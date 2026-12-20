import json
import shutil
import subprocess
import sys
import zipfile
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from inferrsi.knowledge.atomic import knowledge_find, knowledge_operations, source_catalog
from inferrsi.knowledge.atomic.generation import filesystem_root
from inferrsi.knowledge.knowledge_find import installed_skill_root
from inferrsi.knowledge.knowledge_operations import (
    Bundle,
    IdentityError,
    KnowledgeReader,
    RevisionConflict,
    resolve_resource_key,
    safe_path,
    service_body,
    service_resources,
)

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows extended-length filesystem paths")
def test_deep_installed_library_keeps_find_read_and_retained_material(tmp_path, monkeypatch):
    from tests.fixtures.legacy_catalog import stage_checkout_catalog

    query = "reproducible diffusion baseline correctness fixed seed end to end benchmark design"

    def lookup(reader):
        result = reader.find(query, backend="cuda", limit=3, pin_material=True)
        hits = result["items"]
        assert any("--installed-library" in hit["material_read_args"] for hit in hits)
        return result, [reader.read_hit(hit) for hit in hits]

    def retain(destination):
        reader = KnowledgeReader()
        # Exercise only the installed source, independent of the snapshot destination depth.
        destination = filesystem_root(destination)
        result = reader.find(query, backend="cuda", limit=1, retained_source=destination)
        hit, = result["items"]
        return result, reader.read_hit(hit, retained_source=destination / hit["id"])

    expected = lookup(KnowledgeReader())
    retained = retain(tmp_path / "short")
    identity = "inferrsi.common.skills.inference_benchmark_design"
    record = source_catalog.lookup_record(identity)
    link = record["skill_metadata"]["references"][0]
    linked = service_body(record, link)

    # Use the extended spelling only to populate and remove the test installation.
    with TemporaryDirectory(dir=filesystem_root(tmp_path)) as stage:
        base = tmp_path / Path(stage).name
        package = base / ("p" * max(1, 175 - len(str(base)))) / "inferrsi"
        data = filesystem_root(package) / "knowledge" / "data"
        source = filesystem_root(files("inferrsi.knowledge") / "data")
        shutil.copytree(source, data)
        stage_checkout_catalog(source / "skill_library", data / "skill_library")
        for module in (knowledge_find, knowledge_operations, source_catalog):
            monkeypatch.setattr(module, "files", lambda name: (
                package if name == "inferrsi" else package / "knowledge"
            ))
        root = package / "knowledge" / "data" / "skill_library"
        assert lookup(KnowledgeReader()) == expected
        assert lookup(KnowledgeReader(skill_root=root)) == expected
        assert lookup(KnowledgeReader(skill_root=filesystem_root(root))) == expected
        assert retain(tmp_path / "deep") == retained
        assert service_body(record, link) == linked
        assert service_resources(record)[linked[0]] == linked[1]
        with pytest.raises(ValueError, match="Unsafe bundle path"):
            service_body(record, "../" * 10 + "outside")

        body = filesystem_root(package) / "knowledge" / record["skill_documents"]["original"]
        body.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="Stale skill metadata"):
            KnowledgeReader().read("package:" + identity)
        body.unlink()
        with pytest.raises(ValueError, match="Unknown skill"):
            KnowledgeReader().find(query)


def test_package_traversable_is_not_coerced_to_a_filesystem_path(tmp_path, monkeypatch):
    key = "data/skill_library/demo/SKILL.md"
    record = {"skill_documents": {"original": key}}
    with zipfile.ZipFile(tmp_path / "package.zip", "w") as archive:
        archive.writestr("knowledge/" + key, "content")
        archive.writestr("knowledge/data/skill_library/records/README.md", "")
        package = zipfile.Path(archive)
        for module in (knowledge_operations, source_catalog):
            monkeypatch.setattr(module, "files", lambda _: package)
        assert service_body(record, key)[:2] == (key, b"content")
        assert service_resources(record)[key] == b"content"
        assert source_catalog.knowledge_records(include_skill_views=False) == []


@pytest.mark.parametrize(("reader_options", "find_options", "expected_ref"), [
    ({"include_package": False}, {}, "checkout:cgroup-resource-controls"),
    ({}, {"include_package": False}, "checkout:cgroup-resource-controls"),
    ({}, {}, "package:inferrsi.common.skills.cgroup_resource_controls"),
], ids=("reader-scope", "call-scope", "default-scope"))
def test_installed_skill_find_pin_reopens(reader_options, find_options, expected_ref):
    reader = KnowledgeReader(skill_root=installed_skill_root(), **reader_options)
    hit, = reader.find("cgroupv2", kinds=("skill",), limit=1, pin_material=True,
                       **find_options)["items"]
    view, context = reader.read_hit(hit)
    assert hit["material_ref"] == view["ref"] == context["ref"] == expected_ref
    assert hit["revision"] == view["revision"] == context["revision"]
    assert hit["body_resource"] == view["content_resource"]
    assert "cpu.max" in view["content"]


def test_checkout_only_find_does_not_fall_back_to_package_without_yaml(monkeypatch):
    from inferrsi.knowledge.knowledge_find import find, load_corpus

    corpus = load_corpus(installed_skill_root(), kinds=("skill",), include_package=False)
    monkeypatch.setitem(sys.modules, "yaml", None)
    hit, = find("cgroupv2", corpus, limit=1)["items"]
    assert "read_args" not in hit
    assert "[skills]" in hit["unreadable"]


def test_retained_service_read_obeys_package_scope(tmp_path):
    default = KnowledgeReader()
    destination = tmp_path / "service"
    result = default.find("cgroupv2", limit=1, retained_source=destination)
    hit, = result["items"]
    material = destination / hit["id"]
    view, _ = default.read_hit(hit, retained_source=material)
    assert view["content"]

    checkout_only = KnowledgeReader(include_package=False)
    with pytest.raises(ValueError, match="requires the installed package catalog"):
        checkout_only.find("cgroupv2", retained_source=tmp_path / "disabled")
    with pytest.raises(ValueError, match="requires the installed package catalog"):
        checkout_only.read_hit(hit, retained_source=material)


def test_service_attachments_belong_to_the_source_record_or_a_declared_edition(legacy_records):
    from inferrsi.knowledge.catalog import lookup_record

    record = lookup_record("vllm.common.llm.bounded_serving_measurement", file_fingerprints=False)
    primary, metadata, _ = service_body(record)
    assert primary == "record.json" and json.loads(metadata)["id"] == record["id"]
    edition = record["skill_documents"]["en"]
    assert service_body(record, edition)[:2] == (
        edition, (ROOT / edition.removeprefix("data/skill_library/")).read_bytes(),
    )
    skill = lookup_record("inferrsi.common.skills.inference_benchmark_design",
                          file_fingerprints=False)
    link = next(name for name in skill["skill_metadata"]["references"] if name.startswith("../"))
    path, raw, _ = service_body(skill, link + "#section")
    assert raw == (ROOT / path.removeprefix("data/skill_library/")).read_bytes()
    with pytest.raises(ValueError, match="Unknown resource"):
        service_body(skill, "data/skill_library/systems/frameworks/mlx/"
                            "lazy-evaluation-stream-lifetimes/SKILL.md")
    with pytest.raises(ValueError, match="Unsafe bundle path"):
        service_body(skill, "")


def test_normalized_sources_and_original_catalog_identity(legacy_records):
    reader = KnowledgeReader(skill_root=ROOT)
    repository = reader.read("audit-vllm-kv-lifetimes")
    paper = reader.read("calibrate-serving-simulation")
    case = reader.read("case.admission-drain-occupancy")
    assert repository.metadata["sources"][0]["type"] == "git"
    assert paper.metadata["sources"][0]["type"] == "paper"
    assert "commit" not in paper.metadata["sources"][0]
    assert case.metadata["sources"][0]["type"] == "internal"
    assert case.metadata["state"] == "historical_observation"
    record = reader.read("vllm.common.llm.runtime_and_kv_ownership")
    assert record.metadata["state"] == "imported"
    assert record.metadata["tier"] == "contribution"
    assert not any("zh-CN" in path for path in record.content)
    assert any(path.endswith("architecture-search-space/SKILL.md") for path in record.content)
    assert any(path.endswith("LICENSE") for path in record.content)
    assert record.dependencies["data/skill_library"].startswith("sha256:")


def test_resource_only_change_invalidates_old_snapshot_revision(tmp_path):
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\nname: selected\ndescription: test\n---\nBody")
    resource = directory / "notes.md"
    resource.write_text("first")
    reader = KnowledgeReader(skill_root=tmp_path)
    original = reader.read("selected")
    assert reader.resource("selected", "selected/notes.md", revision=original.revision) == b"first"
    resource.write_text("second")
    assert reader.read("selected").revision != original.revision
    with pytest.raises(RevisionConflict):
        reader.resource("selected", "selected/notes.md", revision=original.revision)


def test_default_checkout_reads_preserve_pre_catalog_revision(tmp_path):
    owner = tmp_path / "demo"
    owner.mkdir()
    core = b"---\nname: demo\ndescription: Test demo\n---\nProcedure"
    (owner / "SKILL.md").write_bytes(core)
    (owner / "notes.md").write_bytes(b"Owner reference")
    (owner / "metadata.json").write_text(json.dumps({
        "backend": "ascend", "references": ["notes.md"],
        "provenance_readsets": ["../evidence.txt"],
        "sources": [{"type": "unknown", "third_party_notices": "../NOTICE"}],
    }), encoding="utf-8")
    for name in ("LICENSE", "NOTICE", "evidence.txt"):
        (tmp_path / name).write_bytes(b"External source")
    # Produced by the pre-catalog reader on these exact fixture bytes. This pin
    # covers both the resource manifest and normalized metadata/dependencies.
    revision = "sha256:ae8e211aff1bbf0e98080f6a804fb3e43e78e67f8852c2f2a329a4433cf61982"
    ref = "checkout:demo"
    reader = KnowledgeReader(skill_root=tmp_path)
    bundle = reader.read(ref, revision=revision)
    assert set(bundle.content) == {"demo/SKILL.md", "demo/metadata.json", "demo/notes.md"}
    assert reader.resource(ref, "demo/SKILL.md", revision=revision) == core
    result = reader.collect(ids=[ref], revisions={ref: revision})
    assert not result["omissions"]
    assert result["items"][0]["revision"] == revision


def test_collect_limits_omissions_and_shared_resource_revision():
    reader = KnowledgeReader(skill_root=ROOT)
    selected = reader.read("inference-benchmark-design")
    shared = (
        "casebooks/inference/inference-optimization-casebook/cases/admission-drain-occupancy.md"
    )
    assert shared in selected.content and shared in selected.dependencies
    result = reader.collect(
        ids=["inference-benchmark-design", "dense-performance-evidence"], limit=1
    )
    assert len(result["items"]) == 1
    assert result["omissions"] == [{"id": "dense-performance-evidence", "reason": "output_limit"}]
    limited = reader.collect(ids=["calibrate-serving-simulation"], max_bytes=1, material=True)
    assert limited["no_match"] and limited["omissions"]
    missing = reader.collect(ids=["not-a-real-id"])
    assert missing["no_match"] and missing["omissions"]
    with pytest.raises(ValueError, match="explicit IDs"):
        reader.collect(query="doesnotmatchanyrecord", ids=["calibrate-serving-simulation"])


def test_collect_filters_and_revision_conflicts(legacy_records):
    reader = KnowledgeReader()
    result = reader.collect(repo="flashinfer", tier="dependency", material=True)
    assert len(result["items"]) == 1
    item = result["items"][0]
    assert json.loads(item["content"])["id"] == item["id"]
    assert item["sources"][0]["type"] == "git"
    assert item["authority"] == "package" and item["ref"] == f"package:{item['id']}"
    conflict = reader.collect(ids=[item["id"]], revisions={item["id"]: "sha256:" + "0" * 64})
    assert conflict["no_match"]
    assert conflict["omissions"][0]["reason"] == "unavailable_revision"


def _case(root: Path, identity: str) -> None:
    cases = root / "owner" / "cases"
    cases.mkdir(parents=True)
    (root / "owner" / "SKILL.md").write_text(
        "---\nname: owner\ndescription: test\n---\nBody", encoding="utf-8"
    )
    (cases / "note.md").write_text("observation", encoding="utf-8")
    record = {
        "id": identity,
        "kind": "case",
        "state": "historical_observation",
        "content": "note.md",
        "sources": [{"type": "internal", "issue": "local", "artifact": "fixture"}],
        "applicability": [],
        "limitations": [],
        "attribution": "fixture",
    }
    (cases / "note.json").write_text(json.dumps(record), encoding="utf-8")


def test_cross_adapter_collision_is_ambiguous_not_shadowed(tmp_path):
    package_id = KnowledgeReader().identities()[0].partition(":")[2]
    _case(tmp_path, package_id)
    reader = KnowledgeReader(skill_root=tmp_path)
    with pytest.raises(IdentityError, match="Ambiguous") as error:
        reader.read(package_id)
    assert error.value.code == "ambiguous_identity"
    assert reader.read(f"checkout:{package_id}").metadata["kind"] == "case"
    assert reader.read(f"package:{package_id}").metadata["kind"] == "knowledge"
    explicit = reader.collect(ids=[package_id])
    assert explicit["no_match"] and explicit["omissions"][0]["reason"] == "ambiguous_identity"
    everything = reader.collect(kind="case", limit=100)
    assert package_id in everything["collisions"]
    assert [item["ref"] for item in everything["items"]] == [f"checkout:{package_id}"]


def test_every_package_record_normalizes_with_legacy_types_kept(legacy_records):
    reader = KnowledgeReader()
    references = reader.identities()
    legacy = []
    for reference in references:
        bundle = reader.read(reference)
        legacy += [s for s in bundle.metadata["sources"] if "original_type" in s]
    assert references and legacy
    assert all(s["type"] in ("git", "unknown") for s in legacy)
    unknown = [s for s in legacy if s["type"] == "unknown"]
    assert unknown and all("commit" not in s or s["original_type"] for s in unknown)
    result = reader.collect(limit=len(references))
    assert not [o for o in result["omissions"] if o["reason"] == "invalid"]


def test_malformed_items_are_reported_not_raised(tmp_path):
    _case(tmp_path, "case.no-sources")
    record = tmp_path / "owner" / "cases" / "note.json"
    record.write_text(record.read_text(encoding="utf-8").replace('"sources"', '"x"'), "utf-8")
    reader = KnowledgeReader(skill_root=tmp_path)
    result = reader.collect(ids=["case.no-sources", "owner"])
    assert [o["reason"] for o in result["omissions"]] == ["invalid"]
    assert [item["ref"] for item in result["items"]] == ["checkout:owner"]


def test_incidental_files_and_hashes_do_not_affect_reads(tmp_path):
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\nname: selected\ndescription: t\n---\nBody")
    before = KnowledgeReader(skill_root=tmp_path).read("selected").revision
    (directory / "__pycache__").mkdir()
    (directory / "__pycache__" / "x.pyc").write_bytes(b"\0")
    reader = KnowledgeReader(skill_root=tmp_path)
    assert reader.read("selected").revision == before
    from inferrsi.knowledge.knowledge_find import find, load_corpus

    assert find("sha256", load_corpus(tmp_path, kinds=("skill",)))["no_match"]


def test_qualified_identity_rules(tmp_path):
    _case(tmp_path, "case.local-only")
    reader = KnowledgeReader(skill_root=tmp_path)
    assert reader.resolve("case.local-only") == "checkout:case.local-only"
    for reference, code in [
        ("package:case.local-only", "unknown_identity"),
        ("elsewhere:case.local-only", "invalid_identity"),
        ("Bad ID", "invalid_identity"),
    ]:
        with pytest.raises(IdentityError) as error:
            reader.resolve(reference)
        assert error.value.code == code
    duplicate = reader.collect(ids=["case.local-only", "checkout:case.local-only"])
    assert len(duplicate["items"]) == 1
    assert duplicate["omissions"][0]["reason"] == "duplicate_identity"
    package_filter = reader.collect(ids=["case.local-only"], repo="flashinfer")
    assert package_filter["omissions"] == [{"id": "case.local-only", "reason": "filters"}]


def test_legacy_frontmatter_reference_is_a_dependency(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "SKILL.md").write_text("---\nname: other\ndescription: t\n---\nB")
    target = tmp_path / "other" / "notes.md"
    target.write_text("first")
    (tmp_path / "selected").mkdir()
    (tmp_path / "selected" / "SKILL.md").write_text(
        "---\nname: selected\ndescription: t\nreferences: [../other/notes.md]\n"
        "applicability: {backend: any}\n---\nBody"
    )
    reader = KnowledgeReader(skill_root=tmp_path)
    original = reader.read("selected")
    assert original.metadata["applicability"] == {"backend": "any"}
    assert original.content["other/notes.md"] == b"first"
    assert "other/notes.md" in original.dependencies
    target.write_text("second")
    assert reader.read("selected").revision != original.revision
    target.unlink()
    with pytest.raises(ValueError, match="Missing skill reference"):
        reader.read("selected")


def _declare(root: Path, **fields) -> None:
    path = root / "owner" / "cases" / "note.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, **fields}), encoding="utf-8")


def test_case_required_resources_are_retained_and_checked(tmp_path):
    _case(tmp_path, "case.measured")
    data = tmp_path / "owner" / "cases" / "measurements.csv"
    data.write_text("a,1", encoding="utf-8")
    plain = KnowledgeReader(skill_root=tmp_path).read("case.measured")
    assert plain.metadata["required_resources"] == ["note.md", "case.json"]
    _declare(tmp_path, required_resources=["measurements.csv"])
    reader = KnowledgeReader(skill_root=tmp_path)
    original = reader.read("case.measured")
    assert original.content["measurements.csv"] == b"a,1"
    data.write_text("a,2", encoding="utf-8")
    assert reader.read("case.measured").revision != original.revision
    data.unlink()
    with pytest.raises(ValueError, match="Missing case resource"):
        reader.read("case.measured")
    data.write_text("a,1", encoding="utf-8")
    for fields, message in [
        ({"required_resources": ["../SKILL.md"]}, "Unsafe"),
        ({"required_resources": "measurements.csv"}, "string list"),
        ({"required_resources": ["measurements.csv"] * 2}, "repeat"),
        ({"required_resources": ["case.json"]}, "collides"),
        ({"required_resources": [], "references": ["x.md"]}, "not supported"),
        ({"required_resources": [], "dependencies": {}}, "not supported"),
    ]:
        path = tmp_path / "owner" / "cases" / "note.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record.pop("references", None)
        record.pop("dependencies", None)
        path.write_text(json.dumps({**record, **fields}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            KnowledgeReader(skill_root=tmp_path).read("case.measured")


def test_missing_declared_skill_document_is_explicit():
    reader = KnowledgeReader()
    identity, record = next((i, r) for i, r in reader.records().items() if r.get("skill_documents"))
    library, digest = reader._skill_library()
    target = next(iter(record["skill_documents"].values()))
    reader._library = ({k: v for k, v in library.items() if k != target}, digest)
    with pytest.raises(ValueError, match="Missing declared skill document"):
        reader.read(identity)
    result = reader.collect(ids=[identity])
    assert result["omissions"][0]["reason"] == "invalid"


def test_malformed_checkout_discovery_fails_explicitly(tmp_path):
    _case(tmp_path, "case.broken")
    (tmp_path / "owner" / "cases" / "note.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        KnowledgeReader(skill_root=tmp_path).collect(ids=["owner"])


@pytest.mark.parametrize("path", ["../outside", "/absolute", "a\\b", "C:/outside", "a/../b"])
def test_unsafe_resource_paths_fail(path):
    with pytest.raises(ValueError, match="Unsafe"):
        safe_path(path)


def test_body_links_respect_exact_keys_and_the_bundle_boundary():
    body = "guide/SKILL.md"
    members = {body, "guide/note.md", "note.md", "cases/case.md"}
    assert resolve_resource_key("note.md", body, members) == "note.md"
    assert resolve_resource_key("./note.md", body, members) == "guide/note.md"
    assert resolve_resource_key("note.md#setup", body, members) == "guide/note.md"
    assert resolve_resource_key("guide/note.md#setup", body, members) == "guide/note.md"
    assert resolve_resource_key("../cases/case.md#setup", body, members) == "cases/case.md"
    with pytest.raises(ValueError, match="Unsafe bundle path"):
        resolve_resource_key("../../note.md", body, members)
    with pytest.raises(ValueError, match="Unknown resource"):
        resolve_resource_key("missing.md", body, members)


def _skill(root: Path, name: str = "sk", **frontmatter) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    extra = "".join(f"{key}: {value}\n" for key, value in frontmatter.items())
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test\n{extra}---\nBody", encoding="utf-8"
    )
    return directory


def _junction(link: Path, target: Path) -> None:
    # Junctions need no privilege, but they exist only on Windows and is_symlink()
    # reports False for them, which is exactly the gap under test.
    if not sys.platform.startswith("win"):
        pytest.skip("NTFS junctions are Windows-only")
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"junction unavailable: {result.stdout}{result.stderr}")


def test_directory_junction_cannot_escape_the_skills_root(tmp_path):
    skills = tmp_path / "skills"
    directory = _skill(skills)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("foreign", encoding="utf-8")
    _junction(directory / "linked", outside)
    reader = KnowledgeReader(skill_root=skills)
    with pytest.raises(ValueError, match="escapes the skills root: sk/linked"):
        reader.read("sk")
    result = reader.collect(ids=["sk"], context_bytes=65536)
    assert result["no_match"]
    assert result["omissions"] == [
        {"id": "sk", "reason": "invalid", "detail": "Resource escapes the skills root: sk/linked"}
    ]


def test_junction_cycle_fails_instead_of_recursing(tmp_path):
    skills = tmp_path / "skills"
    _skill(skills)
    _junction(skills / "sk" / "loop", skills / "sk")
    reader = KnowledgeReader(skill_root=skills)
    with pytest.raises(ValueError, match="cycle inside the skills root: sk/loop"):
        reader.read("sk")
    result = reader.collect(ids=["sk"])
    assert result["omissions"][0]["reason"] == "invalid"


def test_unquoted_yaml_date_is_named_and_normalized(tmp_path):
    # YAML parses an unquoted date as datetime.date, which json.dumps cannot encode.
    # The bundle identity is JSON, so ingestion normalizes it to the ISO string
    # instead of failing later at revision time.
    _skill(tmp_path, sources="[{type: unknown, accessed: 2026-10-23}]")
    reader = KnowledgeReader(skill_root=tmp_path)
    bundle = reader.read("sk")
    assert bundle.metadata["sources"][0]["accessed"] == "2026-10-23"
    assert (tmp_path / "sk" / "SKILL.md").read_text(encoding="utf-8").find("2026-10-23") > 0
    quoted = Bundle(
        {**bundle.metadata, "sources": [{"type": "unknown", "accessed": "2026-10-23"}]},
        dict(bundle.content),
        dict(bundle.dependencies),
    )
    assert quoted.revision == bundle.revision
    result = reader.collect(ids=["sk"], material=True)
    assert [item["ref"] for item in result["items"]] == ["checkout:sk"]
    assert "Body" in result["items"][0]["content"]


def test_metadata_without_a_json_form_names_the_field_at_ingestion():
    metadata = {
        "id": "x",
        "kind": "skill",
        "entrypoint": "x/SKILL.md",
        "sources": [{"type": "unknown", "tags": {1, 2}}],
        "applicability": {},
        "state": "candidate",
        "limitations": [],
        "attribution": [],
    }
    with pytest.raises(ValueError, match="metadata.sources\\[0\\].tags.*set"):
        Bundle(metadata, {"x/SKILL.md": b"Body"}, {})


def test_cyclic_alias_is_an_invalid_omission_not_a_crash(tmp_path):
    # YAML aliases can make a container its own descendant; normalization must
    # report that field instead of recursing until the interpreter gives up.
    _skill(tmp_path, applicability="&loop [*loop]")
    _skill(tmp_path, "ok")
    reader = KnowledgeReader(skill_root=tmp_path)
    result = reader.collect(ids=["sk", "ok"])
    assert [item["ref"] for item in result["items"]] == ["checkout:ok"]
    assert [(o["id"], o["reason"]) for o in result["omissions"]] == [("sk", "invalid")]
    assert "metadata.applicability" in result["omissions"][0]["detail"]
    assert "cycle" in result["omissions"][0]["detail"]


def test_malformed_sidecar_is_an_omission_without_aborting_valid_neighbours(tmp_path):
    # Enumeration reads registered names only. Content validation happens when
    # Collect reads the requested owner, so a malformed sidecar attributes the
    # failure to that skill instead of aborting the whole collection.
    _skill(tmp_path, "sk")
    _skill(tmp_path, "ok")
    (tmp_path / "sk" / "metadata.json").write_text(
        '{"applicability": []}', encoding="utf-8"
    )
    reader = KnowledgeReader(skill_root=tmp_path)
    mixed = reader.collect(ids=["sk", "ok"])
    assert [item["ref"] for item in mixed["items"]] == ["checkout:ok"]
    assert [(o["id"], o["reason"]) for o in mixed["omissions"]] == [("sk", "invalid")]
    assert "applicability" in mixed["omissions"][0]["detail"]
    # An unrequested malformed owner must not reach a request that omits it.
    assert [item["ref"] for item in reader.collect(ids=["ok"])["items"]] == ["checkout:ok"]
    assert not reader.collect(ids=["ok"])["omissions"]


@pytest.mark.parametrize(
    "sidecar, field",
    [
        ('{"applicability": []}', "applicability"),
        ('{"applicability": {"scope": ""}}', "applicability"),
        ('{"recommendations": "bad"}', "recommendations"),
        ('{"recommendations": [""]}', "recommendations"),
    ],
)
def test_malformed_declared_fields_stay_invalid_and_strict(tmp_path, sidecar, field):
    # Isolation must not weaken validation: the malformed owner still fails.
    _skill(tmp_path, "sk")
    _skill(tmp_path, "ok")
    (tmp_path / "sk" / "metadata.json").write_text(sidecar, encoding="utf-8")
    result = KnowledgeReader(skill_root=tmp_path).collect(ids=["sk", "ok"])
    assert [item["ref"] for item in result["items"]] == ["checkout:ok"]
    assert [(o["id"], o["reason"]) for o in result["omissions"]] == [("sk", "invalid")]
    assert field in result["omissions"][0]["detail"]


def test_shared_acyclic_reference_is_still_normalized():
    # The same object under two sibling fields is not a cycle.
    shared = {"note": "x"}
    metadata = {
        "id": "x",
        "kind": "skill",
        "entrypoint": "x/SKILL.md",
        "sources": [{"type": "unknown"}],
        "applicability": {"left": shared, "right": shared},
        "state": "candidate",
        "limitations": [],
        "attribution": [],
    }
    bundle = Bundle(metadata, {"x/SKILL.md": b"Body"}, {})
    assert bundle.metadata["applicability"] == {"left": {"note": "x"}, "right": {"note": "x"}}
    assert bundle.revision.startswith("sha256:")


def test_malformed_case_identity_is_rejected_at_registration(tmp_path):
    _case(tmp_path, "Upper.Case")
    with pytest.raises(ValueError, match="Invalid case identity in note.json: 'Upper.Case'"):
        KnowledgeReader(skill_root=tmp_path).identities()
    _declare(tmp_path, id=123)
    with pytest.raises(ValueError, match="Invalid case identity in note.json: 123"):
        KnowledgeReader(skill_root=tmp_path).collect()


def test_revision_keys_use_the_resolved_identity_not_the_spelling(tmp_path):
    _skill(tmp_path)
    reader = KnowledgeReader(skill_root=tmp_path)
    revision = reader.read("sk").revision
    other = "sha256:" + "0" * 64
    for ids, keys in [
        (["sk"], {"checkout:sk": revision}),
        (["checkout:sk"], {"sk": revision}),
        (["sk"], {"checkout:sk": revision, "sk": revision}),
    ]:
        result = reader.collect(ids=ids, revisions=keys)
        assert [(item["ref"], item["revision"]) for item in result["items"]] == [
            ("checkout:sk", revision)
        ]
    unpinned = reader.collect(ids=["checkout:sk"], revisions={"sk": revision})
    assert [item["ref"] for item in unpinned["items"]] == ["checkout:sk"]
    with pytest.raises(
        ValueError, match="Revision requested for an unselected identity: package:x"
    ):
        reader.collect(ids=["sk"], revisions={"package:x": revision})
    with pytest.raises(ValueError, match="Conflicting revisions for the same identity: sk"):
        reader.collect(ids=["sk"], revisions={"checkout:sk": revision, "sk": other})


@pytest.mark.parametrize(("options", "message"), [
    ({"ids": "sk"}, "ids must be a list of identity strings"),
    ({"ids": ["sk", 3]}, "ids must be a list of identity strings"),
    ({"ids": ("sk",)}, "ids must be a list of identity strings"),
    ({"limit": "10"}, "limit must be a positive integer"),
    ({"limit": True}, "limit must be a positive integer"),
    ({"max_bytes": 1.5}, "max_bytes must be a positive integer"),
    ({"revisions": {"sk": 7}}, "revisions must map identity strings"),
])
def test_collect_arguments_are_type_checked_before_selection(options, message):
    with pytest.raises(ValueError, match=message):
        KnowledgeReader().collect(**options)

