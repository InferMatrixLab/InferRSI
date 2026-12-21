"""Checkout and isolated package reads share one skill projection contract."""

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from importlib.resources import files

import pytest

from inferrsi.knowledge.atomic import (
    _skill_build,
    _skill_owners,
    _source_snapshot,
    knowledge_find,
    knowledge_operations,
    knowledge_store,
    skill_catalog,
    source_catalog,
)
from inferrsi.knowledge.atomic._skill_selection import indexed_skill
from inferrsi.knowledge.atomic.catalog_selection import CatalogSelection
from inferrsi.knowledge.atomic.decision_cards import project_decision_card
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.atomic.searchspace_index import (
    LAYERS,
    MATRIX,
    StaleSearchspaceIndex,
    load_searchspace_index,
)
from tests.knowledge.test_skill_catalog_build import candidate, commit, git
from tests.knowledge.test_skill_catalog_build import project as project
from tools.knowledge import build_skill_index as builder

REGISTRY = "data/skill_library/skill-index.json"
OWNER = "systems/platforms/cuda/prefetch"
BODY = f"data/skill_library/{OWNER}/SKILL.md"


@pytest.fixture
def library(project, monkeypatch, request):
    source = project / builder.LIBRARY
    (source / "records").mkdir()
    builder._write(source / "_compiled", builder.build_index(project, commit(project)))
    if request.param != "legacy":
        candidate(source / OWNER)
        (source / OWNER / "sample.txt").write_bytes(b"Example")
        pin = commit(project)
    if request.param == "checkout":
        root = source
    else:
        root = project / "package/inferrsi/knowledge/data/skill_library"
        shutil.copytree(source, root)
        if request.param == "derived":
            builder._write(root, builder.build_catalog(project, pin))

    def package(name):
        return root.parents[2] if name == "inferrsi" else files(name)

    for module in (knowledge_operations, knowledge_find, source_catalog, knowledge_store):
        monkeypatch.setattr(module, "files", package)
    return root


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_released_records_preserve_live_checkout_skill_owners(library, project, monkeypatch):
    from tests.fixtures import legacy_catalog

    monkeypatch.setattr(legacy_catalog, "files", source_catalog.files)
    head = git(project, "rev-parse", "HEAD")
    with legacy_catalog.released_catalog():
        records = KnowledgeReader().records()
        reader = KnowledgeReader()
        archived = "xdit.cuda.diffusion.parallelism_freshness_and_topology"
        assert reader.record(archived) == records[archived]
        for name in ("old", "prefetch"):
            identity = source_catalog.packaged_skill_id(name, "cuda")
            record = reader.record(identity)
            assert record == records[identity]
            assert record["sources"][0]["commit"] == head
            bundle = reader.read("package:" + identity)
            assert json.loads(bundle._skill_snapshot)["source_revision"] == head


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_installed_copy_keeps_checkout_skill_owners(library, project):
    from tests.fixtures.legacy_catalog import stage_checkout_catalog

    installed = shutil.copytree(library, project / "package/inferrsi/knowledge/data/skill_library")
    stage_checkout_catalog(library, installed)
    assert list(source_catalog.skill_views(installed)) == list(source_catalog.skill_views(library))


@pytest.mark.parametrize("library", ["derived", "checkout"], indirect=True)
def test_candidate_visible_with_git_pin_and_delivered_registry(library, project):
    records = {r["title"]: r for r in source_catalog.search_knowledge(repo="inferrsi")}
    assert records.keys() == {"old", "prefetch"}
    record = records["prefetch"]
    ref = "package:" + record["id"]
    reader = KnowledgeReader()
    hit, = reader.find("prefetch", pin_material=True, decision_cards=True)["items"]
    assert hit["material_ref"] == ref and hit["body_resource"] == BODY
    revision = hit["revision"]
    assert hit["decision_card"]["ref"] == ref
    assert hit["decision_card"]["revision"] == revision
    targeted, = reader.find("prefetch", kinds=("skill",), backend="cuda",
                            pin_material=True)["items"]
    assert (targeted["material_ref"], targeted["revision"]) == (ref, revision)
    resolved = reader.read_resolved(ref, revision=revision)
    bundle = resolved[1]
    raw = bundle.content[REGISTRY]
    git_bytes = (project / builder.LIBRARY / "skill-index.json").read_bytes()
    assert raw != git_bytes
    git_hash = hashlib.sha256(git_bytes).hexdigest()
    assert record["source_files"][_source_snapshot.REGISTRY] == git_hash
    assert bundle.view()["resources"][REGISTRY] == hashlib.sha256(raw).hexdigest()
    assert not any("_compiled" in path for path in bundle.content)
    assert json.loads(bundle.content["record.json"]) == record
    direct = reader.collect(ids=[ref], revisions={ref: revision}, context_bytes=65536)
    packed = reader.pack_find_hits([hit], cue="prefetch", limit=1, context_bytes=65536)
    for result in (direct, packed):
        assert not result["context_omissions"]
        context, = result["contexts"]
        assert context["revision"] == revision
        assert BODY in {r["path"] for r in context["resources"]}
    assert f"data/skill_library/{OWNER}/notes.md" in {
        r["path"] for r in direct["contexts"][0]["resources"]
    }
    retained, = reader.find("prefetch", kinds=("skill",),
                            retained_source=project / "retained")["items"]
    assert retained["id"] == record["id"]
    assert retained["revision"] == git(project, "rev-parse", "HEAD")
    assert retained["revision"] == record["sources"][0]["commit"]
    assert not git(project, "diff", "--name-only", "--", str(builder.LIBRARY))
    catalog = CatalogSelection()
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    selected = {"ref": ref, "revision": revision, "questions": [], "reason": "prefetch"}
    result = catalog.complete(snapshot["snapshot_id"], [selected], context_bytes=65536,
                              expansion_depth=0, **scope)
    assert result["contexts"][0]["ref"] == ref
    if library != project / builder.LIBRARY:
        (library / "_compiled/_provenance.json").unlink()
    card = project_decision_card(resolved, reference=ref, revision=revision)
    assert card["card"]["atom"]["kind"] == "skill"


@pytest.mark.parametrize("library", ["legacy", "derived"], indirect=True)
def test_isolated_package_reads_need_neither_git_nor_yaml(library, monkeypatch):
    def unexpected(*args):
        pytest.fail("an installed package must use its own snapshot")

    monkeypatch.setattr(_skill_build.subprocess, "run", unexpected)
    monkeypatch.setattr(skill_catalog, "_yaml", unexpected)
    ref = "package:" + source_catalog.packaged_skill_id("old", "cuda")
    reader = KnowledgeReader()
    record = reader.record(ref.removeprefix("package:"))
    assert record["backend"] == "cuda" and record["title"] == "old"
    first = reader.read(ref)
    revision = first.view()["revision"]
    held = KnowledgeReader().read_resolved(ref, revision=revision)
    assert held[1].view() == first.view()
    result = reader.collect(ids=[ref], revisions={ref: revision}, context_bytes=65536)
    assert not result["context_omissions"] and result["contexts"][0]["ref"] == ref
    manifest = library / "_compiled/_provenance.json"
    if json.loads(manifest.read_bytes())["schema_version"] == 1:
        # Historical callers have no private evidence and retain exact map equality.
        held = (ref, replace(first, _skill_snapshot=None))
    manifest.unlink()
    with pytest.raises(FileNotFoundError):
        KnowledgeReader().read(ref)
    card = project_decision_card(held, reference=ref, revision=revision)
    assert card["card"]["atom"]["kind"] == "skill"


@pytest.mark.parametrize("library", ["legacy", "derived"], indirect=True)
def test_only_legacy_projection_can_skip_registry_fingerprint(library):
    reader = KnowledgeReader()
    identity = source_catalog.packaged_skill_id("old", "cuda")
    assert reader.record(identity)
    registry = library / "skill-index.json"
    registry.write_bytes(registry.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="registry changed"):
        reader.read("package:" + identity)
    with pytest.raises(ValueError, match="registry disagrees"):
        source_catalog.knowledge_records()
    if "prefetch" in json.loads(registry.read_bytes())["skills"]:
        with pytest.raises(ValueError, match="registry disagrees"):
            source_catalog.knowledge_records(file_fingerprints=False)
    else:
        record, = source_catalog.knowledge_records(file_fingerprints=False)
        assert "source_files" not in record
    registry.unlink()
    # A document-only read must not authorize a skill that lost its index.
    assert REGISTRY not in reader._skill_library()[0]
    with pytest.raises(ValueError, match="Missing packaged skill registry"):
        reader.read("package:" + identity)
    with pytest.raises(FileNotFoundError):
        KnowledgeReader().read("package:" + identity)


@pytest.mark.parametrize("library", ["legacy", "derived"], indirect=True)
def test_held_record_survives_drift_without_granting_context_or_pinned_access(library):
    reader = KnowledgeReader()
    ref = "package:" + source_catalog.packaged_skill_id("old", "cuda")
    revision = reader.read(ref).revision
    resources = dict(reader._skill_library()[0])
    del resources[REGISTRY]
    hashes = {path: hashlib.sha256(raw).hexdigest() for path, raw in resources.items()}
    reader._library = resources, "sha256:" + knowledge_operations._hash(
        knowledge_operations._json(hashes),
    )

    explicit = reader.collect(ids=[ref], context_bytes=65536)
    assert explicit["items"] and not explicit["contexts"], explicit["omissions"]
    assert explicit["context_omissions"][0]["reason"] == "index_unavailable"
    pinned = reader.collect(ids=[ref], revisions={ref: revision})
    assert pinned["omissions"][0]["reason"] == "unavailable_revision"


@pytest.mark.parametrize("library", ["derived"], indirect=True)
def test_projection_proof_is_specific_to_the_same_snapshot_and_exact_owner(library):
    reader = KnowledgeReader()
    ref = "package:" + source_catalog.packaged_skill_id("prefetch", "cuda")
    bundle = reader.read(ref)
    view = {**bundle.view(), "authority": "package"}
    record = json.loads(bundle.content["record.json"])
    proof = bundle._skill_snapshot
    snapshot = json.loads(proof)
    assert indexed_skill(record, view, bundle.content, snapshot=proof)[0] == BODY
    other = {
        "source_revision": "f" * 40,
        "registry": {**snapshot["registry"], "sha256": "f" * 64},
        "derived_registry_sha256": "f" * 64,
    }
    for invalid in [None, *(json.dumps({**snapshot, k: v}).encode() for k, v in other.items())]:
        held = replace(bundle, _skill_snapshot=invalid)
        assert held.view() == bundle.view()
        with pytest.raises(ValueError, match="snapshot|projection"):
            project_decision_card((ref, held), reference=ref, revision=view["revision"])
    wrong = {**view["resources"], REGISTRY: snapshot["registry"]["sha256"]}
    with pytest.raises(ValueError, match="snapshot"):
        indexed_skill(record, {**view, "resources": wrong}, bundle.content, snapshot=proof)
    for path, data in [
        (REGISTRY, bundle.content[REGISTRY] + b" "),
        (BODY, b"Altered body"),
        (f"data/skill_library/{OWNER}/unrecorded.txt", b"Extra"),
        (f"data/skill_library/{OWNER}/notes.md", None),
    ]:
        content = dict(bundle.content)
        if data is None:
            del content[path]
        else:
            content[path] = data
        with pytest.raises(ValueError, match="snapshot"):
            indexed_skill(record, view, content, snapshot=proof)


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
@pytest.mark.parametrize("staged", [False, True])
def test_missing_only_committed_addition_cannot_restore_the_reviewed_catalog(
    library, project, staged,
):
    (library / OWNER / "SKILL.md").unlink()
    if staged:
        git(project, "add", "-u")
    with pytest.raises(ValueError, match="input paths differ"):
        builder.build_catalog(project, "HEAD")
    with pytest.raises(ValueError, match="input paths differ"):
        list(source_catalog.skill_views(library))
    with pytest.raises(ValueError, match="input paths differ"):
        KnowledgeReader().record(source_catalog.packaged_skill_id("old", "cuda"))
    with pytest.raises(ValueError, match="input paths differ"):
        skill_catalog.skill_registrations(library)
    with pytest.raises(ValueError, match="input paths differ"):
        KnowledgeReader().find("prefetch", kinds=("skill",))


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
@pytest.mark.parametrize("operation", ["collect", "identities", "owners", "cases"])
def test_checkout_inventory_rejects_missing_committed_entries(library, operation):
    (library / OWNER / "SKILL.md").unlink()
    reader = KnowledgeReader(skill_root=library, include_package=False)
    with pytest.raises(ValueError, match="input paths differ"):
        if operation == "collect":
            reader.collect(kind="skill", include_package=False)
        else:
            getattr(reader, operation)()


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_collect_checks_one_fresh_inventory_after_targeted_reads(library, monkeypatch):
    reader = KnowledgeReader(skill_root=library, include_package=False)
    calls = []
    run = _skill_owners._git

    def capture(project, *args):
        calls.append(args[0])
        return run(project, *args)

    monkeypatch.setattr(_skill_owners, "_git", capture)
    reader.read("checkout:prefetch")
    assert not calls
    result = reader.collect(kind="skill", include_package=False)
    assert len(result["items"]) == 2
    assert calls == ["ls-tree"]
    (library / OWNER / "SKILL.md").unlink()
    with pytest.raises(ValueError, match="input paths differ"):
        reader.identities()


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_no_yaml_fallback_still_checks_for_missing_owners(library, project, monkeypatch):
    candidate(library / "playbooks/another")
    commit(project)
    monkeypatch.setitem(sys.modules, "yaml", None)
    old, = source_catalog.skill_views(library)
    assert old["title"] == "old"
    (library / OWNER / "SKILL.md").unlink()
    with pytest.raises(ValueError, match="input paths differ"):
        list(source_catalog.skill_views(library))


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_find_checks_head_once_for_the_catalog_not_per_hit(library, project, monkeypatch):
    candidate(library / "playbooks/another")
    commit(project)
    run = _skill_build.subprocess.run
    discover = _skill_owners._documents
    calls = []
    scans = []

    def scan(root):
        scans.append(root)
        return discover(root)

    def capture(command, *args, **kwargs):
        if "ls-tree" in command:
            calls.append(command)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(_skill_build.subprocess, "run", capture)
    monkeypatch.setattr(_skill_owners, "_documents", scan)
    hits = KnowledgeReader(skill_root=library).find(
        "cuda Candidate", kinds=("skill",), include_package=False,
        pin_material=True, decision_cards=True,
    )["items"]
    assert len(hits) == 2
    assert all(hit["decision_card"]["revision"] == hit["revision"] for hit in hits)
    assert len(calls) == 1
    # The corpus and the live read previews each observe the checkout once.
    assert len(scans) == 2


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_discovery_reuse_still_rechecks_live_entries_and_registration(library):
    reader = KnowledgeReader(skill_root=library)
    ref = "checkout:prefetch"
    pin = reader.read(ref).revision
    body = library / OWNER / "SKILL.md"
    body.write_bytes(body.read_bytes() + b"New instructions\n")
    with pytest.raises(knowledge_operations.UnavailableRevision):
        reader.read(ref, revision=pin)
    index = library / "skill-index.json"
    registry = json.loads(index.read_bytes())
    registry["skills"]["old"]["path"] = "moved/old"
    index.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown skill: old"):
        reader.read(ref)


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("change", ["add", "edit", "delete"])
def test_router_drift_cannot_hide_a_committed_engine(project, staged, change):
    root = project / builder.LIBRARY
    builder._write(root / "_compiled", builder.build_index(project, commit(project)))
    owner = root / "systems/engines/runner"
    candidate(owner, backend="common")
    manifest = root / _skill_owners.ROUTES
    if change != "add":
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(b'{"sources":[]}')
    commit(project)
    if change == "delete":
        manifest.unlink()
        manifest.parent.rmdir()
        manifest.parent.parent.rmdir()
    else:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_bytes(b'{"sources":[{"skill":"runner"}]}')

    for missing in (False, True):
        if missing:
            (owner / "SKILL.md").unlink()
        if staged:
            git(project, "add", ".")
        with pytest.raises(ValueError, match="differ from the source revision"):
            list(source_catalog.skill_views(root))
        with pytest.raises(ValueError, match="differ from the source revision"):
            skill_catalog.skill_registrations(root)
        reader = KnowledgeReader(skill_root=root, include_package=False)
        with pytest.raises(ValueError, match="differ from the source revision"):
            reader.identities()


def test_router_and_sub_skill_entries_are_not_checkout_owners(project, monkeypatch):
    source = project / builder.LIBRARY
    revision = commit(project)
    builder._write(source / "_compiled", builder.build_index(project, revision))
    research = source / "workflows/research/inference-engine-research"
    excluded = [
        research, source / "systems/engines/runner", source / "methods/old/sub-skills/detail",
    ]
    for directory in excluded:
        candidate(directory)
    (research / "references").mkdir()
    manifest = source / _skill_owners.ROUTES
    manifest.write_bytes(b'{"sources":[{"skill":"runner"}]}\n')
    (project / ".gitattributes").write_bytes(b"source-manifest.json text eol=crlf\n")
    commit(project)
    manifest.unlink()
    git(project, "checkout", "--", manifest.relative_to(project).as_posix())
    assert b"\r\n" in manifest.read_bytes()
    for directory in excluded:
        (directory / "SKILL.md").unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("A complete reviewed index needs no rebuild")

    monkeypatch.setattr(_skill_build, "build_catalog", unexpected)
    record, = source_catalog.skill_views(source)
    assert record["sources"][0]["commit"] == revision
    assert set(skill_catalog.skill_registrations(source)) == {"old"}


def test_source_archive_without_git_retains_the_reviewed_snapshot(project, monkeypatch):
    source = project / builder.LIBRARY
    revision = commit(project)
    builder._write(source / "_compiled", builder.build_index(project, revision))
    archive = shutil.copytree(source, project / "archive" / builder.LIBRARY)

    def unexpected(*args, **kwargs):
        pytest.fail("A source archive must not consult an enclosing repository")

    monkeypatch.setattr(_skill_build.subprocess, "run", unexpected)
    record, = source_catalog.skill_views(archive)
    assert record["sources"][0]["commit"] == revision
    assert set(skill_catalog.skill_registrations(archive)) == {"old"}


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_reader_reuses_the_verified_checkout_across_owners(library, monkeypatch):
    reader = KnowledgeReader()
    identity = source_catalog.packaged_skill_id("prefetch", "cuda")
    assert reader.record(identity)

    def unexpected(*args):
        pytest.fail("the catalog was already captured for this reader")

    monkeypatch.setattr(_skill_build, "build_catalog", unexpected)
    records = reader.records()
    assert len(records) == 2
    for key in records:
        assert json.loads(reader.read("package:" + key).content["record.json"]) == records[key]


def _matrix(project):
    matrix = project / MATRIX
    matrix.parent.mkdir()
    matrix.write_text("".join(
        f"## {number} · {heading}\n| Lifecycle step | Candidate Skills |\n"
        for number, heading in LAYERS.items()
    ), encoding="utf-8")


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
@pytest.mark.parametrize("remaining", [False, True])
def test_fresh_coordinates_reject_missing_committed_owners(library, project, remaining):
    _matrix(project)
    if remaining:
        candidate(library / "playbooks/another")
        commit(project)
    assert "prefetch" in dict(load_searchspace_index(project).ranking_skills())
    (library / OWNER / "SKILL.md").unlink()
    with pytest.raises(StaleSearchspaceIndex, match="sources are missing or invalid"):
        load_searchspace_index(project)


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_coordinate_inputs_include_new_owners_and_detect_further_additions(library, project):
    _matrix(project)
    index = load_searchspace_index(project)
    entry = index.entry(skill_root=library, skill_id="prefetch", path=f"{OWNER}/SKILL.md")
    assert entry.state == "unknown" and not entry.coordinates
    index.require_current()
    candidate(library / "playbooks/another")
    with pytest.raises(StaleSearchspaceIndex):
        index.require_current()
    with pytest.raises(ValueError, match="differ from the source revision"):
        source_catalog.knowledge_records()
