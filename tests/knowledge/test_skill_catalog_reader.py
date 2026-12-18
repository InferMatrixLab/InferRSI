"""Checkout and isolated package reads share one skill projection contract."""

import hashlib
import json
import shutil
from dataclasses import replace
from importlib.resources import files

import pytest

from inferrsi.knowledge.atomic import (
    _skill_build,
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

    monkeypatch.setattr(_skill_build, "_git", unexpected)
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


@pytest.mark.parametrize("library", ["checkout"], indirect=True)
def test_coordinate_inputs_include_new_owners_and_detect_further_additions(library, project):
    matrix = project / MATRIX
    matrix.parent.mkdir()
    matrix.write_text("".join(
        f"## {number} · {heading}\n| Lifecycle step | Candidate Skills |\n"
        for number, heading in LAYERS.items()
    ), encoding="utf-8")
    index = load_searchspace_index(project)
    entry = index.entry(skill_root=library, skill_id="prefetch", path=f"{OWNER}/SKILL.md")
    assert entry.state == "unknown" and not entry.coordinates
    index.require_current()
    candidate(library / "playbooks/another")
    with pytest.raises(StaleSearchspaceIndex):
        index.require_current()
    with pytest.raises(ValueError, match="differ from the source revision"):
        source_catalog.knowledge_records()
