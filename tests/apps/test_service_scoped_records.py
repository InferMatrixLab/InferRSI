"""Service sessions retain decision inputs by value and never regain raw access."""

import hashlib
import json
import stat
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.storage import artifacts
from inferrsi.apps.views.dashboard_service import service_inputs
from inferrsi.harness.manager import _state, observe_service_records
from inferrsi.harness.manager.search import indexer_evolution
from inferrsi.harness.records import (
    artifact_primitives,
    decision_capture,
    evidence,
    knowledge_capture,
    service_io,
)
from inferrsi.knowledge.atomic import (
    atom_parts,
    decision_view,
    knowledge_find,
    knowledge_operations,
    records,
    retained_decisions,
)
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from tests.fixtures.service_reuse import call, diagnose, rejected
from tests.fixtures.service_reuse import campaign as campaign
from tests.knowledge.test_decision_view import shared
from tests.knowledge.test_eligibility import END, NOW, TARGET
from tests.knowledge.test_installed_decisions import MemoryGeneration
from tests.knowledge.test_record_contract import action, edge, key, record


@pytest.fixture(scope="module")
def sealed_release():
    """Build the immutable package before starting any guarded service attempt."""
    row, basis = shared()
    row.pop("skill_documents")
    basis["claims"][0]["review"]["evidence"] = "source"
    old, latest = record("old"), record("latest")
    old["claims"][0]["review"].update(state="superseded", replaced_by=edge(latest))
    latest["claims"][0]["description"] = "Replacement body is private"
    disputed = dict(action(edge(old)), id="dispute", evidence_refs=["source"])
    disputed["review"]["state"] = "disputed"
    row["recommendations"].append(disputed)
    inputs = row, basis, old, latest
    library = InstalledKnowledge(MemoryGeneration(*inputs, retain=True))
    return library, tuple(key(source)[0] for source in inputs)


@pytest.fixture(autouse=True)
def package_only(monkeypatch, sealed_release):
    """Permit only immutable release validation, never a copy read back from the attempt."""
    bundles = sealed_release[0].source._bundles.values()
    originals = {id(raw) for bundle in bundles for raw in bundle.content.values()}
    manifests = {stable_json(bundle.manifest()) for bundle in bundles}
    forbidden = []

    def refuse(*args, **kwargs):
        forbidden.append(True)
        raise AssertionError("Attempt fingerprints and legacy catalog access are forbidden")

    def release_hash(raw):
        if id(raw) not in originals and raw not in manifests:
            refuse()
        return hashlib.sha256(raw)

    for module in (artifact_primitives, artifacts, evidence, knowledge_capture,
                   decision_capture, knowledge_find):
        monkeypatch.setattr(module, "hashlib", SimpleNamespace(sha256=refuse))
    for module in knowledge_operations, atom_parts:
        monkeypatch.setattr(module, "hashlib", SimpleNamespace(sha256=release_hash))
    for module in decision_view, retained_decisions:
        monkeypatch.setattr(module, "sha256", release_hash)
    monkeypatch.setattr(knowledge_operations, "knowledge_records", refuse)
    yield
    assert not forbidden


@pytest.fixture
def registered(sealed_release, campaign, monkeypatch, tmp_path):
    call(campaign, "start")
    diagnose(campaign)
    library, refs = sealed_release
    monkeypatch.setattr(InstalledKnowledge, "installed", classmethod(lambda cls: library))
    clock = [NOW]
    for module in records, knowledge_operations:
        monkeypatch.setattr(module, "_now", lambda: clock[0])
    target = tmp_path / "conditions.json"
    target.write_bytes(stable_json(TARGET))
    root = campaign["root"]
    assert main(["find", "cache", "--limit", "1", "--backend", "ascend",
                 "--purpose", "action", "--conditions", str(target), "--session", str(root)]) == 0
    found = json.loads(campaign["capsys"].readouterr().out)
    service_io.no_fingerprints(found)
    assert found["prepared_not_consumed"] is True
    hit, = found["items"]
    assert hit["ref"] == refs[0] and "material_read_args" not in hit
    path = root / found["reference"]["path"]
    search = service_io.read(path)
    receipt = search["items"][0]["decision_receipt"]
    assert receipt["max_bytes"] is None and receipt["omitted"] == 0
    folder = root / search["source_snapshot"]
    assert {p.parent.name for p in folder.glob("*/reviewed.json")} == {
        ref.removeprefix("package:") for ref in refs
    }
    target.unlink()
    return root, path, folder, hit["read_args"], clock, refs[1]


def test_sealed_service_find_never_opens_legacy_catalog(registered, campaign):
    root = registered[0]
    before = (root / "state.json").read_bytes()
    files = set(root.rglob("*"))
    assert rejected(["find", "cache", "--session", str(root)]) == 2
    streams = campaign["capsys"].readouterr()
    assert "--purpose" in streams.err and not streams.out
    assert (root / "state.json").read_bytes() == before
    assert set(root.rglob("*")) == files


def test_service_legacy_validation_cannot_be_used_for_decision_content():
    context = {"ref": "r", "resources": [], "content_bytes": 0}
    doc = {
        "kind": "service_knowledge_context", "context_id": "b", "request": {}, "selection": {},
        "retrieval": {"entrypoint": "read"}, "items": [], "contexts": [context],
        "context_omissions": [], "context_bytes_used": 0,
    }
    assert indexer_evolution._verify_service_capture(stable_json(doc)) == (doc, "verified")
    decision_capture.check_service({}, doc)
    context.update(kind="decision_view", content="unchecked", decision_receipt={})
    assert indexer_evolution._verify_service_capture(stable_json(doc)) == (None, "invalid_format")
    with pytest.raises(ValueError):
        decision_capture.check_service({}, doc)


def test_service_keeps_only_the_pins_for_a_warning_that_fits(registered, campaign, sealed_release):
    root, _, folder, args, _, _ = registered
    _, (ref, _, old, latest) = sealed_release
    assert main(args) == 0
    full = json.loads(campaign["capsys"].readouterr().out)
    expected = {**full["decision_view"], "items": []}
    warning, = expected["warnings"]
    assert warning["ref"] == ref and warning["id"] == "dispute"
    assert warning["reasons"] == ["disputed", "retired_basis"]
    source, = warning["evidence"]
    assert source["locator"] == "layout.py#L12-L17"
    raw = stable_json(expected)
    assert main([*args, "--max-bytes", str(len(raw))]) == 0
    opened = json.loads(campaign["capsys"].readouterr().out)
    service_io.no_fingerprints(opened)
    receipt = opened["decision_receipt"]
    assert not receipt["delivered"] and receipt["bytes"] == len(raw)
    assert {pin["ref"] for pin in receipt["sources"]} == {ref, old, latest}
    saved = service_io.read(root / opened["reference"]["path"])
    context, = saved["contexts"]
    assert context["content"].encode() == raw == stable_json(opened["decision_view"])
    assert "Replacement body is private" not in repr((full, opened, saved))
    # Reuse the full Find registration, never the preceding limited Read.
    assert main([*args, "--max-bytes", "65536"]) == 0
    larger = json.loads(campaign["capsys"].readouterr().out)
    assert larger["decision_view"] == full["decision_view"]
    assert larger["decision_receipt"]["sources"] == full["decision_receipt"]["sources"]
    replacement = folder / latest.removeprefix("package:")
    replacement.rename(folder / "detached")
    assert rejected(args) == 2


def test_service_rechecks_expiry_and_records_only_visible_text(registered, campaign):
    root, _, folder, args, clock, _ = registered
    clock[0] = END
    assert main([*args, "--max-bytes", "65536"]) == 0
    opened = json.loads(campaign["capsys"].readouterr().out)
    service_io.no_fingerprints(opened)
    assert opened["prepared_not_consumed"] is True
    saved = service_io.read(root / opened["reference"]["path"])
    context, = saved["contexts"]
    assert context["content"].encode() == stable_json(opened["decision_view"])
    service_io.no_fingerprints(json.loads(context["content"]))
    source, = opened["decision_view"]["items"][0]["requires"][0]["evidence"]
    assert source["commit"] == "a" * 40 and set(source) <= {"url", "commit", "locator"}
    assert [item["id"] for item in opened["decision_receipt"]["delivered"]] == ["a", "c"]
    assert "15.80%" not in repr(saved) and "15.80%" not in repr(opened)
    assert main([*args, "--max-bytes", "1"]) == 0
    short = json.loads(campaign["capsys"].readouterr().out)
    service_io.no_fingerprints(short)
    assert short["decision_view"] is None and not short["decision_receipt"]["delivered"]
    assert not service_io.read(root / short["reference"]["path"])["contexts"]
    path = opened["reference"]["path"]
    state = service_io.read(root / "state.json")
    citation = path + "#" + context["ref"]
    assert _state._validate_service_round_refs(root, state, [citation]) == [citation]
    for invalid in (path + "#package:unknown", short["reference"]["path"], opened["search_ref"]):
        with pytest.raises(ValueError):
            _state._validate_service_round_refs(root, state, [invalid])
    parsed, status = indexer_evolution._verify_service_capture((root / path).read_bytes())
    assert parsed == saved and status == "verified"
    detached = indexer_evolution._service_capture_payload(
        saved, evidence_id="capture", kind="read", actual_sha="fixture",
    )
    assert context["content"] in detached["assembled_text"]
    assert detached["source_recheck"] == "unavailable_in_detached_capture"

    # Removing a snapshot blocks new reads, never erases the historical receipt.
    folder.rename(folder.with_name("detached"))
    assert rejected(args) == 2
    assert not campaign["capsys"].readouterr().out
    plan, state, summary, captures = observe_service_records(root)
    assert captures[path] == saved
    _, read, empty = service_inputs(plan, state, captures)["managed_retrievals"]
    assert read["items"][0]["delivered"] and not empty["items"][0]["delivered"]
    assert read["source_recheck"] == "unavailable_in_observation"
    assert summary["knowledge_deliveries"][1]["prepared_not_consumed"] is True

    # A nested fingerprint must fail even when serialized as visible JSON text.
    view = json.loads(context["content"])
    view["items"][0]["evidence"] = [{"sha256": "0" * 64}]
    raw = stable_json(view)
    context.update(content=raw.decode(), content_bytes=len(raw))
    saved["context_bytes_used"] = len(raw)
    for part in context, saved["retrieval"]["display"]:
        part["decision_receipt"]["bytes"] = len(raw)
    with pytest.raises(ValueError, match="fingerprints"):
        decision_capture.verify(saved, service=True)
    assert indexer_evolution._verify_service_capture(stable_json(saved))[0] is None


@pytest.mark.parametrize("tamper", [
    "basis", "target", "revoked", "generation", "forged", "display", "unregistered",
    "omitted", "max_bytes",
])
def test_service_requires_the_original_inputs_and_grants(
    registered, sealed_release, campaign, monkeypatch, tamper,
):
    root, path, folder, args, _, basis = registered
    library, _ = sealed_release
    if tamper == "basis":
        source = folder / basis.removeprefix("package:") / "reviewed.json"
        source.chmod(source.stat().st_mode | stat.S_IWRITE)
        raw = source.read_bytes()
        altered = raw.replace(b"Unselected raw", b"Unselected new")
        assert raw != altered and len(raw) == len(altered)
        source.write_bytes(altered)
    elif tamper in ("omitted", "max_bytes"):
        # A budgeted Read, even with the original pins, cannot seed another Read.
        search = service_io.read(path)
        receipt = search["items"][0]["decision_receipt"]
        receipt[tamper] = 1 if tamper == "omitted" else receipt["bytes"]
        path.write_bytes(stable_json(search))
    elif tamper == "target":
        search = service_io.read(path)
        for part in search, search["retrieval"]:
            part["request"]["decision"]["target"]["engine_version"] = "0.29.0"
        search["items"][0]["decision_receipt"]["binding"]["target"]["engine_version"] = "0.29.0"
        path.write_bytes(stable_json(search))
    elif tamper == "display":
        search = service_io.read(path)
        search["retrieval"]["display"]["material_read_args"] = ["read", "forged"]
        path.write_bytes(stable_json(search))
    elif tamper == "unregistered":
        state = service_io.read(root / "state.json")
        location = path.relative_to(root).as_posix()
        entry, = (item for item in state["contexts"] if item["path"] == location)
        entry.pop("decision_registration")
        (root / "state.json").write_bytes(stable_json(state))
    elif tamper == "revoked":
        grants = library.retaining_reader()
        grants.permits = lambda pin, op: (pin.ref, op) != (basis + ".l1", "retain")
        monkeypatch.setattr(library, "retaining_reader", lambda: grants)
    elif tamper == "generation":
        monkeypatch.setattr(library, "generation", "other")
    else:
        read_hit = knowledge_operations.KnowledgeReader.read_hit

        def forge(*args, **kwargs):
            display, context = read_hit(*args, **kwargs)
            display["decision_view"]["items"][-1]["text"] = "Check crash."
            raw = stable_json(display["decision_view"])
            context.update(content=raw.decode(), content_bytes=len(raw))
            for part in display, context:
                part["decision_receipt"]["bytes"] = len(raw)
            return display, context

        monkeypatch.setattr(knowledge_operations.KnowledgeReader, "read_hit", forge)
    before = (root / "state.json").read_bytes()
    assert rejected(args) == 2
    assert not campaign["capsys"].readouterr().out
    assert (root / "state.json").read_bytes() == before
