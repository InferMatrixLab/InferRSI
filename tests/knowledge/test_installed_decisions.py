"""Exercise the installed reader and its real atom grants, without publishing v2."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from inferrsi.knowledge.atomic import knowledge_operations, records
from inferrsi.knowledge.atomic.catalog import _InstalledCatalog
from inferrsi.knowledge.atomic.catalog_selection import SelectionError, short_catalog
from inferrsi.knowledge.atomic.composition import AtomPin
from inferrsi.knowledge.atomic.generation import InstalledGeneration
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.knowledge_find import find
from inferrsi.knowledge.atomic.knowledge_operations import Bundle, KnowledgeReader
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY
from inferrsi.knowledge.atomic.read_contract import DecisionQuery, PinnedRead
from inferrsi.knowledge.atomic.source_catalog import list_knowledge
from tests.knowledge.test_decision_view import shared
from tests.knowledge.test_eligibility import END, NOW, TARGET, report
from tests.knowledge.test_record_contract import DEADLINE, key

QUERY = DecisionQuery(TARGET, "action")


class MemoryGeneration(InstalledGeneration):
    """Stand in for the loader only. Preserve real composition revisions and ranges."""

    tasks = {}

    def __init__(self, *rows, retain=False):
        self._retain = retain
        self._release_pinned = True
        self.generation = "fixture-generation"
        self._catalog, self._bundles, self.legacy_packages = {}, {}, {}
        for row in rows:
            self.add(row)

    def _hold(self, bundle):
        ref = "package:" + bundle.metadata["id"]
        revision = bundle.revision
        self._bundles[AtomPin(ref, revision)] = bundle
        self._catalog[ref] = {
            "revision": revision, "kind": "knowledge", "title": "Unsafe 15.80%",
            "summary": "Unsafe 15.80%", "source_range_verified": True,
        }
        return {"ref": ref, "revision": revision}

    def add(self, row):
        identity = row["id"]
        raw = json.dumps(row, ensure_ascii=False, indent=2).encode()
        digest = sha256(raw).hexdigest()
        origin = {
            "type": "git", "url": "https://example.org/records", "commit": "c" * 40,
            "path": f"records/{identity}.json", "sha256": digest,
        }
        metadata = {
            "id": identity, "kind": "knowledge", "entrypoint": "record.json",
            "state": "imported", "applicability": {}, "limitations": ["Unsafe 15.80%"],
            "sources": [origin], "attribution": row["sources"], "summary": "Unsafe 15.80%",
            "required_resources": ["record.json"],
        }
        grants = {"when": {}, "license": "Apache-2.0", "permissions": {"read": True}}
        if self._retain:
            grants["permissions"]["retain"] = True
        plan = {**grants, "nodes": {}, "routes": {}}
        for layer in ("L0", "L1", "L2", "L3"):
            atom = {
                **grants, "layer": layer, "source_pointers": [""],
                "source_span": {"source_index": 0, "path": origin["path"],
                                "byte_range": [0, len(raw)], "sha256": digest},
            }
            name = layer.lower()
            fields = dict(metadata, id=f"{identity}.{name}", atom=atom)
            plan["nodes"][name] = self._hold(Bundle(fields, {"record.json": raw}, {}))
            plan["routes"][name] = {"layer": layer, "required": [name]}
        self._hold(Bundle(dict(metadata, composition=plan), {"record.json": stable_json(row)}, {}))


def prepare(monkeypatch, *, retain=False):
    row, basis = shared()
    row.pop("skill_documents")
    basis["claims"][0]["review"]["evidence"] = "source"
    source = MemoryGeneration(row, basis, retain=retain)
    library = InstalledKnowledge(source)
    monkeypatch.setattr(records, "_now", lambda: END)
    ref = key(row)[0]
    request = PinnedRead(ref, library.catalog[ref]["revision"], decision=QUERY)
    return library, request, key(basis)[0]


@pytest.mark.parametrize("route", ["show", "read", "direct"])
def test_read_samples_time_after_the_last_basis_grant(monkeypatch, route):
    library, request, basis = prepare(monkeypatch)
    catalog = library.records
    original = catalog._open_reviewed
    clock = [NOW]

    def open_reviewed(generation, pin):
        raw = original(generation, pin)
        if pin.ref == basis:
            clock[0] = END
        return raw

    monkeypatch.setattr(catalog, "_open_reviewed", open_reviewed)
    monkeypatch.setattr(records, "_now", lambda: clock[0])
    monkeypatch.setattr(knowledge_operations, "_now", lambda: clock[0])
    if route == "show":
        result = catalog.catalog_record(request.ref.removeprefix("package:"), decision=QUERY)
    elif route == "read":
        result = library.read(request)
    else:
        reader = KnowledgeReader(decisions=catalog.decision_reader())
        result = reader.read_decision(request.ref, revision=request.revision, decision=QUERY)
    assert result["decision_receipt"]["as_of"] == DEADLINE
    assert [i["id"] for i in result["decision_view"]["items"]] == ["a", "c"]


def test_catalog_samples_time_once_after_opening_both_rows_and_their_shared_basis(monkeypatch):
    row, basis = shared()
    row.pop("skill_documents")
    basis["claims"][0]["review"]["evidence"] = "source"
    other = dict(row, id=row["id"] + "2", recommendations=row["recommendations"][::2])
    catalog = InstalledKnowledge(MemoryGeneration(row, basis, other)).records
    opened, samples = [], []
    original = catalog._open_reviewed

    def open_reviewed(generation, pin):
        raw = original(generation, pin)
        opened.append(pin.ref)
        return raw

    def now():
        samples.append(len(opened))
        return END if len(set(opened)) == 3 else NOW

    monkeypatch.setattr(catalog, "_open_reviewed", open_reviewed)
    monkeypatch.setattr(records, "_now", now)
    rows = list(catalog.catalog_records(decision=QUERY))
    assert [r["id"] for r in rows] == [row["id"], other["id"]]
    assert samples == [3] and len(opened) == 3
    for r in rows:
        assert r["decision_receipt"]["as_of"] == DEADLINE
        assert [i["id"] for i in r["decision_view"]["items"]] == ["a", "c"]
        assert r == catalog.catalog_record(r["id"], decision=QUERY)


def test_installed_collect_uses_the_same_pins_and_current_grants_as_direct_read(monkeypatch):
    library, request, basis = prepare(monkeypatch)
    monkeypatch.setattr(knowledge_operations, "_now", lambda: END)
    monkeypatch.setattr(knowledge_operations, "knowledge_records", lambda **kwargs: [])
    reader = KnowledgeReader(decisions=library.records.decision_reader())
    options = dict(ids=[request.ref], decision=QUERY, context_bytes=100_000)
    ctx, = reader.collect(**options)["contexts"]
    direct = library.read(replace(request, max_bytes=100_000))
    assert ctx["content"].encode() == stable_json(direct["decision_view"])
    assert ctx["decision_receipt"] == direct["decision_receipt"]
    library.reader.permits = lambda pin, op: pin.ref != basis + ".l1"
    assert not reader.collect(**options)["contexts"]
    with pytest.raises(ValueError, match="unavailable"):
        reader.read_decision(request.ref, revision=request.revision, decision=QUERY)


def test_same_installed_decision_drives_search_and_read_on_either_side_of_expiry(monkeypatch):
    library, request, _ = prepare(monkeypatch)
    clock = [NOW]
    monkeypatch.setattr(records, "_now", lambda: clock[0])
    initial = library.find_source(
        "cache", kinds=("record",), backend="ascend", repo=None, scenario=None, tier=None,
        revisions={}, limit=1, explain=True, ranking_policy=DEFAULT_RANKING_POLICY, decision=QUERY,
    )
    tokens, expanded, scored = initial.rank()
    hit, = initial.project(tokens, expanded, len(scored), scored)["items"]
    binding = hit["decision_receipt"]["binding"]
    assert [i["id"] for i in hit["decision_view"]["items"]] == ["a", "b", "c"]
    clock[0] = END
    with pytest.raises(ValueError, match="Repeat Find"):
        initial.project(tokens, expanded, len(scored), scored)
    result = library.read(replace(request, registered=binding))
    assert [i["id"] for i in result["decision_view"]["items"]] == ["a", "c"]
    assert "15.80%" not in repr(result)
    assert result["decision_receipt"]["sha256"] == sha256(stable_json(
        result["decision_view"]
    )).hexdigest()
    for layer in ("L0", "L1", "L2"):
        assert library.read(replace(request, layer=layer)) == result
    corpus = library.corpus(("record",), decision=QUERY)
    current, = find("cache", corpus, render=library.find_view, explain=True)["items"]
    assert current["decision_view"] == result["decision_view"]
    assert current["decision_receipt"] == result["decision_receipt"]
    assert not library.corpus(("record",), repo="other", decision=QUERY).documents
    assert not library.corpus(("record",), backend="cuda", decision=QUERY).documents
    assert "material_ref" not in hit and "material_read_args" not in hit
    short = library.read(replace(request, max_bytes=1))
    assert short["status"] == "over_budget" and short["decision_view"] is None
    assert short["decision_receipt"]["bytes"] == 0
    with pytest.raises(ValueError, match="Repeat Find"):
        library.read(replace(request, decision=replace(QUERY, target={}), registered=binding))


@pytest.mark.parametrize("layer", ["l0", "l1", "l2", "l3"])
def test_no_more_access_after_a_route_or_dependency_is_revoked(monkeypatch, layer):
    library, request, basis = prepare(monkeypatch)
    assert library.read(request)["status"] == "delivered"
    denied = (request.ref if layer == "l2" else basis) + "." + layer
    library.reader.permits = lambda pin, op: pin.ref != denied
    assert not find("cache", library.corpus(("record",), decision=QUERY))["items"]
    with pytest.raises(ValueError, match="unavailable"):
        library.read(request)
    with pytest.raises(ValueError, match="Historical Record"):
        library.read(replace(request, layer="L3", decision=None, history=True))


def test_installed_card_helpers_cannot_export_scoped_l1_or_material_navigation(monkeypatch):
    library, request, _ = prepare(monkeypatch)
    catalog = library.records
    assert catalog.decision_source(request.ref, request.revision) is None
    doc = catalog.documents(QUERY)[request.ref]
    hit = catalog.find_view(doc, 1.0, ["cache"], True, 999)
    assert hit == library.find_view(doc, 1.0, ["cache"], True)
    assert "15.80%" not in repr(hit)
    assert not {"read_args", "decision_card", "next_read_content_bytes"} & hit.keys()
    with pytest.raises(ValueError, match="scoped decision"):
        catalog.find_view(replace(doc, requires_decision=False), 1.0, [], True, 999)


def test_no_implicit_material_original_catalog_or_fallback_on_missing_grants(monkeypatch):
    library, request, _ = prepare(monkeypatch)
    for options in ({"layer": "L3"}, {"material": True}, {"resource": "record.json"},
                    {"decision": None}, {"decision": None, "layer": "L3"}):
        with pytest.raises(ValueError, match="decision query"):
            library.read(replace(request, **options))
    history = replace(request, layer="L3", decision=None, history=True)
    exact = library.read(history)
    assert "15.80%" in exact["bodies"][0]["text"]
    assert sha256(exact["bodies"][0]["text"].encode()).hexdigest() == (
        exact["receipt"]["delivered"][0]["sha256"]
    )
    for change in ({"registered": {}}, {"revision": "wrong"}, {"decision": QUERY}):
        with pytest.raises(ValueError, match="Historical Record"):
            library.read(replace(history, **change))
    inventory = library.collect_inventory(
        ids=[request.ref], revisions={}, kind=None, limit=1, max_bytes=None,
    )
    for value in (library.navigation(), inventory, list(library.records.catalog_records())):
        assert "15.80%" not in repr(value)
    assert inventory["items"][0]["requires_decision"]
    assert "read_args" not in inventory["items"][0]
    library.source._release_pinned = False
    with pytest.raises(ValueError, match="unavailable"):
        library.read(request)
    with pytest.raises(ValueError, match="Historical Record"):
        library.read(history)


def test_catalog_has_only_inventory_or_the_same_scoped_view_with_receipt(monkeypatch):
    library, request, basis = prepare(monkeypatch)
    catalog = library.records
    identity = request.ref.removeprefix("package:")
    header = catalog.catalog_record(identity)
    assert header["requires_decision"] and header["title"] == identity
    assert "15.80%" not in repr(header) and not header["sources"]
    assert header in list(catalog.catalog_records())
    shown = catalog.catalog_record(identity, decision=QUERY)
    listed = list_knowledge(
        records=catalog.catalog_records(decision=QUERY), backend="ascend", explain=True,
    )
    assert listed["items"] == [shown] and "15.80%" not in repr(listed)
    for name in ("decision_view", "decision_receipt"):
        assert shown[name] == library.read(request)[name]
    library.reader.permits = lambda pin, op: pin.ref != basis + ".l1"
    assert not list(catalog.catalog_records(decision=QUERY))
    with pytest.raises(ValueError, match="unavailable"):
        catalog.catalog_record(identity, decision=QUERY)
    library.reader.permits = lambda pin, op: pin.ref != request.ref + ".l0"
    assert header not in list(catalog.catalog_records())
    with pytest.raises(ValueError, match="Unknown"):
        catalog.catalog_record(identity)


def test_selection_rechecks_decisions_after_rebuilding_the_snapshot(monkeypatch):
    library, request, _ = prepare(monkeypatch)
    catalog = _InstalledCatalog(library, decision=QUERY)
    clock = [NOW]
    monkeypatch.setattr(records, "_now", lambda: clock[0])
    snapshot = catalog.snapshot()
    original = catalog._checked
    checks = []

    def checked(*args):
        prepared = original(*args)
        checks.append(prepared)
        if len(checks) == 2:
            clock[0] = END
        return prepared

    monkeypatch.setattr(catalog, "_checked", checked)
    selection = {"ref": request.ref, "questions": [], "reason": "layout", "layer": "L1"}
    with pytest.raises(ValueError, match="Repeat Find"):
        catalog.complete(snapshot["snapshot_id"], [selection])
    assert clock[0] == END


def test_catalog_selection_renews_grants_and_time_without_raw_expansion(monkeypatch):
    library, request, basis = prepare(monkeypatch)
    catalog = _InstalledCatalog(library, decision=QUERY)
    monkeypatch.setattr(records, "_now", lambda: NOW)
    snapshot = catalog.snapshot()
    identity = snapshot["snapshot_id"]
    card, = snapshot["cards"]
    assert card["ref"] == request.ref and card["revision"] == request.revision
    assert card["references"] == [] and card["read_bytes"] is None
    assert "15.80%" not in repr((snapshot, short_catalog(snapshot)))
    selection = {"ref": request.ref, "questions": [], "reason": "layout", "layer": "L1"}
    with pytest.raises(SelectionError, match="L3"):
        catalog.read(request.ref)
    monkeypatch.setattr(records, "_now", lambda: END)
    result = catalog.complete(identity, [selection], conditions=TARGET)
    assert "15.80%" not in repr(result) and "record.json" not in repr(result)
    assert "decision_cards" not in result
    context, = result["contexts"]
    assert context["kind"] == "decision_view"
    assert context["content_bytes"] == len(context["content"].encode())
    assert sha256(context["content"].encode()).hexdigest() == context["decision_receipt"]["sha256"]
    assert [i["id"] for i in json.loads(context["content"])["items"]] == ["a", "c"]
    search = catalog.find_fallback("cache", identity)
    assert search["items"][0]["decision_view"] == json.loads(context["content"])
    short = catalog.complete(identity, [selection], context_bytes=1)
    assert short["contexts"] == [] and short["omissions"][0]["reason"] == "context_limit"
    with pytest.raises(SelectionError, match="query changed"):
        catalog.complete(identity, [selection], conditions=dict(TARGET, hardware="910B"))
    with pytest.raises(SelectionError, match="query changed"):
        catalog.complete(identity, [dict(selection, purpose="method")])
    with pytest.raises(ValueError, match="raw layers"):
        catalog.complete(identity, [dict(selection, layer="L3")])
    library.reader.permits = lambda pin, op: pin.ref != basis + ".l1"
    with pytest.raises(SelectionError, match="refresh"):
        catalog.complete(identity, [selection])
    assert not catalog.snapshot()["cards"]


def test_use_and_local_verification_do_not_grant_measurement_strength(monkeypatch):
    monkeypatch.setattr(records, "_now", lambda: NOW)
    row = report()
    row["status"] = "reviewed"
    row["verification"]["locally_verified"] = True
    claim = row["claims"][0]
    claim.update(use="effect")
    claim["review"]["recheck_by"] = DEADLINE
    for level, expected in ((None, "unverified_source"), ("source", "missing_measurement"),
                            ("measurement", None)):
        if level is None:
            claim["review"].pop("evidence", None)
        else:
            claim["review"]["evidence"] = level
        library = InstalledKnowledge(MemoryGeneration(row))
        ref = key(row)[0]
        request = PinnedRead(ref, library.catalog[ref]["revision"],
                             decision=DecisionQuery(TARGET, "effect"))
        view = library.read(request)["decision_view"]
        if expected:
            assert expected in view["warnings"][0]["reasons"]
            assert not view["items"] and "15.80%" not in repr(view)
        else:
            assert view["items"][0]["text"] == claim["description"]
