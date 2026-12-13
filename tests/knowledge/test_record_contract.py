"""Record v2 checks are over a snapshot, never a search result or the live network."""

import json
from copy import deepcopy

import pytest

from inferrsi.knowledge.atomic import _source_snapshot, source_catalog
from inferrsi.knowledge.atomic.atom_parts import validate_pinned_records
from inferrsi.knowledge.atomic.composition import AtomPin
from inferrsi.knowledge.atomic.generation import digest
from inferrsi.knowledge.atomic.knowledge_operations import Bundle
from inferrsi.knowledge.atomic.record_contract import (
    binding_revision,
    index_records,
    validate_transition,
)
from inferrsi.knowledge.atomic.source_catalog import authored_records, decode_record

CHECKED = "2025-02-01T00:00:00Z"
DEADLINE = "2025-03-01T00:00:00Z"


def record(name="layout"):
    return {
        "id": f"vllm_omni.ascend.diffusion.{name}",
        "title": "Review shard ownership", "summary": "Check a specific layout",
        "repo": "vllm_omni", "backend": "ascend", "component": "diffusion",
        "scenario": "diffusion.image_generation", "schema_version": 2, "status": "imported",
        "verification": {"locally_verified": False},
        "sources": [{"id": "source", "url": "https://example.org/layout", "commit": "a" * 40,
                     "locator": "layout.py#L12-L17"}],
        "when": {"hardware": ["910B", "910B1"]},
        "claims": [{
            "id": "kv", "kind": "source_observed", "description": "The cache is sharded.",
            "use": "mechanism", "when": {}, "evidence_refs": ["source"], "review": review(),
        }],
        "recommendations": [],
    }


def review():
    return {"state": "active", "reason": "Read layout.py", "checked_through": CHECKED,
            "revisit_when": ["Change to the layout"]}


def edge(row, name="kv"):
    return {"ref": "package:" + row["id"], "id": name}


def key(row, name="kv"):
    return "package:" + row["id"], name


def action(*dependencies):
    return {"id": "audit", "text": "Check shards.", "when": {}, "requires": list(dependencies),
            "review": review()}


def decode(row):
    return decode_record(row["id"] + ".json", json.dumps(row).encode())


def snapshot(*rows):
    return index_records(map(decode, rows))


def test_scope_is_local_identity_is_stable_and_positions_are_revision_specific():
    first, second = record(), record("other")
    first["claims"].extend(dict(first["claims"][0], id=k) for k in ("b", "c"))
    first["recommendations"] = [action(edge(second))]
    before = snapshot(first, second)
    assert before[key(first, "audit")].requires == (key(second),)
    assert before[key(first, "c")].pointer == "/claims/2"
    del first["claims"][1]
    after = snapshot(second, first)
    assert after[key(first, "c")].pointer == "/claims/1"
    assert before[key(first, "c")].revision == after[key(first, "c")].revision
    assert key(first, "b") not in after and key(first, "b") in before
    validate_transition(before, after)


@pytest.mark.parametrize("bad", ["kv", {"id": "kv"}, {"ref": "kv", "id": "kv"},
                                 {"ref": "package:test", "id": "x", "fallback": "kv"}])
def test_no_implicit_local_or_fallback_references(bad):
    row = record()
    row["recommendations"].append(action(bad))
    with pytest.raises(ValueError, match="explicit Record edge"):
        snapshot(row)


def test_no_binding_to_a_legacy_row_or_an_action_even_if_the_name_exists():
    row, other = record(), record("other")
    row["recommendations"].append(action(edge(other)))
    legacy = dict(other, schema_version=1, claims=[])
    del legacy["when"]
    with pytest.raises(ValueError, match="unresolved claim"):
        snapshot(row, legacy)
    other["claims"] = []
    other["recommendations"] = [dict(action(), id="kv", evidence_refs=["source"])]
    with pytest.raises(ValueError, match="unresolved claim"):
        snapshot(row, other)
    assert not snapshot(other)[key(other)].is_claim
    del other["recommendations"][0]["evidence_refs"]
    with pytest.raises(ValueError, match="evidence_refs"):
        snapshot(other)


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r.update(schema_version=1), "require Record v2"),
    (lambda r: r.update(schema_version=True), "schema"),
    (lambda r: r.update(index_type="packaged-skill"), "authored"),
    (lambda r: r["verification"].update(locally_verified=True), "Imported"),
    (lambda r: r.update(when={"hardware": []}), "when.hardware"),
    (lambda r: r.update(when={"unsupported": "x"}), "when fields"),
    (lambda r: r.update(when={"backend": "cuda"}), "disjoint when.backend"),
    (lambda r: r["sources"][0].update(commit="abc"), "revision"),
    (lambda r: r["sources"][0].update(locator=""), "locator"),
    (lambda r: r["sources"].append(r["sources"][0]), "unique source"),
    (lambda r: r["claims"][0].update(evidence_refs=["absent"]), "evidence_refs"),
    (lambda r: r["claims"][0].update(evidence_refs=[]), "evidence_refs"),
    (lambda r: r["claims"][0].update(use="method"), "claim"),
    (lambda r: r["claims"][0].update(requires=[]), "claim"),
    (lambda r: r["claims"][0].update(use="effect"), "recheck_by"),
    (lambda r: r["claims"][0].update(use="quality"), "recheck_by"),
    (lambda r: r["claims"][0]["review"].update(recheck_by=CHECKED), "must follow"),
    (lambda r: r["claims"][0]["review"].update(checked_through="2025-02-30T00:00:00Z"), "UTC"),
    (lambda r: r["claims"][0]["review"].update(revisit_when=[]), "revisit_when"),
    (lambda r: r["claims"][0]["review"].update(evidence=None), "review.evidence"),
    (lambda r: r["claims"][0]["review"].update(evidence="effect"), "review.evidence"),
    (lambda r: r["claims"][0]["review"].update(evidence=["source"]), "review.evidence"),
    (lambda r: r["claims"][0]["review"].update(replaced_by=edge(r)), "only superseded"),
    (lambda r: r["claims"][0]["review"].update(state="superseded"), "explicit Record edge"),
    (lambda r: r["recommendations"].append("inspect"), "stable item id"),
    (lambda r: r["recommendations"].append(dict(action(edge(r)), id="kv")), "Duplicate Record"),
    (lambda r: r["recommendations"].append(action(edge(r), edge(r))), "duplicate requires"),
    (lambda r: r["recommendations"].append(
        dict(action(), evidence_refs=["source"], review=dict(review(), time_sensitive=True))
    ), "recheck_by"),
])
def test_invalid_contracts(mutation, reason):
    row = record()
    mutation(row)
    with pytest.raises(ValueError, match=reason):
        snapshot(row)


@pytest.mark.parametrize("field,value", [
    ("status", "open"), ("merge_commit", None), ("merge_commit", "b" * 40),
    ("upstream_state", "closed"), ("metadata", {"status": "merged"}), ("acessed_at", None),
])
def test_v2_source_fields_are_closed_but_legacy_provenance_survives(field, value):
    row = record()
    source = row["sources"][0]
    source.update(type="source_code", authors=["Owner"], accessed_at="2025-01-01",
                  rechecked_at="2025-01-02", content_sha256="a" * 64)
    snapshot(row)
    source[field] = value
    with pytest.raises(ValueError, match=field):
        snapshot(row)
    del source["content_sha256"]
    with pytest.raises(ValueError, match=field):
        snapshot(row)
    by_digest = dict(source, content_sha256="d" * 64)
    del by_digest["commit"]
    with pytest.raises(ValueError, match=field):
        snapshot(dict(row, sources=[by_digest]))

    legacy = dict(row, schema_version=1)
    del legacy["when"], legacy["claims"]
    assert decode(legacy)["sources"][0] == source


@pytest.mark.parametrize("field,value", [
    ("type", "  "), ("authors", "Ada"), ("authors", []), ("authors", ["Owner", None]),
    ("rechecked_at", "2025-02-29"), ("accessed_at", 20250101), ("accessed_at", "20250101"),
])
def test_optional_provenance_has_explicit_types(field, value):
    row = record()
    row["sources"][0][field] = value
    with pytest.raises(ValueError, match=field):
        snapshot(row)


def test_v2_source_accepts_trial_identity_alongside_provenance():
    row = record()
    source = row["sources"][0]
    source.update(type="upstream_report", authors=["Owner"], content_sha256="b" * 64,
                  trial={"project": "a/b", "session": "s", "id": "1", "arm": "base"})
    snapshot(row)
    del source["commit"]
    snapshot(row)


def test_fixed_content_can_substitute_for_a_commit_only_on_v2():
    row = record()
    source = row["sources"][0]
    del source["commit"]
    source.update(content_sha256="a" * 64)
    snapshot(row)
    source.update(content_sha256="broken")
    with pytest.raises(ValueError, match="content_sha256"):
        snapshot(row)
    source.update(content_sha256="a" * 64)
    row["schema_version"] = 1
    del row["when"], row["claims"]
    with pytest.raises(ValueError, match="revision"):
        snapshot(row)


def test_all_conditions_must_intersect_but_unknown_is_not_proof_of_conflict():
    first, second, third = record(), record("b"), record("c")
    second["when"]["hardware"] = ["910b1", "910C"]
    third["when"]["hardware"] = ["910B", "910C"]
    first["recommendations"] = [action(edge(second), edge(third))]
    with pytest.raises(ValueError, match="audit.*requires.*disjoint when.hardware"):
        snapshot(first, second, third)
    third["when"]["hardware"] = "unknown"
    snapshot(first, second, third)
    first["when"]["engine_version"] = ">=0.28"
    second["when"]["engine_version"] = "0.30"
    snapshot(first, second, third)


def test_one_hop_is_rechecked_per_snapshot_including_retained_inactive_items():
    a, b, c = record(), record("b"), record("c")
    a["claims"][0]["review"].update(state="superseded", replaced_by=edge(b))
    b["claims"][0]["review"].update(state="disputed")
    old = snapshot(a, b)
    for target in (a, b, c):
        b["claims"][0]["review"].update(state="superseded", replaced_by=edge(target))
        with pytest.raises(ValueError, match="one-hop"):
            snapshot(a, b, c)
    with pytest.raises(ValueError, match="one-hop"):
        snapshot(a, c)
    a["claims"][0]["review"].update(replaced_by=edge(c))
    assert snapshot(a, b, c)[key(a)].replacement == key(c)
    assert old[key(a)].replacement == key(b)
    c["recommendations"] = [action(edge(c))]
    a["claims"][0]["review"].update(replaced_by=edge(c, "audit"))
    with pytest.raises(ValueError, match="one-hop"):
        snapshot(a, b, c)


def test_no_automatic_rebind_or_silent_removal_even_for_identical_claim_text():
    a, b, c = record(), record("b"), record("c")
    a["recommendations"] = [action(edge(b))]
    old = snapshot(a, b)
    b["claims"][0]["review"].update(state="superseded", replaced_by=edge(c))
    with pytest.raises(ValueError, match="audit.*retired.*diffusion.b"):
        snapshot(a, b, c)
    request = a["recommendations"][0]
    request.update(requires=[], evidence_refs=["source"])
    with pytest.raises(ValueError, match="audit.*unreviewed.*diffusion.b"):
        validate_transition(old, snapshot(a, b, c))
    request.update(requires=[edge(c)])
    candidate = snapshot(a, b, c)
    with pytest.raises(ValueError, match="unreviewed"):
        validate_transition(old, candidate)
    request["review"].update(
        reason="Checked c on both devices.",
        binding_revision=binding_revision(candidate[key(a, "audit")], candidate),
    )
    validate_transition(old, snapshot(a, b, c))
    c["sources"][0]["commit"] = "b" * 40
    with pytest.raises(ValueError, match="unreviewed"):
        validate_transition(old, snapshot(a, b, c))


def test_narrowing_and_expiry_do_not_rewrite_history_or_change_review_state():
    a, b = record(), record("b")
    a["recommendations"] = [action(edge(b))]
    old = snapshot(a, b)
    b["claims"][0]["description"] = "Edited wording"
    b["when"]["hardware"] = "910B1"
    b["claims"][0]["review"].update(recheck_by=DEADLINE)
    candidate = snapshot(a, b)
    validate_transition(old, candidate)
    assert candidate[key(b)].state == "active"
    assert candidate[key(b)].revision != old[key(b)].revision
    b["claims"][0].update(use="procedure")
    with pytest.raises(ValueError, match="unreviewed"):
        validate_transition(old, snapshot(a, b))
    b["claims"][0]["review"].update(state="withdrawn")
    a["recommendations"][0]["review"].update(state="withdrawn")
    validate_transition(old, snapshot(a, b))
    with pytest.raises(ValueError, match="unresolved claim"):
        snapshot(a)


def test_legacy_api_never_delivers_v2_and_full_catalog_catches_unselected_edges(
    tmp_path, monkeypatch,
):
    root = tmp_path / "knowledge/data/skill_library"
    folder = root / "records"
    folder.mkdir(parents=True)
    monkeypatch.setattr(source_catalog, "files", lambda name: tmp_path)
    row, other = record(), record("other")
    row["recommendations"] = [action(edge(other))]
    path = folder / (row["id"] + ".json")
    path.write_text(json.dumps(row))
    assert source_catalog.lookup_record(row["id"]) is None
    with pytest.raises(ValueError, match="unresolved claim"):
        source_catalog.knowledge_records(include_skill_views=False)
    (folder / (other["id"] + ".json")).write_text(json.dumps(other))
    assert len(authored_records(root)) == 2
    assert source_catalog.knowledge_records(include_skill_views=False) == []
    with pytest.raises(ValueError, match="stored Skill"):
        _source_snapshot.compact(row)
    path.write_text('{"id":"duplicate",' + json.dumps(row)[1:])
    with pytest.raises(ValueError, match="Duplicate Record field"):
        authored_records(root)


def pinned(rows):
    material, compositions = {}, {}
    for row in rows:
        ref, _ = key(row)
        raw = json.dumps(row).encode()
        source = AtomPin(ref + ".original", "sha256:" + digest(raw))
        material[source] = raw, {
            "source_path": f"src/inferrsi/knowledge/data/skill_library/records/{row['id']}.json",
            "layer": "L3", "source_byte_range": [0, len(raw)],
            "sha256": digest(raw), "source": {"sha256": digest(raw)},
        }
        content = {"record.json": json.dumps(row, sort_keys=True, separators=(",", ":")).encode()}
        if row.get("skill_documents"):
            content.update({path: b"manual" for path in row["skill_documents"].values()})
        compositions[AtomPin(ref, "sha256:" + digest(content["record.json"]))] = Bundle({
            "id": row["id"], "kind": "knowledge", "entrypoint": "record.json",
            "composition": {
                "resource_aliases": {"record.json": "original"},
                "nodes": {"original": {"ref": source.ref, "revision": source.revision}},
            },
        }, content, {})
    return material, compositions


@pytest.mark.parametrize("attached", [True, False])
def test_pinned_graph_uses_compositions_not_unbound_originals_and_never_seals_as_v1(attached):
    a, b = record(), record("b")
    if attached:
        a["skill_documents"] = {"original": "data/skill_library/manual/SKILL.md"}
    a["recommendations"] = [action(edge(b))]
    material, compositions = pinned([a, b])
    assert validate_pinned_records(material, compositions) == material.keys()
    partial = deepcopy(compositions)
    partial.pop(next(pin for pin in partial if pin.ref == key(b)[0]))
    with pytest.raises(ValueError, match="unresolved claim"):
        validate_pinned_records(material, partial)
    with pytest.raises(ValueError, match="fully bound"):
        validate_pinned_records(material, {})


def test_reviewed_record_cannot_use_an_unrelated_atom_as_its_original():
    material, compositions = pinned([record()])
    (pin, value), = material.items()
    other = AtomPin("package:other.original", pin.revision)
    bundle, = compositions.values()
    bundle.metadata["composition"]["nodes"]["original"]["ref"] = other.ref
    with pytest.raises(ValueError, match="own pinned original"):
        validate_pinned_records({other: value}, compositions)
