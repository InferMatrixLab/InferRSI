"""Synthetic contract data, not a hardware result.

Exercise the two-slot controller with one ordered stream of operations and receipts.
"""

import pytest

from inferrsi.harness.manager.stream_pool.controller import replay
from inferrsi.harness.records.service_io import no_fingerprints

A = {"slot_id": "A", "slot_generation": 7}
B = {"slot_id": "B", "slot_generation": 3}
NEXT = {"slot_id": "A", "slot_generation": 8}
ACCEPT = {"verdict": "PASS", "eligible": True}


def reserve(name, slot=A, revision="src-a"):
    return {
        **slot, "event_kind": "reserve", "operation_id": name,
        "attempt_id": f"try-{name}", "source_revision": revision,
    }


def quality(operation, assessment=ACCEPT):
    return {
        **operation, "event_kind": "quality", "stage_seq": 1,
        "event_id": "quality-" + operation["operation_id"], "assessment": assessment,
    }


def cleanup(operation):
    return {
        **operation, "event_kind": "cleanup", "stage_seq": 1,
        "event_id": "cleanup-" + operation["operation_id"], "cleanup_verified": True,
    }


def completed(operation, assessment=ACCEPT):
    return [operation, quality(operation, assessment), cleanup(operation)]


def run(*events):
    return replay({
        "pool_id": "example",
        "slots": [{**A, "root": "a7"}, {**B, "root": "b3"}],
        "events": list(events),
    })


def test_one_binding_per_attempt_and_one_pending_attempt_per_generation():
    a, b, c = reserve("a"), reserve("b", B), reserve("c")
    release = {**A, "event_kind": "release"}
    bind = {**NEXT, "event_kind": "bind", "root": "a8"}
    report = run(
        a, a, {**a, "source_revision": "changed"}, {**b, "attempt_id": "try-a"},
        b, c, release, bind, quality(a), cleanup(b),
    )
    assert report["outcomes"] == [
        "reserved", "duplicate", "conflict", "conflict", "reserved",
        "busy", "busy", "busy", "recorded", "recorded",
    ]
    left, right = report["slots"].values()
    assert left["pending"]["attempt_id"] == "try-a"
    assert right["pending"]["attempt_id"] == "try-b"
    assert left["pending"]["source_revision"] == right["pending"]["source_revision"]
    assert left["best"] is right["best"] is None
    assert left["cleaned"] is False and right["eligible"] is None
    assert report["settled"] == []
    no_fingerprints(report)

    report = run(
        *completed(a), release, c, {**bind, "slot_generation": 7}, bind,
        reserve("d", NEXT), a,
    )
    assert report["outcomes"][3:] == [
        "released", "stale", "stale", "bound", "reserved", "duplicate",
    ]
    assert report["slots"]["A"]["root"] == "a8"
    assert report["slots"]["A"]["pending"]["operation_id"] == "d"


def test_retired_generation_receipts_are_audit_only():
    a, d = reserve("a"), reserve("d", NEXT)
    prefix = [
        *completed(a), {**A, "event_kind": "release"},
        {**NEXT, "event_kind": "bind", "root": "a8"}, d,
    ]
    late = [{**event, "event_id": "late-" + event["event_id"], "stage_seq": 2}
            for event in (quality(a), cleanup(a))]
    before = run(*prefix)
    after = run(*prefix, quality(a), cleanup(a), *late, reserve("e", NEXT))
    assert after["outcomes"][-5:] == ["duplicate", "duplicate", "archived", "archived", "busy"]
    assert after["slots"] == before["slots"]
    assert after["slots"]["A"]["best"] is None
    assert after["settled"] == ["a"]


@pytest.mark.parametrize("changed", [
    {"pool_id": "other"}, B, NEXT, {"operation_id": "other"},
    {"attempt_id": "other"}, {"source_revision": "other"},
])
def test_receipts_require_the_complete_original_binding(changed):
    a = reserve("a")
    report = run(a, {**quality(a), **changed}, {**cleanup(a), **changed})
    assert report["outcomes"] == ["reserved", "unbound", "unbound"]
    assert report["slots"] == run(a)["slots"]


def test_an_early_receipt_cannot_complete_a_future_reservation():
    a = reserve("a")
    report = run(quality(a), a, cleanup(a), quality(a))
    assert report["outcomes"] == ["unbound", "reserved", "recorded", "duplicate"]
    assert report["settled"] == []
    assert report["slots"]["A"]["pending"]["attempt_id"] == "try-a"


def test_early_stages_cannot_be_reissued_under_new_delivery_ids():
    a = reserve("a")
    q, c = quality(a), cleanup(a)
    prefix = [q, c, a, {**q, "event_id": "retry-q"}, {**c, "event_id": "retry-c"}]
    report = run(*prefix, {**q, "event_id": "changed", "assessment": {"verdict": "FAIL"}})
    assert report["outcomes"] == [
        "unbound", "unbound", "reserved", "duplicate", "duplicate", "conflict",
    ]
    assert report["slots"] == run(a)["slots"]
    assert report["settled"] == []
    fresh = run(*prefix, {**q, "event_id": "q2", "stage_seq": 2},
                {**c, "event_id": "c2", "stage_seq": 2})
    assert fresh["settled"] == ["a"]


@pytest.mark.parametrize("wrong", [B, NEXT, {"source_revision": "different"}])
def test_unbound_stage_does_not_block_a_different_binding(wrong):
    a = reserve("a")
    report = run({**quality(a), **wrong, "event_id": "misrouted"}, *completed(a))
    assert report["outcomes"] == ["unbound", "reserved", "recorded", "settled"]


def test_delivery_id_collision_cannot_hide_an_early_stage():
    a, b = reserve("a"), reserve("b", B)
    report = run(b, quality(b), {**quality(a), "event_id": "quality-b"}, a, cleanup(a), quality(a))
    assert report["outcomes"][2] == "conflict"
    assert report["outcomes"][-1] == "duplicate"
    assert report["settled"] == []


@pytest.mark.parametrize("first", ["quality", "cleanup"])
def test_deduplicate_deliveries_and_logical_stages_before_settlement(first):
    a, b = reserve("a"), reserve("b")
    q, c = quality(a), cleanup(a)
    changed = {**q, "assessment": {**ACCEPT, "eligible": 1}}
    initial, last = (q, c) if first == "quality" else (c, q)
    events = [
        a, initial, initial, {**initial, "event_id": "retry"}, b, last,
        last, {**last, "event_id": "again"}, b, changed, {**changed, "event_id": "conflict"},
        {**cleanup(b), "event_id": "retry"},
    ]
    report = run(*events)
    assert report == run(*events)
    assert report["outcomes"] == [
        "reserved", "recorded", "duplicate", "duplicate", "busy", "settled",
        "duplicate", "duplicate", "reserved", "conflict", "conflict", "conflict",
    ]
    assert report["settled"] == ["a"]
    slot = report["slots"]["A"]
    assert slot["best"]["attempt_id"] == "try-a"
    assert slot["pending"]["attempt_id"] == "try-b" and not slot["cleaned"]


def test_partial_cleanup_and_conflicting_quality_never_release_a_slot():
    a = reserve("a")
    report = run(
        a, {**cleanup(a), "cleanup_verified": False}, quality(a, {"verdict": "FAIL"}),
        {**quality(a), "event_id": "changed", "stage_seq": 2}, reserve("b"),
        {**cleanup(a), "event_id": "verified", "stage_seq": 2},
    )
    assert report["outcomes"][-3:] == ["conflict", "busy", "settled"]
    assert report["settled"] == ["a"]
    assert report["slots"]["A"]["best"] is None


@pytest.mark.parametrize("sequences", [(2, 1), (1, 2), (1, 1)])
def test_cleanup_requires_the_latest_uncontested_confirmation(sequences):
    a, b = reserve("a"), reserve("b")
    yes = cleanup(a)
    no = {**yes, "cleanup_verified": False, "event_id": "not-clean", "stage_seq": max(sequences)}
    first, second = (no, yes) if sequences == (2, 1) else (yes, no)
    prefix = [a, first, second, quality(a), b]
    report = run(*prefix)
    assert report["outcomes"][-1] == "busy"
    assert not report["slots"]["A"]["cleaned"]
    assert report["slots"]["A"]["best"] is None
    assert report["settled"] == []
    after = run(*prefix, {**yes, "event_id": "verified", "stage_seq": 3}, *completed(b))
    assert after["settled"] == ["a", "b"]


def test_older_negative_cleanup_cannot_cancel_a_newer_confirmation():
    a = reserve("a")
    report = run(a, {**cleanup(a), "event_id": "verified", "stage_seq": 2},
                 {**cleanup(a), "cleanup_verified": False}, quality(a))
    assert report["settled"] == ["a"]


@pytest.mark.parametrize("assessment", [
    {"verdict": "PASS", "reason": "performance_reference_refreshed", "eligible": False},
    {"verdict": "PASS", "reason": "performance_reference_refreshed", "eligible": True},
    {"verdict": "PASS"}, {"verdict": "FAIL", "eligible": True},
    *[{"verdict": "PASS", "eligible": value} for value in (False, 1, "true", None)],
])
def test_ineligible_pass_preserves_best(assessment):
    a, b = reserve("a"), reserve("b", revision="src-b")
    report = run(*completed(a), *completed(b, assessment))
    assert report["settled"] == ["a", "b"]
    assert report["slots"]["A"]["best"]["source_revision"] == "src-a"
    control = run(*completed(a), *completed(b))
    assert control["slots"]["A"]["best"]["source_revision"] == "src-b"


SELECT = {**A, "event_kind": "select_final", "selection_id": "pick", "final_protocol": "p1"}
FINAL = {
    **SELECT, "event_kind": "final", "event_id": "actual", "attempt_id": "final-a",
    "candidate_revision": "src-a",
}


def test_early_final_cannot_match_by_changing_its_delivery_id():
    report = run(
        FINAL, *completed(reserve("a")), SELECT, {**FINAL, "event_id": "retry"},
        {**FINAL, "attempt_id": "fresh", "event_id": "fresh"},
    )
    assert report["outcomes"][0] == "unbound"
    assert report["outcomes"][-2:] == ["duplicate", "matched"]


def test_final_selections_reference_the_source_without_copying_its_revision():
    source = reserve("a", revision="r" * 128)
    report = run(*completed(source), SELECT, {**SELECT, "selection_id": "second"})
    for selection in report["selections"].values():
        assert selection["source"]["operation_id"] == source["operation_id"]
        assert "source_revision" not in selection["source"]


def test_oversized_revision_is_rejected_before_final_projection():
    operation = reserve("a", revision="x" * (128 * 1024))
    with pytest.raises(ValueError, match="source_revision"):
        run(*completed(operation), SELECT)


@pytest.mark.parametrize("revision", ["src-a", "src-b"])
def test_final_reselects_when_the_same_slots_best_changed_before_admission(revision):
    a, b = reserve("a"), reserve("b", revision="src-b")
    actual = {**FINAL, "candidate_revision": revision}
    report = run(*completed(a), SELECT, *completed(b), actual, actual)
    assert report["selections"]["pick"]["source"]["attempt_id"] == "try-a"
    assert report["slots"]["A"]["best"]["attempt_id"] == "try-b"
    assert report["outcomes"][-2:] == ["reselect", "duplicate"]
    assert report["settled"] == ["a", "b"]


def test_same_revision_does_not_preserve_the_selected_attempt():
    report = run(*completed(reserve("a")), SELECT, *completed(reserve("b")), FINAL)
    assert report["outcomes"][-1] == "reselect"


@pytest.mark.parametrize("changed", [
    NEXT, B, {"candidate_revision": "src-b"}, {"final_protocol": "p2"},
])
def test_final_requires_frozen_identity_and_a_fresh_selection_after_mismatch(changed):
    prefix = [*completed(reserve("a")), SELECT]
    assert run(*prefix, FINAL)["outcomes"][-1] == "matched"
    report = run(
        *prefix, {**FINAL, **changed}, {**FINAL, "event_id": "correction"},
        {**SELECT, "selection_id": "new"},
        {**FINAL, "selection_id": "new", "event_id": "new-final", "attempt_id": "final-b"},
    )
    assert report["outcomes"][-4:] == ["reselect", "conflict", "selected", "matched"]


@pytest.mark.parametrize("field", ["slot_generation", "stage_seq"])
def test_boolean_is_never_a_sequence_number(field):
    with pytest.raises(ValueError, match=field):
        run({**quality(reserve("a")), field: True})
