"""Offline contracts shared by Record selection and delivery."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from inferrsi.knowledge.atomic.eligibility import AuthorizedSnapshot, evaluate, select_ranked
from inferrsi.knowledge.atomic.knowledge_find import Corpus, load_documents, rank
from tests.knowledge.test_record_contract import (
    DEADLINE,
    action,
    edge,
    key,
    record,
    snapshot,
)

NOW = datetime(2025, 2, 14, tzinfo=timezone.utc)
END = datetime(2025, 3, 1, tzinfo=timezone.utc)
TARGET = {"backend": "ascend", "hardware": "910B1", "engine_version": "0.28.0"}


def authorized(*rows):
    items = snapshot(*rows)
    verified = frozenset(item.revision for item in items.values())
    return AuthorizedSnapshot("test-generation", items, verified)


def report():
    row = record("measurement")
    claim = row["claims"][0]
    claim.update(kind="upstream_reported", description="Single run: 15.80%", use="observation",
                 when={"engine_version": "0.28.0"})
    return row


def test_observation_is_never_a_current_effect_or_quality_guarantee():
    row = report()
    row["claims"][0]["review"]["recheck_by"] = DEADLINE
    source = authorized(row)
    for target in ({}, TARGET, dict(TARGET, engine_version="0.30.0")):
        observed = evaluate(source, key(row), target, "observation", END)
        assert observed.disposition == "deliver"
        assert observed.reasons == ("historical_only",)
        for purpose in ("effect", "quality", "action"):
            assert evaluate(source, key(row), target, purpose, NOW).disposition == "withhold"
    missing = replace(source, verified=frozenset())
    assert evaluate(missing, key(row), {}, "observation", END).reasons == ("unverified_source",)


@pytest.mark.parametrize("purpose", ["effect", "quality"])
def test_measurement_requires_its_own_reviewed_revision_and_exact_target(purpose):
    row = report()
    claim = row["claims"][0]
    claim.update(use=purpose)
    claim["review"]["recheck_by"] = DEADLINE
    source = authorized(row)
    missing = evaluate(source, key(row), TARGET, purpose, NOW)
    assert missing.disposition == "warn"
    assert missing.reasons == ("missing_measurement",)
    supported = replace(source, measured=source.verified)
    exact = evaluate(supported, key(row), TARGET, purpose, NOW)
    assert exact.disposition == "deliver" and exact.recheck_by == DEADLINE
    for target, reason in (
        ({"backend": "ascend", "hardware": "910B1"}, "unknown.engine_version"),
        (dict(TARGET, engine_version="0.30.0"), "conflict.engine_version"),
        (dict(TARGET, engine_version="v0.28.0"), "conflict.engine_version"),
        (dict(TARGET, engine_version=">=0.28"), "unknown.engine_version"),
        (dict(TARGET, workload="multimodal"), "unknown.workload"),
        (dict(TARGET, hardware="unknown"), "unknown.hardware"),
    ):
        result = evaluate(supported, key(row), target, purpose, NOW)
        assert result.disposition == "warn" and reason in result.reasons
    claim["description"] = "A different result"
    new = replace(authorized(row), measured=supported.measured)
    assert evaluate(new, key(row), TARGET, purpose, NOW).reasons == ("missing_measurement",)


@pytest.mark.parametrize("purpose", ["effect", "quality"])
def test_action_cannot_supply_the_missing_version_of_its_measurement(purpose):
    row, basis = record(), report()
    basis["claims"][0].update(use=purpose, when={})
    basis["claims"][0]["review"]["recheck_by"] = DEADLINE
    row["recommendations"] = [dict(action(edge(basis)), when={"engine_version": "0.28.0"})]
    source = authorized(row, basis)
    supported = replace(source, measured=source.verified)
    for identity, use in ((key(row, "audit"), "action"), (key(basis), purpose)):
        verdict = evaluate(supported, identity, TARGET, use, NOW)
        assert verdict.disposition == "warn" and verdict.reasons == ("unknown.engine_version",)


@pytest.mark.parametrize("time,reason", [
    (None, "unknown_time"),
    (NOW.replace(tzinfo=None), "unknown_time"),
    (NOW - timedelta(days=30), "before_review"),
    (END, "expired"),
    (END.astimezone(timezone(timedelta(hours=8))), "expired"),
    (END + timedelta(seconds=1), "expired"),
])
def test_find_does_not_extend_delivery_or_mutate_the_review(time, reason):
    row, basis = record(), record("other")
    row["recommendations"] = [action(edge(basis))]
    row["recommendations"][0]["review"]["recheck_by"] = "2025-06-01T00:00:00Z"
    basis["claims"][0]["review"].update(
        recheck_by=DEADLINE, checked_through="2025-01-10T00:00:00Z",
    )
    source = authorized(row, basis)
    before = deepcopy(source)
    which = key(row, "audit")
    found = evaluate(source, which, TARGET, "action", END - timedelta(microseconds=1))
    assert found.disposition == "deliver"
    assert found.recheck_by == DEADLINE and found.checked_through == "2025-01-10T00:00:00Z"
    later = evaluate(source, which, TARGET, "action", time)
    assert later.disposition == "warn" and reason in later.reasons
    assert before == source


def test_missing_access_emits_nothing_and_never_uses_a_same_named_claim():
    row, basis = record(), record("private")
    row["recommendations"] = [action(edge(basis), edge(row))]
    source = authorized(row, basis)
    assert evaluate(source, key(row, "audit"), TARGET, "action", NOW).disposition == "deliver"
    restricted = replace(source, items={k: v for k, v in source.items.items() if k != key(basis)})
    assert evaluate(restricted, key(row, "audit"), TARGET, "action", NOW) is None
    assert evaluate(restricted, key(basis), TARGET, "mechanism", NOW) is None
    assert evaluate(restricted, key(row), TARGET, "mechanism", NOW).disposition == "deliver"


def test_independent_method_survives_a_dispute_and_the_other_actions_do_not():
    row, basis = record(), record("private")
    basis["claims"][0]["review"].update(state="disputed", reason="sensitive text")
    row["recommendations"] = [
        action(edge(basis)), dict(action(), id="independent", evidence_refs=["source"]),
    ]
    source = authorized(row, basis)
    decision = evaluate(source, key(row, "audit"), TARGET, "action", NOW)
    assert decision.disposition == "warn" and decision.reasons == ("disputed",)
    assert "sensitive" not in repr(decision) and "private" not in repr(decision)
    assert evaluate(source, key(row, "independent"), TARGET, "action", NOW).disposition == "deliver"


def test_historical_observation_as_a_dependency_is_subject_to_current_constraints():
    row, basis = record(), report()
    row["recommendations"] = [action(edge(basis))]
    source = authorized(row, basis)
    wrong = dict(TARGET, engine_version="0.30.0")
    assert evaluate(source, key(basis), wrong, "observation", NOW).disposition == "deliver"
    blocked = evaluate(source, key(row, "audit"), wrong, "action", NOW)
    assert blocked.disposition == "warn" and blocked.reasons == ("conflict.engine_version",)


def test_replacements_are_evaluated_independently_and_never_redirect_a_key():
    old, new = record("old"), record("new")
    old["claims"][0]["review"].update(state="superseded", replaced_by=edge(new))
    new["claims"][0]["review"]["state"] = "disputed"
    source = authorized(old, new)
    assert evaluate(source, key(old), TARGET, "mechanism", NOW).disposition == "withhold"
    assert evaluate(source, key(new), TARGET, "mechanism", NOW).disposition == "warn"
    with pytest.raises(ValueError, match="policy"):
        evaluate(source, key(old), TARGET, "mechanism", NOW, policy_version=0)
    with pytest.raises(ValueError, match="purpose"):
        evaluate(source, key(old), TARGET, "anything", NOW)
    with pytest.raises(ValueError, match="condition"):
        evaluate(source, key(old), {"typo": True}, "mechanism", NOW)


def test_limit_counts_records_with_eligible_items_only():
    stale, mixed, extra, basis = map(record, ("a", "b", "c", "d"))
    stale["title"] = "Shards layout"
    mixed["summary"] = "Shards review"
    for row in (stale, mixed, extra):
        row["recommendations"] = [action(edge(basis))]
    stale["recommendations"][0]["review"]["recheck_by"] = DEADLINE
    mixed["recommendations"].extend([
        dict(action(edge(basis)), id="b"), dict(action(edge(basis)), id="c"),
    ])
    mixed["recommendations"][1]["review"]["state"] = "disputed"
    source = authorized(stale, mixed, extra, basis)
    corpus = Corpus(load_documents(kinds=("record",), records=[extra, mixed, stale]))
    _, _, order = rank("shards", corpus)
    refs = [corpus.documents[hit[2]].qualified for hit in order]
    assert refs == [key(stale)[0], key(mixed)[0], key(extra)[0]]
    result = select_ranked(source, refs, TARGET, "action", END, limit=1)
    assert list(result.records) == [key(mixed)[0]]
    assert result.scanned == 2
    assert [item.key[1] for item in result.records[key(mixed)[0]]] == ["audit", "c"]
    assert [item.reasons for item in result.warnings] == [("expired",), ("disputed",)]
    all_hits = select_ranked(source, refs, TARGET, "action", END, limit=2)
    assert list(all_hits.records) == refs[1:]
    assert all_hits.scanned == 3


def test_denied_dependencies_do_not_leak_through_ranked_diagnostics():
    private, row = record("private"), record()
    row["claims"] = []
    row["recommendations"] = [action(edge(private))]
    source = authorized(row, private)
    restricted = replace(source, items={key(row, "audit"): source.items[key(row, "audit")]})
    refs = [key(private)[0], key(row)[0]]
    hidden = select_ranked(restricted, refs, TARGET, "action", NOW, limit=1)
    assert hidden == select_ranked(restricted, [], TARGET, "action", NOW, limit=1)
    assert evaluate(restricted, key(row, "audit"), {}, "mechanism", NOW) is None
    with pytest.raises(ValueError, match="limit"):
        select_ranked(source, refs, TARGET, "action", NOW, limit=False)


def test_backend_alone_never_scopes_a_performance_claim():
    row = report()
    row["when"] = {}
    row["claims"][0].update(use="effect", when={})
    row["claims"][0]["review"]["recheck_by"] = DEADLINE
    source = authorized(row)
    source = replace(source, measured=source.verified)
    assert evaluate(source, key(row), TARGET, "effect", NOW).reasons == ("unknown_scope",)


def test_review_metadata_cannot_add_matches_or_change_existing_scores():
    row, other = record("unspeakableid"), record("peer")
    row["recommendations"] = [action(edge(other))]
    before = Corpus(load_documents(kinds=("record",), records=[row, other]))
    row["claims"][0]["review"].update(
        reason="uniquereviewterm cache cache", revisit_when=["shards"], state="disputed",
        checked_through="2037-02-15T00:00:00Z",
    )
    row["claims"][0]["id"] = "anotherprivatekey"
    row["sources"][0]["locator"] = "sensitivelocator"
    row["verification"]["audit"] = "sensitiveverification"
    snapshot(row, other)
    after = Corpus(load_documents(kinds=("record",), records=[row, other]))
    assert before.documents[0].ranked_sources != after.documents[0].ranked_sources
    for query in ("cache", "shards", "910B1", "diffusion"):
        assert rank(query, before)[2]
        assert rank(query, before) == rank(query, after)
    for query in ("uniquereviewterm", "2037", "anotherprivatekey", "unspeakableid",
                  "sensitivelocator", "sensitiveverification"):
        assert not rank(query, after)[2]
