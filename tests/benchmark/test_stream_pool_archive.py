"""Synthetic contract data, not a hardware result. Each mutation isolates one obligation."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from inferrsi.benchmark.stream_pool.archive import _Stream, index_history, replay_archive

SAMPLES = Path(__file__).parents[1] / "fixtures/stream_pool"
CELL = "scheduler/balanced/hotswap_compact"


@pytest.fixture
def log():
    return json.loads((SAMPLES / "archive-log.json").read_bytes())


def _only(log):
    archive, = replay_archive(log)["archives"]
    return archive


def _challenge(log, seq=2, latency=85, rate=30, *, epoch=0, version="fixture-a"):
    row = deepcopy(log["events"][0])
    row.update(event_id=f"round-{seq}", commit_seq=seq, attempt_id=f"attempt-{seq}",
               reference_epoch=epoch, rule_version=version, round_number=seq)
    receipts = row["receipts"]
    for receipt in receipts.values():
        for key in ("attempt_id", "reference_epoch", "rule_version", "round_number"):
            receipt[key] = row[key]
    receipts["acceptance"]["accepted_attempt_ids"] = [row["attempt_id"]]
    for name, value in (("latency", latency), ("rate", rate)):
        receipts["measurements"]["samples"][name] = [value, value]
        receipts["measurements"]["values"][name] = value
        score = receipts["assessment"]["performance"]["metrics"][name]
        baseline = 100 if name == "latency" else 10
        delta = baseline - value if name == "latency" else value - baseline
        change = 100 * delta / baseline
        score.update(value=value, parent_change=change, initial_change=change,
                     gain_passed=name == "latency" and change >= 4)
    log["events"].append(row)
    return row


def _control(log, kind, seq=2, **fields):
    row = {k: log["events"][0][k] for k in ("label", "rule_version", "reference_epoch")}
    row["committed"] = True
    if kind == "refresh":
        row["reference_epoch"] += 1
    row.update(kind=kind, event_id=f"control-{seq}", commit_seq=seq,
               source_revision=f"source-{seq}", **fields)
    log["events"].append(row)
    return row


def test_history_never_enters_even_with_complete_looking_native_evidence():
    report = json.loads((SAMPLES / "v1-report.json").read_bytes())
    original = deepcopy(report)
    result = index_history(report)
    assert report == original
    assert result["archives"] == []
    observed, pending, rejected = result["index"]
    assert observed["records"][0]["current_eligible"] is True
    assert observed["excluded"] == "history_only"
    assert observed["pool_gaps"] == report["sessions"][0]["pool_gaps"]
    assert pending["status"] == "pending" and rejected["status"] == "quarantined"
    assert pending["root"] == report["sessions"][1]["root"]
    report["sessions"][2]["conflict_key"] = {"session_id": "other", "attempt_id": "local"}
    assert index_history(report)["index"][2]["conflict_key"] == report["sessions"][2][
        "conflict_key"
    ]
    assert rejected["gaps"][0]["field"] == "slot_generation"
    report["sessions"][0]["pool_gaps"] = []
    assert index_history(report)["archives"] == []


@pytest.mark.parametrize("receipt", [
    "assessment", "acceptance", "execution", "measurements", "canary", "cleanup",
    "quality", "precheck", "S0", "S2",
])
@pytest.mark.parametrize("mutation", [
    "missing", "attempt_id", "reference_epoch", "revision", "round_number", "rule_version",
    "binding", "source_revision",
])
def test_independent_receipts_cannot_be_omitted_or_borrowed(log, receipt, mutation):
    receipts = log["events"][0]["receipts"]
    if mutation == "missing":
        del receipts[receipt]
        gap = receipt
    else:
        receipts[receipt][mutation] = {
            "reference_epoch": False, "round_number": True,
        }.get(mutation, "different")
        gap = f"{receipt}.{mutation}"
    result = _only(log)
    assert result["events"][0]["excluded"] == gap
    assert not result["cells"] and not result["accepted_attempt_ids"]


@pytest.mark.parametrize(("path", "bad", "gap"), [
    ("assessment.eligible", 1, "assessment.eligible"),
    ("assessment.verdict", "FAIL", "assessment.verdict"),
    ("assessment.reason", "performance_reference_refreshed", "assessment.reason"),
    ("assessment.reason", "references_refreshed_not_candidate_acceptance", "assessment.reason"),
    ("assessment.reason", "performance_gate_not_met", "assessment.reason"),
    ("assessment.status", "pending", "assessment.status"),
    ("assessment.quality_passed", False, "assessment.quality_passed"),
    ("acceptance.accepted_attempt_ids", ["other"], "accepted_attempt_ids"),
    ("execution.status", "interrupted", "execution.status"),
    ("execution.search_only", True, "execution.search_only"),
    ("execution.qualification", "search_only", "execution.qualification"),
    ("execution.cleanup_verified", False, "execution.cleanup_verified"),
    ("execution.external_cleanup_verified", False, "execution.external_cleanup_verified"),
    ("execution.client_cleanup_verified", False, "execution.client_cleanup_verified"),
    ("execution.domain.conditions.effective_config.mode", "other", "execution.domain"),
    ("execution.domain.protocol_path", "different", "execution.domain"),
    ("execution.domain.sampling.warmups", True, "execution.domain"),
    ("execution.runs.short", [2], "execution.runs.short"),
    ("execution.runs.long", [3, 2], "execution.runs.long"),
    ("execution.runs", {"long": [3, 3]}, "execution.runs"),
    ("execution.successes", {"short": [0, 0]}, "execution.successes"),
    ("measurements.values", {}, "values"),
    ("measurements.samples.rate", [30], "samples.rate"),
    ("measurements.samples.latency", [True, 179], "samples.latency"),
    ("measurements.values.rate", 42, "values.rate"),
    ("measurements.window_id", "mixed", "measurements.window_id"),
    ("measurements.scenarios.rate", "short", "scenarios.rate"),
    ("assessment.performance.passed", 1, "performance"),
    ("assessment.performance.metrics.rate.value", 42, "metrics.rate"),
    ("assessment.performance.metrics.latency.unit", "s", "metrics.latency"),
    ("assessment.performance.metrics.rate.thresholds", {}, "thresholds.rate"),
    ("assessment.performance.metrics.latency.gain_passed", False, "gain_passed.latency"),
    ("assessment.performance.metrics.rate.gain_passed", True, "gain_passed.rate"),
    ("assessment.performance.metrics.latency.parent_change", -12.5, "parent_change.latency"),
    ("assessment.performance.metrics.latency.initial_change", -12.5, "initial_change.latency"),
    ("assessment.performance.reason", "performance_gate_not_met", "performance.reason"),
    ("canary.window_id", "other", "canary.window_id"),
    ("canary.passed", False, "canary.passed"),
    ("canary.manifest_id", "other", "canary.manifest_id"),
    ("canary.mask_id", "other", "canary.mask_id"),
    ("canary.epoch", False, "canary.epoch"),
    ("canary.valid_positions", {}, "canary.valid_positions"),
    ("canary.valid_positions.short", [[0], [False]], "canary.valid_positions.short"),
    ("canary.valid_positions.long", [[1], []], "canary.valid_positions.long"),
    ("canary.coverage", 0, "canary.coverage"),
    ("canary.coverage.short", 1, "canary.coverage.short"),
    ("S0.mechanism", "kernel-change", "S0.aspect"),
    ("S0.aspect", "kernel", "S0.aspect"),
    ("precheck.passed", None, "precheck.passed"),
    ("quality.passed", False, "quality.passed"),
    ("S2.status", "not_performed", "S2.status"),
    ("cleanup.verified", 1, "cleanup.verified"),
    ("execution.features.mode", None, "features.mode"),
    ("execution.features.peak_baseline", 0, "features.peak"),
    ("execution.features.canary_isolated", False, "features.canary_isolated"),
    ("execution.features.aspect", "kernel", "features.aspect"),
    ("execution.features.aspect", "unknown", "features.aspect"),
])
def test_insufficient_challenge_does_not_change_incumbent_or_stagnation(log, path, bad, gap):
    obj = _challenge(log)["receipts"]
    *parts, key = path.split(".")
    for part in parts:
        obj = obj[part]
    obj[key] = bad
    result = _only(log)
    assert result["events"][1]["excluded"] == gap
    assert result["cells"][CELL]["event_id"] == "a"
    assert result["cells"][CELL]["stagnation_rounds"] == 0


@pytest.mark.parametrize("kind", ["baseline", "search", "final", "unrun", "reference_refresh"])
def test_non_round_pass_is_never_admitted(log, kind):
    log["events"][0]["kind"] = kind
    assert _only(log)["events"][0]["excluded"] == "not_ordinary_round"


def test_waiver_requires_frozen_reason_and_nonperformance(log):
    rule = log["rules"][0]
    rule["required"].remove("S2")
    rule["waivers"] = {"S2": "host_only"}
    receipt = log["events"][0]["receipts"]["S2"]
    receipt.pop("passed")
    receipt.update(status="not_performed", reason="not_available")
    assert _only(log)["events"][0]["excluded"] == "S2.waiver"
    receipt["reason"] = "host_only"
    assert _only(log)["cells"][CELL]["event_id"] == "a"
    rule["required"].remove("canary")
    rule["waivers"]["canary"] = "host_only"
    with pytest.raises(ValueError, match="requirements"):
        replay_archive(log)


@pytest.mark.parametrize(("latency", "rate", "winner"), [
    (90, 30, "a"), (90, 31, "round-2"), (90, 29, "a"),
    (89.9, 50, "a"), (89.91, 10, "a"), (90.1, 50, "a"),
    (89.89, 25, "round-2"), (90.11, 50, "a"),
])
def test_lexicographic_strict_win_with_independent_neutral_band(log, latency, rate, winner):
    _challenge(log, latency=latency, rate=rate)
    log["events"].reverse()
    cell = _only(log)["cells"][CELL]
    assert cell["event_id"] == winner
    assert cell["stagnation_rounds"] == (1 if winner == "a" else 0)


def test_frozen_snapshot_owns_comparison_even_after_new_policy(log):
    _challenge(log, latency=89, rate=29)
    saved = json.dumps(log)
    original = replay_archive(log)
    assert original["archives"][0]["cells"][CELL]["event_id"] == "round-2"
    new_policy = deepcopy(log)
    new_policy["rules"][0]["version"] = "rate-first"
    for event in new_policy["events"]:
        event["rule_version"] = "rate-first"
        for receipt in event["receipts"].values():
            receipt["rule_version"] = "rate-first"
    new_policy["rules"][0]["ranking"].reverse()
    assert _only(new_policy)["cells"][CELL]["event_id"] == "a"
    assert replay_archive(json.loads(saved)) == original
    assert json.dumps(log) == saved


@pytest.mark.parametrize(("key", "value"), [
    ("task", "another"), ("benchmark_reference", "other"), ("protocol_id", "other"),
    ("protocol_path", "elsewhere"), ("sampling.warmups", 2),
    ("conditions.model", "other"), ("conditions.workload", "different"),
    ("conditions.topology", "other"), ("conditions.hardware", "other"),
    ("conditions.effective_config.mode", "new"),
])
def test_same_cell_and_conditions_id_across_distinct_domains(log, key, value):
    other = deepcopy(log["rules"][0])
    other["version"] = "fixture-b"
    obj = other["domain"]
    *parts, field = key.split(".")
    for part in parts:
        obj = obj[part]
    obj[field] = value
    log["rules"].append(other)
    event = _challenge(log, version=other["version"])
    event["receipts"]["execution"]["domain"] = deepcopy(other["domain"])
    a, b = replay_archive(log)["archives"]
    assert a["cells"][CELL]["event_id"] == "a"
    assert b["cells"][CELL]["event_id"] == "round-2"


def test_frozen_grid_edges_coverage_and_independent_cells(log):
    for seq, features in enumerate([
        {"mode": "warm", "prefill_tokens": 3, "decode_tokens": 7},
        {"mode": "cold", "prefill_tokens": 7, "decode_tokens": 3},
        {"peak_candidate": 106}, {"aspect": "kernel"},
    ], 2):
        receipts = _challenge(log, seq)["receipts"]
        receipts["execution"]["features"].update(features)
        if features.get("aspect") == "kernel":
            receipts["S0"].update(mechanism="kernel-change", aspect="kernel")
    result = _only(log)
    assert result["coverage"] == 1
    assert list(result["cells"]) == [
        CELL, "scheduler/decode_heavy/restart_required",
        "scheduler/prefill_heavy/restart_required",
        "scheduler/balanced/hotswap_heavy", "kernel/balanced/hotswap_compact",
    ]
    log["rules"][0]["grid"]["reachable"] = []
    result = _only(log)
    assert result["coverage"] is None and result["coverage_reason"] == "no_reachable_cells"
    assert not result["cells"]


@pytest.mark.parametrize("verdict", ["PASS", "FAIL", "INCONCLUSIVE"])
def test_only_completed_successful_refresh_changes_epoch_and_revokes(log, verdict):
    state = "active" if verdict == "PASS" else "blocked"
    _control(
        log, "refresh", committed=verdict != "INCONCLUSIVE", resulting_state=state,
        assessment={"verdict": verdict, "reason": "fixture", "eligible": False,
                    "status": "pending" if verdict == "INCONCLUSIVE" else "completed"},
    )
    result = _only(log)
    entry = result["events"][1]
    assert entry["excluded"] == "refresh"
    assert entry["resulting_state"] == state and entry["reason"] == "fixture"
    if verdict != "PASS":
        assert result["reference_epoch"] == 0
        assert result["accepted_attempt_ids"] == ["attempt-a"]
        assert not result["revocations"]
        assert result["cells"][CELL]["event_id"] == "a"
        return
    assert result["reference_epoch"] == 1 and not result["accepted_attempt_ids"]
    assert not result["cells"]
    revoked, = result["revocations"]
    assert revoked["event_id"] == "a" and revoked["source_revision"] == "source-2"
    assert revoked["reason"] == "successful_refresh"
    _challenge(log, 3, latency=50)
    _challenge(log, 4, epoch=1, latency=95)
    after = _only(log)
    assert after["events"][2]["excluded"] == "epoch_mismatch"
    assert after["cells"][CELL]["event_id"] == "round-4"
    assert after["cells"][CELL]["revision"] == revoked["revision"]


def test_invalidation_blocks_later_challenges_in_same_epoch(log):
    _control(log, "invalidate_reference", reason="baseline_withdrawn")
    _challenge(log, 3)
    result = _only(log)
    assert not result["reference_valid"] and not result["cells"]
    assert result["revocations"][0]["reason"] == "baseline_withdrawn"
    assert result["events"][-1]["excluded"] == "invalid_reference"


def test_rebuild_after_withdrawal_and_redelivery(log):
    winner = _challenge(log)
    _challenge(log, 3, latency=88)
    _control(log, "withdraw", 4, target_event_id="round-2", reason="bad_samples")
    log["events"].append(dict(winner, event_id="alias", commit_seq=5))
    expected = _only(log)
    assert expected["accepted_attempt_ids"] == ["attempt-a", "attempt-3"]
    assert expected["cells"][CELL]["event_id"] == "round-3"
    assert expected["events"][-1]["excluded"] == "attempt_already_settled"
    withdrawal, = expected["revocations"]
    assert withdrawal["source_revision"] == "source-4" and withdrawal["reason"] == "bad_samples"
    log["events"] = list(reversed(log["events"])) + log["events"]
    assert _only(log) == _only(deepcopy(log)) == expected


@pytest.mark.parametrize(("updates", "reason"), [
    ({"event_id": False}, "event_id"), ({"commit_seq": True}, "commit_seq"),
    ({"commit_seq": 1.0}, "commit_seq"), ({"reference_epoch": False}, "reference_epoch"),
    ({"event_id": "alias"}, "conflicting commit_seq"),
    ({"commit_seq": 3}, "conflicting event_id"), ({"committed": 1}, "conflicting event_id"),
    ({"rule_version": "unknown"}, "unknown rule version"),
    ({"label": ""}, "synthetic event"),
])
def test_invalid_or_ambiguous_delivery_fails_before_publication(log, updates, reason):
    log["events"].append(dict(log["events"][0], **updates))
    with pytest.raises(ValueError, match=reason):
        replay_archive(log)


@pytest.mark.parametrize("path", [
    "schema", "version", "ranking", "required", "waivers", "metrics.latency.direction",
    "metrics.latency.neutral", "metrics.latency.thresholds", "metrics.rate.aggregate",
    "metrics.latency.unit",
    "grid.axes", "grid.decode_max", "grid.compact_max", "grid.reachable",
    "domain.sampling.repetitions", "domain.conditions.topology", "domain.protocol_id",
    "domain.conditions.precision", "domain.conditions.runtime", "domain.conditions.timing_scope",
    "domain.conditions.effective_config", "metrics.rate.gain", "metrics.rate.domain",
    "domain.scenarios.short.required_successes", "domain.canary.positions", "grid.mechanisms",
])
def test_incomplete_snapshot_cannot_inherit_defaults(log, path):
    obj = log["rules"][0]
    *parts, key = path.split(".")
    for part in parts:
        obj = obj[part]
    del obj[key]
    with pytest.raises(ValueError):
        replay_archive(log)


def test_missing_unknown_and_conflicting_rules_cannot_publish(log):
    rule = log["rules"][0]
    expected = _only(log)
    log["rules"].append(deepcopy(rule))
    assert _only(log) == expected
    log["rules"][1]["metrics"]["rate"]["neutral"] = 10
    with pytest.raises(ValueError, match="conflicting rule version"):
        replay_archive(log)
    log["rules"][1]["version"] = "shadow"
    with pytest.raises(ValueError, match="conflicting domain"):
        replay_archive(log)
    rule["schema"] = "map-elites/unknown"
    with pytest.raises(ValueError, match="rule schema"):
        replay_archive(log)
    del log["rules"]
    with pytest.raises(ValueError, match="rules"):
        replay_archive(log)


def test_uncommitted_candidate_and_inconsistent_control(log):
    log["events"][0]["committed"] = 1
    assert _only(log)["events"][0]["excluded"] == "committed"
    _control(log, "refresh", committed=False, resulting_state="active",
             assessment={"status": "completed", "verdict": "PASS", "reason": "fixture"})
    with pytest.raises(ValueError, match="unsettled refresh"):
        replay_archive(log)


def test_history_cannot_supply_synthetic_challenges(log):
    report = json.loads((SAMPLES / "v1-report.json").read_bytes())
    with pytest.raises(ValueError, match="mixed"):
        replay_archive({**report, **log})
    with pytest.raises(ValueError, match="mixed"):
        index_history({**report, **log})
    log["events"][0]["switch_target"] = "other_stage"
    assert _only(log)["events"][0]["excluded"] == "unexpected_round_fields"


def test_distinct_aggregation_policies_are_isolated(log):
    other = deepcopy(log["rules"][0])
    other["version"] = "mean"
    other["metrics"]["latency"]["aggregate"] = "mean"
    log["rules"].append(other)
    _challenge(log, version="mean")
    _control(log, "invalidate_reference", 3, reason="invalid_baseline")
    retired, live = replay_archive(log)["archives"]
    assert not retired["cells"] and len(retired["revocations"]) == 1
    assert live["cells"][CELL]["event_id"] == "round-2" and not live["revocations"]


def test_full_replay_includes_all_earlier_valid_contenders(log):
    winner = _challenge(log, 2, latency=70)
    _challenge(log, 3, latency=90)
    _control(log, "withdraw", 4, target_event_id=winner["event_id"], reason="bad_samples")
    initial = _only(log)
    assert initial["cells"][CELL]["event_id"] == "a"
    assert initial["cells"][CELL]["stagnation_rounds"] == 1
    _control(log, "refresh", 5, committed=True, resulting_state="active",
             assessment={"status": "completed", "verdict": "PASS", "reason": "fixture"})
    _challenge(log, 6, epoch=1)
    result = _only(log)
    assert [r["event_id"] for r in result["revocations"]] == ["round-2", "a", "round-3"]
    assert result["accepted_attempt_ids"] == ["attempt-6"]
    assert result["cells"][CELL]["stagnation_rounds"] == 0
    log["events"] = log["events"][::2] + log["events"][1::2] + log["events"]
    assert _only(log) == result


def test_nonranking_guard_is_measured_but_never_breaks_a_tie(log):
    rule = log["rules"][0]
    rule["ranking"] = ["latency"]
    other = _challenge(log, latency=90, rate=31)
    assert _only(log)["cells"][CELL]["event_id"] == "a"
    other["receipts"]["measurements"]["samples"]["rate"] = [0, 62]
    assert _only(log)["events"][1]["excluded"] == "samples.rate"
    for ranking in ([], ["unknown"], ["latency", "latency"]):
        rule["ranking"] = ranking
        with pytest.raises(ValueError, match="ranking"):
            replay_archive(log)


@pytest.mark.parametrize(("key", "value"), [
    ("workload", "different"), ("successes", 1), ("successes", True),
    ("requests", 1), ("successes", 3),
])
def test_every_repetition_must_satisfy_its_workload(log, key, value):
    row = _challenge(log)
    row["receipts"]["execution"]["runs"]["short"][1][key] = value
    assert _only(log)["events"][1]["excluded"] == "execution.runs.short"


def test_nonphysical_latency_cannot_replace_a_realistic_incumbent(log):
    _challenge(log, latency=-10)
    result = _only(log)
    assert result["cells"][CELL]["event_id"] == "a"
    assert result["events"][1]["excluded"] == "samples.latency"


@pytest.mark.parametrize("kind", ["withdraw", "invalidate_reference"])
@pytest.mark.parametrize("committed", [False, None, 1, "yes"])
def test_unconfirmed_controls_leave_eligibility_intact(log, kind, committed):
    _control(log, kind, committed=committed, target_event_id="a", reason="unconfirmed")
    result = _only(log)
    assert result["reference_valid"] and not result["revocations"]
    assert result["cells"][CELL]["event_id"] == "a"
    assert result["events"][1]["excluded"] == "uncommitted_control"


def test_withdrawal_after_reference_loss_is_audited_once(log):
    _control(log, "invalidate_reference", reason="invalid")
    _control(log, "withdraw", 3, target_event_id="a", reason="independent_withdrawal")
    result = _only(log)
    assert len(result["revocations"]) == 1 and not result["cells"]
    late = result["events"][-1]
    assert late["excluded"] == "already_inactive" and late["target_event_id"] == "a"
    assert late["reason"] == "independent_withdrawal" and late["source_revision"] == "source-3"
    _control(log, "withdraw", 4, target_event_id="unknown", reason="invalid")
    with pytest.raises(ValueError, match="unknown withdrawal"):
        replay_archive(log)


def test_alias_withdrawal_resolves_without_scanning_other_entries(log):
    event = log["events"][0]
    log["events"].append(dict(event, event_id="copy", commit_seq=2))
    _control(log, "withdraw", 3, target_event_id="copy", reason="withdrawn")
    _control(log, "withdraw", 4, target_event_id="a", reason="repeated")
    result = _only(log)
    assert not result["cells"]
    assert [r["event_id"] for r in result["revocations"]] == ["a"]
    assert result["events"][-1]["excluded"] == "already_inactive"


def test_conflicting_settlement_cannot_publish_even_under_distinct_event_ids(log):
    second = _challenge(log)
    second.update(attempt_id="attempt-a", round_number=1)
    for receipt in second["receipts"].values():
        receipt.update(attempt_id="attempt-a", round_number=1)
    second["receipts"]["acceptance"]["accepted_attempt_ids"] = ["attempt-a"]
    for _ in range(2):
        with pytest.raises(ValueError, match="conflicting settlement"):
            replay_archive(log)
        log["events"].reverse()


@pytest.mark.parametrize(("key", "value"), [
    ("pool_id", "pool-b"), ("slot_id", "slot-b"), ("slot_generation", 2),
    ("session_id", "other-session"),
])
def test_attempt_ids_are_local_to_the_reservation(log, key, value):
    second = deepcopy(log["events"][0])
    second.update(event_id="second", commit_seq=2)
    for item in (second, *second["receipts"].values()):
        item["binding"][key] = value
    log["events"].append(second)
    _control(log, "withdraw", 3, target_event_id="a", reason="only_first")
    result = _only(log)
    assert result["cells"][CELL]["event_id"] == "second"
    assert result["cells"][CELL]["binding"][key] == value
    assert result["revocations"][0]["binding"][key] != value


@pytest.mark.parametrize("verdict", ["PASS", "FAIL", "INCONCLUSIVE"])
@pytest.mark.parametrize("stage", [True, False])
def test_changed_domain_activates_only_at_successful_refresh(log, stage, verdict):
    target = deepcopy(log["rules"][0])
    target.update(version="new", initial_epoch=1)
    target["domain"]["conditions"]["id"] = "c1"
    if stage:
        target["domain"].update(stage_id="next", protocol_id="next-protocol")
    log["rules"].append(target)

    def new_round(seq):
        row = _challenge(log, seq, epoch=1, version="new")
        row["receipts"]["execution"]["domain"] = deepcopy(target["domain"])

    new_round(2)
    refresh = _control(
        log, "refresh", 3, target_rule_version="new", committed=verdict != "INCONCLUSIVE",
        resulting_state="active" if verdict == "PASS" else "blocked",
        assessment={"verdict": verdict, "status": "completed", "reason": "fixture"},
    )
    if stage:
        refresh["switch_target"] = "next"
    _challenge(log, 4, epoch=1)
    new_round(5)
    log["events"].reverse()
    old, new = replay_archive(log)["archives"]
    assert new["events"][0]["excluded"] == "inactive_domain"
    if verdict == "PASS":
        assert not old["cells"] and not old["reference_valid"]
        assert old["events"][-1]["excluded"] == "inactive_domain"
        assert new["cells"][CELL]["event_id"] == "round-5"
        assert len(old["revocations"]) == 1
    else:
        assert old["cells"][CELL]["event_id"] == "a" and not old["revocations"]
        assert not new["cells"] and not new["reference_valid"]


def test_refresh_must_identify_the_frozen_target(log):
    row = _control(log, "refresh", switch_target="other", resulting_state="active",
                   assessment={"verdict": "PASS", "reason": "fixture", "status": "completed"})
    with pytest.raises(ValueError, match="refresh"):
        replay_archive(log)
    del row["switch_target"]
    row["conditions"] = {"id": "changed"}
    with pytest.raises(ValueError, match="refresh"):
        replay_archive(log)
    del row["conditions"]
    row["reference_epoch"] = 0
    with pytest.raises(ValueError, match="refresh"):
        replay_archive(log)


def test_single_withdrawal_uses_only_the_indexed_target(log):
    class PointLookupOnly(dict):
        def __iter__(self):
            pytest.fail("Single withdrawal traversed the active archive")

        keys = values = items = copy = __iter__

    stream = _Stream(log["rules"][0], 0)
    stream.active = PointLookupOnly(a=log["events"][0], untouched={})
    cause = _control(log, "withdraw", target_event_id="a", reason="revoked")
    stream.revoke(cause, "revoked", "a")
    assert len(stream.active) == 1 and "untouched" in stream.active
    assert stream.revoked[0]["event_id"] == "a"


@pytest.mark.parametrize("kind", ["withdraw", "invalidate_reference"])
def test_pending_control_cannot_override_the_commit_flag(log, kind):
    _control(log, kind, target_event_id="a", status="pending", reason="in progress")
    assert _only(log)["accepted_event_ids"] == ["a"]


def test_late_withdrawal_does_not_revoke_a_new_epoch(log):
    _control(log, "refresh", resulting_state="active",
             assessment={"status": "completed", "verdict": "PASS", "reason": "drift"})
    _challenge(log, 3, epoch=1)
    _control(log, "withdraw", 4, reference_epoch=1, target_event_id="a", reason="late")
    result = _only(log)
    assert result["events"][1]["previous_epoch"] == 0
    assert result["events"][1]["resulting_epoch"] == 1
    assert result["accepted_event_ids"] == ["round-3"]
    assert result["events"][-1]["excluded"] == "already_inactive"
    assert [r["event_id"] for r in result["revocations"]] == ["a"]


def test_withdrawal_is_local_to_the_domain(log):
    other = deepcopy(log["rules"][0])
    other.update(version="independent")
    other["domain"]["task"] = "other"
    log["rules"].append(other)
    _control(log, "withdraw", rule_version="independent", target_event_id="a", reason="wrong")
    with pytest.raises(ValueError, match="unknown withdrawal"):
        replay_archive(log)


@pytest.mark.parametrize(("field", "value"), [
    ("precision", ""), ("runtime", None), ("timing_scope", False), ("effective_config", []),
])
def test_matching_invalid_conditions_do_not_form_a_domain(log, field, value):
    log["rules"][0]["domain"]["conditions"][field] = value
    log["events"][0]["receipts"]["execution"]["domain"]["conditions"][field] = value
    with pytest.raises(ValueError, match=f"conditions.{field}"):
        replay_archive(log)


@pytest.mark.parametrize("position", [[], [0, 0], [False], [2]])
def test_manifest_positions_are_unique_and_in_range(log, position):
    log["rules"][0]["domain"]["canary"]["positions"]["short"] = position
    with pytest.raises(ValueError, match="canary.positions.short"):
        replay_archive(log)


def test_true_gate_flags_cannot_override_both_regression_limits(log):
    receipt = _challenge(log, latency=90)["receipts"]["assessment"]
    score = receipt["performance"]["metrics"]["latency"]
    score.update(parent_value=80, parent_change=-12.5, initial_change=-12.5)
    log["rules"][0]["metrics"]["latency"]["initial_value"] = 80
    log["events"].pop(0)
    assert _only(log)["events"][0]["excluded"] == "limits_passed.latency"
    assert not _only(log)["cells"]


def test_gain_is_checked_independently_of_ranking(log):
    rule = log["rules"][0]
    rule["ranking"] = ["rate"]
    _challenge(log, latency=97, rate=45)
    result = _only(log)
    assert result["cells"][CELL]["event_id"] == "a"
    assert result["events"][1]["excluded"] == "performance.gain"


@pytest.mark.parametrize("generation", [1.0, True, 0, "1"])
def test_binding_must_be_valid_even_if_all_receipts_agree(log, generation):
    event = log["events"][0]
    for item in (event, *event["receipts"].values()):
        item["binding"]["slot_generation"] = generation
    assert _only(log)["events"][0]["excluded"] == "binding.slot_generation"
