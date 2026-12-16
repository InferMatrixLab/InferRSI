"""Controlled paired efficiency conclusions over retained normalized observations."""

import json
from copy import deepcopy

import pytest

from inferrsi.benchmark.comparison import (
    DEFAULT_POLICY,
    DEFAULT_TASKS,
    allocation_seconds,
    attempt_accounting,
    summarize,
    validate_policy,
)


def trial(task="task", repeat=1, condition="on", *, speedup=2, wall=10, tokens=100):
    return {"id": f"{task}-{repeat}-{condition}", "task": task, "repeat": repeat,
            "condition": condition, "status": "completed", "eligible": True, "gaps": [],
            "metrics": {"speedup": speedup, "wall_seconds": wall, "tokens": tokens}}


def assess(on, off, policy=None):
    return summarize([on, off], ["task"], 1, policy or DEFAULT_POLICY)


@pytest.mark.parametrize(("off_start", "off_end", "status", "seconds"), [
    (100, 110, "overlap", 6),
    (100, 106.125, "overlap", 2.125),
    (100, 104, "disjoint", 0),
    (90, 100, "disjoint", 0),
    (105, 105, "disjoint", 0),
], ids=["contained", "fractional", "touching", "separate", "empty"])
def test_campaign_overlap_is_advisory(off_start, off_end, status, seconds):
    on = trial(speedup=1.2, wall=6)
    off = trial(condition="off", speedup=1.2, wall=10)
    original = assess(on, off)
    on["campaign_window"] = {"started_at": 104, "ended_at": 110}
    off["campaign_window"] = {"started_at": off_start, "ended_at": off_end}

    result = assess(on, off)
    pair, = result["pairs"]
    assert pair["campaign_overlap"] == {"status": status, "seconds": seconds}
    assert result["conclusion"] == original["conclusion"]
    assert result["conclusion"]["kind"] == "efficiency_improved"
    assert result["tasks"] == original["tasks"]
    assert pair["eligible"] == original["pairs"][0]["eligible"]
    assert pair["metrics"] == original["pairs"][0]["metrics"]


@pytest.mark.parametrize("window", [
    None,
    [100, 110],
    {"started_at": 100},
    {"started_at": True, "ended_at": 110},
    {"started_at": 100, "ended_at": "110"},
    {"started_at": 100, "ended_at": float("nan")},
    {"started_at": 100, "ended_at": float("inf")},
    {"started_at": 110, "ended_at": 100},
], ids=["null", "list", "partial", "bool", "string", "nan", "infinite", "reversed"])
def test_campaign_overlap_with_invalid_window_is_unknown(window):
    on = {**trial(), "campaign_window": {"started_at": 104, "ended_at": 110}}
    off = {**trial(condition="off"), "campaign_window": window}

    pair, = assess(on, off)["pairs"]
    assert pair["campaign_overlap"] == {"status": "unknown", "seconds": None}


def test_campaign_overlap_uses_current_windows_instead_of_archived_attempts():
    on = trial()
    on["attempts"] = [{"campaign_window": {"started_at": 104, "ended_at": 110}}]
    off = {**trial(condition="off"), "campaign_window": {"started_at": 100, "ended_at": 110}}

    pair, = assess(on, off)["pairs"]
    assert pair["campaign_overlap"] == {"status": "unknown", "seconds": None}

    on["campaign_window"] = {"started_at": 110, "ended_at": 120}
    pair, = assess(on, off)["pairs"]
    assert pair["campaign_overlap"] == {"status": "disjoint", "seconds": 0}


@pytest.mark.parametrize(("speedup", "wall", "expected"), [
    (3, 9, "efficiency_improved"),
    (2, 10, "no_gain"),
    (1, 11, "regression"),
    (3, 11, "tradeoff"),
    (1, 9, "tradeoff"),
])
def test_effect_and_cost_are_both_required_for_efficiency(speedup, wall, expected):
    result = assess(trial(speedup=speedup, wall=wall), trial(condition="off"))
    assert result["conclusion"]["kind"] == expected
    assert result["conclusion"]["inference"] == "descriptive_only"
    assert result["counts"]["eligible_pairs"] == 1
    assert "statistical significance" in result["conclusion"]["limitation"]


def test_default_knowledge_suite_has_both_requested_tasks():
    assert DEFAULT_TASKS == ("qwen21-denoise-npu", "moe-forward-npu")


def test_unknown_supplemental_tokens_do_not_become_zero_or_imply_token_efficiency():
    result = assess(trial(speedup=3, wall=9, tokens=None), trial(condition="off"))
    assert result["conclusion"]["kind"] == "efficiency_improved"
    assert result["conclusion"]["scope"]["metrics"] == ["speedup", "wall_seconds"]
    assert result["tasks"][0]["metrics"]["tokens"]["paired_factor"] is None
    policy = deepcopy(DEFAULT_POLICY)
    policy["metrics"].append("tokens")
    assert assess(trial(tokens=None), trial(condition="off"), policy)["conclusion"]["kind"] == (
        "insufficient_evidence")


@pytest.mark.parametrize("mutation", [
    {"status": "failed", "eligible": False, "gaps": ["independent final failed"]},
    {"status": "running", "eligible": False},
    {"status": "blocked", "eligible": False},
    {"status": "completed", "eligible": False, "gaps": ["source binding unverified"]},
])
def test_failures_stay_in_denominator_instead_of_improving_the_result(mutation):
    on = trial(speedup=5, wall=1)
    on.update(mutation)
    result = assess(on, trial(condition="off"))
    assert result["conclusion"]["kind"] == "insufficient_evidence"
    assert result["counts"]["planned_trials"] == result["counts"]["observed_trials"] == 2
    assert result["counts"]["eligible_pairs"] == 0
    assert result["tasks"][0]["metrics"]["speedup"]["paired_factor"] is None
    assert result["pairs"][0]["gaps"]


def test_missing_pair_and_minimum_sample_policy_are_not_silently_dropped():
    records = [trial(repeat=1), trial(repeat=1, condition="off")]
    missing = summarize(records, ["task"], 2, DEFAULT_POLICY)
    assert missing["conclusion"]["kind"] == "insufficient_evidence"
    assert missing["counts"]["planned_trials"] == 4
    assert missing["counts"]["missing_trials"] == 2
    assert len(missing["pairs"]) == 2
    assert missing["pairs"][1]["on"] is None
    assert missing["pairs"][1]["campaign_overlap"] == {"status": "unknown", "seconds": None}
    policy = {**DEFAULT_POLICY, "minimum_pairs": 2}
    assert summarize(records, ["task"], 1, policy)["conclusion"]["kind"] == (
        "insufficient_evidence")


def test_pairs_are_matched_before_aggregation():
    records = [trial(repeat=1, speedup=1), trial(repeat=1, condition="off", speedup=10),
               trial(repeat=2, speedup=10), trial(repeat=2, condition="off", speedup=20)]
    result = summarize(list(reversed(records)), ["task"], 2, DEFAULT_POLICY)
    metrics = result["tasks"][0]["metrics"]["speedup"]
    assert metrics["paired_factor"] == pytest.approx(0.05**0.5)
    assert metrics["on_median"] / metrics["off_median"] != pytest.approx(0.05**0.5)
    assert result["conclusion"]["kind"] == "regression"


def test_two_tasks_keep_separate_axes_and_mixed_effects_are_a_tradeoff():
    records = [trial(task="first", speedup=3), trial(task="first", condition="off"),
               trial(task="second", speedup=1), trial(task="second", condition="off")]
    result = summarize(records, ["first", "second"], 1, DEFAULT_POLICY)
    assert result["conclusion"]["kind"] == "tradeoff"
    assert [row["conclusion"]["kind"] for row in result["tasks"]] == [
        "efficiency_improved", "regression"]
    assert "aggregate_speedup" not in result


def test_frozen_neutral_band_is_reciprocal_and_does_not_claim_equivalence():
    policy = deepcopy(DEFAULT_POLICY)
    policy["tolerances"]["speedup"] = 0.1
    first = assess(trial(speedup=2.1), trial(condition="off"), policy)
    second = assess(trial(), trial(condition="off", speedup=2.1), policy)
    assert first["conclusion"]["kind"] == second["conclusion"]["kind"] == "no_gain"
    assert "neutral tolerances" in first["conclusion"]["text"]


@pytest.mark.parametrize("value", [None, True, 0, -1, float("nan"), float("inf"), 10**400])
def test_invalid_primary_metric_remains_insufficient(value):
    assert assess(trial(speedup=value), trial(condition="off"))["conclusion"]["kind"] == (
        "insufficient_evidence")


def test_ratio_overflow_stays_missing_instead_of_emitting_infinity():
    result = assess(trial(speedup=1e308), trial(condition="off", speedup=1e-308))
    assert result["pairs"][0]["metrics"]["speedup"]["factor"] is None
    assert result["conclusion"]["kind"] == "insufficient_evidence"


def test_even_count_medians_of_finite_observations_do_not_overflow():
    records = [trial(repeat=repeat, condition=condition, wall=1e308)
               for repeat in (1, 2) for condition in ("on", "off")]
    result = summarize(records, ["task"], 2, DEFAULT_POLICY)
    assert result["tasks"][0]["metrics"]["wall_seconds"]["on_median"] == 1e308
    assert result["conclusion"]["kind"] == "no_gain"


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(extra=True),
    lambda p: p.update(metrics=["wall_seconds"]),
    lambda p: p.update(metrics=["speedup", "speedup"]),
    lambda p: p.update(metrics=["speedup", "money"]),
    lambda p: p.update(minimum_pairs=True),
    lambda p: p.update(minimum_pairs=0),
    lambda p: p["tolerances"].update(speedup=True),
    lambda p: p["tolerances"].update(tokens=-1),
    lambda p: p["tolerances"].update(wall_seconds=float("inf")),
    lambda p: p["tolerances"].pop("tokens"),
])
def test_ambiguous_policy_is_rejected(mutate):
    policy = deepcopy(DEFAULT_POLICY)
    mutate(policy)
    with pytest.raises(ValueError):
        validate_policy(policy)


def test_validated_policy_is_independent_of_input_and_defaults():
    policy = validate_policy(DEFAULT_POLICY)
    policy["metrics"].append("tokens")
    policy["tolerances"]["speedup"] = 0.1
    assert DEFAULT_POLICY["metrics"] == ["speedup", "wall_seconds"]
    assert DEFAULT_POLICY["tolerances"]["speedup"] == 0


@pytest.mark.parametrize("records", [
    [trial(), trial()],
    [trial(task="unexpected")],
    [{**trial(), "repeat": True}],
    [{**trial(), "repeat": 2}],
    [{**trial(), "condition": "baseline"}],
    [{**trial(), "status": "PASS"}],
    [{**trial(), "eligible": "true"}],
    [trial(), {**trial(condition="off"), "id": "task-1-on"}],
])
def test_duplicate_or_out_of_matrix_records_are_rejected(records):
    with pytest.raises(ValueError):
        summarize(records, ["task"], 1, DEFAULT_POLICY)


def _attempt(number=1, *, status="completed", eligible=True, wall_seconds=4.0, window=None):
    record = {"attempt": number, "status": status, "eligible": eligible,
              "wall_seconds": wall_seconds}
    if window is not None:
        record["attempt_window"] = window
    return record


@pytest.mark.parametrize("bad_number", [True, 1.0, "1", None])
def test_attempt_accounting_rejects_bool_and_non_int_attempt_number(bad_number):
    with pytest.raises(ValueError, match="consecutive"):
        attempt_accounting([_attempt(bad_number, window={"started_at": 0.0, "ended_at": 5.0})])


@pytest.mark.parametrize("bad_window", [None, [0.0, 5.0], "0..5", 123, True])
def test_attempt_accounting_handles_non_dict_attempt_window_without_attribute_error(bad_window):
    single_bad = attempt_accounting([_attempt(1, window=bad_window)])
    assert single_bad["total_wall_seconds"] is None
    assert single_bad["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: attempt_window_unknown"
    ]
    assert single_bad["success_wall_seconds"] == 4.0

    two_attempts = attempt_accounting([
        _attempt(1, status="failed", eligible=False, window={"started_at": 0.0, "ended_at": 2.0}),
        _attempt(2, window=bad_window),
    ])
    assert two_attempts["total_wall_seconds"] is None
    assert two_attempts["missing_reasons"]["total_wall_seconds"] == [
        "attempt 2: attempt_window_unknown"
    ]


@pytest.mark.parametrize(("start", "end"), [(-1e308, 1e308), (-10**308, 10**308)])
def test_attempt_accounting_rejects_nonfinite_total_wall_seconds_overflow(start, end):
    result = attempt_accounting([
        _attempt(1, wall_seconds=1.0, window={"started_at": start, "ended_at": end})
    ])
    assert result["total_wall_seconds"] is None
    assert result["missing_reasons"]["total_wall_seconds"] == ["attempt_window_span_nonfinite"]
    assert result["success_wall_seconds"] == 1.0
    assert json.dumps(result, allow_nan=False)


def test_attempt_accounting_accepts_int_attempt_number_and_finite_window():
    result = attempt_accounting([
        _attempt(1, wall_seconds=10.0, window={"started_at": 10.0, "ended_at": 25.5})
    ])
    assert result["attempts"] == 1
    assert result["total_wall_seconds"] == pytest.approx(15.5)
    assert result["success_wall_seconds"] == 10.0
    assert "total_wall_seconds" not in result["missing_reasons"]


def _allocations(*spans):
    return {"complete": True, "unit": "seconds", "intervals": [
        {"device": device, "started_at": start, "ended_at": end}
        for device, start, end in spans]}


def test_allocation_union_counts_concurrent_devices_and_gaps():
    export = _allocations(("a", 3, 5), ("b", 1, 5), ("a", 1, 4), ("a", 2, 3),
                          ("a", 3, 5), ("a", 5, 6), ("a", 8, 8.25))
    window = {"started_at": 1, "ended_at": 8.25}
    assert allocation_seconds(export, window) == (9.25, None)
    assert allocation_seconds(_allocations(), window) == (0, None)
    assert allocation_seconds({**_allocations(), "complete": 1}, window) == (
        None, "device_allocations_incomplete")


@pytest.mark.parametrize("bad", [
    None, {}, {**_allocations(), "intervals": [None]}, {"complete": True, "intervals": {}},
    {**_allocations(), "unit": "ms"}, {**_allocations(), "complete": False},
    _allocations(("a", 1, 2), ("b", 4, 6)), _allocations(("a", -1, 3)),
    _allocations(("a", 1, 1)), _allocations(("a", 2, 1)), _allocations((" ", 0, 3)),
    _allocations(("a", True, 3)), _allocations(("a", 0, float("inf"))),
    _allocations(("a", float("nan"), 3)), _allocations(("a", 0, 10**400)),
])
def test_one_bad_interval_withholds_the_attempt(bad):
    value, reason = allocation_seconds(bad, {"started_at": 0, "ended_at": 5})
    assert value is None and reason


def test_device_seconds_overflow_never_enters_the_report():
    export = _allocations(("a", 0, 1e308), ("b", 0, 1e308))
    assert allocation_seconds(export, {"started_at": 0, "ended_at": 1e308}) == (
        None, "device_seconds_overflow")
    result = attempt_accounting([{**_attempt(n), "device_seconds": 1e308} for n in (1, 2)])
    assert result["device_seconds"] is None and result["observed_device_seconds"] is None
    assert result["missing_reasons"]["device_seconds"] == ["arm total: device_seconds_overflow"]
    json.dumps(result, allow_nan=False)

    single = attempt_accounting([{**_attempt(), "device_seconds": None,
                                  "device_seconds_missing": "device_seconds_overflow"}])
    assert single["missing_reasons"]["device_seconds"] == ["attempt 1: device_seconds_overflow"]
