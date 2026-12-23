"""Benchmark metrics use retained observations, never invented costs or generic scores."""

import json
import math
from copy import deepcopy

import pytest

from inferrsi.benchmark.comparison import DEFAULT_POLICY, final_performance
from inferrsi.benchmark.metrics import read_metric, validate_metric
from inferrsi.benchmark.summary import POLICY, comparison, single, token_usage

SELECTION = {"metric": "speedup", "direction": "maximize"}


def step(identity="r1", status="completed", *, accepted=False, verified=True):
    return {"candidate_id": identity, "assessment_status": status, "record_verified": verified,
            "execution_state": "completed", "execution_returncode": 0,
            "selection_decision": "retained" if accepted else "not_retained",
            "best_candidate": {"candidate_id": identity if accepted else "older"}}


def summary(*, speedup=2, tokens=None, rounds=None, policy=POLICY, selection=SELECTION):
    return single(policy, [step(accepted=True)] if rounds is None else rounds,
                  {"score": speedup}, {"kind": "candidate"}, final_verified=True,
                  usage=tokens, selection=selection)


def usage(inputs=100, outputs=20, cached=50, **changes):
    record = {"value": {"input_tokens": inputs, "output_tokens": outputs,
                        "cached_input_tokens": cached}, "source": "retained-receipt-sha256",
              "scope": "trial_agent_session", "coverage": "complete"}
    record.update(changes)
    return record


def test_acceptance_counts_promotions_rejections_and_uncertain_attempts_separately():
    rows = [step(accepted=True), step("r2"), step("r3", "candidate_failure"),
            step("r4", "infrastructure_failure"), step("r5", verified=False),
            {"phase": "final"}]
    value = summary(rounds=rows)
    assert value["accepted_steps"] == 1
    assert value["assessed_steps"] == 3
    assert value["submitted_steps"] == 5
    assert value["infrastructure_failures"] == value["unresolved_steps"] == 1
    assert value["step_acceptance_rate"] == pytest.approx(1 / 3)
    assert value["step_coverage"] == "partial"


def test_generic_score_cannot_be_a_speedup_even_with_a_successful_final():
    value = summary(selection={"metric": "latency", "direction": "minimize"})
    assert value["final_speedup"] is value["final_kind"] is None
    assert value["missing_reasons"]["final_speedup"]


@pytest.mark.parametrize("score", [None, 0, -1, float("nan"), float("inf"), True])
def test_invalid_final_values_stay_unknown(score):
    assert summary(speedup=score)["final_speedup"] is None


def test_baseline_fallback_is_identified_and_candidate_regression_not_clipped():
    fallback = single(POLICY, [], {"score": 0.99}, {"kind": "baseline"},
                      final_verified=True, selection=SELECTION)
    assert fallback["final_speedup"] == 1
    assert fallback["final_kind"] == "baseline_fallback"
    assert fallback["step_acceptance_rate"] is None
    assert summary(speedup=0.8)["final_speedup"] == 0.8
    assert summary(speedup=1)["final_kind"] == "candidate"
    incomplete = single(POLICY, [], {"score": 4}, {"kind": "candidate"}, selection=SELECTION)
    assert incomplete["final_speedup"] is incomplete["final_kind"] is None


def test_schema_binding_rejects_unknown_versions_and_legacy_without_mutating_input():
    policy = {**POLICY, "metrics_schema_version": 2}
    before = deepcopy(policy)
    for candidate in (None, [], [1], policy, {**POLICY, "metrics_schema_version": True}):
        value = summary(policy=candidate)
        assert value["final_speedup"] is value["step_acceptance_rate"] is None
        assert value["submitted_steps"] is value["assessed_steps"] is None
        assert value["missing_reasons"]
    assert policy == before
    assert summary(policy=deepcopy(POLICY))["final_speedup"] == 2


def test_complete_tokens_cached_subset_and_partial_subtotals():
    assert token_usage(usage())["total_tokens"] == 120
    partial = token_usage(usage(coverage="unknown"))
    assert partial["total_tokens"] is None
    assert partial["observed_tokens"] == 120
    assert token_usage(usage(cached=101))["total_tokens"] is None
    assert token_usage(usage(scope="settled_search_rounds"))["total_tokens"] is None
    no_cache = usage()
    del no_cache["value"]["cached_input_tokens"]
    assert token_usage(no_cache)["total_tokens"] == 120


def trial(side, repeat=1, *, speedup=2, tokens=None, **changes):
    value = {"task": "task", "condition": side, "repeat": repeat, "metrics_comparable": True,
             "benchmark_metrics": summary(speedup=speedup, tokens=tokens)}
    value.update(changes)
    return value


def test_paired_estimator_is_not_ratio_of_arm_medians_and_missing_tokens_is_local():
    trials = [trial("on", 1, speedup=2), trial("off", 1, speedup=1),
              trial("on", 2, speedup=4), trial("off", 2, speedup=8)]
    value = comparison(trials, ["task"], 2, POLICY)
    metrics = value["tasks"][0]["metrics"]
    assert metrics["performance_benefit_ratio"]["value"] == pytest.approx(1)
    assert metrics["token_consumption_ratio"]["value"] is None
    assert metrics["token_consumption_ratio"]["eligible_pairs"] == 0


def test_missing_required_pair_keeps_observed_only_but_no_official_total():
    value = comparison([trial("on"), trial("off")], ["task"], 2, POLICY)
    metric = value["tasks"][0]["metrics"]["performance_benefit_ratio"]
    assert metric["value"] is value["performance_benefit_ratio"] is None
    assert metric["observed_only"] == 1
    assert metric["eligible_pairs"] == 1 and metric["planned_pairs"] == 2
    assert any("on" in reason for reason in metric["missing_reasons"])
    assert any("off" in reason for reason in metric["missing_reasons"])


def test_three_pair_counterexample_preserves_pairing_and_reciprocity():
    # Synthetic example: https://github.com/InferMatrixLab/InferRSI/issues/536#issuecomment-7034821517
    reference, treatment = [1, 100, 100], [2, 3, 200]
    trials = [item for repeat, (off, on) in enumerate(zip(reference, treatment), 1)
              for item in (trial("on", repeat, speedup=on), trial("off", repeat, speedup=off))]
    assert comparison(trials, ["task"], 3, POLICY)["performance_benefit_ratio"] == pytest.approx(2)
    reversed_trials = deepcopy(trials)
    for item in reversed_trials:
        item["condition"] = "off" if item["condition"] == "on" else "on"
    assert comparison(reversed_trials, ["task"], 3, POLICY)[
        "performance_benefit_ratio"] == pytest.approx(0.5)


@pytest.mark.parametrize("on,off,expected", [(60, 120, 0.5), (0, 120, 0), (0, 0, None)])
def test_token_consumption_direction_and_zero_denominator(on, off, expected):
    trials = [trial("on", tokens=usage(on, 0, 0)), trial("off", tokens=usage(off, 0, 0))]
    result = comparison(trials, ["task"], 1, POLICY)
    assert result["tasks"][0]["metrics"]["token_consumption_ratio"]["value"] == expected


def test_partial_acceptance_and_incomparable_identity_do_not_produce_a_pair():
    trials = [trial("on"), trial("off")]
    trials[0]["benchmark_metrics"]["step_coverage"] = "partial"
    result = comparison(trials, ["task"], 1, POLICY)["tasks"][0]["metrics"]
    assert result["performance_benefit_ratio"]["value"] == 1
    assert result["acceptance_rate_delta_pp"]["value"] is None
    trials[0]["metrics_comparable"] = False
    assert comparison(trials, ["task"], 1, POLICY)["performance_benefit_ratio"] is None


@pytest.mark.parametrize(("factor", "expected"), [
    (1.2, 1), (1.1, 0), (1.05, 0), (1, 0), (1 / 1.1, 0), (0.8, -1),
])
def test_final_direction_uses_the_frozen_reciprocal_speedup_band(factor, expected):
    trials = [trial("candidate", speedup=factor), trial("baseline", speedup=1)]
    policy = deepcopy(DEFAULT_POLICY)
    policy["tolerances"].update(speedup=0.1, tokens=0.5)
    for arms, direction in [(("candidate", "baseline"), expected),
                            (("baseline", "candidate"), -expected)]:
        metrics = comparison(trials, ["task"], 1, POLICY, arms=arms)
        before = deepcopy(metrics)
        result = final_performance(metrics, policy)
        assert metrics == before
        assert result["inference"] == "descriptive_only"
        assert result["metric"] == "performance_benefit_ratio"
        assert (result["treatment"], result["reference"]) == arms
        assert result["speedup_tolerance"] == 0.1
        row, = result["tasks"]
        assert row["direction"] == direction
        assert row["value"] == metrics["tasks"][0]["metrics"]["performance_benefit_ratio"]["value"]
        assert row["missing_reasons"] == []


def test_complete_final_ratio_is_retained_below_the_minimum_pair_count():
    trials = [trial("on", speedup=3), trial("off", speedup=1)]
    metrics = comparison(trials, ["task"], 1, POLICY)
    policy = {**DEFAULT_POLICY, "minimum_pairs": 2}
    result = final_performance(metrics, policy)
    assert result["minimum_pairs"] == 2
    row, = result["tasks"]
    assert row == {"task": "task", "eligible_pairs": 1, "planned_pairs": 1, "value": 3,
                   "direction": None, "missing_reasons": ["minimum_pairs_not_met"]}
    # Adding the policy gap must leave the versioned metric unchanged.
    assert not metrics["tasks"][0]["metrics"]["performance_benefit_ratio"]["missing_reasons"]


@pytest.mark.parametrize("damage", [
    "missing", "duplicate", "incomparable", "unknown", "legacy", "no_final", "overflow",
])
def test_observed_final_subset_never_gives_a_direction_even_if_it_meets_the_minimum(damage):
    trials = [trial("on", 1, speedup=4), trial("off", 1), trial("on", 2), trial("off", 2)]
    if damage == "missing":
        trials.pop()
    elif damage == "duplicate":
        trials.append(deepcopy(trials[-1]))
    elif damage == "incomparable":
        trials[-1]["metrics_comparable"] = False
    elif damage == "unknown":
        del trials[-1]["metrics_comparable"]
    elif damage == "legacy":
        trials[-1]["benchmark_metrics"]["metrics_schema_version"] = True
    elif damage == "no_final":
        trials[-1]["benchmark_metrics"]["final_speedup"] = None
    else:
        trials[-1] = trial("off", 2, speedup=1e-308)

    metrics = comparison(trials, ["task"], 2, POLICY)
    performance = metrics["tasks"][0]["metrics"]["performance_benefit_ratio"]
    assert performance["observed_only"] == 2
    row, = final_performance(metrics, DEFAULT_POLICY)["tasks"]
    assert row["value"] is row["direction"] is None
    assert row["eligible_pairs"] == 1 and row["planned_pairs"] == 2
    assert row["missing_reasons"] == performance["missing_reasons"]
    assert any("repeat 2" in reason for reason in row["missing_reasons"])


@pytest.mark.parametrize("metrics_policy", [None, {}, {**POLICY, "metrics_schema_version": 2}])
def test_unsupported_metrics_policy_keeps_final_direction_unknown(metrics_policy):
    metrics = comparison([trial("on"), trial("off")], ["task"], 1, metrics_policy)
    row, = final_performance(metrics, DEFAULT_POLICY)["tasks"]
    assert row["value"] is row["direction"] is None
    assert row["eligible_pairs"] == 0
    assert any("input_unavailable" in reason for reason in row["missing_reasons"])


def test_final_directions_are_per_task_even_when_the_cross_task_ratio_is_neutral_or_missing():
    trials = [trial("off", task="first"), trial("on", task="second", speedup=1),
              trial("on", task="first", speedup=4), trial("off", task="second")]
    metrics = comparison(trials, ["first", "second"], 1, POLICY)
    assert metrics["performance_benefit_ratio"] == 1
    result = final_performance(metrics, DEFAULT_POLICY)
    assert "direction" not in result
    first, second = result["tasks"]
    assert (first["task"], first["direction"]) == ("first", 1)
    assert (second["task"], second["direction"]) == ("second", -1)

    partial = comparison(trials[:-1], ["first", "second"], 1, POLICY)
    assert partial["performance_benefit_ratio"] is None
    complete, missing = final_performance(partial, DEFAULT_POLICY)["tasks"]
    assert complete == first
    assert missing["direction"] is None


def test_final_direction_uses_unrounded_ratio_and_ignores_cost_selection():
    benefit = math.nextafter(1.0, math.inf)
    trials = [trial("on", speedup=benefit), trial("off", speedup=1)]
    metrics = comparison(trials, ["task"], 1, POLICY)
    result = final_performance(metrics, DEFAULT_POLICY)
    row, = result["tasks"]
    assert row["value"] == benefit and row["direction"] == 1
    for selected in (["speedup"], ["speedup", "tokens"], ["wall_seconds", "tokens", "speedup"]):
        policy = {**DEFAULT_POLICY, "metrics": selected}
        assert final_performance(metrics, policy) == result


@pytest.mark.parametrize("on,off", [(1e-300, 1e300), (1e300, 1e-300)])
def test_unrepresentable_performance_ratio_is_unknown_without_breaking_report(on, off):
    trials = [trial("on", speedup=on), trial("off", speedup=off)]
    result = comparison(trials, ["task"], 1, POLICY)
    assert result["performance_benefit_ratio"] is None
    metric = result["tasks"][0]["metrics"]["performance_benefit_ratio"]
    assert metric["value"] is None
    assert metric["missing_reasons"]


@pytest.mark.parametrize("bad", [0, 0.0, -10.0, float("nan"), float("inf"), float("-inf"),
                                 10**400, -10**400])
def test_validate_metric_rejects_non_positive_nonfinite_and_overflowing_values(bad):
    with pytest.raises(ValueError, match="finite and positive"):
        validate_metric("metrics.latency_ms", bad)
    with pytest.raises(ValueError, match="finite and positive"):
        read_metric({"metrics": {"latency_ms": bad}}, "metrics.latency_ms")


@pytest.mark.parametrize("bad", [True, False, None, "10", []])
def test_validate_metric_rejects_non_numeric_values(bad):
    with pytest.raises(ValueError, match="must be a number"):
        validate_metric("metrics.latency_ms", bad)


def test_validate_metric_accepts_positive_finite_numbers():
    assert validate_metric("metrics.latency_ms", 5) == 5.0
    assert validate_metric("metrics.latency_ms", 1e308) == 1e308
    assert read_metric({"metrics": {"latency_ms": 12.5}}, "metrics.latency_ms") == 12.5


@pytest.mark.parametrize("selected", [None, [], "baseline", 1])
def test_single_handles_none_and_non_dict_selected_without_attribute_error(selected):
    value = single(
        POLICY, [step(accepted=True)], {"score": 2.0}, selected,
        final_verified=True, selection=SELECTION,
    )
    assert value["final_speedup"] is None
    assert value["final_kind"] is None
    assert value["missing_reasons"]["final_speedup"] == ["verified_speedup_final_unavailable"]
    assert json.dumps(value, allow_nan=False)


def test_single_preserves_valid_baseline_and_candidate_selected_dicts():
    baseline_val = single(
        POLICY, [step(accepted=True)], {"score": 2.0}, {"kind": "baseline"},
        final_verified=True, selection=SELECTION,
    )
    assert baseline_val["final_speedup"] == 1.0
    assert baseline_val["final_kind"] == "baseline_fallback"

    candidate_val = single(
        POLICY, [step(accepted=True)], {"score": 2.0}, {"kind": "candidate"},
        final_verified=True, selection=SELECTION,
    )
    assert candidate_val["final_speedup"] == 2.0
    assert candidate_val["final_kind"] == "candidate"


@pytest.mark.parametrize("bad_version", [True, 1.0, 2, None, "1"])
def test_comparison_rejects_bool_and_non_int_one_metrics_schema_version(bad_version):
    on = trial("on", speedup=4, tokens=usage(60, 0, 0))
    off = trial("off", speedup=2, tokens=usage(120, 0, 0))
    on["benchmark_metrics"]["metrics_schema_version"] = bad_version
    result = comparison([on, off], ["task"], 1, POLICY)
    assert result["performance_benefit_ratio"] is None
    for field in ("performance_benefit_ratio", "token_consumption_ratio",
                  "acceptance_rate_delta_pp"):
        metric = result["tasks"][0]["metrics"][field]
        assert metric["value"] is None
        assert metric["eligible_pairs"] == 0


@pytest.mark.parametrize("bad_usage", [None, [], "unknown", 0])
def test_comparison_handles_non_dict_token_usage_without_attribute_error(bad_usage):
    on = trial("on", speedup=4, tokens=usage(60, 0, 0))
    off = trial("off", speedup=2, tokens=usage(120, 0, 0))
    on["benchmark_metrics"]["token_usage"] = bad_usage
    result = comparison([on, off], ["task"], 1, POLICY)
    metrics = result["tasks"][0]["metrics"]
    assert metrics["performance_benefit_ratio"]["value"] == pytest.approx(2.0)
    assert metrics["token_consumption_ratio"]["value"] is None
    assert metrics["token_consumption_ratio"]["eligible_pairs"] == 0
    assert metrics["token_consumption_ratio"]["missing_reasons"]


def test_comparison_accepts_int_one_schema_version_and_dict_token_usage():
    on = trial("on", speedup=4, tokens=usage(60, 0, 0))
    off = trial("off", speedup=2, tokens=usage(120, 0, 0))
    result = comparison([on, off], ["task"], 1, POLICY)
    metrics = result["tasks"][0]["metrics"]
    assert result["performance_benefit_ratio"] == pytest.approx(2.0)
    assert metrics["token_consumption_ratio"]["value"] == pytest.approx(0.5)
    assert json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad_selection", ["oops", [], 1, True])
def test_single_handles_non_dict_selection_without_attribute_error(bad_selection):
    value = single(
        POLICY, [step(accepted=True)], {"score": 2.0}, {"kind": "candidate"},
        final_verified=True, selection=bad_selection,
    )
    assert value["final_speedup"] is None
    assert value["missing_reasons"]["final_speedup"] == ["verified_speedup_final_unavailable"]
    assert json.dumps(value, allow_nan=False)


@pytest.mark.parametrize("bad_summary", ["oops", [], 123, True])
def test_comparison_handles_non_dict_benchmark_metrics_without_attribute_error(bad_summary):
    on = trial("on", speedup=4, tokens=usage(60, 0, 0))
    off = trial("off", speedup=2, tokens=usage(120, 0, 0))
    on["benchmark_metrics"] = bad_summary
    result = comparison([on, off], ["task"], 1, POLICY)
    assert result["performance_benefit_ratio"] is None
    for field in ("performance_benefit_ratio", "token_consumption_ratio",
                  "acceptance_rate_delta_pp"):
        metric = result["tasks"][0]["metrics"][field]
        assert metric["value"] is None
        assert metric["eligible_pairs"] == 0
    assert json.dumps(result, allow_nan=False)
