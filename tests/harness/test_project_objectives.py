"""Pure objective boundaries; these numbers are test controls, never campaign defaults."""

import copy
import json
from math import nextafter

import pytest

from inferrsi.harness import evaluator
from inferrsi.harness.evaluator import service_evidence


def test_service_decisions_use_the_recorded_role_and_performance_gate():
    gate = {"passed": True}
    quality = {"reference_path": "quality/baseline.json"}
    baseline = evaluator.service_measurement_decision("baseline", None, gate, quality)
    candidate = evaluator.service_measurement_decision("candidate", None, gate, quality)
    assert baseline.assessment is candidate.assessment is None
    assert baseline.quality_reference == quality["reference_path"]
    assert candidate.quality_reference is None

    parent = evaluator.service_measurement_decision("baseline", "parent", gate, quality)
    assert parent.assessment["reason"] == "performance_reference_refreshed"
    assert parent.assessment["eligible"] is False
    assert parent.skipped == ((("quality", "profile"), "performance_reference_only"),)

    missed = evaluator.service_measurement_decision("candidate", None, {"passed": False}, quality)
    assert missed.assessment["verdict"] == "FAIL"
    assert missed.skipped == ((("quality",), "performance_gate_not_met"),)
    assert evaluator.service_profile_eligible(missed.assessment["reason"])
    rejected = evaluator.service_quality_decision("candidate", gate, False)
    assert rejected.skipped == ((("profile",), "quality_gate_not_met"),)
    assert not evaluator.service_profile_eligible(rejected.assessment["reason"])


def objective(direction="minimize", kind="relative_percent"):
    return {
        "id": "a",
        "unit": "ms",
        "direction": direction,
        "threshold_type": kind,
        "gain": True,
        "gain_threshold": 4,
        "parent_regression_limit": 3,
        "cumulative_regression_limit": 3,
    }


@pytest.mark.parametrize("direction,sign", [("minimize", -1), ("maximize", 1)])
def test_zero_thresholds_and_both_directions(direction, sign):
    obj = objective(direction)
    assert evaluator.service_metric_change(obj, 0, 0) == 0
    with pytest.raises(ValueError, match="Undefined"):
        evaluator.service_metric_change(obj, 1, 0)
    for kind in ("absolute", "percentage_point"):
        obj["threshold_type"] = kind
        assert evaluator.service_metric_change(obj, 2, 0) == sign * 2
        assert evaluator.service_metric_change(obj, 0, 0) == 0
    obj.update(gain_threshold=0, parent_regression_limit=0, cumulative_regression_limit=0)
    config = {"objectives": [obj]}
    assert not evaluator.assess_service_performance(
        config, {"values": {"a": 1}}, {"values": {"a": 1}}, {"values": {"a": 1}}
    )["passed"]


def test_combined_gain_and_dual_limits_include_exact_boundary():
    a, b = objective(), objective()
    b["id"] = "b"
    config = {"objectives": [a, b], "ranking": ["a", "b"]}
    base = {"values": {"a": 100, "b": 100}}
    assert evaluator.assess_service_performance(
        config, {"values": {"a": 95, "b": 103}}, base, base
    )["passed"]
    assert not evaluator.assess_service_performance(
        config, {"values": {"a": 95, "b": 104}}, base, base
    )["passed"]
    parent = {"values": {"a": 95, "b": 102}}
    assert not evaluator.assess_service_performance(
        config, {"values": {"a": 90, "b": 104}}, parent, base
    )["passed"]
    assert evaluator.prefer_service_measurements(config, {"a": 95, "b": 103}, base["values"])
    assert not evaluator.prefer_service_measurements(config, base["values"], base["values"])
    assert not evaluator.prefer_service_measurements(config, {"a": 101, "b": 10}, base["values"])


@pytest.mark.parametrize(("mode", "limit", "verdict"), [
    ("absolute", 100, "PASS"),
    ("absolute", 99, "FAIL"),
    ("relative_improvement_pct", 1, "FAIL"),
])
def test_service_gate_replays_frozen_final_target(tmp_path, mode, limit, verdict):
    metric = dict(objective(), key="latency", aggregate="median", scenario="case",
                  domain={"min": 0, "max": 200})
    config = {
        "objectives": [metric], "ranking": ["a"],
        "sampling": {"final": {"warmups": 0, "repetitions": 1}},
        "scenarios": [
            {"id": "case", "workload": "fixture", "requests": 1, "required_successes": 1},
        ],
        "quality": {
            "mode": "absolute", "direction": "minimize", "threshold": 1, "key": "errors",
            "dataset": "fixture", "scorer": "test-scorer", "samples": 1, "unit": "%",
        },
    }
    plan = {"evaluation_settings": config,
            "performance_target": {"target_kind": mode, "target_value": limit}}
    measure = {"scenarios": {"case": {
        "workload": "fixture", "requests": 1, "successes": 1, "units": {"a": "ms"}, "latency": 100,
    }}}
    measured = evaluator.aggregate_service_measurements(config, [measure], "final")
    initial = {"measurements": measured, "quality_score": 0.5}
    record = {
        "path": "final/attempt", "role": "final", "parent": None, "initial": initial,
        "revision": "fixture", "attempt_id": "final", "conditions": {"effective_config": {}},
    }
    binding = {key: record[key] for key in ("revision", "attempt_id", "conditions")}
    binding.update(service_id="service", run_id="run", effective_config={})

    def write(path, document):
        target = tmp_path / record["path"] / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(document), encoding="utf-8")

    def stage(name, **document):
        write(f"execution/{name}/result.json", dict(document, binding=binding, status="completed"))

    write("request.json", binding)
    write("effective-config.json", {})
    write("service/owner.json", dict(binding, cwd="fixture", pid=123))
    stage("precheck", passed=True)
    stage("ready", ready=True, ownership="local_process_domain", owner_pid=123,
          loaded_root="fixture", loaded_revision=record["revision"])
    stage("measure-001", **measure)

    gate = evaluator.service_trial_gate(plan, record, measured)
    decision = evaluator.service_measurement_decision("final", None, gate, config["quality"])
    score = None
    if decision.assessment is None:
        receipt = {"errors": 0.005, "unit": "fraction", "dataset": "fixture",
                   "scorer": "test-scorer", "samples": 1}
        stage("quality", **receipt)
        score = evaluator.service_quality_score(config, receipt)
        quality_ok = evaluator.service_quality_passed(config, score, initial["quality_score"])
        decision = evaluator.service_quality_decision("final", gate, quality_ok)
    assert decision.assessment["verdict"] == verdict
    record.update(assessment=decision.assessment, execution={
        "binding": binding, "measurements": measured, "quality_score": score,
    })
    assert service_evidence.evaluation_reason(tmp_path, plan, record) is None
    record["assessment"]["performance"]["passed"] = verdict != "PASS"
    assert service_evidence.evaluation_reason(tmp_path, plan, record) == (
        "unverifiable_evaluation_evidence"
    )


def test_screening_actual_gain_is_not_an_estimated_or_formal_threshold():
    obj = objective()
    config = {"objectives": [obj]}
    reference, measured = {"values": {"a": 100}}, {"values": {"a": 99}}
    assert evaluator.assess_service_performance(
        config, measured, reference, reference, screening=True
    )["passed"]
    assert not evaluator.assess_service_performance(config, measured, reference, reference)[
        "passed"
    ]
    obj["gain_threshold"] = 0
    assert evaluator.assess_service_performance(config, measured, reference, reference)["passed"]


def test_quality_requires_reference_and_has_absolute_semantics():
    config = {"quality": {"mode": "absolute", "direction": "maximize", "threshold": 0.9}}
    assert evaluator.service_quality_passed(config, 0.9)
    comparison = copy.deepcopy(config)
    comparison["quality"].update(mode="baseline_comparison", tolerance=0)
    with pytest.raises(ValueError, match="Missing compatible"):
        evaluator.service_quality_passed(comparison, 0.9)
    assert evaluator.service_quality_passed(comparison, 0.9, 0.9)
    assert not evaluator.service_quality_passed(comparison, 0.8, 0.9)


@pytest.mark.parametrize("bad", [None, True, float("nan"), float("inf"), -1, 101])
def test_metric_evidence_requires_finite_domain_valid_numbers(bad):
    obj = objective()
    obj.update(scenario="s", key="metric", aggregate="mean", domain={"min": 0, "max": 100})
    config = {
        "sampling": {"candidate": {"repetitions": 1}},
        "objectives": [obj],
        "scenarios": [{"id": "s", "workload": "fixed", "requests": 2, "required_successes": 2}],
    }
    doc = {
        "scenarios": {
            "s": {
                "workload": "fixed",
                "requests": 2,
                "successes": 2,
                "metric": bad,
                "units": {"a": "ms"},
            }
        }
    }
    with pytest.raises(ValueError):
        evaluator.aggregate_service_measurements(config, [doc], "candidate")


@pytest.mark.parametrize("invalid", [-1, True, "20", None, float("inf"), float("nan")])
def test_final_min_improvement_requires_finite_nonnegative_percentage(invalid):
    from inferrsi.harness.executor.serving._plan import validate_service_settings
    from tests.fixtures.service_reuse import settings

    config = settings()
    config["objectives"][1]["final_min_improvement_pct"] = invalid
    with pytest.raises(ValueError):
        validate_service_settings(config)


@pytest.mark.parametrize(("direction", "baseline", "candidate", "passed"), [
    ("minimize", 1.019, 0.3057, True),
    ("minimize", 1.019, nextafter(0.3057, 1.0), False),
    ("minimize", 1.019, 0.3058, False),
    ("maximize", 1.5, 2.55, True),
    ("maximize", 1.5, nextafter(2.55, 0.0), False),
])
def test_service_relative_targets_include_the_exact_decimal_boundary(
    direction, baseline, candidate, passed,
):
    metric = objective(direction)
    plan = {"evaluation_settings": {"ranking": ["a"], "objectives": [metric]}}
    attempt = {"role": "final", "initial": {"measurements": {"values": {"a": baseline}}}}
    measured = {"values": {"a": candidate}}
    target = {"target_kind": "relative_improvement_pct", "target_value": 70}
    primary = evaluator.service_trial_gate(
        {**plan, "performance_target": target}, attempt, measured
    )
    assert primary["passed"] is passed
    search = evaluator.service_trial_gate(
        {**plan, "candidate_min_improvement_pct": 70}, {**attempt, "role": "candidate"}, measured
    )
    assert search["passed"] is passed

    metric["final_min_improvement_pct"] = 70
    gate = evaluator.service_trial_gate(plan, attempt, measured)
    assert gate["passed"] is passed
    assert gate["final_targets"]["a"]["passed"] is passed


def test_final_min_improvement_uses_refreshed_reference_and_each_direction():
    a, b = objective(), {**objective(), "id": "b", "direction": "maximize",
                          "final_min_improvement_pct": 25}
    plan = {"stage_refresh_final_baseline": True,
            "evaluation_settings": {"ranking": ["a"], "objectives": [a,b]}}
    initial = {"measurements": {"values": {"a": 100, "b": 200}}}
    refreshed = {"measurements": {"values": {"a": 90, "b": 100}}}
    attempt = {"role":"final", "initial":initial}
    measured = {"values": {"a": 70, "b": 125}}
    gate = evaluator.service_trial_gate(plan, attempt, measured, final_baseline=refreshed)
    assert gate["passed"] and gate["final_targets"]["b"]["passed"]
    refreshed["measurements"]["values"]["b"] = 0
    with pytest.raises(ValueError, match="baseline"):
        evaluator.service_trial_gate(plan, attempt, measured, final_baseline=refreshed)


@pytest.mark.parametrize(("updates", "error"), [
    ({"baseline_samples": [100, 104]}, "indistinguishable_from_baseline"),
    ({"baseline_samples": [100]}, "repeated baseline"),
    ({"baseline_samples": [True, 100]}, "repeated baseline"),
    ({"attainable_value": None}, "calibrated attainable value"),
    ({"unit": "seconds"}, "not comparable"),
    ({"calibration_evidence": " "}, "calibration evidence"),
    ({"method": "theoretical_peak"}, "measurement or calibrated projection"),
])
def test_unsupported_target_calibration(tmp_path, updates, error):
    from inferrsi.harness.evaluator.project_objectives import review_targets
    from tests.fixtures.target_review import calibration, write_review

    ctx = {"scope": "test"}
    obj = {**objective(kind="absolute"), "aggregate": "mean", "key": "metric"}
    record = {**calibration("ms", "minimize"), "threshold_type": "absolute",
              "baseline_samples": [100, 100], "attainable_value": 90, **updates}
    path = tmp_path / "goal.json"
    write_review(path, ctx, {"a": record}, {"a": 4})
    with pytest.raises(ValueError, match=error):
        review_targets(path, ctx, [obj])
    if "baseline_samples" not in updates:
        with pytest.raises(ValueError, match=error):
            review_targets(path, ctx, [obj], defer=True)


def test_percentage_point_review_uses_native_units_and_the_service_aggregate(tmp_path):
    from inferrsi.harness.evaluator.project_objectives import review_targets
    from tests.fixtures.target_review import calibration, write_review

    obj = {**objective("maximize", "percentage_point"), "key": "metric", "unit": "%",
           "aggregate": "mean", "scenario": "a", "domain": {"min": 0, "max": 100}}
    context = {"scope": "test"}
    calibrated = {**calibration("%", "maximize"), "threshold_type": "percentage_point",
                  "aggregate": "mean", "scenario": "a", "baseline_samples": [90, 90, 93],
                  "attainable_value": 95}
    path = tmp_path / "goals.json"
    write_review(path, context, {"a": calibrated}, {"a": 4})
    row = review_targets(path, context, [obj])["objectives"]["a"]
    assert (row["decision"], row["baseline"], row["observed_noise"], row["attainable_gain"]) == (
        "supported", 91, 3, 4,
    )


@pytest.mark.parametrize("kind,unit", [
    ("relative_percent", "tokens/s"), ("absolute", "tokens/s"), ("percentage_point", "%"),
])
@pytest.mark.parametrize("direction,sign", [("minimize", -1), ("maximize", 1)])
@pytest.mark.parametrize("towards", [0, None, 5], ids=["below", "equal", "above"])
def test_paired_noise_gate_is_independent_of_estimated_gain(kind, unit, direction, sign, towards):
    from inferrsi.harness.evaluator.project_objectives import measured_targets
    from tests.fixtures.target_review import calibration

    noise = 4 if kind == "relative_percent" else 2
    target = noise if towards is None else nextafter(noise, towards)
    obj = dict(objective(direction, kind), key="metric", unit=unit, gain_threshold=target)
    goal = dict(calibration(unit, direction), threshold_type=kind, target=target,
                source="user", target_reference="Synthetic goal")
    measured = {"samples": {"a": [49, 51]}, "values": {"a": 50}}
    for estimate in (45, 48, 49, 50, 51, 52, 55):
        review = {"objectives": {"a": dict(goal, attainable_value=estimate)}}
        row = measured_targets({"objectives": [obj]}, review, measured, advisory=True)["a"]
        assert row["observed_noise"] == noise and row["exceeds_noise"] is (target > noise)
        gain = sign * (estimate - 50) * (2 if kind == "relative_percent" else 1)
        assert row["attainable_gain"] == gain
        assert (row["decision"] == "outside_attainable_range") is (gain < target)


def test_large_valid_estimate_cannot_block_the_measured_noise_gate():
    from inferrsi.harness.evaluator.project_objectives import measured_targets
    from tests.fixtures.target_review import calibration

    obj = dict(objective("maximize"), key="metric", domain={"min": 0, "max": 1e308})
    goal = dict(calibration("ms", "maximize"), target=4, source="user",
                target_reference="Synthetic goal", attainable_value=1e307)
    measured = {"samples": {"a": [1, 1]}, "values": {"a": 1}}
    row = measured_targets({"objectives": [obj]}, {"objectives": {"a": goal}}, measured,
                           advisory=True)["a"]
    assert row["exceeds_noise"] and row["attainable_gain"] == str(100 * (10**307 - 1))


@pytest.mark.parametrize("target", [70, nextafter(70, 100)])
def test_relative_target_must_exceed_recorded_baseline_spread(tmp_path, target):
    from inferrsi.harness.evaluator.project_objectives import review_targets
    from tests.fixtures.target_review import calibration, write_review

    obj = dict(objective("maximize"), gain_threshold=target, aggregate="median", key="metric")
    record = {**calibration("ms", "maximize"), "baseline_samples": [0.3057, 1.019, 1.019],
              "attainable_value": 2.038}
    path = tmp_path / "goals.json"
    write_review(path, {}, {"a": record}, {"a": target})
    if target == 70:
        with pytest.raises(ValueError, match="indistinguishable_from_baseline"):
            review_targets(path, {}, [obj])
    else:
        assert review_targets(path, {}, [obj])["objectives"]["a"]["decision"] == "supported"
