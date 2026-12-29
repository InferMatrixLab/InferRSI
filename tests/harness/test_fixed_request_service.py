"""Regress the fixed-request P95 gate with deterministic CPU receipts."""

import json

import pytest

from inferrsi.harness import evaluator
from inferrsi.harness.evaluator.service_evidence import evaluation_reason

MANIFEST = {f"{group}-{i}": group for group in ("short", "long") for i in range(20)}
DOC_SETTINGS = {
    "schema_version": 2,
    "scenarios": [{"id": "case", "workload": "fixture", "requests": 40, "required_successes": 20,
                   "fixed_requests": {"manifest": MANIFEST, "timing_unit": "ms",
                                      "percentile": "nearest_rank_p95"}}],
    "objectives": [{"id": "p95", "scenario": "case", "key": "latency", "unit": "ms",
                    "domain": {"min": 1, "max": 1000}, "direction": "minimize",
                    "aggregate": "median", "threshold_type": "relative_percent", "gain": True,
                    "gain_threshold": 10, "parent_regression_limit": 0,
                    "cumulative_regression_limit": 0}],
    "ranking": ["p95"],
    "sampling": {role: {"repetitions": 3, "warmups": 0}
                 for role in ("baseline", "candidate", "final")},
    "quality": {"mode": "absolute", "threshold": 1, "direction": "maximize", "unit": "pts",
                "samples": 1, "key": "score", "dataset": "fixture", "scorer": "fixture"},
}


def receipt(long_ms, *, omit_long=False):
    outcomes = []
    for request_id, group in MANIFEST.items():
        success = group == "short" if omit_long else int(request_id.rsplit("-", 1)[1]) < 10
        outcomes.append({"id": request_id, "group": group,
                         "status": "success" if success else "timeout",
                         "duration": 20 if group == "short" else long_ms})
    return {"scenarios": {"case": {
        "workload": "fixture", "requests": 40, "successes": 20, "timing_unit": "ms",
        "units": {"p95": "ms"}, "latency": 20 if omit_long else long_ms,
        "request_results": outcomes,
    }}}


def measured(docs, role):
    return evaluator.aggregate_service_measurements(DOC_SETTINGS, docs, role)


@pytest.mark.parametrize("role", ["candidate", "final"])
@pytest.mark.parametrize(("drift", "expected"), [
    ("none", "PASS"), ("cohort", "INCONCLUSIVE"), ("group", "INCONCLUSIVE"),
])
def test_fixed_request_live_gate_and_retained_replay(tmp_path, role, drift, expected):
    baseline = {"measurements": measured([receipt(500)] * 3, "baseline"), "quality_score": 1}
    improved = receipt(20)
    middle = receipt(500, omit_long=True) if drift == "cohort" else receipt(20)
    if drift == "group":
        rows = middle["scenarios"]["case"]["request_results"]
        rows[0]["group"], rows[20]["group"] = rows[20]["group"], rows[0]["group"]
    docs = [improved, middle, improved]
    output = measured(docs, role)
    assert output["samples"] == {"p95": [20, 20] if drift == "group" else [20, 20, 20]}
    plan = {"evaluation_settings": DOC_SETTINGS,
            "performance_target": {"target_kind": "relative_improvement_pct", "target_value": 10}}
    job = {"path": "attempt", "role": role, "parent": baseline, "initial": baseline,
           "revision": "fixture", "attempt_id": "attempt", "conditions": {"effective_config": {}}}
    binding = {key: job[key] for key in ("revision", "attempt_id", "conditions")}
    binding.update(service_id="service", run_id="run", effective_config={})

    def write(path, document):
        target = tmp_path / job["path"] / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(document), encoding="utf-8")

    def stage(name, **data):
        write(f"execution/{name}/result.json", dict(data, binding=binding, status="completed"))

    write("request.json", binding)
    write("effective-config.json", {})
    write("service/owner.json", dict(binding, cwd="fixture", pid=123))
    stage("precheck", passed=True)
    stage("ready", ready=True, ownership="local_process_domain", owner_pid=123,
          loaded_root="fixture", loaded_revision="fixture")
    for i, doc in enumerate(docs, 1):
        stage(f"measure-{i:03d}", **doc)

    gate = evaluator.service_trial_gate(plan, job, output)
    decision = evaluator.service_measurement_decision(role, None, gate, DOC_SETTINGS["quality"])
    quality_score = None
    if drift == "cohort":
        assert gate["reason"] == "service_success_ids_changed"
        assert {row["repetition"] for row in gate["mismatches"]} == {2}
        assert output["request_cohorts"]["case"][1]["groups"]["long"]["completion_rate"] == 0
    elif drift == "group":
        assert gate["reason"] == "invalid_service_request_evidence"
        assert output["request_cohorts"]["case"][1]["errors"] == ["request_group_mismatch"]
        assert output["request_cohorts"]["case"][1]["success_ids"] == (
            output["request_cohorts"]["case"][0]["success_ids"]
        )
    else:
        stage("quality", dataset="fixture", scorer="fixture", samples=1, unit="pts", score=1)
        quality_score = 1
        decision = evaluator.service_quality_decision(role, gate, True)
    assert decision.assessment["verdict"] == expected
    job.update(assessment=decision.assessment, execution={
        "binding": binding, "measurements": output, "quality_score": quality_score,
    })
    assert evaluation_reason(tmp_path, plan, job) is None
    stage("measure-002", **receipt(500, omit_long=drift == "none"))
    assert evaluation_reason(tmp_path, plan, job) == "unverifiable_evaluation_evidence"


@pytest.mark.parametrize("failure", [
    "missing", "duplicate", "unknown", "count", "metric", "unit", "group", "missing_group",
])
def test_invalid_fixed_request_receipts_are_inconclusive(failure):
    doc = receipt(20)
    result = doc["scenarios"]["case"]
    rows = result["request_results"]
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows.append(rows[0])
    elif failure == "unknown":
        rows[0]["id"] = "outside-manifest"
    elif failure == "count":
        result["successes"] += 1
    elif failure == "metric":
        result["latency"] -= 1
    elif failure == "group":
        rows[0]["group"] = "long"
    elif failure == "missing_group":
        rows[0].pop("group")
    else:
        result["timing_unit"] = "s"
    output = measured([doc] * 3, "candidate")
    gate = evaluator.service_trial_gate({"evaluation_settings": DOC_SETTINGS},
                                        {"role": "candidate"}, output)
    decision = evaluator.service_measurement_decision("candidate", None, gate, {})
    assert decision.assessment["verdict"] == "INCONCLUSIVE"
    assert decision.assessment["reason"] == "invalid_service_request_evidence"
    errors = output["request_cohorts"]["case"][0]["errors"]
    assert errors
    if failure in ("group", "missing_group"):
        assert "request_group_mismatch" in errors


def test_final_compares_the_refreshed_baseline():
    initial = {"measurements": measured([receipt(500)] * 3, "baseline")}
    refreshed = {"measurements": measured([receipt(500, omit_long=True)] * 3, "baseline")}
    output = measured([receipt(20)] * 3, "final")
    gate = evaluator.service_trial_gate(
        {"stage_refresh_final_baseline": True, "evaluation_settings": DOC_SETTINGS},
        {"role": "final", "initial": initial}, output, final_baseline=refreshed,
    )
    assert gate["inconclusive"]
    assert {row["reference"] for row in gate["mismatches"]} == {"final_baseline"}
