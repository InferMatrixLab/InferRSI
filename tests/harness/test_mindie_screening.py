"""The optional predictors may consume private data only within their frozen scope."""

import json
import time

import pytest
from mindie_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _mindie as screening


@pytest.fixture
def task(tmp_path, monkeypatch):
    conditions = {"runtime": "CANN", "model": "example", "effective_config": {
        "soc": "Ascend910_9362", "lease": "0", "trace": "capture://test",
        "operator": "rmsnorm", "driver": "fixture",
    }}
    settings = {"protocol_id": "ascend-hotspot-cold-v2", "conditions": conditions,
                "verify_cold_operator": True, "cold_device_lease": "0"}
    case = {"model": "example", "sku": "Ascend910_9362", "tp": 1,
            "steps": [{"phase": "decode", "lengths": [16]},
                      {"phase": "decode", "lengths": [16, 16]}],
            "history": {"cold": [100]}, "reuse": 10, "noise": 0.05,
            "window": {"phase": "decode", "entry": "scheduler.py",
                       "requests": [{"length": 16}, {"length": 16, "arrival_ms": 1}],
                       "parent_batches": [[0], [1]]}}
    monkeypatch.setattr(prepare, "version", lambda package: "fixture")
    monkeypatch.setattr(prepare, "predict", lambda case: (
        dict(s, ms=4 + len(s["lengths"]), prefix=0) for s in case["steps"]
    ))
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    screening.validate(settings)
    parent = {"kind": "baseline", "attempt_id": "base", "conditions": conditions,
              "measurements": {"values": {"compute": 0.5}}}
    pending = {"attempt_id": "first", "path": "attempt", "parent": parent,
               "pre_check": {"snapshot_id": "snapshot"}, "conditions": conditions,
               "evaluation_deadline": time.time() + 30}
    plan = {"candidate_name": "candidate", "evaluation_settings": settings}
    candidate = tmp_path / "attempt/candidate"
    candidate.mkdir(parents=True)
    (candidate / "scheduler.py").write_text(
        "def evaluate(requests, table):\n    return [list(range(len(requests)))]\n"
    )
    return plan, pending, policy, case


def read(root, name):
    return json.loads((root / f".private/mindie/first/{name}.json").read_bytes())


def test_reuse_only_matching_costs(task, monkeypatch):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    seen = []

    def predict(case):
        seen.append(case["steps"])
        for step in case["steps"]:
            yield dict(step, ms=10)

    monkeypatch.setattr(prepare, "predict", predict)
    extra = {"phase": "prefill", "lengths": [32], "prefix": 8}
    case["steps"] += [extra, extra]
    full = prepare.prepare(settings, case, cached=policy)
    assert seen == [[extra]] and len(full["table"]) == 3
    assert prepare.prepare(settings, case, cached=full)["table"] == full["table"]
    assert seen == [[extra]]
    monkeypatch.setattr(prepare, "version", lambda package: "changed")
    case["estimate_seconds"] = 101
    with pytest.raises(ValueError, match="budget"):
        prepare.prepare(settings, case, cached=full)
    assert seen == [[extra]]


def test_profiler_requires_a_unique_compatible_capture(task):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    row = {"family": "rmsnorm", "obs_kernel_name": None, "match_status": "matched",
           "occurrence_key": [0, 1, 0, "rmsnorm"], "obs_duration_us": 9, "pred_duration_us": 7}
    report = {"outcome": "succeeded", "payload": {
        "sku_id": case["sku"], "capture_uri": "capture://test", "layer1_ops": [row],
        "schema_version": "mindie-profiler.reconciliation-report/3",
        "disjoint_from_fit_lineage": True}}
    policy = prepare.prepare(settings, case, report=report)
    assert policy["hotspot"]["observed_us"] == 9
    assert not policy.get("short_measurement")
    settings["mindie_screening"] = dict(policy, short_measurement=True)
    screening.validate(settings)
    report["payload"]["layer1_ops"].append(row)
    with pytest.raises(ValueError, match="single selected"):
        prepare.prepare(settings, case, report=report)
    report["payload"]["capture_uri"] = "another"
    with pytest.raises(ValueError, match="Profiler"):
        prepare.prepare(settings, case, report=report)


def test_cpu_replay_and_recovery(task, tmp_path):
    plan, pending, _, _ = task
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    result = read(tmp_path, "s1")["s1"]
    if result.get("reason") == "cpu_isolation_unavailable":
        pytest.skip("This host does not support the bubblewrap boundary")
    assert result["window_ms"] == 7 and result["parent_ms"] == 10
    assert result["advice"] == "improvement"
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    assert read(tmp_path, "s1")["s1"] == result


@pytest.mark.parametrize("batches,reason", [
    ([[0, 0]], "unavailable_input"), ([[0]], "unavailable_input"),
    (None, "missing_decisions"), ([[1, 0]], "uncovered_window"),
])
def test_no_advice_on_unverified_work(task, tmp_path, monkeypatch, batches, reason):
    plan, pending, policy, _ = task
    if reason == "uncovered_window":
        policy["table"].pop()
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *args, **kwargs: [batches])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    result = read(tmp_path, "s1")["s1"]
    assert result["reason"] == reason and result["advice"] == "unknown"


@pytest.mark.parametrize("condition,reason", [
    ("hot", "hot_switch"), ("gpu", "deployment_changed"),
    ("parallel", "deployment_changed"), ("model", "deployment_changed"),
    ("no_history", "insufficient_budget"), ("over_budget", "insufficient_budget"),
])
def test_skip_before_dispatch(task, tmp_path, monkeypatch, condition, reason):
    plan, pending, policy, _ = task
    if condition == "gpu":
        pending["conditions"]["runtime"] = "CUDA"
    if condition == "parallel":
        pending["conditions"]["effective_config"]["hardware_profile"] = {"parallelism": {"tp": 2}}
    if condition == "model":
        pending["conditions"]["model"] = "unrelated"
    if condition == "no_history":
        policy["history"] = {}
    if condition == "over_budget":
        policy["preparation_seconds"] = 101
    monkeypatch.setattr(screening, "_prediction", lambda *args: pytest.fail("dispatched"))
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], hot=condition == "hot")
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": reason}
    assert not screening.short_measurement(tmp_path, plan, pending, leased=True,
                                           deadline=time.monotonic() + 10)
    assert read(tmp_path, "s3")["reason"] == reason


def test_startup_budget_uses_only_comparable_time(task, tmp_path):
    _, pending, policy, _ = task
    policy.update(history={}, preparation_seconds=10)
    screening.record_full_run(tmp_path, pending["parent"], "cold", 100, 20)
    assert screening._budget(tmp_path, pending, policy, "cold") == 9
    assert screening._budget(tmp_path, pending, policy, "warm") == 1
    policy["history"]["warm"] = [30]
    assert screening._budget(tmp_path, pending, policy, "warm") == 2


def test_early_exit_reports_actual_preparation_cost(task, tmp_path):
    plan, pending, policy, _ = task
    policy["preparation_seconds"] = 15
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    screening.begin(tmp_path, plan, dict(pending, attempt_id="switch"), [], hot=True)
    row, = account.costs(tmp_path)
    assert row["over_budget"] and row["actual_share_seconds"] == 15
    screening.begin(tmp_path, plan, dict(pending, attempt_id="second"), ["R1_kernel"])
    assert all(row["actual_share_seconds"] == 7.5 for row in account.costs(tmp_path))


@pytest.mark.parametrize("missing", ["lease", "parent", "time", "scope"])
def test_s3_requires_live_device_parent_and_budget(task, tmp_path, missing):
    plan, pending, policy, _ = task
    policy.update(short_measurement=True, hotspot={"operator": "rmsnorm"})
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    if missing == "parent":
        pending["parent"]["measurements"]["values"].clear()
    if missing == "scope":
        pending["pre_check"]["snapshot_id"] = "different"
    assert not screening.short_measurement(
        tmp_path, plan, pending, leased=missing != "lease",
        deadline=time.monotonic() + (1 if missing == "time" else 10),
    )
    assert read(tmp_path, "s3")["status"] == "skipped"
