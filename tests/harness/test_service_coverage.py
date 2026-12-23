import json
import time
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import (
    service_evaluation_reason,
    service_precheck_passed,
    service_settlement_reason,
)
from inferrsi.harness.executor.serving import _attempt
from inferrsi.harness.executor.trials import external
from inferrsi.harness.manager.stream_pool.settlement import collect_settlement
from tests.fixtures.service_reuse import begin, settings, submit
from tests.fixtures.service_reuse import campaign as campaign

CONTINUE = dict(status="completed", screening="INCONCLUSIVE", dispatch="continue",
                reason="untriggered")


def start(campaign, receipt, *, enabled=True):
    protocol = campaign["root"].parent / "protocol"
    (protocol / "check.py").write_text("""import json, sys
from pathlib import Path
candidate, baseline, output = map(Path, sys.argv[1:4])
same = (candidate / "engine.py").read_bytes() == (baseline / "engine.py").read_bytes()
output.write_text(json.dumps({"status": "completed", "passed": True}) if same else sys.argv[4])
""")
    config = settings()
    config["commands"]["precheck"] = [
        "{python}", "{protocol}/check.py", "{candidate}", "{baseline}", "{result}",
        json.dumps(receipt),
    ]
    if enabled:
        config["commands"]["precheck"].append("--continue-on-coverage")
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)


@pytest.mark.parametrize("reason,quality", [
    ("untriggered", 1), ("insufficient_coverage", 0), ("stage_timeout", 1),
])
def test_coverage_continues_once_without_passing_precheck(campaign, reason, quality):
    receipt = CONTINUE | {"reason": reason}
    start(campaign, receipt)
    result = submit(campaign, version="candidate", a=82, quality=quality)
    root = campaign["root"]
    directory = root / result["latest_observation"]["path"]
    record = json.loads((directory / "observation.json").read_bytes())
    assert result["allocated_rounds"] == result["completed_rounds"] == 1
    assert record["assessment"]["verdict"] == ("PASS" if quality else "FAIL")
    steps = record["execution"]["steps"]
    assert [s["id"] for s in steps].count("service") == 1
    precheck, = (s for s in steps if s["id"] == "precheck")
    assert precheck["result"] == receipt and precheck["cleanup_verified"] is True
    with pytest.raises(ValueError):
        service_precheck_passed(receipt)
    if quality:
        candidate = collect_settlement(root)["records"][-1]
        assert not candidate["current_eligible"]
        assert any(g["field"] == "precheck" for g in candidate["gaps"])
    plan = json.loads((root / "plan.json").read_bytes())
    assert service_evaluation_reason(root, plan, record) is None
    launch, = (s for s in steps if s["id"] == "service")
    launch["status"] = "skipped"
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    launch["status"] = "completed"
    launch["pid"] += 1
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    launch["pid"] -= 1
    steps.append({"id": "service"})
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    steps.pop()
    dispatch = directory / "coverage-dispatch.json"
    marker = json.loads(dispatch.read_bytes())
    assert marker == {"attempt_id": record["attempt_id"], "reason": reason,
                      "run_id": record["execution"]["binding"]["run_id"]}
    dispatch.write_text(json.dumps(marker | {"run_id": "another-run"}))
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    dispatch.write_text(json.dumps(marker))
    command = plan["evaluation_settings"]["commands"]["precheck"]
    command[1] = "{protocol}/other.py"
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    command[1] = "{protocol}/check.py"
    command.pop()
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    command.append("--continue-on-coverage")
    (directory / "execution/precheck/result.json").write_text(
        json.dumps({"status": "completed", "passed": True})
    )
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"


def test_precheck_process_must_identify_the_candidate_on_replay(campaign):
    start(campaign, CONTINUE)
    result = submit(campaign, version="candidate", a=82)
    root = campaign["root"]
    directory = root / result["latest_observation"]["path"]
    plan = json.loads((root / "plan.json").read_bytes())
    record = json.loads((directory / "observation.json").read_bytes())
    step, = (s for s in record["execution"]["steps"] if s["id"] == "precheck")
    path = directory / "execution/precheck/execution.json"
    process = json.loads(path.read_bytes())
    baseline = str(root / plan["baseline_path"])
    rebound = [baseline if arg == process["cwd"] else arg for arg in process["argv"]]
    for change in ({"cwd": baseline, "argv": rebound}, {"pid": None}, {"process_exited": False}):
        step.update(process | change)
        path.write_text(json.dumps(process | change))
        assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    step.update(process)
    path.write_text(json.dumps(process))
    assert service_evaluation_reason(root, plan, record) is None
    step["execution_status"] = "timeout"
    assert service_evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"


@pytest.mark.parametrize("enabled", [False, True])
def test_confirmed_rejection_still_consumes_one_round(campaign, enabled):
    start(campaign, {"status": "completed", "passed": False}, enabled=enabled)
    result = submit(campaign, version="candidate")
    record = result["latest_observation"]
    assert result["allocated_rounds"] == result["completed_rounds"] == 1
    assert record["assessment"]["verdict"] == "FAIL"
    directory = campaign["root"] / record["path"]
    assert not (directory / "service").exists()
    assert not (directory / "coverage-dispatch.json").exists()
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_bytes())
    state = json.loads((root / "state.json").read_bytes())
    assert service_settlement_reason(root, plan, state, record) is None
    if enabled:
        launch, = (s for s in record["execution"]["steps"] if s["id"] == "service")
        launch["status"] = "completed"
        assert service_settlement_reason(root, plan, state, record) == (
            "unverifiable_evaluation_evidence"
        )
        launch["status"] = "skipped"
    (directory / "execution/precheck/result.json").unlink()
    assert service_settlement_reason(root, plan, state, record) == (
        "unverifiable_evaluation_evidence" if enabled else None
    )


@pytest.mark.parametrize("enabled,change", [
    (False, {}), (True, {"reason": "unknown_identity"}), (True, {"passed": True}),
    (True, {"passed": False}),
    (True, {"dispatch": "stop"}), (True, {"screening": "PASS"}),
])
def test_invalid_continuation_never_launches(campaign, enabled, change):
    start(campaign, CONTINUE | change, enabled=enabled)
    result = submit(campaign, version="candidate", a=82, expected=2)
    record = result["latest_observation"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["allocated_rounds"] == 1 and result["completed_rounds"] == 0
    assert record["execution"]["measurements"] is None
    assert not (campaign["root"] / record["path"] / "service").exists()


@pytest.mark.parametrize("receipt", [
    {"status": "candidate_failure", "passed": True},
    {"status": "completed", "passed": False, "reason": "stage_timeout"},
    {"status": "candidate_failure", "reason": "insufficient_coverage"},
])
def test_conflicting_precheck_cannot_reject_a_candidate(campaign, receipt):
    start(campaign, receipt)
    result = submit(campaign, version="candidate", expected=2)
    record = result["latest_observation"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["completed_rounds"] == 0
    assert not (campaign["root"] / record["path"] / "service").exists()


@pytest.mark.parametrize("fault", [
    "cleanup", "timeout", "expired", "expired_before_launch", "duplicate", "nonzero_exit",
    "not_exited", "terminated", "foreign_receipt",
])
def test_unverified_precheck_stops_coverage(campaign, monkeypatch, fault):
    start(campaign, CONTINUE)
    original = external.execute_trial
    write = _attempt.atomic_write_json

    def expire():
        clock = SimpleNamespace(time=time.time, monotonic=lambda: time.monotonic() + 3600)
        monkeypatch.setattr(_attempt, "time", clock)

    def expire_before_launch(path, value):
        write(path, value)
        if value.get("steps") and value["steps"][-1]["id"] == "service":
            expire()

    def unverified(*args, **kwargs):
        record = original(*args, **kwargs)
        assert kwargs["include_cleanup"] is True
        if fault == "cleanup":
            return record | {"cleanup_verified": False}
        if fault == "timeout":
            return record | {"status": "timeout"}
        if fault == "expired":
            expire()
        elif fault == "expired_before_launch":
            monkeypatch.setattr(_attempt, "atomic_write_json", expire_before_launch)
        elif fault == "duplicate":
            (args[2].parents[1] / "coverage-dispatch.json").write_text("{}")
        else:
            record.update({
                "nonzero_exit": {"returncode": 2},
                "not_exited": {"process_exited": False},
                "terminated": {"termination_requested": True},
                "foreign_receipt": {"result_path": "other.json"},
            }[fault])
            write(args[2] / "execution.json", record)
        return record

    monkeypatch.setattr(external, "execute_trial", unverified)
    result = submit(campaign, version="candidate", a=82, expected=2)
    record = result["latest_observation"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    if fault == "cleanup":
        assert record["execution"]["client_cleanup_verified"] is False
    if fault.startswith("expired"):
        assert "deadline" in record["assessment"]["reason"]
    assert result["allocated_rounds"] == 1 and result["completed_rounds"] == 0
    assert not (campaign["root"] / record["path"] / "service").exists()
