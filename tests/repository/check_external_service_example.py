"""Check the documented example with public Manager APIs; also works against a wheel."""

import _thread
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    FinalizeSession,
    RecoverSession,
    SessionStatus,
    StartProjectSession,
    run_session,
)
from inferrsi.knowledge.ranking_policy import managed_ranking_policy


def operation(request, **options):
    return run_session(
        request, ranking_policy_for=managed_ranking_policy, assess_packaged=None, **options
    )


def commit(project, **changes):
    path = project / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(changes)
    path.write_text(json.dumps(config), encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(project), "add", "config.json"], check=True, capture_output=True
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(project),
            "-c",
            "user.name=CPU example",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "CPU example configuration",
        ],
        check=True,
        capture_output=True,
    )


def assert_precheck_rejection(session):
    assert not list(session.rglob("service.json"))
    (execution,) = session.rglob("execution/execution.json")
    record = json.loads(execution.read_text(encoding="utf-8"))
    assert record["cleanup_verified"] is True, record
    assert record["assessment"]["verdict"] == "FAIL", record
    assert record["assessment"]["reason"] == "functional_check_rejected", record
    (service,) = (step for step in record["steps"] if step["id"] == "service")
    assert service["status"] == "skipped", service
    assert service["reason"] == "precheck_rejected", service
    assert service.get("pid") is None, service
    assert service.get("process_group_id") is None, service
    assert service.get("started_at") is None, service
    assert service.get("owner_path") is None, service


def verify(directory, example, *, calibrate=None, fixed_requests=False):
    # Copy the example outside the checkout before importing it.
    copied = directory / "example"
    shutil.copytree(example, copied)
    spec = importlib.util.spec_from_file_location("prepare_cpu_example", copied / "prepare.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    if calibrate is None:
        calibrate = setup.calibrate

    def start(name, **config):
        root = setup.prepare(
            directory / name, with_calibration=False, fixed_requests=fixed_requests,
        )
        if config:
            commit(root / "project", **config)
        moved = root / "moved protocol"
        (root / "protocol").rename(moved)
        operation(
            StartProjectSession(
                session=root / "session",
                repo=root / "project",
                include=["config.json"],
                protocol=moved,
                target_review=calibrate(root, moved),
                instructions=root / "TASK.md",
                evaluation_config=root / "evaluation.json",
                rounds=2,
                max_minutes=3,
                evaluation_timeout_seconds=30,
                final_reserve_seconds=15,
                condition="CPU example integration only",
                knowledge="off",
                python=getattr(sys, "_base_executable", sys.executable),
            )
        )
        # Manager must use its retained copy, not this source directory.
        moved.rename(root / "protocol relocated after start")
        return root

    root = start("normal")
    baseline = operation(BaselineSession(session=root / "session"))
    assert baseline["best"]["kind"] == "baseline", baseline
    summary = root / "observed.txt"
    summary.write_text("CPU integer sum-squares integration; no model claim.", encoding="utf-8")
    operation(
        DiagnoseSession(session=root / "session", bottleneck="integer loop", evidence=summary)
    )
    commit(root / "project", label="B", algorithm="formula")
    operation(
        EvaluateSessionRound(
            session=root / "session",
            candidate=root / "project",
            hypothesis="Replace integer loop with exact closed form",
        )
    )
    execution_files = sorted((root / "session").rglob("execution/execution.json"))
    assert len(execution_files) == 2
    configurations = []
    for path in execution_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["cleanup_verified"] is True, record
        measurements = list(path.parent.glob("measure-*/result.json"))
        assert len(measurements) == (3 if fixed_requests else 1), str(path)
        measured = json.loads(measurements[0].read_text(encoding="utf-8"))
        configurations.append(measured["observed_config"]["label"])
        assert measured["scenarios"]["sum"]["seconds"] > 0
        assert measured["client_roundtrip_seconds"] > 0
        assert measured["timing_boundary"].startswith("server compute only")
        if fixed_requests:
            assert record["assessment"]["verdict"] == "PASS", record["assessment"]
            for cohort in record["measurements"]["request_cohorts"]["sum"]:
                assert len(cohort["success_ids"]) == 10 and not cohort["errors"]
    assert sorted(configurations) == ["A", "B"]
    if fixed_requests:
        final = operation(FinalizeSession(session=root / "session", reason="CPU example final"))
        assert final["final"]["assessment"]["verdict"] == "PASS", final["final"]

    rejected = start("rejected", allow=False)
    operation(BaselineSession(session=rejected / "session"))
    assert_precheck_rejection(rejected / "session")

    cancelled = start("cancelled")
    seen = threading.Event()

    def interrupt_owned_attempt():
        until = time.monotonic() + 15
        while time.monotonic() < until:
            if list((cancelled / "session").rglob("service.json")):
                seen.set()
                _thread.interrupt_main()
                return
            time.sleep(0.005)

    watcher = threading.Thread(target=interrupt_owned_attempt)
    watcher.start()
    try:
        try:
            operation(BaselineSession(session=cancelled / "session"))
        except KeyboardInterrupt:
            pass
    finally:
        watcher.join(timeout=16)
    assert seen.is_set() and not watcher.is_alive()
    (interrupted_execution,) = (cancelled / "session").rglob("execution/execution.json")
    interrupted = json.loads(interrupted_execution.read_text(encoding="utf-8"))
    assert interrupted["cleanup_verified"] is True, interrupted
    assert interrupted["assessment"]["verdict"] == "INCONCLUSIVE", interrupted
    assert "KeyboardInterrupt" in interrupted["assessment"]["reason"], interrupted
    before = sorted(str(p) for p in (cancelled / "session").rglob("request.json"))
    operation(RecoverSession(session=cancelled / "session"))
    operation(SessionStatus(session=cancelled / "session"))
    assert before == sorted(str(p) for p in (cancelled / "session").rglob("request.json"))
    return {
        "normal_configurations": sorted(configurations),
        "relocated_protocol": True,
        "precheck_rejection_service_launches": 0,
        "cancelled_owned_cleanup_verified": True,
        "status_does_not_relaunch": True,
        "model_performance_claim": False,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_external_service_example.py EXAMPLE_DIRECTORY NEW_OUTPUT")
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = verify(output, Path(sys.argv[1]).resolve())
    (output / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
