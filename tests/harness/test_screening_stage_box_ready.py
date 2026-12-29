"""Regression tests for screening stage Box cleanup and service_evidence._box_ready."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.session import run as run_session_op
from inferrsi.harness.evaluator import service_evidence
from inferrsi.harness.executor.serving._attempt import execute_service_attempt
from inferrsi.harness.executor.serving.box_resident import read_owner_record, retire_resident_box
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchError,
    BoxSearchProfile,
    ManagedBoxSearch,
    NativeVllmBoxSearch,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    RecoverSession,
    ScreenServiceCandidates,
    SessionStatus,
    WaitSession,
)
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_evidence
from tests.fixtures.service_reuse import settings
from tests.fixtures.target_review import service_review

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *argv: str) -> str:
    return subprocess.check_output(
        [
            "git", "-C", str(repo), "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv,
        ],
        text=True,
    ).strip()


def _commit_engine(repo: Path, body: str, module="engine") -> str:
    source = f"def predict(value):\n    return {body}\n"
    (repo / f"{module}.py").write_text(source, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Synthetic revision")
    return _git(repo, "rev-parse", "HEAD")


_SCREEN_PROBE = """import json, os, sys
from pathlib import Path
from urllib.request import Request, urlopen

mode, receipt_path, result_path = sys.argv[1:4]
binding = json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text(encoding="utf-8"))
stage = os.environ.get("INFERRSI_BOX_STAGE")
url = json.loads(Path(receipt_path).read_text(encoding="utf-8"))["endpoint"]

if mode == "nonzero_exit":
    sys.exit("synthetic screening exit failure")
if mode == "failed_result":
    Path(result_path).write_text(json.dumps({
        "status": "failed", "binding": binding, "error": "synthetic screening status failure",
    }), encoding="utf-8")
    sys.exit(0)
if mode == "bad_binding":
    Path(result_path).write_text(json.dumps({
        "status": "completed", "binding": {**binding, "service_id": "wrong-service"},
    }), encoding="utf-8")
    sys.exit(0)
if mode == "disconnected_stream":
    headers = {"X-Box-Stage": stage} if stage else {}
    with urlopen(Request(url + "/disconnected-stream", headers=headers), timeout=5) as response:
        assert response.read() == b"started\\n"
    sys.exit("synthetic screening disconnected stream")
raise SystemExit(f"unknown screening mode: {mode}")
"""


def _formal_box_screening_campaign(tmp_path: Path, screen_mode: str, *, adaptive=False):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    multistage = screen_mode in ("s4", "s4_task")
    module = "scheduler" if multistage else "engine"
    baseline = _commit_engine(repo, "value + 1, 100", module)
    candidate = tmp_path / "cand-a"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    _commit_engine(candidate, "value + 9, 80" if screen_mode == "s4" else "1 + value, 80", module)

    if multistage:
        from tests.harness.test_s4 import configuration as s4_configuration

        configuration = s4_configuration()
        del configuration["commands"]["profile"]
        configuration["commands"]["measure"][1:3] = ["{protocol}/protocol.py", "s4"]
        if screen_mode == "s4_task":
            from inferrsi.harness.executor.serving.s4 import configure_task

            del configuration["sampling"]["s4"]
            configure_task(configuration, "mixed")
            configuration["commands"]["measure"][1:3] = ["{protocol}/s4_task_client.py", "infer"]
            shutil.copy(REPO_ROOT / "tests/fixtures/s4_task_client.py", protocol)
    else:
        configuration = settings()
        configuration["scenarios"] = [
            {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
        ]
        configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
        configuration["ranking"] = ["latency"]
        configuration["screening"] = {
            "command": [
                "{python}", "{protocol}/screen_probe.py", screen_mode,
                "{service_receipt}", "{result}",
            ],
            "estimated_gain": 50,
        }
        (protocol / "screen_probe.py").write_text(_SCREEN_PROBE, encoding="utf-8")
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
    configuration["conditions"]["effective_config"] = {"fault": None}
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["baseline"]["repetitions"] = 2 if multistage else 1
    if adaptive:
        configuration["sampling"].update(adaptive=True, ci_half_width_pct=75)
        if screen_mode == "s4":
            configuration["sampling"]["s4"]["stop"] = "observe"
        for role in ("baseline", "candidate", "final"):
            configuration["sampling"][role]["repetitions"] = 7
    configuration["box_resident"] = {"enabled": True, "idle_timeout_seconds": 60.0}
    shutil.copyfile(REPO_ROOT / "tests/fixtures/box_serving_protocol.py", protocol / "protocol.py")

    profile = BoxSearchProfile(
        id="cpu-screening-fixture",
        qualification="synthetic-cpu-conformance",
        device="cpu-screening-device",
        conditions_digest=conditions_digest(configuration["conditions"]),
        protocol_digest=protocol_digest(
            protocol, configuration, python=sys.executable, prefix=[],
        ),
        module=module,
        module_path=f"{module}.py",
        targets=("predict",),
        workload="predict",
        workload_input=1,
        reset_items=("requests",),
        warmup_requests=1,
        participant="cpu-screening-process",
        round_qualification="synthetic-formal-cpu-conformance",
    )
    configuration["box_search_profile"] = profile.registration
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Formal Box screening fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")
    args = [
        "session", "start", "project", "--session", str(root),
        "--repo", str(repo), "--include", f"{module}.py", "--protocol", str(protocol),
        "--instructions", str(instructions), "--evaluation-config", str(config_path),
        "--target-review", str(review), "--rounds", "3" if multistage else "1",
        "--max-minutes", "4",
        "--evaluation-timeout-seconds", "40", "--final-reserve-seconds", "30",
        "--python", sys.executable, "--box-profile", str(profile_path),
    ]
    if multistage:
        args.append("--multistage")
    assert cli_main(approved_start(args, overrides={"protocol.hot_reload_box": "on"})) == 0
    run_session_op(BaselineSession(session=root), project=None)
    run_session_op(
        DiagnoseSession(session=root, bottleneck="Synthetic op", evidence=diagnosis_evidence(root)),
        project=None,
    )
    return root, candidate


def _run_round_cli(root: Path, candidate: Path, lease_dir: Path):
    completed = subprocess.run(
        [
            sys.executable, "-m", "inferrsi", "session", "round",
            "--session", str(root), "--candidate", str(candidate),
            "--hypothesis", "Screening failure contract test",
        ],
        env={
            **os.environ,
            "INFERRSI_BOX_LEASE_DIR": str(lease_dir),
            "PYTHONPATH": str(REPO_ROOT / "src"),
        },
        capture_output=True,
        text=True,
        timeout=75,
        check=False,
    )
    return completed, json.loads(completed.stdout)


def test_async_probe_ownership_ends_at_worker_acceptance(tmp_path):
    from inferrsi.harness.manager import _async_round, _l1_worker, _round_worker
    from inferrsi.harness.records.artifact_primitives import file_lock

    pending = {"attempt_id": "attempt", "path": "round", "async_round": True,
               "pre_check": {"phase": "l1_running"}}
    directory = tmp_path / "round"
    directory.mkdir()
    with file_lock(directory / _l1_worker.LOCK):
        assert _async_round.worker_state(tmp_path, pending) == "running"
    assert _async_round.worker_state(tmp_path, pending) is None
    atomic_write_json(directory / _round_worker.ACCEPTED, {"attempt_id": "attempt"})
    assert _async_round.worker_state(tmp_path, pending) == "recover"


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
def test_async_multistage_waits_for_s4_and_settles_the_sealed_attempt(tmp_path, monkeypatch):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
    from inferrsi.harness.manager import _async_round, _static_round

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    root, candidate = _formal_box_screening_campaign(tmp_path, "s4")
    request = EvaluateSessionRound(
        session=root, candidate=candidate, hypothesis="Test sealed S4", async_round=True,
    )
    scan = _static_round.scan_handoff

    def observe_scan(*args, **kwargs):
        status = run_session_op(SessionStatus(session=root), project=None)
        assert status["next_action"] == "wait_for_pending_round"
        assert status["progress"]["stage"] == "precheck"
        wait = WaitSession(session=root, attempt=status["pending"]["attempt_id"], timeout=0)
        result = run_session_op(wait, project=None)
        assert result["exit_code"] == 124 and result["worker_running"]
        assert result["progress"]["stage"] == "precheck"
        return scan(*args, **kwargs)

    try:
        (candidate / "scheduler.py").write_text("def broken(:\n")
        with monkeypatch.context() as patch:
            patch.setattr(_static_round, "scan_handoff", observe_scan)
            rejected = run_session_op(request, project=None)["latest_observation"]
        assert rejected["pre_check"]["verdict"] == "FAIL"
        assert rejected["execution"]["status"] == "not_started"
        assert not (root / rejected["path"] / "runtime-accepted.json").exists()

        def interrupt(*args):
            raise OSError("interrupted before acceptance")

        _commit_engine(candidate, "1 + value, 500", "scheduler")
        with monkeypatch.context() as patch:
            patch.setattr(_async_round, "spawn_async_worker", interrupt)
            with pytest.raises(OSError, match="before acceptance"):
                run_session_op(request, project=None)
        pending = service_io.read(root / "state.json")["pending"]
        assert run_session_op(SessionStatus(session=root), project=None)[
            "next_action"
        ] == "recover_pending_round"
        assert pending["pre_check"]["phase"] == "settled"
        assert pending["pre_check"]["snapshot_id"] == pending["snapshot_id"]
        (candidate / "scheduler.py").write_text("def broken(:\n")
        receipt = run_session_op(RecoverSession(session=root), project=None)
        assert receipt["status"] == "submitted" and not receipt["authoritative"]
        attempt = receipt["attempt_id"]
        assert attempt == pending["attempt_id"]
        progress = json.loads((root / receipt["progress_path"]).read_text())
        assert progress["attempt_id"] == attempt and progress["stage"] == "measuring"
        _commit_engine(candidate, "1 + value, 70", "scheduler")
        with pytest.raises(ValueError, match="pending|running|busy"):
            run_session_op(request, project=None)
        wait = WaitSession(session=root, attempt=attempt, timeout=40)
        settled = run_session_op(wait, project=None)
        assert settled["authoritative"] and settled["verdict"] == "FAIL"
        record = settled["latest_observation"]
        assert record["assessment"]["reason"] == "performance_gate_not_met"
        assert record["revision"] == receipt["sealed_revision"]
        assert [s["id"] for s in record["execution"]["steps"]].count("precheck") == 1
        plan = service_io.read(root / "plan.json")
        assert service_evidence.evaluation_reason(root, plan, record) is None

        receipt = run_session_op(request, project=None)
        assert receipt["status"] == "submitted"
        progress = json.loads((root / receipt["progress_path"]).read_text())
        assert progress["measure"]["window_started_at"] is not None
        wait = WaitSession(session=root, attempt=receipt["attempt_id"], timeout=40)
        settled = run_session_op(wait, project=None)
        record = settled["latest_observation"]
        assert settled["verdict"] == "PASS" and record["selected"]
        assert record["revision"] == receipt["sealed_revision"]
        assert record["execution"]["resident"]["reused"]
        assert [s["id"] for s in record["execution"]["steps"]].count("measure-001") == 1
        assert replay_screening_attempt_evidence(root, record["path"])["status"] == "verified"
    finally:
        retire_resident_box(root)


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
def test_async_task_box_audits_measurements_but_quality_is_offline(tmp_path, monkeypatch):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    root, candidate = _formal_box_screening_campaign(tmp_path, "s4_task", adaptive=True)
    try:
        submitted = run_session_op(EvaluateSessionRound(
            session=root, candidate=candidate, hypothesis="Review task output", async_round=True,
        ), project=None)
        settled = run_session_op(WaitSession(
            session=root, attempt=submitted["attempt_id"], timeout=40,
        ), project=None)
        record = settled["latest_observation"]
        assert record["selected"], record["assessment"]
        execution = record["execution"]
        assert execution["s4_mode"] == "task" and execution["evaluation_path"] == "box"
        assert execution["measurements"]["median_ci"]["n"] == 5
        stages = execution["box"]["drain_window_verification"]["stages"]
        assert [(s["stage"], s["requests_verified"]) for s in stages] == [
            ("warmup-001", 1), *[(f"measure-{i:03d}", 32) for i in range(1, 6)],
        ]
        assert replay_screening_attempt_evidence(root, record["path"])["status"] == "verified"
    finally:
        retire_resident_box(root)


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
def test_async_box_replays_exhausted_matrix_without_promoting_it(tmp_path, monkeypatch):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    root, candidate = _formal_box_screening_campaign(tmp_path, "s4", adaptive=True)
    try:
        for cold, verdict, reason in ((False, "FAIL", "quality_gate_not_met"),
                                      (True, "FAIL", "quality_gate_not_met"),
                                      (False, "INCONCLUSIVE", "median_ci")):
            if cold:
                (candidate / "scheduler.py").write_text(
                    "def wrap(fn):\n    return fn\n\n"
                    "@wrap\ndef predict(value):\n    return value + 9, 71\n"
                )
                _git(candidate, "commit", "-qam", "Require a cold Box restart")
            else:
                body = "value + 9" if verdict == "FAIL" else "1 + value"
                _commit_engine(candidate, f"{body}, 71", "scheduler")
            receipt = run_session_op(EvaluateSessionRound(
                session=root, candidate=candidate, hypothesis="Vary wave timing", async_round=True,
            ), project=None)
            wait = WaitSession(session=root, attempt=receipt["attempt_id"], timeout=40)
            record = run_session_op(wait, project=None)["latest_observation"]
            assert record["assessment"]["verdict"] == verdict
            assert record["assessment"]["reason"] == reason
            execution = record["execution"]
            if cold:
                assert execution["box"]["cold_loaded"]
            else:
                assert execution["evaluation_path"] == "box"
            assert not record["selected"] and execution["measurements"] is None
            assert replay_screening_attempt_evidence(root, record["path"])["status"] == "verified"
            launch, = (s for s in execution["steps"] if s["id"] == "service")
            assert launch["status"] == "completed"
            if verdict == "INCONCLUSIVE":
                assert execution["resident"]["state"] == "absent"
                owner = root / launch["owner_path"]
                atomic_write_json(owner, {**service_io.read(owner), "domain_empty": False})
                replay = replay_screening_attempt_evidence(root, record["path"])
                assert replay["status"] == "refused"
    finally:
        retire_resident_box(root)


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
def test_multistage_s4_stop_drains_hot_box_and_reuses_parent(tmp_path, monkeypatch):
    lease_dir = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    root, candidate = _formal_box_screening_campaign(tmp_path, "s4")

    def run_round(number, signal):
        completed, _ = _run_round_cli(root, candidate, lease_dir)
        attempt = next((root / f"rounds/round-{number:02d}").glob("attempt-*"))
        obs = service_io.read(attempt / "observation.json")
        assert completed.returncode == 0, (obs["assessment"], completed.stderr)
        execution = obs["execution"]
        assert obs["pre_check"]["verdict"] == "PASS"
        assert execution["evaluation_path"] == "box" and execution["s4_mode"] == "matrix"
        plan = service_io.read(root / "plan.json")
        assert service_evidence.evaluation_reason(root, plan, obs) is None
        box = execution["box"]
        if signal == "precision":
            assert obs["assessment"]["reason"] == "s4_early_stop"
            assert obs["selected"] is False and box["handoff"]["retained"] is False
            assert box["handoff"]["revision"] == obs["parent"]["revision"]
            box["handoff"]["retained"] = True
            assert service_evidence.evaluation_reason(root, plan, obs) is not None
            box["handoff"]["retained"] = False
            identity = box["handoff"]["identity"]
            box["handoff"]["identity"] = {**identity, "instance_id": "foreign"}
            assert service_evidence.evaluation_reason(root, plan, obs) is not None
            box["handoff"]["identity"] = identity
            for field, bad in (
                ("uninstall", None),
                ("uninstall", {**box["uninstall"], "code": "failed"}),
                ("handoff", {**box["handoff"], "patch_stack": [box["patch_id"]]}),
            ):
                changed = deepcopy(obs)
                if bad is None:
                    del changed["execution"]["box"][field]
                else:
                    changed["execution"]["box"][field] = bad
                assert service_evidence.evaluation_reason(root, plan, changed) is not None
            changed = deepcopy(obs)
            changed["execution"]["resident"]["service_pid"] += 1
            assert service_evidence.evaluation_reason(root, plan, changed) is not None
            changed = deepcopy(obs)
            changed["execution"]["steps"].append({"id": "quality", "status": "completed"})
            assert service_evidence.evaluation_reason(root, plan, changed) is not None
            assert execution["s4_stop"]["trigger"]["reason"] == "precision"
            count = execution["s4_stop"]["requests"]
            assert 0 < count < 32
        elif signal == "performance":
            assert obs["assessment"]["reason"] == "performance_gate_not_met"
            assert obs["selected"] is False and box["handoff"]["retained"] is False
            assert "s4_stop" not in execution and execution["measurements"] is not None
            summary = service_io.read(attempt / "execution/measure-001/result.json")["s4"]
            assert summary["performance_observation"]["boundary"] == 12
            assert summary["trigger"] is None and not summary["interrupted"]
            count = 32
        else:
            assert obs["selected"] is True and box["handoff"]["retained"] is True
            count = 32
        assert execution["resident"]["state"] == "idle_ready"
        stages = box["drain_window_verification"]["stages"]
        assert [(s["stage"], s["requests_verified"]) for s in stages] == [
            ("warmup-001", 1), ("measure-001", count),
        ]
        return execution["resident"]

    try:
        with pytest.raises(ValueError, match="session round for the frozen candidate"):
            run_session_op(
                ScreenServiceCandidates(session=root, candidates=(candidate,)), project=None,
            )
        assert not (root / "search").exists()
        first = run_round(1, "precision")
        for number, delay, reason in ((2, 500, "performance"), (3, 70, None)):
            _commit_engine(candidate, f"1 + value, {delay}", "scheduler")
            resident = run_round(number, reason)
            assert resident["reused"]
            assert resident["service_pid"] == first["service_pid"]
            assert resident["instance_id"] == first["instance_id"]
    finally:
        retire_resident_box(root)


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="private Unix socket and flock fixture",
)
@pytest.mark.parametrize("screen_mode", ["nonzero_exit", "failed_result", "bad_binding"])
def test_formal_box_round_recovers_after_cleaned_screening_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, screen_mode: str,
):
    lease_dir = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    root, candidate = _formal_box_screening_campaign(tmp_path, screen_mode)
    try:
        completed, _ = _run_round_cli(root, candidate, lease_dir)
        attempt_dir = next((root / "rounds/round-01").glob("attempt-*"))
        obs = service_io.read(attempt_dir / "observation.json")
        assert completed.returncode == 0, (obs["assessment"], completed.stderr)
        assert obs["selected"] is True
        execution = obs["execution"]
        assert execution["evaluation_path"] == "box"
        assert execution["screening"]["error"]
        steps = {step["id"]: step for step in execution["steps"]}
        assert steps["screening-001"]["status"] == "failed"
        assert "box_request_audit" in steps["screening-001"]
        assert steps["measure-001"]["status"] == "completed"
        assert steps["quality"]["status"] == "completed"
        stages = execution["box"]["drain_window_verification"]["stages"]
        screening_audits = [row for row in stages if row["stage"] == "screening-001"]
        assert len(screening_audits) == 1
        assert screening_audits[0]["verified"] is False
        plan = service_io.read(root / "plan.json")
        assert service_evidence.evaluation_reason(root, plan, obs) is None
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"
    finally:
        retire_resident_box(root)


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="private Unix socket and flock fixture",
)
def test_formal_box_round_fails_closed_before_measure_when_screening_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    lease_dir = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    root, candidate = _formal_box_screening_campaign(tmp_path, "disconnected_stream")
    try:
        completed, _ = _run_round_cli(root, candidate, lease_dir)
        attempt_dir = next((root / "rounds/round-01").glob("attempt-*"))
        obs = service_io.read(attempt_dir / "observation.json")
        assert completed.returncode == 2
        assert obs["selected"] is False
        assert obs["assessment"]["verdict"] == "INCONCLUSIVE"
        execution = obs["execution"]
        assert execution["failed_stage"] == "screening-001"
        assert "screening" not in execution
        step_ids = [step["id"] for step in execution["steps"]]
        assert "screening-001" in step_ids
        assert not any(step_id.startswith("measure-") for step_id in step_ids)
    finally:
        retire_resident_box(root)


def _setup_direct_attempt(tmp_path: Path, screen_mode: str):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    parent_rev = _commit_engine(repo, "value + 1, 100")
    cand_rev = _commit_engine(repo, "value + 1, 80")

    root = tmp_path / "session"
    protocol = root / "frozen/protocol"
    protocol.mkdir(parents=True)
    (protocol / "runner.py").write_text(
        """import json, os, sys
from pathlib import Path

phase, result_path = sys.argv[1], Path(sys.argv[2])
binding = json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text(encoding="utf-8"))
if phase == "precheck":
    result_path.write_text(json.dumps({"status": "completed", "passed": True}), encoding="utf-8")
elif phase == "ready":
    result_path.write_text(json.dumps({
        "status": "completed", "binding": binding, "ready": True,
        "ownership": "local_process_domain", "owner_pid": int(sys.argv[3]),
        "loaded_root": sys.argv[4], "loaded_revision": sys.argv[5],
    }), encoding="utf-8")
elif phase == "screening":
    mode = sys.argv[3]
    if mode == "nonzero_exit":
        sys.exit("screening exited nonzero")
    if mode == "failed_result":
        result_path.write_text(json.dumps({
            "status": "failed", "binding": binding, "error": "screening reported failed",
        }), encoding="utf-8")
    elif mode == "bad_binding":
        result_path.write_text(json.dumps({
            "status": "completed", "binding": {**binding, "service_id": "foreign"},
        }), encoding="utf-8")
elif phase in ("warmup", "measure"):
    result_path.write_text(json.dumps({
        "status": "completed", "binding": binding,
        "scenarios": {"a": {
            "workload": "synthetic", "requests": 2, "successes": 2,
            "latency": 80, "units": {"latency": "ms"},
        }},
    }), encoding="utf-8")
elif phase == "quality":
    result_path.write_text(json.dumps({
        "status": "completed", "binding": binding,
        "dataset": "synthetic", "scorer": "exact-v1", "unit": "points",
        "samples": 1, "quality": 1,
    }), encoding="utf-8")
""",
        encoding="utf-8",
    )

    owner_dir = root / "resident/service"
    owner_dir.mkdir(parents=True)
    loaded_root = root / "resident/launch/workspace"
    loaded_root.mkdir(parents=True)
    pid = os.getpid()
    conditions = {"id": "c0", "effective_config": {"mode": "fixture"}}
    plan = {
        "python": sys.executable,
        "baseline_path": "baseline",
        "working_candidate": str(repo),
        "baseline_revision": parent_rev,
        "candidate_includes": ["engine.py"],
        "evaluation_prefix": [],
        "evaluation_timeout_seconds": 30,
        "comparison": {
            "protocol": "reference_then_candidate",
            "reference_guard": {"disabled": True},
        },
        "service_lifetime": {"scope": "attempt"},
        "box_round": {
            "registration": "reg-1",
            "lease_dir": str(tmp_path / "leases"),
            "native_tensor_parallel_size": 1,
        },
        "evaluation_settings": {
            "commands": {
                "precheck": ["{python}", "{protocol}/runner.py", "precheck", "{result}"],
                "service": ["{python}", "-c", "pass"],
                "ready": [
                    "{python}", "{protocol}/runner.py", "ready", "{result}",
                    str(pid), str(loaded_root), parent_rev,
                ],
                "warmup": ["{python}", "{protocol}/runner.py", "warmup", "{result}"],
                "measure": ["{python}", "{protocol}/runner.py", "measure", "{result}"],
                "quality": ["{python}", "{protocol}/runner.py", "quality", "{result}"],
                "stop": ["{python}", "-c", "pass"],
            },
            "screening": {
                "command": [
                    "{python}", "{protocol}/runner.py", "screening", "{result}", screen_mode,
                ],
                "estimated_gain": 20,
            },
            "sampling": {
                "stage_timeout_seconds": 10.0,
                "baseline": {"warmups": 1, "repetitions": 1},
                "candidate": {"warmups": 1, "repetitions": 1},
            },
            "scenarios": [{
                "id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2,
            }],
            "objectives": [{**settings()["objectives"][0], "id": "latency"}],
            "ranking": ["latency"],
            "quality": {**settings()["quality"], "samples": 1},
        },
    }
    attempt_dir = root / "rounds/round-01/attempt-1"
    attempt_dir.mkdir(parents=True)
    parent_ref = {
        "revision": parent_rev,
        "source_repo": str(repo),
        "measurements": {"values": {"latency": 100.0}, "samples": {"latency": [100.0]}},
        "quality_score": 1.0,
    }
    pending = {
        "kind": "round",
        "role": "candidate",
        "attempt_id": "attempt-1",
        "candidate_id": "cand-1",
        "path": "rounds/round-01/attempt-1",
        "protocol_path": "frozen/protocol",
        "revision": cand_rev,
        "source_repo": str(repo),
        "conditions": conditions,
        "parent": parent_ref,
        "initial": parent_ref,
    }
    atomic_write_json(owner_dir / "owner.json", {
        "pid": pid,
        "cwd": str(loaded_root),
        "revision": parent_rev,
        "service_id": "svc-1",
        "conditions": conditions,
        "domain_empty": True,
    })
    return root, attempt_dir, plan, pending, loaded_root, parent_rev, pid


class _FakeNativeManagedSearch:
    def __init__(
        self, root: Path, loaded_root: Path, loaded_revision: str, pid: int,
        *, fail_begin_on: str | None = None, fail_finish_on: str | None = None,
    ):
        self.directory = root / "resident"
        self.service_id = "svc-1"
        self.service_receipt = self.directory / "service-endpoint.json"
        self.loaded_root = loaded_root
        self.loaded_revision = loaded_revision
        self.reused = True
        self.client_cleanup_verified = True
        self.pid = pid
        self.fail_begin_on = fail_begin_on
        self.fail_finish_on = fail_finish_on
        self.active_stage: str | None = None
        self.began: list[str] = []
        self.finished: list[tuple[str, str | None]] = []
        self._evidence: dict | None = None
        self._counter = 0

    def open(self, workspace, argv, env, expected, pending, end, cleanup, evidence, **kwargs):
        self._evidence = evidence
        identity = {
            "instance_id": "inst-1", "lease_id": "lease-1", "participant": "worker-0",
            "generation": 1, "activation_id": "act-1",
        }
        evidence.update({
            "activation": {
                "profile": "reg-1",
                "loaded_root": str(self.loaded_root),
                "loaded_revision": self.loaded_revision,
                "revision": pending["revision"],
                "artifact_id": "sha256:" + "a" * 64,
                "identity": identity,
            },
            "install": {"code": "ok", "identity": identity},
            "evaluation_reset": {"code": "ok", "identity": identity},
            "workers": [{"rank": 0, "pid": self.pid + 1000, "device": "cpu:0"}],
            "check": {
                "code": "ok",
                "transaction_id": "tx-check-1",
                "identity": identity,
                "details": {"participants": {"workers/rank0": {"pid": self.pid + 1000}}},
            },
            "drain_window_verification": {
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "check_transaction_id": "tx-check-1",
                "activation_id": "act-1",
                "verified": False,
                "stages": [],
            },
        })
        return SimpleNamespace(pid=self.pid, poll=lambda: None), {"pid": self.pid}

    def begin_stage(self, name: str, deadline: float, *, requests=None):
        phase = name.split("-", 1)[0]
        if phase not in ("warmup", "screening", "measure", "quality"):
            return None
        if self.active_stage is not None:
            raise AssertionError(f"previous stage {self.active_stage!r} left open before {name!r}")
        if self.fail_begin_on == name:
            raise BoxSearchError(f"synthetic begin_stage failure for {name}")
        self._counter += 1
        stage_id = f"stage-{self._counter}"
        self.active_stage = stage_id
        self.began.append(name)
        required = 1 if phase in ("warmup", "quality") else 2
        return stage_id, name, required, True, 0.0

    def finish_stage(self, scope, document, deadline, definition):
        if scope is None:
            return
        stage_id, name, required, _, _ = scope
        doc_status = document.get("status") if isinstance(document, dict) else None
        self.finished.append((name, doc_status))
        if self.fail_finish_on == name:
            raise BoxSearchError(f"synthetic finish_stage failure for {name}")
        assert self.active_stage == stage_id
        self.active_stage = None
        if doc_status != "completed":
            audit = {
                "stage": name,
                "stage_id": stage_id,
                "activation_id": "act-1",
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "stage_status": doc_status,
                "verified": False,
            }
        else:
            audit = {
                "stage": name,
                "stage_id": stage_id,
                "activation_id": "act-1",
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "counter_source": "proxy_stage+metrics",
                "requests_required": required,
                "completed_requests_delta": required,
                "metrics_delta": float(required),
                "verified": True,
            }
            self._evidence["drain_window_verification"]["verified"] = True
        definition["box_request_audit"] = audit
        self._evidence["drain_window_verification"]["stages"].append(audit)


@pytest.mark.parametrize("screen_mode", ["nonzero_exit", "failed_result", "bad_binding"])
def test_native_http_screening_failure_cleans_stage_and_settles_ready(
    tmp_path: Path, screen_mode: str,
):
    root, attempt_dir, plan, pending, loaded_root, parent_rev, pid = _setup_direct_attempt(
        tmp_path, screen_mode,
    )
    managed = _FakeNativeManagedSearch(root, loaded_root, parent_rev, pid)
    execution = execute_service_attempt(
        root, attempt_dir, plan, pending, time.time() + 30, managed_search=managed,
    )
    assert managed.active_stage is None
    assert managed.began == ["warmup-001", "screening-001", "measure-001", "quality"]
    assert ("screening-001", "failed") in managed.finished
    assert execution["assessment"]["verdict"] == "PASS"
    assert execution["screening"]["error"]
    stages = execution["box"]["drain_window_verification"]["stages"]
    screening_entry = next(row for row in stages if row["stage"] == "screening-001")
    assert screening_entry["verified"] is False
    assert "requests_required" not in screening_entry
    if screen_mode in ("failed_result", "bad_binding"):
        assert (attempt_dir / "execution/screening-001/result.json").is_file()
    record = {**pending, "execution": execution, "assessment": execution["assessment"]}
    assert service_evidence.evaluation_reason(root, plan, record) is None


@pytest.mark.parametrize(
    ("screen_mode", "fail_begin_on", "fail_finish_on"),
    [
        ("nonzero_exit", None, "screening-001"),
        ("failed_result", None, "screening-001"),
        ("bad_binding", None, "screening-001"),
        ("nonzero_exit", "screening-001", None),
    ],
)
def test_screening_cleanup_failure_stops_fail_closed_before_measure(
    tmp_path: Path, screen_mode: str, fail_begin_on: str | None, fail_finish_on: str | None,
):
    root, attempt_dir, plan, pending, loaded_root, parent_rev, pid = _setup_direct_attempt(
        tmp_path, screen_mode,
    )
    managed = _FakeNativeManagedSearch(
        root, loaded_root, parent_rev, pid,
        fail_begin_on=fail_begin_on, fail_finish_on=fail_finish_on,
    )
    execution = execute_service_attempt(
        root, attempt_dir, plan, pending, time.time() + 30, managed_search=managed,
    )
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["failed_stage"] == "screening-001"
    assert "screening" not in execution
    assert "measure-001" not in managed.began
    assert not any(step["id"].startswith("measure-") for step in execution["steps"])


def test_screening_unverified_client_cleanup_fails_closed_before_measure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from inferrsi.harness.executor.trials import external as external_trials

    root, attempt_dir, plan, pending, loaded_root, parent_rev, pid = _setup_direct_attempt(
        tmp_path, "nonzero_exit",
    )
    managed = _FakeNativeManagedSearch(root, loaded_root, parent_rev, pid)
    real_execute = external_trials.execute_trial

    def unverified_screening(argv, cwd, out_dir, deadline, metric, **kwargs):
        if Path(out_dir).name == "screening-001":
            return {"status": "failed", "returncode": 1, "cleanup_verified": False}
        return real_execute(argv, cwd, out_dir, deadline, metric, **kwargs)

    monkeypatch.setattr(external_trials, "execute_trial", unverified_screening)
    execution = execute_service_attempt(
        root, attempt_dir, plan, pending, time.time() + 30, managed_search=managed,
    )
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["failed_stage"] == "screening-001"
    assert execution["client_cleanup_verified"] is False
    assert "measure-001" not in managed.began


def _native_search():
    identity = SimpleNamespace(activation_id="act-1", generation=1)
    search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
    search.formal = True
    search._stage_identity = identity
    search.box = SimpleNamespace(identity=identity, isolated=False)
    search.require_owner = lambda: None
    search.profile = SimpleNamespace(warmup_requests=1, is_compound=False)
    search.settings = {"scenarios": [{"requests": 2}], "quality": {"samples": 1}}
    search._timeout = 5.0
    search.end = time.monotonic() + 30.0
    search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}
    return search


@pytest.fixture
def native_s4_stage(tmp_path):
    from inferrsi.box.repos.vllm_common.http_lab import _InferenceProxy

    proxy = _InferenceProxy(tmp_path / "unused.sock", 0, lambda: False)
    search = _native_search()
    search.settings.update(sampling={"s4": {"stop": "enforce"}}, scenarios=[{"requests": 32}])
    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _: False,
        request_success_total=lambda _: proxy.completed_requests,
        begin_inference_stage=proxy.begin_stage,
        finish_inference_stage=proxy.finish_stage,
    )
    try:
        yield search, proxy
    finally:
        proxy.close()


@pytest.mark.parametrize(("sent", "interrupted", "completed", "metrics", "error"), [
    (12, True, 12, 12, None),
    (12, True, 12, None, None),
    (32, False, 32, 32, None),
    (12, False, 12, 12, "Invalid S4"),
    (12, True, 13, 12, "proxy counter"),
    (12, True, 12, 13, "/metrics"),
    (32, False, 33, 33, "proxy counter"),
])
def test_native_s4_closes_stage_and_counts_all_requests(
    native_s4_stage, sent, interrupted, completed, metrics, error,
):
    search, proxy = native_s4_stage
    samples = iter([100, 100 + metrics] if metrics is not None else [None])
    search._lab.request_success_total = lambda _: next(samples)
    scope = search.begin_stage("measure-001", search.end)
    assert scope[2] == 32
    for _ in range(completed):
        request = proxy._enter_counted_request()
        proxy._record_completed(request)
        proxy._exit_counted_request(request)
    step = {"id": "measure-001"}
    doc = {"status": "completed", "s4": {"requests": sent, "interrupted": interrupted}}
    if error:
        with pytest.raises(BoxSearchError, match=error):
            search.finish_stage(scope, doc, search.end, step)
        assert not search._current_evidence["drain_window_verification"]["verified"]
    else:
        search.finish_stage(scope, doc, search.end, step)
        audit = step["box_request_audit"]
        assert audit["requests_required"] == audit["completed_requests_delta"] == sent
        assert audit["admitted_requests_delta"] == sent
        assert audit["failed_requests_delta"] == audit["in_flight"] == 0
        assert audit["metrics_delta"] == metrics and audit["verified"]
    assert proxy._active_stage_id is None


@pytest.mark.parametrize("extra", ["failed", "pending", "terminal_without_eof"])
def test_native_s4_rejects_hidden_failure_or_incomplete_drain(native_s4_stage, extra):
    search, proxy = native_s4_stage
    scope = search.begin_stage("measure-001", search.end)
    request = proxy._enter_counted_request()
    proxy._record_completed(request)
    if extra != "terminal_without_eof":
        proxy._exit_counted_request(request)
        request = proxy._enter_counted_request()
        if extra == "failed":
            proxy._exit_counted_request(request)
    doc = {"status": "completed", "s4": {"requests": 1, "interrupted": True}}
    step = {}
    with pytest.raises(BoxSearchError, match="proxy counter"):
        search.finish_stage(scope, doc, time.monotonic(), step)
    audit = step["box_request_audit"]
    assert not audit["verified"] and proxy._active_stage_id is None
    assert audit["completed_requests_delta"] == 1
    assert audit["admitted_requests_delta"] == (1 if extra == "terminal_without_eof" else 2)
    assert audit["in_flight"] == int(extra != "failed")
    assert audit["failed_requests_delta"] == int(extra == "failed")
    assert search._current_evidence["drain_window_verification"]["stages"] == [audit]


def test_native_task_profile_requires_exact_physical_count(native_s4_stage):
    search, proxy = native_s4_stage
    search.settings["sampling"] = {"s4_mode": "task", "request_profile": "mixed"}
    scope = search.begin_stage("measure-001", search.end)
    for _ in range(33):
        request = proxy._enter_counted_request()
        proxy._record_completed(request)
        proxy._exit_counted_request(request)
    doc = {"status": "completed", "request_ids": [str(i) for i in range(32)]}
    with pytest.raises(BoxSearchError, match="proxy counter"):
        search.finish_stage(scope, doc, search.end, {"id": "measure-001"})
    assert proxy._active_stage_id is None


def test_native_vllm_box_search_finish_stage_fails_closed_on_stage_close_error():
    search = _native_search()

    def raise_close(_stage_id, _deadline=None):
        raise OSError("proxy close error")

    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: 0.0,
        begin_inference_stage=lambda _stage_id: True,
        finish_inference_stage=raise_close,
    )
    scope = search.begin_stage("screening-001", time.monotonic() + 10.0)
    with pytest.raises(BoxSearchError, match="stage cleanup failed"):
        search.finish_stage(
            scope, {"status": "failed"}, time.monotonic() + 10.0, {"id": "screening-001"},
        )

    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: 0.0,
        begin_inference_stage=lambda _stage_id: True,
        finish_inference_stage=lambda _stage_id, _deadline=None: None,
    )
    scope_none = search.begin_stage("screening-001", time.monotonic() + 10.0)
    with pytest.raises(BoxSearchError, match="did not close the active stage"):
        search.finish_stage(
            scope_none, {"status": "failed"}, time.monotonic() + 10.0, {"id": "screening-001"},
        )

    closed = []
    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: 0.0,
        begin_inference_stage=lambda _stage_id: True,
        finish_inference_stage=lambda stage_id, _deadline=None: closed.append(stage_id) or 0,
    )
    scope_ok = search.begin_stage("screening-001", time.monotonic() + 10.0)
    defn: dict = {"id": "screening-001"}
    search.finish_stage(scope_ok, {"status": "failed"}, time.monotonic() + 10.0, defn)
    assert closed == [scope_ok[0]]
    assert defn["box_request_audit"]["verified"] is False
    assert "requests_required" not in defn["box_request_audit"]


def test_managed_box_search_finish_stage_screening_cleanup_vs_strict_formal():
    search = ManagedBoxSearch.__new__(ManagedBoxSearch)
    search.require_owner = lambda: None
    search.profile = SimpleNamespace(is_compound=False, worker_check_evidence=False)
    search.box = SimpleNamespace(isolated=False, identity=None)
    search._worker_check_identity = None
    search._observed_requests = set()
    search._provenance = {"identity": {"activation_id": "act-1"}}
    search._current_evidence = {"drain_window_verification": {"verified": True, "stages": []}}
    search.control = lambda msg, _deadline: {
        "stage_id": msg["stage_id"], "requests": [{"request_id": "req-partial"}],
    }

    defn: dict = {"id": "screening-001"}
    search.finish_stage(("st-1", 2), {"status": "failed"}, time.monotonic() + 10.0, defn)
    assert "req-partial" in search._observed_requests
    assert defn["box_request_audit"] == {
        "stage_id": "st-1", "requests": [{"request_id": "req-partial"}],
    }
    assert search._current_evidence["drain_window_verification"]["stages"] == [{
        "stage": "screening-001",
        "stage_id": "st-1",
        "activation_id": "act-1",
        "stage_status": "failed",
        "verified": False,
    }]

    with pytest.raises(BoxSearchError, match="incomplete Box request evidence"):
        search.finish_stage(
            ("st-2", 2), {"status": "failed"}, time.monotonic() + 10.0, {"id": "measure-001"},
        )

    search.box = SimpleNamespace(isolated=True, identity=None)
    with pytest.raises(BoxSearchError, match="isolated"):
        search.finish_stage(
            ("st-3", 2), {"status": "failed"}, time.monotonic() + 10.0, {"id": "screening-001"},
        )


def _box_ready_fixture(tmp_path: Path, mode: str):
    root = tmp_path / "root"
    attempt_dir = root / "rounds/round-01/attempt-1"
    attempt_dir.mkdir(parents=True)
    for stage_name in (
        "precheck", "ready", "warmup-001", "screening-001", "measure-001", "quality",
    ):
        (attempt_dir / "execution" / stage_name).mkdir(parents=True)
    (root / "resident/service").mkdir(parents=True)
    loaded_root = root / "resident/launch/workspace"
    loaded_root.mkdir(parents=True)

    pid = 42424
    worker_pid = 42425
    conditions = {"id": "c0", "effective_config": {"mode": "fixture"}}
    expected = {
        "attempt_id": "attempt-1",
        "service_id": "svc-1",
        "run_id": "run-1",
        "revision": "rev-cand",
        "conditions": conditions,
        "effective_config": conditions["effective_config"],
    }
    atomic_write_json(attempt_dir / "request.json", expected)
    atomic_write_json(attempt_dir / "effective-config.json", conditions["effective_config"])
    atomic_write_json(root / "resident/service/owner.json", {
        "pid": pid,
        "cwd": str(loaded_root),
        "revision": "rev-parent",
        "service_id": "svc-1",
        "conditions": conditions,
        "domain_empty": True,
    })

    identity = {
        "instance_id": "inst-1", "lease_id": "lease-1", "participant": "worker-0",
        "generation": 1, "activation_id": "act-1",
    }
    activation = {
        "profile": "reg-1",
        "loaded_root": str(loaded_root),
        "loaded_revision": "rev-parent",
        "revision": "rev-cand",
        "artifact_id": "sha256:" + "b" * 64,
        "identity": identity,
    }
    ready = {
        "status": "completed",
        "binding": expected,
        "ready": True,
        "ownership": "local_process_domain",
        "owner_pid": pid,
        "loaded_root": str(loaded_root),
        "loaded_revision": "rev-parent",
    }
    atomic_write_json(
        attempt_dir / "execution/precheck/result.json", {"status": "completed", "passed": True},
    )
    atomic_write_json(attempt_dir / "execution/ready/result.json", ready)
    atomic_write_json(attempt_dir / "execution/screening-001/result.json", {
        "status": "failed", "binding": expected, "error": "diagnostic screening failure",
    })

    scenario_payload = {
        "scenarios": {
            "a": {
                "workload": "synthetic", "requests": 2, "successes": 2,
                "latency": 80, "units": {"latency": "ms"},
            }
        }
    }
    quality_payload = {
        "dataset": "synthetic", "scorer": "exact-v1", "unit": "points", "samples": 1, "quality": 1,
    }
    steps = [{
        "id": "service", "status": "completed", "pid": pid,
        "owner_path": "resident/service/owner.json",
    }]
    stages = []
    if mode == "native_http":
        for name, reqs in (("warmup-001", 1), ("measure-001", 2), ("quality", 1)):
            audit = {
                "stage": name,
                "stage_id": f"st-{name}",
                "activation_id": "act-1",
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "counter_source": "proxy_stage+metrics",
                "requests_required": reqs,
                "completed_requests_delta": reqs,
                "metrics_delta": float(reqs),
                "verified": True,
            }
            steps.append({"id": name, "status": "completed", "box_request_audit": audit})
            stages.append(audit)
        screening_audit = {
            "stage": "screening-001",
            "stage_id": "st-screening-001",
            "activation_id": "act-1",
            "mode": "native_vllm_pause",
            "control_plane": "native_http",
            "stage_status": "failed",
            "verified": False,
        }
        steps.insert(2, {
            "id": "screening-001", "status": "failed", "box_request_audit": screening_audit,
        })
        stages.insert(1, screening_audit)
        for name, payload in (
            ("warmup-001", scenario_payload),
            ("measure-001", scenario_payload),
            ("quality", quality_payload),
        ):
            atomic_write_json(
                attempt_dir / f"execution/{name}/result.json",
                {"status": "completed", "binding": expected, **payload},
            )
        box = {
            "activation": activation,
            "install": {"code": "ok", "identity": identity},
            "evaluation_reset": {"code": "ok", "identity": identity},
            "workers": [{"rank": 0, "pid": worker_pid, "device": "cpu:0"}],
            "check": {
                "code": "ok",
                "transaction_id": "tx-1",
                "identity": identity,
                "details": {"participants": {"workers/rank0": {"pid": worker_pid}}},
            },
            "drain_window_verification": {
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "check_transaction_id": "tx-1",
                "activation_id": "act-1",
                "verified": True,
                "stages": stages,
            },
        }
        box_round = {"registration": "reg-1", "native_tensor_parallel_size": 1}
    else:
        req_idx = 0
        for name, reqs, payload in (
            ("warmup-001", 1, scenario_payload),
            ("measure-001", 2, scenario_payload),
            ("quality", 1, quality_payload),
        ):
            stage_id = f"st-{name}"
            box_reqs = []
            for _ in range(reqs):
                req_idx += 1
                box_reqs.append({
                    **activation, "stage_id": stage_id, "request_id": f"req-{req_idx}",
                })
            atomic_write_json(
                attempt_dir / f"execution/{name}/result.json",
                {"status": "completed", "binding": expected, "box_requests": box_reqs, **payload},
            )
            steps.append({
                "id": name,
                "status": "completed",
                "box_request_audit": {"stage_id": stage_id, "requests": box_reqs},
            })
            stages.append({
                "stage": name,
                "stage_id": stage_id,
                "activation_id": "act-1",
                "requests_verified": reqs,
                "verified": True,
            })
        steps.insert(2, {
            "id": "screening-001",
            "status": "failed",
            "box_request_audit": {"stage_id": "st-screening-001", "requests": []},
        })
        stages.insert(1, {
            "stage": "screening-001",
            "stage_id": "st-screening-001",
            "activation_id": "act-1",
            "stage_status": "failed",
            "verified": False,
        })
        box = {
            "activation": activation,
            "install": {"code": "ok", "identity": identity},
            "evaluation_reset": {"code": "ok", "identity": identity},
            "drain_window_verification": {
                "mode": "serving_admission_stage_ledger",
                "activation_id": "act-1",
                "verified": True,
                "stages": stages,
            },
        }
        box_round = {"registration": "reg-1"}

    plan = {
        "box_round": box_round,
        "comparison": {
            "protocol": "reference_then_candidate",
            "reference_guard": {"disabled": True},
        },
        "evaluation_settings": {
            "sampling": {"candidate": {"warmups": 1, "repetitions": 1}},
            "scenarios": [{
                "id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2,
            }],
            "objectives": [{**settings()["objectives"][0], "id": "latency"}],
            "ranking": ["latency"],
            "quality": {**settings()["quality"], "samples": 1},
        },
    }
    execution = {
        "evaluation_path": "box",
        "binding": expected,
        "box": box,
        "steps": steps,
        "measurements": {"values": {"latency": 80.0}, "samples": {"latency": [80.0]}},
        "quality_score": 1.0,
    }
    parent_ref = {
        "measurements": {"values": {"latency": 100.0}, "samples": {"latency": [100.0]}},
        "quality_score": 1.0,
    }
    gate = service_evidence.service.service_trial_gate(
        plan, {"role": "candidate", "parent": parent_ref, "initial": parent_ref},
        execution["measurements"],
    )
    record = {
        "role": "candidate",
        "attempt_id": "attempt-1",
        "revision": "rev-cand",
        "conditions": conditions,
        "path": "rounds/round-01/attempt-1",
        "protocol_path": "frozen/protocol",
        "parent": parent_ref,
        "initial": parent_ref,
        "execution": execution,
        "assessment": {
            "verdict": "PASS",
            "reason": "fixed_checks_satisfied",
            "performance": gate,
            "quality_passed": True,
        },
    }

    def receipt(name: str):
        return service_io.read(attempt_dir / f"execution/{name}/result.json")

    return root, plan, record, execution, ready, receipt


@pytest.mark.parametrize(
    ("field", "bad"), [
        ("requests_required", 11), ("completed_requests_delta", 13), ("metrics_delta", 13),
        ("admitted_requests_delta", 13), ("admitted_requests_delta", 12.0),
        ("failed_requests_delta", 1), ("failed_requests_delta", False), ("in_flight", 1),
        ("metrics_delta", None), ("counter_source", "proxy_stage"),
    ],
)
def test_native_s4_replay_requires_exact_request_counts(tmp_path, field, bad):
    from tests.harness.test_s4 import configuration

    root, plan, record, execution, ready, receipt = _box_ready_fixture(tmp_path, "native_http")
    plan.update(candidate_pre_check="multistage", evaluation_settings=configuration())
    execution["s4_mode"] = "matrix"
    stages = execution["box"]["drain_window_verification"]["stages"]
    stages[:] = [stage for stage in stages if stage["stage"] != "quality"]
    audit = next(stage for stage in stages if stage["stage"] == "measure-001")
    audit.update(
        requests_required=12, admitted_requests_delta=12, completed_requests_delta=12,
        failed_requests_delta=0, in_flight=0, metrics_delta=12.0,
    )
    path = root / record["path"] / "execution/measure-001/result.json"
    atomic_write_json(path, {
        "status": "completed", "binding": execution["binding"],
        "s4": {"requests": 12, "interrupted": True},
    })
    assert service_evidence._box_ready(root, plan, record, execution, ready, receipt)
    original = audit.copy()
    audit[field] = bad
    assert not service_evidence._box_ready(root, plan, record, execution, ready, receipt)
    audit.update(original, counter_source="proxy_stage", metrics_delta=None)
    assert service_evidence._box_ready(root, plan, record, execution, ready, receipt)
    step = next(item for item in execution["steps"] if item["id"] == "measure-001")
    step["box_request_audit"] = {**audit, "failed_requests_delta": False}
    assert not service_evidence._box_ready(root, plan, record, execution, ready, receipt)


@pytest.mark.parametrize("mode", ["native_http", "legacy_box_requests"])
def test_box_ready_skips_failed_screening_receipts_without_keyerror(tmp_path: Path, mode: str):
    root, plan, record, execution, ready, receipt = _box_ready_fixture(tmp_path, mode)
    assert service_evidence._box_ready(root, plan, record, execution, ready, receipt) is True
    assert service_evidence.evaluation_reason(root, plan, record) is None
    assert (root / record["path"] / "execution/screening-001/result.json").is_file()
    assert any(
        row["stage"] == "screening-001" and row["verified"] is False
        for row in execution["box"]["drain_window_verification"]["stages"]
    )


@pytest.mark.parametrize("mode", ["native_http", "legacy_box_requests"])
@pytest.mark.parametrize(
    "tamper",
    [
        "measure_unverified",
        "measure_missing_requests_key",
        "measure_missing_from_stages",
        "quality_unverified",
        "quality_missing_requests_key",
        "warmup_unverified",
    ],
)
def test_box_ready_keeps_formal_stages_strict(tmp_path: Path, mode: str, tamper: str):
    root, plan, record, execution, ready, receipt = _box_ready_fixture(tmp_path, mode)
    stages = execution["box"]["drain_window_verification"]["stages"]
    steps = {step["id"]: step for step in execution["steps"]}
    if tamper == "measure_unverified":
        target = next(row for row in stages if row["stage"] == "measure-001")
        target["verified"] = False
        if mode == "native_http":
            steps["measure-001"]["box_request_audit"] = dict(target)
    elif tamper == "measure_missing_requests_key":
        target = next(row for row in stages if row["stage"] == "measure-001")
        target.pop("requests_required" if mode == "native_http" else "requests_verified")
        if mode == "native_http":
            steps["measure-001"]["box_request_audit"] = dict(target)
    elif tamper == "measure_missing_from_stages":
        stages[:] = [row for row in stages if row["stage"] != "measure-001"]
    elif tamper == "quality_unverified":
        target = next(row for row in stages if row["stage"] == "quality")
        target["verified"] = False
        if mode == "native_http":
            steps["quality"]["box_request_audit"] = dict(target)
    elif tamper == "quality_missing_requests_key":
        target = next(row for row in stages if row["stage"] == "quality")
        target.pop("requests_required" if mode == "native_http" else "requests_verified")
        if mode == "native_http":
            steps["quality"]["box_request_audit"] = dict(target)
    elif tamper == "warmup_unverified":
        target = next(row for row in stages if row["stage"] == "warmup-001")
        target["verified"] = False
        if mode == "native_http":
            steps["warmup-001"]["box_request_audit"] = dict(target)

    reason = service_evidence.evaluation_reason(root, plan, record)
    assert reason in ("unverifiable_box_activation", "unverifiable_evaluation_evidence")



def test_box_ready_checks_metadata_modules_alongside_execution_witness(tmp_path):
    root, plan, record, execution, ready, receipt = _box_ready_fixture(tmp_path, "native_http")
    plan["box_round"]["adapter"] = "fixture"
    plan["evaluation_settings"]["box_adapter"] = {"qualified_registration": "reg-1"}
    box = execution["box"]
    runtime_targets = {"model.runner": ["run"], "core@model.types": []}
    annotations = {"core@model.types": {"Fields.total": ["class", "field"]}}
    box["runtime_targets"] = runtime_targets
    box["install"]["details"] = {
        "runtime_targets": runtime_targets, "annotation_writes": annotations,
    }
    box["check"]["details"]["witnesses"] = {"model.runner:run": {"hit": True}}
    box["evaluation_reset"]["details"] = {"reset_items": ["requests"]}
    box["measurement_instrumentation"] = [
        {"rank": worker["rank"], "pid": worker["pid"], "enabled": False,
         "identity": box["activation"]["identity"], "reset_items": ["requests"]}
        for worker in box["workers"]
    ]
    assert service_evidence._box_ready(root, plan, record, execution, ready, receipt)

    annotations["core@model.types"]["Fields.total"] = ["constructor"]
    assert not service_evidence._box_ready(root, plan, record, execution, ready, receipt)

    box["install"]["details"]["annotation_writes"] = {
        "model.types": {"Fields.total": ["class"]},
    }
    assert not service_evidence._box_ready(root, plan, record, execution, ready, receipt)


@pytest.mark.parametrize("plain", [False, True])
def test_native_s4_isolated_counts_guards_and_prime(native_s4_stage, plain):
    from inferrsi.harness.executor.serving.s4 import configure_isolated
    from tests.harness.test_s4 import configuration

    search, proxy = native_s4_stage
    config = configuration(builtin=not plain)
    if plain:
        del config["sampling"]["s4"]
        config["sampling"]["s4_mode"] = "task"
    search.settings = configure_isolated(config)
    scope = search.begin_stage("measure-001", search.end)
    assert scope[2] == 7 * (3 * 8 + 16 * 4) + 1
    for _ in range(175):
        request = proxy._enter_counted_request()
        proxy._record_completed(request)
        proxy._exit_counted_request(request)
    step = {"id": "measure-001"}
    doc = {"status": "completed", "physical_requests": 175}
    search.finish_stage(scope, doc, search.end, step)
    assert step["box_request_audit"]["requests_required"] == 175
