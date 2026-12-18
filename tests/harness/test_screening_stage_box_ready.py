"""Regression tests for screening stage Box cleanup and service_evidence._box_ready."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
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
from inferrsi.harness.manager import BaselineSession, DiagnoseSession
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


def _commit_engine(repo: Path, body: str) -> str:
    (repo / "engine.py").write_text(f"def predict(value):\n    return {body}\n", encoding="utf-8")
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


def _formal_box_screening_campaign(tmp_path: Path, screen_mode: str):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    baseline = _commit_engine(repo, "value + 1, 100")
    candidate = tmp_path / "cand-a"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    _commit_engine(candidate, "1 + value, 80")

    configuration = settings()
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
    configuration["conditions"]["effective_config"] = {"fault": None}
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    configuration["screening"] = {
        "command": [
            "{python}", "{protocol}/screen_probe.py", screen_mode, "{service_receipt}", "{result}",
        ],
        "estimated_gain": 50,
    }
    configuration["box_resident"] = {"enabled": True, "idle_timeout_seconds": 60.0}
    shutil.copyfile(REPO_ROOT / "tests/fixtures/box_serving_protocol.py", protocol / "protocol.py")
    (protocol / "screen_probe.py").write_text(_SCREEN_PROBE, encoding="utf-8")

    profile = BoxSearchProfile(
        id="cpu-screening-fixture",
        qualification="synthetic-cpu-conformance",
        device="cpu-screening-device",
        conditions_digest=conditions_digest(configuration["conditions"]),
        protocol_digest=protocol_digest(
            protocol, configuration, python=sys.executable, prefix=[],
        ),
        module="engine",
        module_path="engine.py",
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
        "--repo", str(repo), "--include", "engine.py", "--protocol", str(protocol),
        "--instructions", str(instructions), "--evaluation-config", str(config_path),
        "--target-review", str(review), "--rounds", "1", "--max-minutes", "4",
        "--evaluation-timeout-seconds", "40", "--final-reserve-seconds", "30",
        "--python", sys.executable, "--box-profile", str(profile_path),
    ]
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


def test_native_vllm_box_search_finish_stage_fails_closed_on_stage_close_error():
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
