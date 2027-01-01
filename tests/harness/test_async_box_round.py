"""Gate-1 offline & fault-injection contract tests for Phase 1 async resident Box rounds."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest

from inferrsi.apps.cli import _session_command
from inferrsi.apps.cli.arguments import parser as build_parser
from inferrsi.apps.workflows.session import run
from inferrsi.harness.executor.device_lease import BOX_LEASE_DIR_ENV
from inferrsi.harness.executor.serving.box_resident import (
    _rpc,
    is_resident_record,
    read_owner_record,
    resolve_caller_lock_path,
)
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchProfile,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    FinalizeSession,
    ProfileSession,
    RecoverSession,
    RefreshSessionReferences,
    ResumeSession,
    ScreenServiceCandidates,
    SessionStatus,
    StartProjectSession,
    WaitSession,
    inspect_session_status,
)
from inferrsi.harness.manager._async_round import read_progress
from inferrsi.harness.manager._round_worker import ACCEPTED, LOCK
from inferrsi.harness.manager._state import _control, _locked, _service_load, _service_settle
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_evidence
from tests.fixtures.service_reuse import settings
from tests.fixtures.target_review import service_review

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="private Unix socket and flock fixture",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_STAGE_TIMEOUT_SECONDS = 15.0

_BARRIER_SNIPPET = """
_orig_client = client

def client(phase, receipt_path, result_path, binding, mode):
    barrier_dir = os.environ.get("INFERRSI_ASYNC_TEST_BARRIER")
    if barrier_dir and phase in ("measure", "quality"):
        bdir = Path(barrier_dir)
        hold = bdir / f"hold-{phase}"
        if hold.is_file():
            (bdir / f"entered-{phase}").write_text(str(os.getpid()), encoding="utf-8")
            deadline = time.monotonic() + 20.0
            while hold.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
    return _orig_client(phase, receipt_path, result_path, binding, mode)
"""


def _git(repo: Path, *argv: str) -> str:
    return subprocess.check_output(
        [
            "git", "-C", str(repo), "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv,
        ],
        text=True,
    ).strip()


def _commit(repo: Path, source: str) -> str:
    (repo / "engine.py").write_text("def predict(value):\n    return " + source + "\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Synthetic service version")
    return _git(repo, "rev-parse", "HEAD")


def _op(request, **options):
    return run(request, project=None, **options)


def _wait_file(path: Path, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for file {path}")
        time.sleep(0.02)


def _wait_owner_state(root: Path, expected_state: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = read_owner_record(root)
        if last is not None and is_resident_record(last) and last.get("state") == expected_state:
            return last
        time.sleep(0.03)
    raise AssertionError(f"Expected owner state {expected_state!r}, got {last!r}")


def _session_lock_holder(path: Path) -> str:
    try:
        info = path.stat()
        identity = (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)
        for line in Path("/proc/locks").read_text(encoding="ascii").splitlines():
            fields = line.split()
            if len(fields) < 6 or fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
                continue
            major, minor, inode = fields[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == identity:
                return f"pid {fields[4]}"
    except (OSError, ValueError):
        pass
    return "unknown (holder unavailable or already released)"


@contextmanager
def _acquire_test_session_lock(root: Path, *, timeout: float):
    path = root / ".session.lock"
    deadline = time.monotonic() + timeout
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(file_lock(path))
                break
            except BlockingIOError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BlockingIOError(
                        exc.errno,
                        f"Timed out acquiring {path}; lock holder: {_session_lock_holder(path)}",
                    ) from exc
                time.sleep(min(0.05, remaining))
        yield


def _async_campaign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    repetitions: int = 3,
    warmups: int = 1,
    idle_timeout_seconds: float = 60.0,
    fault: str | None = None,
    pre_check: str | None = None,
    candidate_sources: tuple[tuple[str, str], ...] = (
        ("cand-a", "1 + value, 80"),
        ("cand-b", "value + 0 + 1, 70"),
    ),
):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    baseline = _commit(repo, "value + 1, 100")

    candidates = []
    for name, source in candidate_sources:
        candidate = tmp_path / name
        _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
        candidates.append((candidate, _commit(candidate, source)))

    configuration = settings()
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU async fixture"}
    configuration["conditions"]["effective_config"] = {"fault": fault}
    configuration["sampling"]["stage_timeout_seconds"] = _STAGE_TIMEOUT_SECONDS
    configuration["sampling"]["candidate"]["repetitions"] = repetitions
    configuration["sampling"]["candidate"]["warmups"] = warmups
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["sampling"]["baseline"]["warmups"] = 1
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    configuration["box_resident"] = {
        "enabled": True,
        "idle_timeout_seconds": idle_timeout_seconds,
    }

    base_protocol = (REPO_ROOT / "tests/fixtures/box_serving_protocol.py").read_text(
        encoding="utf-8"
    )
    (protocol / "protocol.py").write_text(
        base_protocol.replace(
            'if __name__ == "__main__":',
            _BARRIER_SNIPPET + '\nif __name__ == "__main__":',
        ),
        encoding="utf-8",
    )

    profile = BoxSearchProfile(
        id="cpu-async-fixture",
        qualification="synthetic-cpu-conformance",
        device="cpu-async-device",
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
        participant="inferrsi.box.serving",
        round_qualification="synthetic-cpu-round-conformance",
    )
    configuration["box_search_profile"] = profile.registration

    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Optimize synthetic latency.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    monkeypatch.setenv(BOX_LEASE_DIR_ENV, str(lease_dir))
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")

    from inferrsi.apps.cli import main

    args = [
        "session", "start", "project", "--session", str(root),
        "--repo", str(repo), "--include", "engine.py", "--protocol", str(protocol),
        "--instructions", str(instructions), "--evaluation-config", str(config_path),
        "--target-review", str(review), "--rounds", "6", "--max-minutes", "30",
        "--evaluation-timeout-seconds", "60", "--final-reserve-seconds", "30",
        "--python", sys.executable, "--box-profile", str(profile_path),
    ]
    if pre_check:
        args.extend(["--candidate-pre-check", pre_check])
    assert main(approved_start(args, overrides={"protocol.hot_reload_box": "on"})) == 0
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root,
        bottleneck="synthetic latency",
        evidence=diagnosis_evidence(root),
    ))
    return root, repo, candidates, lease_dir


def test_async_round_seals_snapshot_and_isolates_worktree_edits(tmp_path, monkeypatch):
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=2, warmups=1,
    )
    (cand_a, _), (cand_b, _) = candidates

    # Hold measure so we can prove lock release & mutate cand_a worktree mid-flight.
    (barrier / "hold-measure").write_text("1", encoding="utf-8")
    receipt = _op(EvaluateSessionRound(
        session=root,
        candidate=cand_a,
        hypothesis="Round 1 async sealed snapshot",
        async_round=True,
    ))
    assert receipt["exit_code"] == 0
    assert receipt["status"] == "submitted"
    assert receipt["snapshot_committed"] is True
    assert receipt["authoritative"] is False
    assert receipt["verdict"] is None
    assert receipt["next_action"] == "wait_for_pending_round"
    attempt_1 = receipt["attempt_id"]

    # .session.lock MUST be released immediately after --async returns.
    with file_lock(root / ".session.lock"):
        _, state = _control(root)
        pending = state["pending"]
        assert pending is not None
        assert pending["attempt_id"] == attempt_1
        assert Path(pending["source_repo"]).name == "source-git"
        assert Path(pending["source_repo"]).is_dir()
        assert pending["revision"] == receipt["sealed_revision"]

    _wait_file(barrier / "entered-measure")

    # Mutate cand_a worktree AFTER --async returned (broken code + new HEAD);
    # the sealed attempt/source-git must be completely unaffected.
    _commit(cand_a, "value + 999, 500")
    (barrier / "hold-measure").unlink()

    settled_1 = _op(WaitSession(session=root, until="settled", attempt=attempt_1, timeout=20.0))
    assert settled_1["exit_code"] == 0
    assert settled_1["authoritative"] is True
    assert settled_1["verdict"] == "PASS"
    assert settled_1["attempt_id"] == attempt_1
    assert settled_1["observation"]["execution"]["evaluation_path"] == "box"
    assert settled_1["observation"]["execution"]["measurements"]["values"]["latency"] == 80.0
    assert settled_1["best"]["attempt_id"] == attempt_1

    # Round 2 reuses the live idle_ready Resident Supervisor (verify_and_acquire path)
    # against Round 1's sealed source-git parent!
    receipt_2 = _op(EvaluateSessionRound(
        session=root,
        candidate=cand_b,
        hypothesis="Round 2 async reuse resident",
        async_round=True,
    ))
    settled_2 = _op(WaitSession(
        session=root, until="settled", attempt=receipt_2["attempt_id"], timeout=20.0,
    ))
    assert settled_2["exit_code"] == 0
    assert settled_2["verdict"] == "PASS"
    assert settled_2["observation"]["execution"]["resident"]["reused"] is True
    assert settled_2["observation"]["execution"]["measurements"]["values"]["latency"] == 70.0
    assert settled_2["best"]["attempt_id"] == receipt_2["attempt_id"]

    # Round 3 sync round against Round 2's async-sealed source-git parent must also reuse Box!
    _commit(cand_b, "value + 1, 65")
    settled_3 = _op(EvaluateSessionRound(
        session=root,
        candidate=cand_b,
        hypothesis="Round 3 sync reuse after async-sealed incumbent",
        async_round=False,
    ))
    assert settled_3["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert settled_3["latest_observation"]["execution"]["evaluation_path"] == "box"
    assert settled_3["latest_observation"]["execution"]["resident"]["reused"] is True
    assert settled_3["latest_observation"]["execution"]["measurements"]["values"]["latency"] == 65.0


def test_busy_transitions_caller_lock_survival_and_sigkill_reclaim(tmp_path, monkeypatch):
    # Test 1: begin_batch survives >0.5s with free .session.lock, then SIGKILL reclaims
    barrier_1 = tmp_path / "b1"
    barrier_1.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier_1))
    root_1, _, candidates_1, _ = _async_campaign(
        tmp_path / "case1", monkeypatch, repetitions=1, warmups=1,
    )
    cand_a1, _ = candidates_1[0]
    (barrier_1 / "hold-measure").write_text("1", encoding="utf-8")

    r1 = _op(EvaluateSessionRound(
        session=root_1, candidate=cand_a1, hypothesis="begin_batch caller lock", async_round=True,
    ))
    _wait_file(barrier_1 / "entered-measure")

    owner = _wait_owner_state(root_1, "busy")
    expected_lock = f"rounds/round-01/attempt-{r1['attempt_id']}/{LOCK}"
    assert owner["caller_lock_path"] == expected_lock

    # Keep .session.lock FREE for > 0.5 s (>5 Supervisor 0.1 s poll ticks); must NOT reclaim!
    time.sleep(0.55)
    with file_lock(root_1 / ".session.lock"):
        owner_after = read_owner_record(root_1)
    assert owner_after["state"] == "busy"
    assert owner_after["caller_lock_path"] == expected_lock

    # Invalid caller_lock_path must be rejected cleanly by validation helper and supervisor RPC.
    with pytest.raises(ValueError):
        resolve_caller_lock_path(root_1, "../escape.lock")
    with pytest.raises(ValueError):
        resolve_caller_lock_path(root_1, "/tmp/abs.lock")
    bad_rpc = _rpc(
        owner_after["supervisor_socket"],
        {
            "action": "begin_batch",
            "nonce": owner_after["supervisor_nonce"],
            "caller_lock_path": "../escape.lock",
        },
        timeout=5.0,
    )
    assert bad_rpc["ok"] is False

    # Now SIGKILL the detached async worker on the begin_batch path -> immediate reclaim!
    attempt_dir_1 = root_1 / f"rounds/round-01/attempt-{r1['attempt_id']}"
    worker_pid_1 = json.loads((attempt_dir_1 / ACCEPTED).read_text(encoding="utf-8"))["pid"]
    os.kill(worker_pid_1, signal.SIGKILL)

    reclaimed_1 = _wait_owner_state(root_1, "unverified_terminal", timeout=10.0)
    assert reclaimed_1["state"] == "unverified_terminal"
    assert reclaimed_1["domain_empty"] is True
    (barrier_1 / "hold-measure").unlink()

    # Test 2: verify_and_acquire (reuse path) survives >0.5s with free .session.lock, then SIGKILL!
    barrier_2 = tmp_path / "b2"
    barrier_2.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier_2))
    root_2, _, candidates_2, _ = _async_campaign(
        tmp_path / "case2", monkeypatch, repetitions=1, warmups=1,
    )
    (cand_a2, _), (cand_b2, _) = candidates_2

    # First round finishes cleanly -> resident moves busy -> idle_ready & clears caller_lock_path
    first = _op(EvaluateSessionRound(
        session=root_2, candidate=cand_a2, hypothesis="warm resident", async_round=True,
    ))
    settled_first = _op(WaitSession(
        session=root_2, until="settled", attempt=first["attempt_id"], timeout=20.0,
    ))
    assert settled_first["verdict"] == "PASS"
    idle_owner = _wait_owner_state(root_2, "idle_ready")
    assert "caller_lock_path" not in idle_owner

    # Second round enters busy via verify_and_acquire -> hold measure for >0.5s then SIGKILL!
    (barrier_2 / "hold-measure").write_text("1", encoding="utf-8")
    second = _op(EvaluateSessionRound(
        session=root_2, candidate=cand_b2, hypothesis="verify_and_acquire lock", async_round=True,
    ))
    _wait_file(barrier_2 / "entered-measure")

    busy_reuse = _wait_owner_state(root_2, "busy")
    expected_lock_2 = f"rounds/round-02/attempt-{second['attempt_id']}/{LOCK}"
    assert busy_reuse["caller_lock_path"] == expected_lock_2
    assert busy_reuse["supervisor_pid"] == idle_owner["supervisor_pid"]

    time.sleep(0.55)
    assert read_owner_record(root_2)["state"] == "busy"

    attempt_dir_2 = root_2 / f"rounds/round-02/attempt-{second['attempt_id']}"
    worker_pid_2 = json.loads((attempt_dir_2 / ACCEPTED).read_text(encoding="utf-8"))["pid"]
    os.kill(worker_pid_2, signal.SIGKILL)

    reclaimed_2 = _wait_owner_state(root_2, "unverified_terminal", timeout=10.0)
    assert reclaimed_2["state"] == "unverified_terminal"
    assert reclaimed_2["domain_empty"] is True
    (barrier_2 / "hold-measure").unlink()

    # Test 3: end_batch non-keep_alive teardown clears _busy_lock_path & retires cleanly;
    # RPC-to-write_owner_record window under held caller lock never triggers false reclaim!
    root_3, _, candidates_3, _ = _async_campaign(
        tmp_path / "case3", monkeypatch, repetitions=1, warmups=1,
    )
    cand_a3, _ = candidates_3[0]
    first_3 = _op(EvaluateSessionRound(
        session=root_3, candidate=cand_a3, hypothesis="non-keep-alive end_batch", async_round=True,
    ))
    settled_3 = _op(WaitSession(
        session=root_3, until="settled", attempt=first_3["attempt_id"], timeout=20.0,
    ))
    assert settled_3["verdict"] == "PASS"
    idle_3 = _wait_owner_state(root_3, "idle_ready")
    custom_lock_rel = "rounds/round-01/.custom-worker.lock"
    custom_lock = root_3 / custom_lock_rel
    with file_lock(custom_lock):
        # Hold custom_lock across RPC BEFORE owner record is updated to busy (covers
        # the RPC-to-write_owner_record window across >0.25s supervisor polls!).
        acq = _rpc(
            idle_3["supervisor_socket"],
            {
                "action": "verify_and_acquire",
                "nonce": idle_3["supervisor_nonce"],
                "instance_id": idle_3["instance_id"],
                "lease_id": idle_3["lease_id"],
                "service_pid": idle_3["service_pid"],
                "service_pgid": idle_3["service_pgid"],
                "patch_stack": idle_3.get("patch_stack", []),
                "expected_binding": idle_3["binding"],
                "caller_lock_path": custom_lock_rel,
            },
            timeout=5.0,
        )
        assert acq["ok"] is True and acq["acquired"] is True
        assert acq["caller_lock_path"] == custom_lock_rel
        time.sleep(0.25)
        ping = _rpc(
            idle_3["supervisor_socket"],
            {"action": "ping", "nonce": idle_3["supervisor_nonce"]},
            timeout=5.0,
        )
        assert ping["ok"] is True and ping["state"] == "busy"
        end_rep = _rpc(
            idle_3["supervisor_socket"],
            {
                "action": "end_batch",
                "nonce": idle_3["supervisor_nonce"],
                "keep_alive": False,
                "client_cleanup_verified": True,
            },
            timeout=10.0,
        )
        assert end_rep["ok"] is True
        assert end_rep["state"] == "absent"
        assert end_rep["cleanup_verified"] is True


def test_progress_json_schema_measured_wait_and_perf_fail_skipped_quality(tmp_path, monkeypatch):
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _, candidates, _ = _async_campaign(
        tmp_path,
        monkeypatch,
        repetitions=3,
        warmups=1,
        candidate_sources=(
            ("cand-pass", "1 + value, 80"),
            ("cand-perf-fail", "value + 0 + 1, 95"),
        ),
    )
    (cand_pass, _), (cand_fail, _) = candidates

    from inferrsi.apps.cli.orchestration import guidance
    from inferrsi.apps.views.agent_trace import agent_trace_report

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    # Hold quality so wait --until measured returns while quality is still blocked!
    (barrier / "hold-quality").write_text("1", encoding="utf-8")
    r_pass = _op(EvaluateSessionRound(
        session=root, candidate=cand_pass, hypothesis="perf pass with quality window",
        async_round=True,
    ))
    aid_pass = r_pass["attempt_id"]

    measured_hint = _op(WaitSession(session=root, until="measured", attempt=aid_pass, timeout=20.0))
    assert measured_hint["exit_code"] == 0
    assert measured_hint["attempt_id"] == aid_pass
    assert measured_hint["authoritative"] is False
    assert measured_hint["verdict"] is None
    assert measured_hint["clock"] == "time.time"
    assert measured_hint["quality"] in ("not_performed", "running")
    measure_obj = measured_hint["measure"]
    assert measure_obj["status"] == "passed"
    assert measure_obj["repeats"] == 3
    assert measure_obj["warmups"] == 1
    assert measure_obj["conditions_id"] == "c0"
    assert isinstance(measure_obj["backend_flags_digest"], str)
    assert measure_obj["window_started_at"] <= measure_obj["window_ended_at"]
    lat = measure_obj["values"]["latency"]
    assert set(lat) == {"median", "min", "max", "spread"}
    assert "p95" not in lat
    assert lat["median"] == 80.0
    assert lat["min"] == 80.0
    assert lat["max"] == 80.0
    assert lat["spread"] == 0.0
    assert measured_hint["cpu_observation"]["authoritative"] is False

    # While still in quality, state["best"] and state["attempts"] MUST NOT be mutated yet!
    plan, mid_state = _control(root)
    assert mid_state["pending"]["attempt_id"] == aid_pass
    hint = guidance(root, "wait", measured_hint, plan, aid_pass)
    window = hint["before_wait"]["evaluation_window"]
    assert window["elapsed_seconds"] >= 0 and window["remaining_seconds"] is None
    assert mid_state["best"]["candidate_id"] == "baseline"
    assert all(a["attempt_id"] != aid_pass for a in mid_state["attempts"])

    # Release quality and settle
    _wait_file(barrier / "entered-quality")
    p_during_qual = read_progress(root, f"rounds/round-01/attempt-{aid_pass}", aid_pass)
    assert p_during_qual["stage"] == "quality"
    assert p_during_qual["quality"] == "running"
    (barrier / "hold-quality").unlink()

    settled_pass = _op(WaitSession(session=root, until="settled", attempt=aid_pass, timeout=20.0))
    assert settled_pass["verdict"] == "PASS"
    assert settled_pass["best"]["attempt_id"] == aid_pass
    hint = guidance(root, "wait", settled_pass, plan, aid_pass)
    forecast = hint["before_wait"]["evaluation_window"]
    assert forecast["sample_count"] == 1 and forecast["typical_seconds"] > 0
    assert forecast["elapsed_seconds"] is None
    deadline = time.monotonic() + 2.0
    p_done = None
    while time.monotonic() < deadline:
        p_done = read_progress(root, f"rounds/round-01/attempt-{aid_pass}", aid_pass)
        if p_done and p_done["stage"] == "settled":
            break
        time.sleep(0.02)
    assert p_done is not None and p_done["stage"] == "settled"
    assert p_done["quality"] == "completed"
    assert p_done["authoritative"] is False
    assert p_done["verdict"] is None
    windows = [w for w in agent_trace_report(root)["experiments"] if w["attempt_id"] == aid_pass]
    assert windows and all(w["scope"] == "box" for w in windows)
    assert windows[0]["stage"] == "install_check"
    assert windows[-1]["stage"] == "settling"
    assert "quality" in {w["stage"] for w in windows}

    # Execution record persists cpu_observation (non-authoritative) and raw measurements.samples
    exec_doc = json.loads(
        (root / f"rounds/round-01/attempt-{aid_pass}/execution/execution.json").read_text(
            encoding="utf-8"
        )
    )
    assert exec_doc["cpu_observation"]["authoritative"] is False
    assert exec_doc["measurements"]["samples"]["latency"] == [80.0, 80.0, 80.0]

    # Round 2: perf FAIL skips quality -> progress.json records measure.status="failed",
    # quality="skipped"
    r_fail = _op(EvaluateSessionRound(
        session=root, candidate=cand_fail, hypothesis="perf fail skips quality", async_round=True,
    ))
    aid_fail = r_fail["attempt_id"]
    settled_fail = _op(WaitSession(session=root, until="settled", attempt=aid_fail, timeout=20.0))
    assert settled_fail["verdict"] == "FAIL"
    assert settled_fail["best"]["attempt_id"] == aid_pass  # unchanged
    p_fail = read_progress(root, f"rounds/round-02/attempt-{aid_fail}", aid_fail)
    assert p_fail["measure"]["status"] == "failed"
    assert p_fail["quality"] == "skipped"
    assert p_fail["authoritative"] is False
    assert p_fail["verdict"] is None


def test_live_worker_status_and_all_mutating_commands_fail_closed(tmp_path, monkeypatch):
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _, candidates, _ = _async_campaign(tmp_path, monkeypatch, repetitions=1, warmups=1)
    (cand_a, _), (cand_b, _) = candidates

    (barrier / "hold-measure").write_text("1", encoding="utf-8")
    r1 = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="live worker guard test", async_round=True,
    ))
    aid = r1["attempt_id"]
    _wait_file(barrier / "entered-measure")
    owner_before = _wait_owner_state(root, "busy")

    # 1. session status (both inspect_session_status and SessionStatus) MUST NOT report
    #    unverified_terminal / blocked while live async worker runs!
    for status in (inspect_session_status(root), _op(SessionStatus(session=root))):
        assert status["state"] == "active"
        assert status["next_action"] == "wait_for_pending_round"
        assert status["box_search_cleanup_pending"] is False
        assert status["box_search_cleanup_state"] == "running"
        assert status["progress"]["attempt_id"] == aid
        assert status["progress"]["authoritative"] is False
        assert status["progress"]["verdict"] is None

    # 2. session wait --timeout returns exit_code 124 while worker is still running
    timed = _op(WaitSession(session=root, until="settled", attempt=aid, timeout=0.08))
    assert timed["exit_code"] == 124
    assert timed["timed_out"] is True
    assert timed["worker_running"] is True
    assert timed["authoritative"] is False
    assert timed["verdict"] is None

    # 3. EVERY mutating command fails closed immediately WITHOUT retiring resident Box!
    receipt_stub = tmp_path / "cleanup.json"
    atomic_write_json(receipt_stub, {"domain_empty": True})
    conditions_stub = tmp_path / "cond.json"
    atomic_write_json(conditions_stub, {"id": "c2", "effective_config": {}})

    mutating_requests = [
        EvaluateSessionRound(session=root, candidate=cand_b, hypothesis="sync dup"),
        EvaluateSessionRound(
            session=root, candidate=cand_b, hypothesis="async dup", async_round=True,
        ),
        ScreenServiceCandidates(session=root, candidates=(cand_b,)),
        RecoverSession(session=root),
        RecoverSession(session=root, cleanup_receipt=receipt_stub),
        ResumeSession(session=root, reason="try resume while live"),
        FinalizeSession(session=root, reason="try final while live"),
        RefreshSessionReferences(session=root, conditions=conditions_stub, reason="try refresh"),
        BaselineSession(session=root),
        DiagnoseSession(
            session=root,
            bottleneck="try diag while live",
            evidence=diagnosis_evidence(root),
        ),
    ]
    for req in mutating_requests:
        with pytest.raises(ValueError, match="still running"):
            _op(req)

    # ProfileSession catches ValueError in _session.py and returns exit_code=2
    prof = _op(ProfileSession(session=root, round=1))
    assert prof["exit_code"] == 2
    assert "still running" in prof["profiling_error"]["message"]

    # Resident Box MUST STILL be alive with the exact same supervisor_pid (never retired!)
    owner_after = read_owner_record(root)
    assert owner_after["state"] == "busy"
    assert owner_after["supervisor_pid"] == owner_before["supervisor_pid"]

    # Release barrier and confirm clean settle
    (barrier / "hold-measure").unlink()
    settled = _op(WaitSession(session=root, until="settled", attempt=aid, timeout=20.0))
    assert settled["exit_code"] == 0
    assert settled["verdict"] == "PASS"


def test_david_interleaved_ab_crash_recover_wait_binding_and_stale_settle(tmp_path, monkeypatch):
    """Exact @david6666666 #7653595160 interleaved A/B crash/recover/waiter/late-settle case."""
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _, candidates, _ = _async_campaign(tmp_path, monkeypatch, repetitions=1, warmups=1)
    (cand_a, _), (cand_b, _) = candidates

    # Attempt A finishes measure (progress reaches measured -> quality) then is SIGKILLed!
    (barrier / "hold-quality").write_text("1", encoding="utf-8")
    r_a = _op(EvaluateSessionRound(
        session=root, candidate=cand_a,
        hypothesis="Attempt A crash after measure", async_round=True,
    ))
    aid_a = r_a["attempt_id"]
    _wait_file(barrier / "entered-quality")

    # Confirm progress.json has stage=quality / measure.status=passed before crash
    prog_a = read_progress(root, f"rounds/round-01/attempt-{aid_a}", aid_a)
    assert prog_a["measure"]["status"] == "passed"
    assert prog_a["stage"] == "quality"

    attempt_dir_a = root / f"rounds/round-01/attempt-{aid_a}"
    worker_pid_a = json.loads((attempt_dir_a / ACCEPTED).read_text(encoding="utf-8"))["pid"]
    os.kill(worker_pid_a, signal.SIGKILL)
    try:
        os.waitpid(worker_pid_a, 0)
    except ChildProcessError:
        pass

    from inferrsi.harness.executor.serving.box_resident import _pid_is_alive

    # Supervisor reclaims abandoned busy -> unverified_terminal and exits
    reclaimed = _wait_owner_state(root, "unverified_terminal", timeout=10.0)
    assert reclaimed["domain_empty"] is True
    resident_pids = [
        pid for key in ("supervisor_pid", "service_pid")
        if isinstance((pid := reclaimed.get(key)), int) and pid > 0
    ]
    wait_exit = time.monotonic() + 10.0
    while time.monotonic() < wait_exit and any(_pid_is_alive(pid) for pid in resident_pids):
        time.sleep(0.02)
    assert not any(_pid_is_alive(pid) for pid in resident_pids)

    # 1. Both --until measured and --until settled bound to dead A MUST return exit_code 2
    #    (never exit 0 on leftover measured progress) while preserving progress for diagnosis.
    for target in ("measured", "settled"):
        wait_dead = _op(WaitSession(session=root, until=target, attempt=aid_a, timeout=5.0))
        assert wait_dead["exit_code"] == 2
        assert wait_dead["state"] == "worker_exited_unsettled"
        assert wait_dead["next_action"] == "recover_pending_round"
        assert wait_dead["authoritative"] is False
        assert wait_dead["verdict"] is None
        assert wait_dead["progress"]["measure"]["status"] == "passed"

    # 2. Plain recover MUST fail closed (does NOT clear pending from dead PID or leftover progress)
    with pytest.raises(ValueError):
        _op(RecoverSession(session=root))
    _, st_blocked = _control(root)
    assert st_blocked["pending"]["attempt_id"] == aid_a

    # 3. Reconcile resident owner with cleanup receipt, then recover pending A -> INCONCLUSIVE
    resident_proof = tmp_path / "reconcile-resident-a.json"
    atomic_write_json(
        resident_proof,
        {
            "schema_version": 1,
            "status": "completed",
            "domain_empty": True,
            "instance_id": reclaimed["instance_id"],
            "lease_id": reclaimed["lease_id"],
            "service_id": reclaimed["service_id"],
            "device": reclaimed["device"],
            "lease_dir": reclaimed["lease_dir"],
        },
    )
    reconciled = _op(RecoverSession(session=root, cleanup_receipt=resident_proof))
    assert reconciled["resident_reconciled"]["domain_empty"] is True
    assert reconciled["resident_reconciled"]["quarantine_cleared"] is True
    # Still need explicit execution cleanup receipt for attempt A's recovery
    exec_proof = tmp_path / "reconcile-exec-a.json"
    atomic_write_json(
        exec_proof,
        {
            "attempt_id": aid_a,
            "reason": "verified teardown after SIGKILL",
            "cleanup_complete": True,
            "observed_at": time.time(),
            "services": [],
        },
    )
    recovered = _op(RecoverSession(session=root, cleanup_receipt=exec_proof))
    assert recovered["pending"] is None
    assert recovered["latest_observation"]["attempt_id"] == aid_a
    assert recovered["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert recovered["best"]["candidate_id"] == "baseline"

    # Resume campaign (state is blocked after INCONCLUSIVE)
    _op(ResumeSession(session=root, reason="investigated A crash; proceed to B"))

    # 4. Admit Attempt B asynchronously (held in measure so B occupies state["pending"])
    (barrier / "hold-quality").unlink()
    (barrier / "hold-measure").write_text("1", encoding="utf-8")
    r_b = _op(EvaluateSessionRound(
        session=root, candidate=cand_b, hypothesis="Attempt B after A recovery", async_round=True,
    ))
    aid_b = r_b["attempt_id"]
    _wait_file(barrier / "entered-measure")

    # 5. Waiter bound to A MUST return A's persisted INCONCLUSIVE record — NEVER follow B!
    wait_a_while_b_runs = _op(WaitSession(
        session=root, until="settled", attempt=aid_a, timeout=5.0,
    ))
    assert wait_a_while_b_runs["attempt_id"] == aid_a
    assert wait_a_while_b_runs["verdict"] == "INCONCLUSIVE"
    assert wait_a_while_b_runs["observation"]["attempt_id"] == aid_a

    # 6. Late/stale _service_settle for A MUST be rejected and NOT touch B's pending!
    with _locked(root):
        live_plan, live_ctrl = _control(root)
        live_plan, live_state = _service_load(root, live_plan, live_ctrl)
        stale_pending_a = {**live_state["pending"], "attempt_id": aid_a}
        with pytest.raises(ValueError, match="Pending attempt identity mismatch"):
            _service_settle(root, live_plan, live_state, stale_pending_a, {})
        assert live_state["pending"]["attempt_id"] == aid_b

    # Release B -> B settles cleanly
    (barrier / "hold-measure").unlink()
    settled_b = _op(WaitSession(session=root, until="settled", attempt=aid_b, timeout=20.0))
    assert settled_b["exit_code"] == 0
    assert settled_b["verdict"] == "PASS"
    assert settled_b["best"]["attempt_id"] == aid_b

    # 7. Repeated recover does NOT increment executed/attempts or mutate best!
    _, before_dup = _control(root)
    attempts_before = len(before_dup["attempts"])
    best_before = before_dup["best"]
    _op(RecoverSession(session=root))
    _, after_dup = _control(root)
    assert len(after_dup["attempts"]) == attempts_before
    assert after_dup["best"] == best_before


def test_cli_async_round_and_wait_exit_codes(tmp_path, monkeypatch, capsys):
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _, candidates, _ = _async_campaign(tmp_path, monkeypatch, repetitions=1, warmups=1)
    cand_a, _ = candidates[0]

    parser = build_parser()
    started = json.loads(capsys.readouterr().out)
    assert "agent_guidance" not in started
    (barrier / "hold-measure").write_text("1", encoding="utf-8")

    args_submit = parser.parse_args([
        "session", "round",
        "--session", str(root),
        "--candidate", str(cand_a),
        "--hypothesis", "CLI async submission",
        "--async",
    ])
    rc_submit = _session_command(args_submit)
    assert rc_submit == 0
    submit_payload = json.loads(capsys.readouterr().out)
    assert submit_payload["status"] == "submitted"
    assert submit_payload["snapshot_committed"] is True
    assert submit_payload["authoritative"] is False
    assert submit_payload["verdict"] is None
    aid = submit_payload["attempt_id"]

    _wait_file(barrier / "entered-measure")

    # CLI wait timeout -> exit code 124
    args_timeout = parser.parse_args([
        "session", "wait",
        "--session", str(root),
        "--until", "settled",
        "--timeout", "0.05",
    ])
    rc_timeout = _session_command(args_timeout)
    assert rc_timeout == 124
    timeout_payload = json.loads(capsys.readouterr().out)
    assert timeout_payload["attempt_id"] == aid
    assert timeout_payload["timed_out"] is True

    # Release and wait --until settled without --attempt (auto-binds and echoes attempt_id)
    (barrier / "hold-measure").unlink()
    args_wait = parser.parse_args([
        "session", "wait",
        "--session", str(root),
        "--until", "settled",
        "--timeout", "20",
    ])
    rc_wait = _session_command(args_wait)
    assert rc_wait == 0
    wait_payload = json.loads(capsys.readouterr().out)
    assert wait_payload["attempt_id"] == aid
    assert wait_payload["verdict"] == "PASS"
    assert wait_payload["authoritative"] is True


@pytest.mark.parametrize("level", ["l0", "l1"])
def test_async_box_keeps_legacy_prechecks_synchronous(tmp_path, monkeypatch, level):
    root, _, candidates, _ = _async_campaign(tmp_path, monkeypatch, pre_check=level)
    with pytest.raises(ValueError, match="L0/L1"):
        _op(EvaluateSessionRound(
            session=root, candidate=candidates[0][0], hypothesis="legacy", async_round=True,
        ))
    assert _control(root)[1]["pending"] is None


@pytest.mark.parametrize("multistage", [False, True])
def test_async_rejected_on_non_box_service_campaign(tmp_path, multistage):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    baseline = _commit(repo, "value + 1, 100")
    cand = tmp_path / "cand"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(cand), baseline)
    _commit(cand, "1 + value, 80")

    configuration = settings()
    configuration["reference_guard"] = {"disabled": True, "reason": "non-box fixture"}
    if multistage:
        configuration["sampling"]["s4_mode"] = "task"
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    shutil.copyfile(REPO_ROOT / "tests/fixtures/box_serving_protocol.py", protocol / "protocol.py")
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Non-box campaign.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )

    _op(StartProjectSession(
        target_review=Path(review),
        session=root, repo=repo, include=["engine.py"], protocol=protocol,
        instructions=instructions, rounds=2, max_minutes=10,
        evaluation_timeout_seconds=30, final_reserve_seconds=30, condition="non-box",
        multistage=multistage,
        evaluation_mode="service_reuse", evaluation_config=config_path,
        python=sys.executable, evaluation_prefix="",
    ))
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="latency", evidence=diagnosis_evidence(root),
    ))
    with pytest.raises(ValueError, match="Box-enabled"):
        _op(EvaluateSessionRound(
            session=root, candidate=cand, hypothesis="non-box async", async_round=True,
        ))


def test_async_box_restart_required_fallback_does_not_emit_premature_failed_early(
    tmp_path, monkeypatch,
):
    """Box install returning restart_required falls back to cold Zygote/resident start;
    progress.json must NOT lock onto failed_early or wake wait --until measured early."""
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=2, warmups=1,
    )
    cand_a, _ = candidates[0]

    # Round 1 establishes a live idle_ready resident Box.
    r1 = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="bootstrap resident Box", async_round=True,
    ))
    s1 = _op(WaitSession(session=root, until="settled", attempt=r1["attempt_id"], timeout=20.0))
    assert s1["exit_code"] == 0 and s1["verdict"] == "PASS"

    # Round 2 adds a decorator to predict() -> Box install rejects with restart_required
    # and falls back to resident_cold restart.
    (cand_a / "engine.py").write_text(
        "def _wrap(fn):\n"
        "    return fn\n\n"
        "@_wrap\n"
        "def predict(value):\n"
        "    return value + 1, 70\n",
        encoding="utf-8",
    )
    _git(cand_a, "add", "engine.py")
    _git(cand_a, "commit", "-q", "-m", "decorated predict triggers restart_required")

    (barrier / "hold-measure").write_text("1", encoding="utf-8")
    r2 = _op(EvaluateSessionRound(
        session=root,
        candidate=cand_a,
        hypothesis="restart_required cold fallback must preserve progress",
        async_round=True,
    ))
    aid2 = r2["attempt_id"]

    # Wait until the cold fallback enters measure; before releasing hold-measure,
    # wait --until measured MUST time out (124) instead of waking prematurely on failed_early!
    _wait_file(barrier / "entered-measure", timeout=20.0)
    early_check = _op(WaitSession(session=root, until="measured", attempt=aid2, timeout=0.3))
    assert early_check["exit_code"] == 124
    assert (early_check.get("progress") or {}).get("stage") == "measuring"

    (barrier / "hold-measure").unlink()
    measured = _op(WaitSession(session=root, until="measured", attempt=aid2, timeout=20.0))
    assert measured["exit_code"] == 0
    assert measured["authoritative"] is False
    assert measured["verdict"] is None
    assert measured["reached"] in ("measured", "quality", "settling", "settled")
    assert measured["measure"]["status"] == "passed"
    assert measured["measure"]["values"]["latency"] == {
        "median": 70.0, "min": 70.0, "max": 70.0, "spread": 0.0,
    }

    settled = _op(WaitSession(session=root, until="settled", attempt=aid2, timeout=20.0))
    assert settled["exit_code"] == 0
    assert settled["authoritative"] is True
    assert settled["verdict"] == "PASS"
    assert settled["observation"]["execution"]["box_fallback"]["reason"] == "restart_required"
    assert settled["observation"]["execution"]["measurements"]["values"]["latency"] == 70.0


def test_wait_reports_authoritative_blocked_state_not_worker_crash(tmp_path, monkeypatch):
    """When _service_settle transitions state to blocked (keeping pending), wait --until settled
    must return authoritative blocked status (exit 2) instead of worker_exited_unsettled."""
    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=1, warmups=1,
    )
    cand_a, _ = candidates[0]
    barrier = tmp_path / "barrier_blk"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    (barrier / "hold-measure").write_text("1", encoding="utf-8")

    r1 = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="blocked settle test", async_round=True,
    ))
    aid = r1["attempt_id"]
    _wait_file(barrier / "entered-measure")

    # Simulate _service_settle marking state="blocked" while keeping pending and worker exits.
    # Kill the worker, mark state="blocked", and confirm wait reports blocked (not crash).
    from inferrsi.harness.manager import _async_round as async_round

    _, state_now = _control(root)
    accepted = json.loads(
        (root / state_now["pending"]["path"] / "runtime-accepted.json").read_text(encoding="utf-8")
    )
    os.kill(accepted["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if async_round.worker_state(root, state_now["pending"]) != "running":
            break
        time.sleep(0.05)

    with _acquire_test_session_lock(root, timeout=max(10.0, _STAGE_TIMEOUT_SECONDS + 10.0)):
        state_path = root / "state.json"
        doc = json.loads(state_path.read_text(encoding="utf-8"))
        doc["state"] = "blocked"
        atomic_write_json(state_path, doc)

    # Hold .session.lock AND plant a pending diagnosis recovery marker while service-search-owner
    # exists: session wait MUST remain strictly lock-free and read-only (never recover or block).
    _wait_owner_state(root, "unverified_terminal", timeout=10.0)
    pending_marker = root / ".diagnosis.trace.pending"
    with _acquire_test_session_lock(root, timeout=10.0):
        pending_marker.write_text('{"marker": true}\n', encoding="utf-8")
        waited = _op(WaitSession(session=root, until="settled", attempt=aid, timeout=5.0))
    assert pending_marker.is_file()
    assert waited["exit_code"] == 2
    assert waited["authoritative"] is True
    assert waited["state"] == "blocked"
    assert waited["box_search_cleanup_state"] == "unverified_terminal"
    assert waited["reached"] == "settled"
    assert waited["attempt_id"] == aid
    assert waited["state"] != "worker_exited_unsettled"
    assert async_round._measure_values_summary({"samples": {"zero": [0.0, 0.0]}})["zero"] == {
        "median": 0.0, "min": 0.0, "max": 0.0, "spread": None,
    }


def test_wait_readonly_when_worker_lock_absent_leaves_dir_unchanged(tmp_path, monkeypatch):
    """session wait & status MUST NOT create/write .runtime-worker.lock on any path."""
    from inferrsi.harness.manager import _async_round as async_round
    from inferrsi.harness.manager import _round_worker

    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=1, warmups=1,
    )
    cand_a, _ = candidates[0]
    r_settled = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="settled A before pending B", async_round=True,
    ))
    settled_a = _op(WaitSession(
        session=root, until="settled", attempt=r_settled["attempt_id"], timeout=20.0,
    ))
    assert settled_a["exit_code"] == 0
    aid_a = r_settled["attempt_id"]
    assert (root / settled_a["observation"]["path"] / _round_worker.FINISHED).is_file()

    attempt_rel = "rounds/round-02/attempt-missing-lock"
    attempt_dir = root / attempt_rel
    attempt_dir.mkdir(parents=True)
    state_path = root / "state.json"
    doc = json.loads(state_path.read_text(encoding="utf-8"))
    doc["pending"] = {
        "attempt_id": "missing-lock-002",
        "kind": "round",
        "path": attempt_rel,
        "round_number": 2,
        "async_round": True,
        "evaluation_deadline": time.time() + 3600.0,
    }
    atomic_write_json(state_path, doc)

    def _snap(directory: Path) -> dict[str, tuple[int, int]]:
        return {
            str(p.relative_to(directory)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }

    before_attempt = _snap(attempt_dir)
    before_root = _snap(root)
    assert not (attempt_dir / _round_worker.LOCK).exists()

    # 1. worker_exited_unsettled path for both --until measured and --until settled
    for target in ("measured", "settled"):
        res = _op(WaitSession(session=root, until=target, attempt="missing-lock-002", timeout=0.0))
        assert res["exit_code"] == 2
        assert res["state"] == "worker_exited_unsettled"
        assert res["worker_running"] is False

    # A worker-exited wait still preserves the recovery boundary when the reader
    # runtime does not match the frozen session runtime.
    monkeypatch.setattr(
        async_round, "_wait_runtime_check",
        lambda plan: (None, "runtime_identity_mismatch"),
    )
    mismatched = _op(WaitSession(
        session=root, until="settled", attempt="missing-lock-002", timeout=0.0,
    ))
    assert mismatched["state"] == "worker_exited_unsettled"
    assert mismatched["read_only"] is True
    assert mismatched["can_finalize"] is False and mismatched["can_continue"] is False
    assert mismatched["next_action"] == "restore_frozen_runtime"

    # 2. Settled target A returned through _settled_wait_payload -> _service_status while
    #    second async attempt B is pending with absent .runtime-worker.lock, plus session status.
    wait_a = _op(WaitSession(session=root, until="settled", attempt=aid_a, timeout=0.0))
    assert wait_a["exit_code"] == 0
    assert wait_a["attempt_id"] == aid_a
    assert wait_a["authoritative"] is True
    status = _op(SessionStatus(session=root))
    assert status["pending"]["attempt_id"] == "missing-lock-002"
    assert async_round.live_async_pending(root) is None
    assert not (attempt_dir / _round_worker.LOCK).exists()
    assert _snap(attempt_dir) == before_attempt
    assert _snap(root) == before_root

    # 3. Authoritative blocked branch -> _service_status with absent .runtime-worker.lock
    doc["state"] = "blocked"
    atomic_write_json(state_path, doc)
    before_attempt_blk = _snap(attempt_dir)
    before_root_blk = _snap(root)
    wait_blk = _op(WaitSession(
        session=root, until="settled", attempt="missing-lock-002", timeout=0.0,
    ))
    assert wait_blk["exit_code"] == 2
    assert wait_blk["authoritative"] is True
    assert wait_blk["state"] == "blocked"
    assert not (attempt_dir / _round_worker.LOCK).exists()
    assert _snap(attempt_dir) == before_attempt_blk
    assert _snap(root) == before_root_blk


def test_wait_rejects_nonfinite_timeout_and_allows_zero(tmp_path, monkeypatch):
    """Non-finite timeouts (nan/inf/-inf) MUST fail closed while timeout=0 remains valid."""
    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=1, warmups=1,
    )
    cand_a, _ = candidates[0]
    barrier = tmp_path / "barrier_timeout"
    barrier.mkdir()
    monkeypatch.setenv("INFERRSI_ASYNC_TEST_BARRIER", str(barrier))
    (barrier / "hold-measure").write_text("1", encoding="utf-8")

    for bad_timeout in (float("nan"), float("inf"), float("-inf"), -0.1, True, False):
        with pytest.raises(ValueError, match="finite nonnegative"):
            _op(WaitSession(session=root, until="settled", timeout=bad_timeout))

    r1 = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="zero timeout check", async_round=True,
    ))
    aid = r1["attempt_id"]
    _wait_file(barrier / "entered-measure")

    waited_zero = _op(WaitSession(session=root, until="settled", attempt=aid, timeout=0.0))
    assert waited_zero["exit_code"] == 124
    assert waited_zero["timed_out"] is True
    assert waited_zero["attempt_id"] == aid

    (barrier / "hold-measure").unlink()
    settled = _op(WaitSession(session=root, until="settled", attempt=aid, timeout=15.0))
    assert settled["exit_code"] == 0
    assert settled["authoritative"] is True


def test_worker_lock_retries_transient_readonly_shared_probe(tmp_path):
    """Starting worker retries transient shared-lock probe contention instead of aborting."""
    import threading

    from inferrsi.harness.manager import _async_round as async_round
    from inferrsi.harness.manager import _round_worker

    attempt_dir = tmp_path / "attempt-race"
    attempt_dir.mkdir()
    lock_path = attempt_dir / _round_worker.LOCK
    lock_path.write_bytes(b"0")

    held = threading.Event()
    release = threading.Event()

    def _hold_transient_probe():
        if os.name == "nt":
            with file_lock(lock_path):
                held.set()
                release.wait(timeout=2.0)
            return
        import fcntl

        fd = os.open(lock_path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            held.set()
            release.wait(timeout=2.0)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    probe_thread = threading.Thread(target=_hold_transient_probe, daemon=True)
    probe_thread.start()
    assert held.wait(timeout=2.0)

    def _release_soon():
        time.sleep(0.06)
        release.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()

    # Must retry across the transient shared-lock window and succeed once released.
    with async_round._acquire_worker_lock(attempt_dir, timeout=1.0, interval=0.005):
        assert async_round._probe_lock_held_readonly(lock_path) is True
    probe_thread.join(timeout=2.0)
    releaser.join(timeout=2.0)

    # Once runtime-accepted.json exists and another worker holds LOCK_EX, fail fast.
    (attempt_dir / _round_worker.ACCEPTED).write_text('{"attempt_id":"x"}\n', encoding="utf-8")
    with file_lock(lock_path):
        started = time.monotonic()
        with pytest.raises(BlockingIOError):
            async_round._acquire_worker_lock(attempt_dir, timeout=1.0, interval=0.005)
        assert time.monotonic() - started < 0.5


def test_wait_settled_waits_for_worker_lock_release_before_returning(tmp_path, monkeypatch):
    """wait --until settled must not return while the worker still holds its lock after commit."""
    import threading

    from inferrsi.harness.manager import _round_worker

    root, _repo, candidates, _lease_dir = _async_campaign(
        tmp_path, monkeypatch, repetitions=1, warmups=1,
    )
    cand_a, _ = candidates[0]
    r1 = _op(EvaluateSessionRound(
        session=root, candidate=cand_a, hypothesis="settle handoff", async_round=True,
    ))
    settled_1 = _op(WaitSession(
        session=root, until="settled", attempt=r1["attempt_id"], timeout=20.0,
    ))
    assert settled_1["exit_code"] == 0
    lock_path = root / settled_1["observation"]["path"] / _round_worker.LOCK
    assert (root / settled_1["observation"]["path"] / _round_worker.FINISHED).is_file()

    # Simulate a worker that has written state.json but has not yet released .runtime-worker.lock.
    held = threading.Event()
    release = threading.Event()

    def _hold_worker_lock():
        with file_lock(lock_path):
            held.set()
            release.wait(timeout=3.0)

    holder = threading.Thread(target=_hold_worker_lock, daemon=True)
    holder.start()
    assert held.wait(timeout=2.0)

    timed = _op(WaitSession(
        session=root, until="settled", attempt=r1["attempt_id"], timeout=0.05,
    ))
    assert timed["exit_code"] == 124
    assert timed["timed_out"] is True
    assert timed["worker_running"] is True
    assert timed["authoritative"] is False

    def _release_soon():
        time.sleep(0.08)
        release.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()
    done = _op(WaitSession(
        session=root, until="settled", attempt=r1["attempt_id"], timeout=5.0,
    ))
    assert done["exit_code"] == 0
    assert done["authoritative"] is True
    assert done["verdict"] == "PASS"
    holder.join(timeout=2.0)
    releaser.join(timeout=2.0)
