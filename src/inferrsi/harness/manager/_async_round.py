"""Detached service and packaged round worker, non-authoritative progress and read-only wait."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from ..records import agent_trace, service_io
from ..records.artifact_primitives import file_lock
from ..records.atomic_json import atomic_write_json, durable_write_json
from . import _round_worker

PROGRESS_FILE = "progress.json"
PROGRESS_SCHEMA_VERSION = 1
PROGRESS_CLOCK = "time.time"
STAGES = (
    "admitted",
    "precheck",
    "installing",
    "warming",
    "measuring",
    "measured",
    "quality",
    "settling",
    "settled",
    "failed_early",
)
_STAGE_RANK = {
    "admitted": 0,
    "precheck": 1,
    "installing": 2,
    "warming": 3,
    "measuring": 4,
    "measured": 5,
    "quality": 6,
    "failed_early": 6,
    "settling": 7,
    "settled": 8,
}
QUALITY_STATES = ("not_performed", "running", "skipped", "completed")
WAIT_TARGETS = ("measured", "settled")
_MEASURED_REACHED_STAGES = frozenset({"measured", "quality", "settling", "settled", "failed_early"})


class _WaitReceipt(dict):
    """Keep the same-command runtime handoff out of serialized wait receipts."""

    __slots__ = ("_wait_runtime_identity",)

    def __copy__(self):
        # Independent previews must not inherit the same-command validation.
        return dict(self)

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return deepcopy(dict(self), memo)


def progress_file_path(root: Path, relative_path: str) -> Path:
    return service_io.safe_path(root, relative_path) / PROGRESS_FILE


def _backend_flags_digest(conditions: dict | None, settings: dict | None) -> str:
    payload = {
        "effective_config": (conditions or {}).get("effective_config"),
        "commands": (settings or {}).get("commands"),
        "sampling": (settings or {}).get("sampling"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _host_load_1m() -> float | None:
    if hasattr(os, "getloadavg"):
        try:
            return round(float(os.getloadavg()[0]), 4)
        except OSError:
            return None
    return None


def _measure_values_summary(measured: dict | None) -> dict[str, dict[str, float | None]]:
    """Summarize per-repeat samples with median/min/max/spread (no p95 in v1)."""
    if not isinstance(measured, dict):
        return {}
    samples_map = measured.get("samples")
    if not isinstance(samples_map, dict):
        return {}
    summary: dict[str, dict[str, float | None]] = {}
    for metric, raw_samples in samples_map.items():
        if not isinstance(raw_samples, list) or not raw_samples:
            continue
        vals = [float(item) for item in raw_samples]
        med = float(statistics.median(vals))
        mn = float(min(vals))
        mx = float(max(vals))
        spread = round((mx - mn) / med, 6) if med != 0 else None
        summary[str(metric)] = {
            "median": med,
            "min": mn,
            "max": mx,
            "spread": spread,
        }
    return summary


def initial_progress_document(pending: dict) -> dict:
    conditions = pending.get("conditions")
    return {
        "schema_version": PROGRESS_SCHEMA_VERSION,
        "attempt_id": pending["attempt_id"],
        "round_number": pending.get("round_number"),
        "stage": "precheck" if pending.get("pre_check") else "admitted",
        "authoritative": False,
        "verdict": None,
        "quality": "not_performed",
        "clock": PROGRESS_CLOCK,
        "updated_at": time.time(),
        "measure": {
            "status": "pending",
            "values": {},
            "repeats": None,
            "warmups": None,
            "conditions_id": conditions.get("id") if isinstance(conditions, dict) else None,
            "backend_flags_digest": None,
            "window_started_at": None,
            "window_ended_at": None,
        },
        "cpu_observation": {
            "authoritative": False,
            "host_load_1m": _host_load_1m(),
            "worker_cpu_pct": None,
        },
    }


def reset_progress(root: Path, pending: dict) -> Path:
    """Atomically initialize or reset attempt/progress.json at admission."""
    path = progress_file_path(root, pending["path"])
    atomic_write_json(path, initial_progress_document(pending))
    return path


def read_progress(root: Path, relative_path: str, expected_attempt_id: str) -> dict | None:
    """Read and validate non-authoritative progress.json for one exact attempt_id."""
    try:
        path = progress_file_path(root, relative_path)
    except ValueError:
        return None
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != PROGRESS_SCHEMA_VERSION
        or data.get("attempt_id") != expected_attempt_id
        or data.get("authoritative") is not False
        or data.get("verdict") is not None
        or data.get("stage") not in STAGES
        or data.get("quality") not in QUALITY_STATES
    ):
        return None
    return data


class ProgressEmitter:
    """Monotonic, atomic, non-authoritative progress writer for one async attempt."""

    def __init__(self, root: Path, pending: dict) -> None:
        self.root = root
        self.pending = pending
        self.path = progress_file_path(root, pending["path"])
        existing = read_progress(root, pending["path"], pending["attempt_id"])
        self._doc = existing if existing is not None else initial_progress_document(pending)
        self._wall_start = time.monotonic()
        self._cpu_start = time.process_time()
        stage = self._doc["stage"]
        self._trace_stage = None if stage == "admitted" else stage

    def begin_install_check(self) -> None:
        """Only actual execution starts a Box window. Admission is not a stage in it."""
        if self._trace_stage is None:
            self._observe_stage("install_check")

    def _observe_stage(self, stage: str) -> None:
        if stage == "admitted" or stage == self._trace_stage or "parent_sha256" in self.pending:
            return
        from ..records.agent_trace import observe_stage

        previous, self._trace_stage = self._trace_stage, stage
        observe_stage(self.root, self.pending["attempt_id"], stage, previous_stage=previous)

    def _sample_cpu(self) -> dict:
        wall = time.monotonic() - self._wall_start
        cpu = time.process_time() - self._cpu_start
        pct = round(max(0.0, (cpu / wall) * 100.0), 2) if wall > 0 else 0.0
        obs = {
            "authoritative": False,
            "host_load_1m": _host_load_1m(),
            "worker_cpu_pct": pct,
        }
        self._doc["cpu_observation"] = obs
        return dict(obs)

    def cpu_observation(self) -> dict:
        return self._sample_cpu()

    def _flush(self) -> None:
        self._doc["authoritative"] = False
        self._doc["verdict"] = None
        self._doc["clock"] = PROGRESS_CLOCK
        self._doc["updated_at"] = time.time()
        self._sample_cpu()
        atomic_write_json(self.path, self._doc)
        self._observe_stage(self._doc["stage"])

    def enter(self, stage: str, *, window_started_at: float | None = None) -> None:
        if stage not in _STAGE_RANK:
            raise ValueError(f"Unknown progress stage: {stage!r}")
        current = self._doc["stage"]
        if _STAGE_RANK[stage] < _STAGE_RANK[current]:
            return
        self._doc["stage"] = stage
        if window_started_at is not None:
            self._doc["measure"]["window_started_at"] = window_started_at
        self._flush()

    def finish_measurement(self, execution: dict) -> None:
        """Packaged tasks report quality and scores only through their independent assessor."""
        self._doc["measure"].update(
            window_ended_at=time.time(), status=execution.get("status", "error"),
        )
        self.enter("measured")

    def record_measured(
        self,
        *,
        measured: dict,
        measure_status: str,
        quality_state: str,
        repeats: int,
        warmups: int,
        conditions: dict,
        settings: dict,
        window_started_at: float,
        window_ended_at: float,
    ) -> None:
        if measure_status not in ("passed", "failed"):
            raise ValueError(f"Invalid measure status: {measure_status!r}")
        if quality_state not in ("not_performed", "skipped"):
            raise ValueError(f"Invalid post-measure quality state: {quality_state!r}")
        if _STAGE_RANK["measured"] >= _STAGE_RANK[self._doc["stage"]]:
            self._doc["stage"] = "measured"
        self._doc["quality"] = quality_state
        self._doc["measure"] = {
            "status": measure_status,
            "values": _measure_values_summary(measured),
            "repeats": repeats,
            "warmups": warmups,
            "conditions_id": conditions.get("id") if isinstance(conditions, dict) else None,
            "backend_flags_digest": _backend_flags_digest(conditions, settings),
            "window_started_at": window_started_at,
            "window_ended_at": window_ended_at,
        }
        self._flush()

    def enter_quality(self) -> None:
        if _STAGE_RANK["quality"] >= _STAGE_RANK[self._doc["stage"]]:
            self._doc["stage"] = "quality"
        self._doc["quality"] = "running"
        self._flush()

    def finish_quality(self) -> None:
        self._doc["quality"] = "completed"
        self._flush()

    def fail_early(self, *, quality_state: str | None = None) -> None:
        if self._doc["stage"] not in ("settling", "settled"):
            self._doc["stage"] = "failed_early"
        if quality_state in QUALITY_STATES:
            self._doc["quality"] = quality_state
        self._flush()

    def mark_settled(self) -> None:
        self._doc["stage"] = "settled"
        self._flush()


def _probe_lock_held_readonly(path: Path) -> bool:
    """Check whether an exclusive OS file lock is held without creating or writing the file."""
    if not path.exists():
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        if os.name == "nt":
            import ctypes
            import msvcrt

            class _Overlapped(ctypes.Structure):
                _fields_ = [
                    ("Internal", ctypes.c_void_p),
                    ("InternalHigh", ctypes.c_void_p),
                    ("Offset", ctypes.c_uint32),
                    ("OffsetHigh", ctypes.c_uint32),
                    ("hEvent", ctypes.c_void_p),
                ]

            handle = msvcrt.get_osfhandle(fd)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            overlapped = _Overlapped()
            # LOCKFILE_FAIL_IMMEDIATELY (0x1) probes a shared lock without creating or writing.
            if not kernel32.LockFileEx(handle, 0x1, 0, 1, 0, ctypes.byref(overlapped)):
                err = ctypes.get_last_error()
                if err == 33:  # ERROR_LOCK_VIOLATION
                    return True
                raise OSError(err, "Read-only lock probe failed", str(path))
            kernel32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlapped))
            return False
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def worker_state(root: Path, pending: dict | None) -> str | None:
    if not isinstance(pending, dict):
        return None
    relative = pending.get("path")
    attempt_id = pending.get("attempt_id")
    if not isinstance(relative, str) or not relative or not isinstance(attempt_id, str):
        return None
    try:
        directory = service_io.safe_path(root, relative)
    except ValueError:
        return None
    deadline = float(pending.get("evaluation_deadline") or (time.time() + 3600.0))
    lock_path = service_io.safe_path(directory, _round_worker.LOCK)
    if _probe_lock_held_readonly(lock_path):
        return "running"
    if result := _round_worker._record(directory, _round_worker.FINISHED, attempt_id):
        return result["status"]
    if _round_worker.accepted(directory, attempt_id):
        if _probe_lock_held_readonly(lock_path):
            return "running"
        return "recover"
    if pending.get("async_round") and pending.get("pre_check"):
        from . import _l1_worker, _static_round

        for lock in (_static_round.SCAN_LOCK, _l1_worker.LOCK):
            if _probe_lock_held_readonly(service_io.safe_path(directory, lock)):
                return "running"
    if _probe_lock_held_readonly(lock_path):
        return "running"
    return _round_worker.EXPIRED if time.time() >= deadline else None


def live_async_pending(root: Path, state: dict | None = None) -> dict | None:
    if state is None:
        state_path = root / "state.json"
        if not state_path.is_file():
            return None
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return None
    pending = state.get("pending") if isinstance(state, dict) else None
    if not isinstance(pending, dict):
        return None
    if not pending.get("async_round"):
        return None
    return pending if worker_state(root, pending) == "running" else None


def spawn_async_worker(
    root: Path, pending: dict, *, startup_timeout: float = 15.0,
) -> subprocess.Popen:
    """Spawn the detached round worker and wait for exclusive acceptance under .session.lock."""
    directory = service_io.safe_path(root, pending["path"])
    attempt_id = pending["attempt_id"]
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    stderr_log = (directory / "worker-stderr.log").open("wb")
    try:
        proc = subprocess.Popen(
            _round_worker.child_command(
                "inferrsi.harness.manager._async_round", root, pending["path"],
            ),
            cwd=_round_worker.child_directory(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_log,
            **options,
        )
    finally:
        stderr_log.close()

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if _round_worker.accepted(directory, attempt_id):
            return proc
        if proc.poll() is not None:
            if _round_worker.accepted(directory, attempt_id):
                return proc
            raise ValueError(
                f"Async round worker exited before acknowledging attempt {attempt_id}"
            )
        time.sleep(0.02)
    raise ValueError(f"Async round worker did not acknowledge attempt {attempt_id} before timeout")


def submit(root: Path, pending: dict) -> dict:
    reset_progress(root, pending)
    spawn_async_worker(root, pending)
    return {
        "session": str(root),
        "status": "submitted",
        "attempt_id": pending["attempt_id"],
        "round_number": pending["round_number"],
        "snapshot_committed": True,
        "sealed_revision": pending.get("revision") or pending["candidate_sha256"],
        **({"parent_sha256": pending["parent_sha256"]} if "parent_sha256" in pending else {}),
        "authoritative": False,
        "verdict": None,
        "progress_path": f"{pending['path']}/{PROGRESS_FILE}",
        "next_action": "wait_for_pending_round",
        "exit_code": 0,
    }


def _matched_worker_running(root: Path, matched: dict) -> bool:
    """Return True iff the detached worker for a settled attempt still holds its lock."""
    relative = matched.get("path")
    if not isinstance(relative, str) or not relative:
        return False
    try:
        lock_path = service_io.safe_path(
            service_io.safe_path(root, relative), _round_worker.LOCK,
        )
    except ValueError:
        return False
    return _probe_lock_held_readonly(lock_path)


def _wait_runtime_check(plan: dict) -> tuple[object | None, str | None]:
    """Check the reader once before exposing a settled asynchronous result."""
    expected = plan.get("runtime_identity")
    try:
        from . import session_runtime_identity
        from ._runtime import session_runtime_digest

        if isinstance(expected, dict):
            actual = session_runtime_identity()
        elif isinstance(expected, str):
            actual = session_runtime_digest()
        else:
            return None, "runtime_identity_missing"
    except (OSError, TypeError, ValueError):
        return None, "runtime_identity_mismatch"
    return actual, None if actual == expected else "runtime_identity_mismatch"


def _read_only_wait_status(status: dict, reason: str) -> dict:
    recovery = ("use_recorded_runtime_version" if reason == "runtime_version_mismatch"
                else "restore_frozen_runtime")
    clean = dict(status)
    # A mismatched reader may inspect history, but must not receive stale search
    # or recovery commands from the retained status projection.
    clean.pop("retrieval_guidance", None)
    clean.pop("recovery_command", None)
    return {
        **clean,
        "read_only": True,
        "can_finalize": False,
        "can_continue": False,
        "next_action": recovery,
        "final_block_reason": reason,
    }


def _settled_wait_payload(root: Path, plan: dict, state: dict, matched: dict, until: str) -> dict:
    from . import _state, _static_round

    attempt_id = matched["attempt_id"]
    if plan.get("task_source") == "benchmark":
        plan, state = _state._load(root, read_only=True)
        matched = next(r for r in state["rounds"] if r.get("attempt_id") == attempt_id)
        status = _state._ordinary_status(root, plan, state)
        observation = _static_round.public(matched)
    else:
        status = _state._service_status(root, plan, state)
        observation = _state._service_round_view(root, matched)
    runtime_identity = runtime_reason = None
    if plan.get("task_source") == "benchmark":
        runtime_identity, runtime_reason = _wait_runtime_check(plan)
        if runtime_reason is not None:
            status = _read_only_wait_status(status, runtime_reason)
    exit_code = 2 if (state.get("state") == "blocked" and state.get("pending") is None) else 0
    result = _WaitReceipt({
        **status,
        "attempt_id": attempt_id,
        "round_number": matched.get("round_number"),
        "wait_target": until,
        "reached": "settled",
        "authoritative": True,
        "verdict": (matched.get("assessment") or {}).get("verdict"),
        "observation": observation,
        "latest_observation": observation,
        "exit_code": exit_code,
    })
    if runtime_reason is None and runtime_identity is not None and agent_trace.enabled():
        # This attribute is intentionally absent from JSON and copied receipts.
        result._wait_runtime_identity = runtime_identity
    return result


def wait_service_round(
    root: Path,
    *,
    until: str = "settled",
    attempt_id: str | None = None,
    timeout: float | None = None,
    poll_interval: float = 0.05,
    submission: dict | None = None,
) -> dict:
    """Read-only wait bound strictly to one attempt_id (never mutates state or holds lock)."""
    from ._state import _control, _service_load

    def read_state(plan, control):
        if plan.get("task_source") == "benchmark":
            # Poll only the atomic control files. Validate retained evidence before feedback.
            return plan, control
        return _service_load(root, plan, control, read_only=True)

    if until not in WAIT_TARGETS:
        raise ValueError(f"wait --until must be one of {', '.join(WAIT_TARGETS)}")
    if timeout is not None and (
        isinstance(timeout, bool) or not math.isfinite(timeout) or timeout < 0
    ):
        raise ValueError("wait --timeout must be a finite nonnegative number")

    plan, control = _control(root)
    if control.get("integrity_error"):
        raise ValueError(control["integrity_error"])
    plan, state = read_state(plan, control)

    history = "rounds" if plan.get("task_source") == "benchmark" else "attempts"
    if attempt_id is None:
        if state["pending"] is not None:
            target_id = state["pending"]["attempt_id"]
        elif state[history]:
            target_id = state[history][-1]["attempt_id"]
        else:
            raise ValueError("No pending or settled attempt to wait for")
    else:
        target_id = attempt_id

    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None

    while True:
        plan, control = _control(root)
        if control.get("integrity_error"):
            raise ValueError(control["integrity_error"])
        plan, state = read_state(plan, control)

        matched = next(
            (item for item in state[history] if item.get("attempt_id") == target_id),
            None,
        )
        if matched is not None:
            if not _matched_worker_running(root, matched):
                return _settled_wait_payload(root, plan, state, matched, until)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    matched_path = matched.get("path")
                    matched_progress = (
                        read_progress(root, matched_path, target_id)
                        if isinstance(matched_path, str) and matched_path
                        else None
                    )
                    return {
                        "session": str(root),
                        "attempt_id": target_id,
                        "round_number": matched.get("round_number"),
                        "wait_target": until,
                        "timed_out": True,
                        "worker_running": True,
                        "authoritative": False,
                        "verdict": None,
                        "next_action": "wait_for_pending_round",
                        "progress": matched_progress,
                        "exit_code": 124,
                    }
                time.sleep(min(poll_interval, remaining))
            else:
                time.sleep(poll_interval)
            continue

        pending = state.get("pending")
        if pending is None or pending.get("attempt_id") != target_id:
            raise ValueError(f"Unknown attempt_id for session wait: {target_id}")

        progress = read_progress(root, pending["path"], target_id)
        running = worker_state(root, pending) == "running"
        if (submission and running and progress
                and progress["stage"] in ("measuring", "measured", "quality")):
            return submission
        if (
            running
            and until == "measured"
            and progress is not None
            and progress.get("stage") in _MEASURED_REACHED_STAGES
        ):
            return {
                "session": str(root),
                "attempt_id": target_id,
                "round_number": pending.get("round_number"),
                "wait_target": until,
                "reached": progress["stage"],
                "authoritative": False,
                "verdict": None,
                "quality": progress["quality"],
                "measure": progress["measure"],
                "cpu_observation": progress["cpu_observation"],
                "clock": progress.get("clock", PROGRESS_CLOCK),
                "progress": progress,
                "exit_code": 0,
            }

        if not running:
            # Re-read once to close the settle-to-worker-exit boundary cleanly.
            plan, control = _control(root)
            plan, state = read_state(plan, control)
            matched = next(
                (item for item in state[history] if item.get("attempt_id") == target_id),
                None,
            )
            if matched is not None:
                return _settled_wait_payload(root, plan, state, matched, until)
            if state.get("state") == "blocked" and history == "attempts":
                from ._service_search import cleanup_status
                from ._state import _service_status

                status = _service_status(root, plan, state)
                status = cleanup_status(root, status, read_only=True) or status
                _, runtime_reason = (
                    _wait_runtime_check(plan)
                    if plan.get("task_source") == "benchmark" else (None, None)
                )
                if runtime_reason is not None:
                    status = _read_only_wait_status(status, runtime_reason)
                return {
                    **status,
                    "attempt_id": target_id,
                    "round_number": pending.get("round_number"),
                    "wait_target": until,
                    "reached": "settled",
                    "worker_running": False,
                    "authoritative": True,
                    "verdict": None,
                    "progress": read_progress(root, pending["path"], target_id),
                    "exit_code": 2,
                }
            _, runtime_reason = (
                _wait_runtime_check(plan)
                if plan.get("task_source") == "benchmark" else (None, None)
            )
            recovery = ("use_recorded_runtime_version"
                        if runtime_reason == "runtime_version_mismatch"
                        else "restore_frozen_runtime")
            return {
                "session": str(root),
                "attempt_id": target_id,
                "round_number": pending.get("round_number"),
                "wait_target": until,
                "state": "worker_exited_unsettled",
                "worker_running": False,
                "authoritative": False,
                "verdict": None,
                "next_action": recovery if runtime_reason is not None else "recover_pending_round",
                **({"read_only": True, "can_finalize": False, "can_continue": False,
                    "final_block_reason": runtime_reason} if runtime_reason is not None else {}),
                "progress": progress,
                "exit_code": 2,
            }

        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {
                    "session": str(root),
                    "attempt_id": target_id,
                    "round_number": pending.get("round_number"),
                    "wait_target": until,
                    "timed_out": True,
                    "worker_running": True,
                    "authoritative": False,
                    "verdict": None,
                    "next_action": "wait_for_pending_round",
                    "progress": progress,
                    "exit_code": 124,
                }
            time.sleep(min(poll_interval, remaining))
        else:
            time.sleep(poll_interval)


def _run_benchmark(root: Path, directory: Path, relative: str) -> None:
    """The submitter still holds the session lock until this worker accepts the snapshot."""
    from functools import partial

    from .. import evaluator, executor
    from ..executor import candidates
    from ..records import agent_trace
    from . import _state, _static_round
    from ._runtime import session_runtime_identity

    plan, state = _state._load(root, read_only=True)
    pending = state.get("pending")
    if (state["state"] != "active" or not plan.get("round_execution", {}).get("async_overlap")
            or not pending or pending.get("kind") != "round" or not pending.get("async_round")
            or pending["path"] != relative or pending["round_number"] != len(state["rounds"]) + 1
            or pending["parent_sha256"] != state["best"]["sha256"]
            or candidates.identity(directory / plan["candidate_name"])
            != pending["candidate_sha256"]):
        return
    runtime = session_runtime_identity()
    if plan.get("grading_job"):
        # The plain host pins its own extra entry. Never import that host into a managed session.
        host = Path(__file__).with_name("benchmark_grading.py")
        runtime[f"harness/manager/{host.name}"] = hashlib.sha256(host.read_bytes()).hexdigest()
    attempt_id = pending["attempt_id"]
    if (plan["runtime_identity"] != runtime or _round_worker.accepted(directory, attempt_id)
            or _round_worker._record(directory, _round_worker.FINISHED, attempt_id)):
        return
    level = _static_round.effective_level(plan)
    if level or _static_round.has_check(pending):
        check = pending.get(_static_round.PRE_CHECK, {})
        if (level != "multistage" or check.get("candidate_pre_check") != level
                or check.get("attempt_id") != attempt_id
                or check.get("snapshot_id") != pending["candidate_sha256"]
                or check.get("phase") != "settled"
                or check.get("verdict") not in ("PASS", "INCONCLUSIVE", "timeout")
                or check.get("allow_downstream") is not True
                or check.get("probe_cleanup_verified") is not True):
            return
        _round_worker.verify_inputs(root, directory, plan, pending)
    deadline = min(pending["evaluation_deadline"],
                   state["deadline"] - plan["final_reserve_seconds"])
    if time.time() >= deadline:
        return
    durable_write_json(
        directory / _round_worker.ACCEPTED,
        {"attempt_id": attempt_id, "accepted_at": time.time(), "pid": os.getpid()},
        exclusive=True,
    )
    emitter = ProgressEmitter(root, pending)
    agent_trace.observe_evaluation_start(root, attempt_id)
    emitter.enter("measuring", window_started_at=time.time())
    execution = _state._ordinary_execution(
        root, directory, plan, deadline, executor.execute_ordinary,
    )
    emitter.finish_measurement(execution)
    assess = partial(evaluator.assess_ordinary, assess_packaged=executor.assess_packaged_task)
    emitter.enter("settling")
    settled = False
    with _state._reacquire_session(root, time.monotonic() + 30.0):
        live_plan, live = _state._control(root)
        if (live_plan == plan and live["pending"] == pending
                and live["best"]["sha256"] == pending["parent_sha256"]):
            _state._settle(root, live_plan, live, pending, execution, assess)
            settled = True
    if settled:
        emitter.mark_settled()
    durable_write_json(
        directory / _round_worker.FINISHED,
        {"attempt_id": attempt_id, "status": _round_worker.SUCCEEDED if settled else "superseded"},
        exclusive=True,
    )


def _run_detached_attempt(root: Path, directory: Path, relative: str) -> None:
    from .. import evaluator
    from . import _static_round
    from ._state import (
        _control,
        _reacquire_session,
        _require_writable_service,
        _service_deadline,
        _service_execute,
        _service_load,
        _service_settle,
    )

    plan, control = _control(root)
    if control.get("integrity_error"):
        return
    if plan.get("task_source") == "benchmark":
        _run_benchmark(root, directory, relative)
        return
    plan, state = _service_load(root, plan, control, read_only=True)
    pending = state.get("pending")
    if (not plan.get("box_round") or not pending or pending.get("kind") != "round"
            or pending.get("path") != relative or not pending.get("async_round")):
        return
    attempt_id = pending["attempt_id"]
    if _round_worker.accepted(directory, attempt_id) or _round_worker._record(
        directory, _round_worker.FINISHED, attempt_id,
    ):
        return
    _require_writable_service(plan)
    level = _static_round.effective_level(plan)
    if level or _static_round.has_check(pending):
        check = pending.get(_static_round.PRE_CHECK, {})
        if (level != "multistage" or check.get("candidate_pre_check") != level
                or check.get("attempt_id") != attempt_id
                or check.get("snapshot_id") != pending["snapshot_id"]
                or check.get("phase") != "settled"
                or check.get("verdict") not in ("PASS", "INCONCLUSIVE", "timeout")
                or check.get("allow_downstream") is not True
                or check.get("probe_cleanup_verified") is not True
                or not pending.get("revision") or time.time() >= pending["evaluation_deadline"]):
            return

    durable_write_json(
        directory / _round_worker.ACCEPTED,
        {"attempt_id": attempt_id, "accepted_at": time.time(), "pid": os.getpid()},
        exclusive=True,
    )

    emitter = ProgressEmitter(root, pending)
    deadline = float(
        pending.get(
            "evaluation_deadline",
            _service_deadline(state) - plan["final_reserve_seconds"],
        )
    )
    caller_lock_path = pending.get("caller_lock_path") or f"{relative}/{_round_worker.LOCK}"

    def _short_session_lock():
        return _reacquire_session(root, time.monotonic() + max(30.0, deadline - time.time()))

    try:
        if _static_round.has_check(pending):
            _round_worker.verify_inputs(root, directory, plan, pending)
        admission = pending.get("admission_failure")
        if admission:
            emitter.fail_early(quality_state="skipped")
            result = {
                "assessment": evaluator.service_assessment("INCONCLUSIVE", admission),
                "cleanup_verified": True,
                "elapsed_seconds": 0,
            }
        else:
            emitter.begin_install_check()
            result = _service_execute(
                root,
                directory,
                plan,
                state,
                deadline,
                caller_lock_path=caller_lock_path,
                session_lock_factory=_short_session_lock,
                progress=emitter,
            )
    except (Exception, KeyboardInterrupt) as error:
        emitter.fail_early()
        receipt = directory / "execution/execution.json"
        try:
            result = service_io.read(receipt)
        except (OSError, ValueError):
            result = {"cleanup_verified": None}
        result["assessment"] = evaluator.service_assessment(
            "INCONCLUSIVE",
            f"coordinator: {error}",
            performance=(result.get("assessment") or {}).get("performance"),
            quality_passed=(result.get("assessment") or {}).get("quality_passed"),
        )

    execution_dir = directory / "execution"
    execution_dir.mkdir(exist_ok=True)
    atomic_write_json(execution_dir / "execution.json", result)

    emitter.enter("settling")
    settled = False
    with _reacquire_session(root, time.monotonic() + 30.0):
        live_plan, live_control = _control(root)
        if not live_control.get("integrity_error"):
            live_plan, live_state = _service_load(root, live_plan, live_control)
            live_pending = live_state.get("pending")
            if live_pending is not None and live_pending.get("attempt_id") == attempt_id:
                _service_settle(root, live_plan, live_state, live_pending, result)
                settled = True
    if settled:
        emitter.mark_settled()
    durable_write_json(
        directory / _round_worker.FINISHED,
        {"attempt_id": attempt_id, "status": _round_worker.SUCCEEDED if settled else "superseded"},
        exclusive=True,
    )


_STARTUP_LOCK_RETRY_SECONDS = 2.0
_STARTUP_LOCK_RETRY_INTERVAL = 0.005


def _acquire_worker_lock(
    directory: Path,
    *,
    timeout: float = _STARTUP_LOCK_RETRY_SECONDS,
    interval: float = _STARTUP_LOCK_RETRY_INTERVAL,
) -> ExitStack:
    """Acquire exclusive .runtime-worker.lock, retrying transient shared-probe contention."""
    lock_path = service_io.safe_path(directory, _round_worker.LOCK)
    accepted_path = service_io.safe_path(directory, _round_worker.ACCEPTED)
    deadline = time.monotonic() + timeout
    while True:
        stack = ExitStack()
        try:
            stack.enter_context(file_lock(lock_path))
            return stack
        except BlockingIOError:
            stack.close()
            if accepted_path.exists() or time.monotonic() >= deadline:
                raise
            time.sleep(interval)


def main() -> None:
    root, relative = Path(sys.argv[1]), sys.argv[2]
    directory = service_io.safe_path(root, relative)
    try:
        with _acquire_worker_lock(directory):
            _run_detached_attempt(root, directory, relative)
    except BlockingIOError:
        return


if __name__ == "__main__":
    main()
