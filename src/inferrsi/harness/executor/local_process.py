import errno
import math
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..records.atomic_json import atomic_write_json

# H local process control domain (moved from infra in H02): one command inside its
# Windows Job or POSIX process group, deadline and cancellation, and tree cleanup.
# Benchmark or quality results are never interpreted here.

# Cancellation handles are polled at this interval; without one, wait is unchanged.
_POLL_SECONDS = 0.05
# Bound for confirming that a terminated process domain holds no live member.
_DRAIN_SECONDS = 10.0


class _Cancelled(Exception):
    """The caller's cancellation handle was set while the command ran."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _WindowsJob:
    """A native Job Object owns descendants; taskkill may lack sandbox privileges."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_uint64)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IOCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class Accounting(ctypes.Structure):
            # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION; ActiveProcesses counts live members.
            _fields_ = [
                ("TotalUserTime", ctypes.c_int64),
                ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64),
                ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD),
            ]

        self.ctypes = ctypes
        self._accounting = Accounting
        # None until close(): True when the Job was confirmed empty before its handle closed.
        self.emptied: bool | None = None
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.kernel.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        self.kernel.QueryInformationJobObject.restype = wintypes.BOOL
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.TerminateJobObject.restype = wintypes.BOOL
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(
            self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            failure = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise failure

    def attach(self, process: subprocess.Popen) -> None:
        process_handle = getattr(process, "_handle", None)
        if process_handle is None:
            raise OSError("Windows subprocess handle unavailable for Job Object supervision")
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process_handle)):
            raise self.ctypes.WinError(self.ctypes.get_last_error())

    def _active_processes(self) -> int | None:
        info = self._accounting()
        if not self.kernel.QueryInformationJobObject(
            self.handle, 1, self.ctypes.byref(info), self.ctypes.sizeof(info), None
        ):
            return None
        return info.ActiveProcesses

    def _drain(self, drain_seconds: float | None = None) -> bool | None:
        """Terminate remaining members until the Job holds none; None when unobservable."""
        bound = _DRAIN_SECONDS if drain_seconds is None else drain_seconds
        deadline = time.monotonic() + bound
        while True:
            active = self._active_processes()
            if active is None:
                return None
            if active == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            # Exit code 0 is what kill-on-close gives members (measured), so legacy
            # timeout records keep their returncode; kill-on-close stays the backstop.
            if not self.kernel.TerminateJobObject(self.handle, 0):
                return None
            time.sleep(_POLL_SECONDS)

    def close(self, *, drain_seconds: float | None = None) -> None:
        if self.handle:
            self.emptied = self._drain(drain_seconds)
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _stop_tree(
    process: subprocess.Popen,
    windows_job: _WindowsJob | None = None,
    *,
    drain_seconds: float | None = None,
) -> dict[int, str] | None:
    """Best-effort tree stop. A leader still alive after the drain bound does not raise.

    Returns the POSIX group membership observed once the kill has landed and before
    this process reaped the orphans it inherited, so a receipt records what the group
    still held, and the refusal name when the group could not be signalled. ``None``
    members on Windows, where the Job Object is the proof instead.
    """
    bound = _DRAIN_SECONDS if drain_seconds is None else drain_seconds
    refused = None
    if windows_job is not None:
        windows_job.close(drain_seconds=bound)
    elif os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            # macOS returns EPERM while the group's only member is the unreaped leader.
            refused = errno.errorcode.get(error.errno, str(error.errno))
    try:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=bound)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        # The caller records domain_empty from the Job or process group, not by exception.
        pass
    if windows_job is not None:
        return None, refused
    members = _group_members(process.pid)
    if members:
        _reap_own_zombies(members, (process.pid,))
    return members, refused


def _group_members(group: int) -> dict[int, str] | None:
    """Return ``{pid: state}`` for every process still in a POSIX group.

    ``None`` means the group cannot be inspected (``/proc`` is absent), which
    keeps the caller on the signal-only proof. A zombie is still a group
    member: ``killpg(group, 0)`` succeeds while one remains, because the
    kernel keeps the entry until the parent reaps it.
    """
    try:
        entries = os.listdir("/proc")
    except (AttributeError, OSError):
        return None
    members: dict[int, str] = {}
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as handle:
                stat = handle.read()
        except OSError:
            continue
        try:
            _pid, rest = stat.split("(", 1)
            _comm, rest = rest.rsplit(")", 1)
            fields = rest.split()
            state, pgrp = fields[0], int(fields[2])
        except (ValueError, IndexError):
            continue
        if pgrp == group:
            members[int(name)] = state
    return members


def _reap_own_zombies(members: dict[int, str], tracked: tuple[int, ...] = ()) -> None:
    """Reap the dead group members this process inherited as orphans.

    A supervisor that is the container's PID 1 inherits every killed
    descendant. It owns no ``Popen`` handle for them, so nothing reaps them
    and they stay in the group as zombies forever, which keeps
    ``killpg(group, 0)`` succeeding. Only a zombie whose parent is this
    process and whose pid is not in ``tracked`` is reaped: ``tracked`` names
    the pids this process still holds a ``Popen`` handle for, because
    ``waitpid`` on one of them consumes the exit status the handle reports
    later as ``returncode = 0``. ``_stop_tree`` passes the group leader it
    owns, including when its own ``wait`` timed out and the handle still has
    to read the status; a caller that owns another handle in the same group
    passes that pid too.
    """
    held = set(tracked)
    for pid, state in members.items():
        if state != "Z" or pid == os.getpid() or pid in held:
            continue
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as handle:
                parent = int(handle.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if parent != os.getpid():
            continue
        try:
            os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            continue


def _group_empty(group: int, *, drain_seconds: float | None = None) -> bool | None:
    """Confirm a POSIX process group has no live member left; None when unobservable.

    A killed member that nobody reaped stays in the group as a zombie. It
    holds no device, no memory and no descriptor, so it does not occupy the
    domain; a member in any other state does.
    """
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return None
    bound = _DRAIN_SECONDS if drain_seconds is None else drain_seconds
    deadline = time.monotonic() + bound
    while True:
        try:
            killpg(group, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return None
        members = _group_members(group)
        if members and all(state == "Z" for state in members.values()):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_SECONDS)


def _wait(process: subprocess.Popen, deadline: float, cancellation) -> None:
    """Wait until exit; TimeoutExpired at the deadline, _Cancelled once the handle is set."""
    if cancellation is None:
        process.wait(timeout=max(0.001, deadline - time.monotonic()))
        return
    while True:
        if cancellation.is_set():
            raise _Cancelled
        remaining = deadline - time.monotonic()
        try:
            process.wait(timeout=max(0.001, min(remaining, _POLL_SECONDS)))
            return
        except subprocess.TimeoutExpired:
            if remaining <= _POLL_SECONDS:
                raise


def _normalize_drain_seconds(drain_seconds: float | None) -> float | None:
    if drain_seconds is None:
        return None
    if isinstance(drain_seconds, bool) or not isinstance(drain_seconds, (int, float)):
        raise ValueError(f"drain_seconds must be a finite positive number, got {drain_seconds!r}")
    try:
        bound = float(drain_seconds)
    except OverflowError as exc:
        raise ValueError(
            f"drain_seconds must be a finite positive number, got {drain_seconds!r}"
        ) from exc
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError(f"drain_seconds must be a finite positive number, got {drain_seconds!r}")
    return bound


def _launch_argv(argv, environment):
    """Load the isolation launcher only for commands with a private evidence directory."""
    if not environment or "INFERRSI_S4_PRIVATE" not in environment:
        return argv
    from ._private import command_prefix

    return [*command_prefix(environment), *argv]


@contextmanager
def supervised_service(
    argv,
    cwd,
    environment,
    directory,
    owner,
    *,
    on_launch_rejected=None,
    drain_seconds: float | None = None,
):
    """Own a foreground service and retain positive proof when its exec is rejected."""
    bound = _normalize_drain_seconds(drain_seconds)
    directory.mkdir(parents=True)
    receipt = {**owner, "argv": argv, "cwd": str(cwd), "pid": None,
               "process_group_id": None, "started_at": None, "ended_at": None,
               "domain_empty": None, "returncode": None, "termination_signal_refused": None}
    path = directory / "owner.json"
    atomic_write_json(path, receipt)
    process, job, launch_rejected = None, None, False
    try:
        if os.name == "nt":
            job = _WindowsJob()
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                   else {"start_new_session": True})
        with (directory / "stdout.log").open("wb") as stdout, (
            directory / "stderr.log"
        ).open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    _launch_argv(argv, environment), cwd=cwd, env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout, stderr=stderr, shell=False, **options,
                )
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                # Popen reports these exec failures before a service can start.
                launch_rejected = True
                raise
            if job is not None:
                job.attach(process)
            receipt.update(pid=process.pid, started_at=_utc_now(),
                           process_group_id=process.pid if os.name != "nt" else None)
            atomic_write_json(path, receipt)
            yield process, receipt
    finally:
        if process is not None:
            members, refused = _stop_tree(process, job, drain_seconds=bound)
            receipt.update(
                returncode=process.poll(),
                ended_at=_utc_now(),
                domain_empty=(
                    job.emptied if job else _group_empty(process.pid, drain_seconds=bound)
                ),
                domain_members=members,
                termination_signal_refused=refused,
            )
        elif job is not None:
            job.close(drain_seconds=bound)
        if launch_rejected:
            receipt.update(launch_status="not_spawned", ended_at=_utc_now(), domain_empty=True)
        atomic_write_json(path, receipt)
        if launch_rejected and on_launch_rejected is not None:
            on_launch_rejected()


def _supervise(
    argv: list[str],
    cwd: Path,
    environment: dict,
    stdout_path: Path,
    stderr_path: Path,
    deadline: float,
    *,
    cancellation=None,
    step_limited: bool = False,
    launch=None,
    before_spawn=None,
) -> dict:
    """Run one command inside its own process domain and return the observed facts.

    ``deadline`` is a ``time.monotonic()`` value. ``step_limited`` identifies a
    per-step bound for the pre-launch timeout diagnostic. ``cancellation`` is an optional
    handle with ``is_set()``. ``status`` keeps the legacy vocabulary: completed, failed, timeout,
    cancelled or error. ``domain_empty`` is True only when the Job or process group was
    confirmed to hold no live member after cleanup.
    """
    run = {
        "status": "pending",
        "returncode": None,
        "pid": None,
        "process_group_id": None,
        "error": None,
        "started_at": None,
        "ended_at": None,
        "process_seconds": None,
        "termination_requested": False,
        "cancellation_source": None,
        "cancellation_requested_at": None,
        "domain_empty": None,
        "termination_signal_refused": None,
        "elapsed_seconds": None,
    }
    started, process, windows_job, attached, launched = time.monotonic(), None, None, False, None

    def stop_tree():
        _, refused = _stop_tree(process, windows_job)
        if refused is not None:
            run["termination_signal_refused"] = refused
    spawned = False
    timeout_before_launch = ("step timeout expired before command start" if step_limited
                             else "whole-run deadline exhausted before command start")
    try:
        remaining = deadline - started
        if remaining <= 0:
            run.update(status="timeout", error=timeout_before_launch)
        else:
            options = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            if os.name == "nt":
                windows_job = _WindowsJob()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                if cancellation is not None and cancellation.is_set():
                    run.update(status="cancelled", error="cancellation requested",
                               cancellation_requested_at=_utc_now(), cancellation_source="caller")
                    return run
                if time.monotonic() >= deadline:
                    run.update(status="timeout", error=timeout_before_launch)
                    return run
                if before_spawn is not None:
                    before_spawn()
                spawned = None
                process = subprocess.Popen(
                    _launch_argv(argv, environment),
                    cwd=cwd,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    shell=False,
                    **options,
                )
                spawned = True
                launched = time.monotonic()
                run["started_at"] = _utc_now()
                run["pid"] = process.pid
                run["process_group_id"] = process.pid if os.name != "nt" else None
                if windows_job is not None:
                    windows_job.attach(process)
                attached = True
                if launch is not None:
                    launch.launched(run)
                try:
                    _wait(process, deadline, cancellation)
                    run.update(
                        status="completed" if process.returncode == 0 else "failed",
                        returncode=process.returncode,
                    )
                except subprocess.TimeoutExpired:
                    run["termination_requested"] = True
                    stop_tree()
                    run.update(
                        status="timeout",
                        returncode=process.returncode,
                        error="whole-run deadline exceeded",
                    )
                except (KeyboardInterrupt, _Cancelled) as exc:
                    run.update(
                        termination_requested=True,
                        cancellation_requested_at=_utc_now(),
                        cancellation_source=(
                            "caller" if isinstance(exc, _Cancelled) else "keyboard_interrupt"
                        ),
                    )
                    stop_tree()
                    run.update(
                        status="cancelled",
                        returncode=process.returncode,
                        error=(
                            "cancellation requested"
                            if isinstance(exc, _Cancelled)
                            else "interrupted by user"
                        ),
                    )
    except (OSError, subprocess.SubprocessError) as exc:
        if process is None and isinstance(exc, (FileNotFoundError, PermissionError)):
            # A rejected executable or working directory never runs the command.
            spawned = False
        if process is not None and process.poll() is None:
            run["termination_requested"] = True
            stop_tree()
        run.update(status="error", error=str(exc))
    finally:
        if windows_job is not None:
            windows_job.close()
        if process is not None and os.name != "nt":
            try:
                stop_tree()
            except (OSError, subprocess.SubprocessError):
                pass
        if process is not None:
            # A process that never joined its domain leaves that domain unconfirmed.
            if attached:
                run["domain_empty"] = (
                    windows_job.emptied if windows_job is not None else _group_empty(process.pid)
                )
            run["ended_at"] = _utc_now()
            if launched is not None:
                run["process_seconds"] = time.monotonic() - launched
        run["elapsed_seconds"] = time.monotonic() - started
        if launch is not None:
            launch.ended(run, spawned)
    return run


def run_device_allocation(child, cwd, work, deadline, *, scheduler_prefix, cancellation):
    """Run one private device probe under the operator's single-device scheduler."""
    prefix = scheduler_prefix or ["gpu", "run", "--gpus", "1", "--"]
    environment = dict(os.environ)
    for selector in ("ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        environment.pop(selector, None)
    for name in ("CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                 "ASCEND_CACHE_PATH"):
        cache = work / name
        cache.mkdir()
        environment[name] = str(cache)
    return _supervise(
        [*prefix, *child], cwd, environment, work / "stdout.log", work / "stderr.log",
        deadline, cancellation=cancellation,
    )


def execute_command(command: tuple[str, ...], cwd: Path, trial_dir: Path, deadline: float, *,
                    environment: dict | None = None, include_cleanup: bool = False,
                    record_launch=None, cancellation=None, before_spawn=None) -> dict:
    """Execute argv under a whole-run deadline, optionally recording the expanded command."""
    trial_dir.mkdir(parents=True)
    result_path = trial_dir / "result.json"
    argv = [arg.replace("{result}", str(result_path)) for arg in command]
    record = {
        "status": "pending",
        "argv": argv,
        "cwd": str(cwd),
        "returncode": None,
        "result_path": str(result_path),
        "stdout_path": str(trial_dir / "stdout.log"),
        "stderr_path": str(trial_dir / "stderr.log"),
        "metric": None,
        "metric_error": None,
    }
    environment = os.environ.copy() if environment is None else environment.copy()
    environment["INFERRSI_RESULT_PATH"] = str(result_path)
    options = {"launch": record_launch(argv)} if record_launch is not None else {}
    if before_spawn is not None:
        options["before_spawn"] = before_spawn
    run = _supervise(
        argv, cwd, environment, trial_dir / "stdout.log", trial_dir / "stderr.log", deadline,
        cancellation=cancellation, **options,
    )
    # Same keys, order and values as the record built before H02.
    record.update(status=run["status"], returncode=run["returncode"])
    if run["pid"] is not None:
        record["pid"] = run["pid"]
        record["process_group_id"] = run["process_group_id"]
    if run["error"] is not None:
        record["error"] = run["error"]
    record["elapsed_seconds"] = run["elapsed_seconds"]
    if include_cleanup:
        record.update(cleanup_verified=(run["domain_empty"] if run["pid"] is not None else True),
                      termination_requested=run["termination_requested"],
                      termination_signal_refused=run["termination_signal_refused"],
                      process_exited=run["returncode"] is not None,
                      process_started_at=run["started_at"], process_ended_at=run["ended_at"])
    return record
