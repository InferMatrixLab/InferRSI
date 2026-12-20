"""Bound Git work and reclaim its attempt-local scratch after supervisor loss."""

import json
import os
import shutil
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

from .launch_records import LaunchRecord, observe
from .local_process import _supervise

SCAN_PREFIX = ".static-scan-"
SEAL_PREFIX = ".runtime-seal-"
_LAUNCH = "launch.json"


def await_launch(scratch, deadline):
    """Never touch Git objects before the parent has recorded process-domain ownership."""
    if hasattr(signal, "setitimer") and os.getpgrp() == os.getpid():
        signal.signal(signal.SIGALRM, lambda *_: os.killpg(os.getpgrp(), signal.SIGKILL))
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.time()))
    while time.time() < deadline and scratch.is_dir():
        try:
            record = json.loads((scratch / _LAUNCH).read_bytes())
        except FileNotFoundError:
            return False
        if record["state"] == "launched" and record["pid"] == os.getpid():
            return True
        if record["state"] == "ended":
            break
        time.sleep(0.01)
    return False


def _windows_venv_base(argv):
    if os.name != "nt" or sys.prefix == sys.base_prefix or not argv or argv[0] != sys.executable:
        return None
    base = getattr(sys, "_base_executable", None)
    prefix, executable = Path(sys.prefix), Path(sys.executable)
    if (base and executable.parent == prefix / "Scripts"
            and Path(base) == Path(sys.base_prefix) / executable.name
            and os.path.isfile(prefix / "pyvenv.cfg") and os.path.isfile(base)):
        return base
    return None


def run(argv, cwd, scratch, deadline, *, cancellation=None):
    environment = dict(os.environ)
    if base := _windows_venv_base(argv):
        # Bypass the venv redirector's extra PID while retaining the child's venv.
        argv = [base, *argv[1:]]
        environment["__PYVENV_LAUNCHER__"] = sys.executable
    launch = LaunchRecord(scratch / _LAUNCH, argv)
    return _supervise(
        argv, cwd, environment, scratch / "result.txt", scratch / "stderr.log",
        time.monotonic() + max(0, deadline - time.time()),
        launch=launch, cancellation=cancellation,
    )


def _only_exited_linux_members(group):
    # PID 1 does not always reap killed children promptly. Zombies cannot use scratch.
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if fields[2] == str(group) and fields[0] not in ("Z", "X"):
                return False
    return True


def _safe_to_reap(work):
    path = work / _LAUNCH
    if path.is_symlink():
        return False
    if not path.exists():
        return True  # The worker cannot start without a durable launch record.
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        return False
    if record.get("state") == "intent" or (
        record.get("state") == "ended" and record.get("pid") is None
        and record.get("started_at") is None and record.get("spawned") is not True
    ):
        return True  # The caller holds the supervisor lock, so this cannot become launched.
    observed = observe(record)
    if observed in {"not_spawned", "recorded_empty", "observed_empty"}:
        return True
    if observed == "live":
        return _only_exited_linux_members(record["process_group_id"])
    if (os.name == "posix" and sys.platform != "linux" and record.get("platform") == sys.platform
            and type(record.get("pid")) is int and record["pid"] > 0
            and record.get("process_group_id") == record["pid"]):
        try:
            os.killpg(record["pid"], 0)
        except ProcessLookupError:
            return True
    return False


def _reap(work):
    try:
        if not work.is_symlink() and work.is_dir() and _safe_to_reap(work):
            shutil.rmtree(work)
    except (OSError, ValueError, IndexError):
        pass  # Leave evidence and objects in place when the process domain is unobservable.


def reap(attempt, prefix):
    for work in attempt.glob(prefix + "*"):
        _reap(work)


@contextmanager
def scratch(attempt, prefix):
    """Use an isolated work tree. The caller must hold its attempt's supervisor lock."""
    reap(attempt, prefix)
    work = Path(mkdtemp(prefix=prefix, dir=attempt))
    try:
        yield work
    finally:
        reap(attempt, prefix)
