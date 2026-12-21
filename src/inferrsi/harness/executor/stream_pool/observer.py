"""Linux host replay with a read-only probe and an external syscall observer.

Only the task interpreter, vetted sources and an inert session copy are
mounted. A separate process observes the entire worker tree. The observation
pipe has one writer. Its reverse channel carries control and model feedback.
"""

import ast
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from ...records.artifact_primitives import sha256

# Audit actual file opens, metadata mutations and lease transport attempts.
_ACCESS = (
    "open,openat,openat2,creat,execve,connect,truncate,unlink,unlinkat,rename,renameat,"
    "renameat2,link,linkat,symlink,symlinkat,chmod,fchmodat,mkdir,mkdirat,rmdir,mknod,mknodat,"
    "utime,utimes,futimesat,utimensat,fchmod,ftruncate,chown,lchown,fchown,fchownat,"
    "setxattr,lsetxattr,fsetxattr,removexattr,lremovexattr,fremovexattr,chdir,fchdir,execveat"
)
_DEVICE = re.compile(r'/dev/(?!null$|zero$|random$|urandom$|shm(?:/|$)|tty$|fd/|pts/)')
_LEASE = """\
import socket
with socket.socket(socket.AF_UNIX) as client:
    client.connect("/lease/request")
    client.sendall(b"acquire synthetic")
    if client.recv(64) != b"denied":
        raise SystemExit(1)
"""
_CONTROL = """\
import errno, os, sys
try:
    os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT)
except OSError as exc:
    if exc.errno == errno.EROFS:
        sys.exit(0)
sys.exit(1)
"""


def _snapshot(root):
    return {str(p.relative_to(root)): (p.lstat().st_mode, sha256(p) if p.is_file() else None)
            for p in (root, *root.rglob("*"))}


class AuditFailure(ValueError):
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


class _DenyLease:
    """Count requests outside the worker and acknowledge only denials."""

    def __init__(self, directory):
        self.requests = 0
        self.denied = 0
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(str(directory / "request"))
        self.listener.listen()
        self.listener.settimeout(0.1)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._serve)

    def _serve(self):
        while not self.stopped.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue
            self.requests += 1
            with conn:
                conn.settimeout(1)
                try:
                    if conn.recv(64) == b"acquire synthetic":
                        conn.sendall(b"denied")
                        self.denied += 1
                except OSError:
                    continue

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopped.set()
        self.thread.join()
        self.listener.close()


def _paths(call, args):
    """Interpret strace -y directory descriptors in the worker's mount namespace."""
    if call == "connect":
        match = re.search(r'sun_path="([^"]*)"', args)
        if match and not match[1].startswith("/"):
            raise ValueError("Unresolved lease transport path")
        return [match[1]] if match else []
    if call == "utimensat" and ", NULL," in args:
        descriptor = re.match(r'^-?\d+<(/[^>]*)>, NULL,', args)
        if descriptor:
            return [descriptor[1]]
    if call in {"ftruncate", "fchmod", "fchown", "fsetxattr", "fremovexattr", "fchdir"}:
        return re.findall(r'^-?\d+<(/[^>]*)>', args)
    paths = []
    for item in re.finditer(r'(?:(?:AT_FDCWD|-?\d+)(?:<([^>]*)>)?, )?("(?:\\.|[^"\\])*")', args):
        if args[item.end():].startswith("..."):
            raise ValueError("Truncated audit path")
        try:
            value = ast.literal_eval(item[2])
        except SyntaxError as error:
            raise ValueError("Invalid audit path encoding") from error
        base = item[1]
        if not value.startswith("/"):
            if not base or not base.startswith("/"):
                raise ValueError("Unresolved relative audit path")
            value = os.path.join(base, value)
        paths.append("/" + os.path.normpath(value).lstrip("/"))
        if call not in {"rename", "renameat", "renameat2", "link", "linkat",
                        "symlink", "symlinkat"}:
            break
    if not paths:
        raise ValueError("Missing audit path")
    return paths


def _calls(lines):
    pending = {}
    for line in lines:
        pid, _, data = line.strip().partition(" ")
        data = data.lstrip()
        if data.endswith("<unfinished ...>"):
            pending[pid] = data.removesuffix("<unfinished ...>")
            continue
        if data.startswith("<... "):
            if pid not in pending or " resumed>" not in data:
                raise ValueError("Unmatched syscall continuation")
            data = pending.pop(pid) + data.partition(" resumed>")[2]
        yield pid, data
    if pending:
        raise ValueError("Incomplete syscall trace")


def _audit(trace, control, events=None):
    if events is None:
        events = {"devices": 0, "leases": 0, "session_writes": 0}
    opened = set()
    worker = None
    exited = set()
    with trace.open(encoding="utf-8") as lines:
        for pid, line in _calls(lines):
            if not worker and line.startswith('execve("/env/bin/python"') and line.endswith("= 0"):
                worker = pid
            if not worker:
                continue
            if line.startswith("+++ exited with "):
                exited.add(pid)
                continue
            if line.startswith("--- "):
                continue
            call, sep, args = line.partition("(")
            if not sep or " = " not in line:
                raise ValueError("Unrecognized syscall record")
            paths = _paths(call, args)
            if any(_DEVICE.match(path) for path in paths):
                events["devices"] += 1
            if any(path == "/lease" or path.startswith("/lease/") for path in paths):
                events["leases"] += 1
            read = (call in {"open", "openat", "openat2"} and "O_RDONLY" in args
                    and not re.search(r"O_CREAT|O_TRUNC|O_APPEND|O_RDWR|O_WRONLY", args))
            if not read and any(p == "/session" or p.startswith("/session/") for p in paths):
                events["session_writes"] += 1
            if read and re.search(r" = \d+", line):
                opened.update(p for p in paths if p.startswith("/source/") or p == "/adapter.py")
    if worker not in exited or events != {key: int(key == control) for key in events}:
        raise ValueError(f"Unexpected or incomplete syscall audit: {events}")
    return events, opened


class Channel:
    """Bound event size independently of the scheduler and reject duplicate JSON keys."""

    def __init__(self, process):
        self.process = process

    def send(self, value):
        self.process.stdin.write(json.dumps(value, allow_nan=False).encode() + b"\n")
        self.process.stdin.flush()

    def receive(self):
        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Duplicate observation key")
            return result

        line = self.process.stdout.readline(65536)
        if not line.endswith(b"\n"):
            raise ValueError("Incomplete probe record")
        value = json.loads(line, object_pairs_hook=unique)
        if not isinstance(value, dict):
            raise ValueError("Expected an observation object")
        return value


def _run(mounts, session, timeout, converse, control=None, settings=None):
    if sys.platform != "linux":
        raise ValueError("Host observation requires Linux")
    roots = [session, *mounts.values()]
    before = [_snapshot(path) for path in roots]
    with tempfile.TemporaryDirectory() as name:
        trace = Path(name) / "audit"
        lease_dir = Path(name) / "lease"
        lease_dir.mkdir()
        args = [
            "strace", "-f", "-q", "-y", "--seccomp-bpf", "-s", "4096", "-e", "trace=" + _ACCESS,
            "-o", str(trace), "bwrap", "--unshare-all", "--die-with-parent", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--ro-bind", str(session), "/session", "--ro-bind", str(lease_dir), "/lease",
        ]
        for target, path in mounts.items():
            args.extend(["--ro-bind", str(path), target])
        for key, value in {
            "HOME": "/tmp", "PATH": "/env/bin:/usr/bin", "PYTHONPATH": "/source",
            "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", **(settings or {}),
        }.items():
            args.extend(["--setenv", key, value])
        args.extend(["--chdir", "/", "--remount-ro", "/", "/env/bin/python", "-B"])
        if control == "leases":
            args.extend(["-c", _LEASE])
        elif control == "session_writes":
            args.extend(["-c", _CONTROL, "/session/marker"])
        else:
            args.append("/adapter.py")
        evidence = {"devices": 0, "leases": 0, "session_writes": 0}
        receipt = {"events": evidence, "complete": False, "unchanged": False,
                   "returncode": None, "timed_out": False}
        endpoint = None
        try:
            with _DenyLease(lease_dir) as endpoint:
                try:
                    result = _invoke(args, timeout, converse, receipt)
                except Exception as error:
                    receipt["worker_error"] = type(error).__name__
                    raise
                finally:
                    try:
                        _, opened = _audit(trace, control, evidence)
                        receipt["complete"] = True
                    finally:
                        receipt["unchanged"] = before == [_snapshot(path) for path in roots]
            if not receipt["unchanged"]:
                raise ValueError("Read-only input changed")
            if endpoint.requests != endpoint.denied or endpoint.denied != int(control == "leases"):
                raise ValueError("Missing independent lease receipt")
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise AuditFailure(str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
                               receipt) from exc
        finally:
            if endpoint is not None:
                receipt.update(lease_calls=endpoint.requests, denied=endpoint.denied)
        return result, receipt, opened


def _invoke(args, timeout, converse, receipt):
    with subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        start_new_session=True, env={"PATH": os.environ["PATH"]},
    ) as process:
        def terminate():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        def expire():
            receipt["timed_out"] = True
            terminate()

        timer = threading.Timer(timeout, expire)
        timer.start()
        try:
            result = converse(Channel(process)) if converse else None
            process.stdin.close()
            if process.stdout.read(1) or process.wait() != 0:
                raise ValueError("Unexpected probe termination or trailing evidence")
        finally:
            timer.cancel()
            timer.join()
            terminate()
            receipt["returncode"] = process.wait()
    return result


def controls(environment, session, timeout):
    """Require distinct evidence for a denied lease and a denied session mutation."""
    return {key: _run({"/env": environment}, session, timeout, None, key)[1]
            for key in ("leases", "session_writes")}


def observe(environment, session, source, adapter, model, timeout, converse, files, settings):
    mounts = {"/env": environment, "/source": source, "/adapter.py": adapter, "/model": model}
    result, audit, opened = _run(mounts, session, timeout, converse, settings=settings)
    expected = {"/adapter.py", *("/source/" + name for name in files)}
    if not expected <= opened:
        raise AuditFailure("Missing independent source-open evidence", audit)
    return {"observations": result, "audit": audit, "opened": sorted(expected)}
