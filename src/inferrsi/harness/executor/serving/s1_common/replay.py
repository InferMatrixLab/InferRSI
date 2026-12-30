"""Bounded RPC for isolated CPU-only scheduler and graph analysis workers."""

import json
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from ....records import service_io as io
from ... import artifact_sandbox
from ...local_process import _stop_tree
from ._screening_window import window_ms

_MAX_LINE = 65536


class WindowError(ValueError):
    def __init__(self, side, reason):
        super().__init__(reason)
        self.side = side
        self.reason = reason


@dataclass
class Window:
    parent_ms: float
    candidate_ms: float
    batches: list
    parent_events: list
    candidate_events: list


def window(spec, table, candidate, *, parent=None, parent_table=None, parent_ms=None, deadline):
    def measure(side, directory, costs):
        try:
            if directory is None:
                batches = spec["parent_batches"]
            else:
                path = io.safe_path(directory, spec["entry"])
                source = artifact_sandbox.read_regular(path, _MAX_LINE)
                args = [spec["requests"], costs]
                if len(json.dumps(args).encode()) > _MAX_LINE:
                    raise WindowError(side, "request_too_large")
                batches, = artifact_sandbox.replay(source, [args], deadline=deadline, diagnose=True)
        except artifact_sandbox.SandboxUnavailable as exc:
            raise WindowError(side, "cpu_isolation_unavailable") from exc
        except artifact_sandbox.ReplayFailure as exc:
            raise WindowError(side, str(exc)) from exc
        except WindowError:
            raise
        except (OSError, ValueError) as exc:
            raise WindowError(side, "unavailable_input") from exc
        if not isinstance(batches, list):
            raise WindowError(side, "missing_decisions")
        events = []
        try:
            ms = window_ms(spec, costs, batches, timeline=events)
        except ValueError as exc:
            raise WindowError(side, "invalid_decisions") from exc
        if ms is None:
            raise WindowError(side, "uncovered_window")
        return ms, batches, events

    current, batches, events = measure("candidate", candidate, table)
    previous_events = []
    if parent_ms is None:
        costs = table if parent_table is None else parent_table
        parent_ms, _, previous_events = measure("parent", parent, costs)
    if not io.positive_number(parent_ms):
        raise WindowError("parent", "uncovered_window")
    return Window(parent_ms, current, batches, previous_events, events)


class DriverError(ValueError):
    """The submitted policy, dependency profile or step protocol is incompatible."""

    def __init__(self):
        super().__init__("driver_incompatible")


def dependency_tree(directory, packages=()):
    """Only the trusted plan can select a dedicated read-only dependency tree."""
    if not isinstance(directory, str):
        raise DriverError
    path = Path(directory)
    if (
        not path.is_absolute()
        or not path.name
        or path == Path.home()
        or ".." in path.parts
        or "\x00" in str(path)
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise DriverError
    for pkg in packages:
        init = path / pkg / "__init__.py"
        if init.parent.is_symlink() or init.is_symlink() or not init.is_file():
            raise DriverError
    return path


def _command(work, site):
    command = artifact_sandbox.sandbox_command(work)
    if site is None:
        return command
    # Only this profile adds an explicit dependency tree. The CPU sees no host devices.
    env = dict(
        HOME="/tmp",
        USER="sandbox",
        TMPDIR="/tmp",
        # The V1 registry launches its own interpreter to inspect the model class.
        PYTHONPATH="/deps",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VLLM_PLUGINS="",
        VLLM_LOGGING_LEVEL="ERROR",
    )
    mounts = ["--ro-bind", str(site), "/deps", "--size", str(64 << 20), "--tmpfs", "/tmp"]
    for key, value in env.items():
        mounts.extend(["--setenv", key, value])
    index = command.index("--remount-ro")
    command[index:index] = mounts
    return command


def _timeout(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


class _Endpoint:
    """One request and one bounded response at a time, under a single absolute deadline."""

    def __init__(self, work, channel):
        self.work = work
        self.channel = channel

    def send(self, message, deadline):
        raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        if len(raw) > _MAX_LINE:
            raise DriverError
        self.channel.settimeout(_timeout(deadline))
        self.channel.sendall(raw)

    def receive(self, deadline):
        data = bytearray()
        while len(data) < _MAX_LINE:
            self.channel.settimeout(_timeout(deadline))
            chunk = self.channel.recv(_MAX_LINE - len(data))
            if not chunk:
                break
            data.extend(chunk)
            if b"\n" in chunk:
                if not data.endswith(b"\n") or data.count(b"\n") != 1:
                    break
                return json.loads(data)
        raise DriverError

    def exchange(self, message, deadline):
        try:
            self.send(message, deadline)
            return self.receive(deadline)
        except TimeoutError:
            raise
        except (OSError, ValueError, RecursionError) as exc:
            raise DriverError from exc

    def ready(self, deadline):
        try:
            info = self.receive(deadline)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            raise DriverError from exc
        if not isinstance(info, dict) or info.get("ready") is not True:
            raise DriverError
        return info["import_seconds"]


@contextmanager
def endpoint(deadline, *, driver, site=None, shape=None, helpers=()):
    """Use a fresh namespace per endpoint. No candidate state survives the comparison."""
    with tempfile.TemporaryDirectory(prefix="s1-step-") as directory:
        work = Path(directory)
        runner = Path(__file__).with_name("_isolated_worker.py")
        (work / "runner.py").write_bytes(runner.read_bytes())
        (work / "driver.py").write_bytes(driver.read_bytes())
        for helper in helpers:
            (work / helper.name).write_bytes(helper.read_bytes())
        command = _command(work, site)
        _timeout(deadline)
        host, child = socket.socketpair()
        with host, child:
            try:
                process = subprocess.Popen(
                    command,
                    stdin=child,
                    stdout=child,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": "/usr/bin:/bin", "LANG": "C"},
                    start_new_session=True,
                )
            except OSError as exc:
                raise artifact_sandbox.SandboxUnavailable from exc
            child.close()
            try:
                worker = _Endpoint(work, host)
                try:
                    if worker.receive(deadline) != "isolated":
                        raise artifact_sandbox.SandboxUnavailable
                    worker.send(shape, deadline)
                except TimeoutError:
                    raise
                except (OSError, ValueError) as exc:
                    raise artifact_sandbox.SandboxUnavailable from exc
                yield worker
            finally:
                _stop_tree(process, drain_seconds=0.02)
