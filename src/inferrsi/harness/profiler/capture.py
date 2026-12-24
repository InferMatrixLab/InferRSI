"""Bounded acquisition of one diagnostic workload on an already owned service."""

import fnmatch
import hashlib
import http.client
import io
import json
import math
import os
import stat
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from ..records import service_io
from ..records.atomic_json import atomic_write_json
from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion
from .decoders.archive import MAX_TRACES
from .plan import validate_trace_pattern

_DIRECTORY_DECODERS = (
    DecoderVersion.KINETO_DIRECTORY,
    DecoderVersion.TORCH_NPU_DIRECTORY,
    DecoderVersion.TORCH_NPU_DIRECTORY_V2,
)
DEFAULT_STOP_BUDGET_SECONDS = 15.0


class CaptureDriver(Protocol):
    def start(self): ...
    def stop(self, workload, finish) -> dict | None:
        """Stop acquisition. Return the declaration after handing bytes to the session."""
        ...


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("profile capture deadline expired")
    return seconds


def _safe_trace_subdirectory(base_dir: Path, relative: object) -> Path:
    target = service_io.safe_path(base_dir, relative)
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if resolved_target == resolved_base or not resolved_target.is_relative_to(resolved_base):
        raise ValueError("profiler trace directory must be a dedicated subdirectory")
    return target


def validate_trace_directory(base_dir: Path, relative: object, *, create: bool = False) -> Path:
    """Validate an owner-only, symlink-free trace subdirectory strictly under ``base_dir``."""
    target = _safe_trace_subdirectory(base_dir, relative)
    if target.is_symlink():
        raise ValueError("missing or symbolic profiler output directory")
    if create and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        _safe_trace_subdirectory(base_dir, relative)
        target.mkdir(mode=0o700, exist_ok=False)
        os.chmod(target, 0o700)
    if target.is_symlink() or not target.is_dir():
        raise ValueError("missing or symbolic profiler output directory")
    st = target.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError("missing or symbolic profiler output directory")
    if os.name == "posix":
        if st.st_uid != os.geteuid():
            raise ValueError("profiler trace directory must be owned by the controller user")
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise ValueError("profiler trace directory must have 0700 permissions")
    return target


def require_empty_trace_directory(trace_dir: Path) -> None:
    """Fail closed if any leftover file, subdirectory, or symlink exists in ``trace_dir``."""
    if trace_dir.is_symlink() or not trace_dir.is_dir():
        raise ValueError("missing or symbolic profiler output directory")
    for entry in trace_dir.iterdir():
        raise ValueError(f"profiler trace directory is not empty: {entry.name}")


def drain_trace_directory(
    base_dir: Path, relative: object, *, deadline: float | None = None
) -> int:
    """Remove all regular files and subdirectories inside ``trace_dir`` and verify emptiness."""
    if deadline is not None:
        remaining(deadline)
    trace_dir = validate_trace_directory(base_dir, relative, create=False)
    files: list[Path] = []
    dirs: list[Path] = []
    stack: list[Path] = [trace_dir]
    while stack:
        if deadline is not None:
            remaining(deadline)
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                if entry.is_symlink():
                    raise ValueError(f"symbolic profile output during drain: {entry.name}")
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(entry_path)
                    stack.append(entry_path)
                elif entry.is_file(follow_symlinks=False):
                    files.append(entry_path)
                else:
                    raise ValueError(f"unsupported special file in trace directory: {entry.name}")
    for path in files:
        if deadline is not None:
            remaining(deadline)
        st = path.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"symbolic or non-regular profile output during drain: {path.name}")
        path.unlink()
    for directory in reversed(dirs):
        if deadline is not None:
            remaining(deadline)
        st = directory.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"symbolic or non-directory entry during drain: {directory.name}")
        directory.rmdir()
    validate_trace_directory(base_dir, relative, create=False)
    remaining_entries = sum(1 for _ in trace_dir.iterdir())
    if remaining_entries != 0:
        raise ValueError("profiler trace directory was not completely drained")
    return remaining_entries


def collect_traces(directory, limit, *, archive, pattern=None):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("missing or symbolic profiler output directory")
    if pattern is not None:
        validate_trace_pattern(pattern)
    traces = []
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("symbolic profile output")
        if path.name.endswith((".json", ".json.gz")) and (
            pattern is None or fnmatch.fnmatchcase(path.name, pattern)
        ):
            traces.append(path)
            if len(traces) > MAX_TRACES:
                raise ValueError("profile trace file count exceeds limit")
    if not traces or (not archive and len(traces) != 1):
        raise ValueError("unexpected trace file count for the frozen decoder")
    if not archive:
        raw = read_regular(traces[0], limit)
    else:
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as bundle:
            for path in sorted(traces):
                name = path.relative_to(directory).as_posix()
                data = read_regular(
                    service_io.safe_path(directory, name), max(0, limit - output.tell())
                )
                if not data or output.tell() + len(data) > limit:
                    raise ValueError("profile exceeds the frozen raw limit")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                bundle.addfile(member, io.BytesIO(data))
        raw = output.getvalue()
    if not 0 < len(raw) <= limit:
        raise ValueError("profile exceeds the frozen raw limit")
    return raw


class HttpCapture:
    def __init__(self, plan, ready, directory, deadline):
        connection = ready.get("profiler", {})
        endpoint = urlsplit(connection.get("endpoint", ""))
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in ("127.0.0.1", "::1", "localhost")
            or not endpoint.port
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
            or endpoint.path not in ("", "/")
        ):
            raise ValueError("ready receipt must bind a local profiler endpoint")
        if connection.get("options", {}) != plan.options:
            raise ValueError("ready profiler settings differ from frozen options")
        self.endpoint = endpoint
        self.directory = service_io.safe_path(directory, connection.get("trace_directory"))
        self.plan = plan
        self.deadline = deadline
        self.headers = {"Content-Type": "application/json"}

    def post(self, path):
        connection = http.client.HTTPConnection(
            self.endpoint.hostname, self.endpoint.port, timeout=remaining(self.deadline)
        )
        try:
            connection.request("POST", path, body=b"{}", headers=self.headers)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise ValueError(f"{path} returned HTTP {response.status}")
            if len(response.read(65537)) > 65536:
                raise ValueError("oversized profiler endpoint reply")
        finally:
            connection.close()

    def start(self):
        if any(self.directory.rglob("*.json")) or any(self.directory.rglob("*.json.gz")):
            raise ValueError("profiler trace directory already contains evidence")
        self.post("/start_profile")

    def stop(self, workload, finish):
        self.post("/stop_profile")
        if workload is not None:
            raw = collect_traces(
                self.directory,
                self.plan.limit,
                archive=self.plan.decoder in _DIRECTORY_DECODERS,
                pattern=self.plan.trace_pattern,
            )
            return finish(raw)


class UdsProfileController(Protocol):
    directory: Path

    def profile_start(
        self, stage_id: str, deadline: float, *, trace_directory: str | None = None
    ) -> dict: ...

    def profile_stop(self, stage_id: str, deadline: float) -> dict: ...

    def profile_drain(self, stage_id: str, deadline: float) -> dict: ...


class UdsProfileCapture:
    """Capture driver routing profiler control over the Box controller UDS."""

    def __init__(
        self,
        plan,
        ready,
        controller: UdsProfileController,
        deadline: float,
        *,
        stop_budget: float = DEFAULT_STOP_BUDGET_SECONDS,
    ):
        connection = ready.get("profiler", {}) if isinstance(ready, dict) else {}
        if connection is None:
            connection = {}
        if not isinstance(connection, dict):
            raise ValueError("ready profiler metadata must be a JSON object")
        if connection.get("options", {}) != plan.options:
            raise ValueError("ready profiler settings differ from frozen options")
        trace_directory = connection.get("trace_directory")
        if trace_directory is not None:
            _safe_trace_subdirectory(controller.directory, trace_directory)
        if (
            isinstance(stop_budget, bool)
            or not isinstance(stop_budget, (int, float))
            or not math.isfinite(float(stop_budget))
            or float(stop_budget) <= 0
        ):
            raise ValueError("profiler stop_budget must be a positive finite number")
        self.plan = plan
        self.controller = controller
        self.deadline = deadline
        self.stop_budget = float(stop_budget)
        self.requested_trace_directory = trace_directory
        self._bound_trace_rel: str | None = None
        self.directory: Path | None = None
        self.stage_id: str | None = None
        self._started = False
        self.cleanup_verified = False

    def bind_stage(self, stage_id: str) -> None:
        if not isinstance(stage_id, str) or not stage_id:
            raise ValueError("profiler capture requires a non-empty stage_id")
        self.stage_id = stage_id

    def start(self) -> None:
        if not self.stage_id:
            raise ValueError("profiler capture requires an active profile-active stage")
        remaining(self.deadline)
        reply = self.controller.profile_start(
            self.stage_id,
            self.deadline,
            trace_directory=self.requested_trace_directory,
        )
        if not isinstance(reply, dict):
            raise ValueError("invalid profiler start receipt")
        trace_rel = reply.get("trace_directory")
        self.directory = validate_trace_directory(
            self.controller.directory, trace_rel, create=False
        )
        self._bound_trace_rel = trace_rel
        self._started = True

    def stop(self, workload, finish):
        if not self._started or not self.stage_id:
            return None
        stop_deadline = time.monotonic() + self.stop_budget
        self.controller.profile_stop(self.stage_id, stop_deadline)
        raw = None
        harvest_error: BaseException | None = None
        try:
            if workload is not None:
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("profile capture deadline expired")
                if self.directory is None or self._bound_trace_rel is None:
                    raise ValueError("missing profiler trace directory")
                validate_trace_directory(
                    self.controller.directory, self._bound_trace_rel, create=False
                )
                raw = collect_traces(
                    self.directory,
                    self.plan.limit,
                    archive=self.plan.decoder in _DIRECTORY_DECODERS,
                    pattern=self.plan.trace_pattern,
                )
        except BaseException as error:
            harvest_error = error
        finally:
            drain_reply = self.controller.profile_drain(self.stage_id, stop_deadline)
            if (
                not isinstance(drain_reply, dict)
                or drain_reply.get("drained") is not True
                or drain_reply.get("remaining_entries") != 0
            ):
                raise ValueError("profiler trace directory drain was not verified")
            if self.directory is None or self._bound_trace_rel is None:
                raise ValueError("missing profiler trace directory")
            validate_trace_directory(
                self.controller.directory, self._bound_trace_rel, create=False
            )
            require_empty_trace_directory(self.directory)
            self.cleanup_verified = True
        if harvest_error is not None:
            raise harvest_error
        if raw is not None:
            return finish(raw)
        return None


class ScriptCapture:
    def __init__(self, plan, directory):
        self.plan = plan
        self.directory = directory

    def start(self):
        pass

    def stop(self, workload, finish):
        if workload is not None:
            source = service_io.safe_path(self.directory, workload.get("raw_artifact"))
            raw = read_regular(source, self.plan.limit)
            if not 0 < len(raw) <= self.plan.limit:
                raise ValueError("script profile exceeds the frozen raw limit")
            return finish(raw)


def publish_ready(directory, binding, declaration, raw):
    path = service_io.safe_path(directory, declaration["raw_artifact"])
    with path.open("xb") as stream:
        stream.write(raw)
    atomic_write_json(
        directory / "execution/profile/artifact-ready.json",
        {
            "binding": binding,
            "profile_evidence": declaration,
            "artifact_ready_at": time.time(),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
        },
    )


def capture_session(
    plan, driver: CaptureDriver, directory, binding, run_phase, *, active_scope=None,
):
    """run_phase supervises a dedicated protocol process under the shared deadline."""

    def phase(name):
        count = plan.window.get(name, 0)
        if not count:
            return None
        window = {"kind": plan.window["kind"], "phase": name, "count": count}
        began = time.monotonic()
        result = run_phase(
            name,
            {
                "INFERRSI_PROFILE_WORKLOAD": plan.workload,
                "INFERRSI_PROFILE_WINDOW": json.dumps(window),
            },
        )
        if (
            result.get("binding") != binding
            or result.get("status") != "completed"
            or result.get("workload") != plan.workload
            or result.get("window") != window
        ):
            raise ValueError("diagnostic workload or window receipt mismatch")
        if window["kind"] == "seconds" and time.monotonic() - began < count:
            raise ValueError("diagnostic workload ended before its declared seconds elapsed")
        return result

    for name in ("wait", "warmup"):
        phase(name)

    def finish(raw):
        nonlocal ended, raw_capture
        ended = time.time()
        raw_capture = raw
        return {
            "capture_id": binding["run_id"],
            "metric": plan.metric,
            "unit": plan.unit,
            "decoder_version": plan.decoder.value,
            "raw_artifact": "execution/profile/capture.raw",
        }

    ended = None
    raw_capture = None
    with active_scope if active_scope is not None else nullcontext():
        started = time.time()
        driver.start()
        workload = None
        try:
            workload = phase("active")
        finally:
            declaration = driver.stop(workload, finish)
    if declaration is None or ended is None:
        raise ValueError("driver did not declare a completed capture")
    if raw_capture is not None:
        publish_ready(directory, binding, declaration, raw_capture)
    result = {
        "status": "completed",
        "binding": binding,
        "validated": True,
        "capture_started_at": started,
        "capture_ended_at": ended,
        "profile_evidence": declaration,
    }
    atomic_write_json(directory / "execution/profile/result.json", result)
    return result
