"""Bounded acquisition of one diagnostic workload on an already owned service."""

import fnmatch
import hashlib
import http.client
import io
import json
import tarfile
import time
from contextlib import nullcontext
from typing import Protocol
from urllib.parse import urlsplit

from ..records import service_io
from ..records.atomic_json import atomic_write_json
from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion
from .decoders.archive import MAX_TRACES
from .plan import validate_trace_pattern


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
                archive=self.plan.decoder
                in (
                    DecoderVersion.KINETO_DIRECTORY,
                    DecoderVersion.TORCH_NPU_DIRECTORY,
                    DecoderVersion.TORCH_NPU_DIRECTORY_V2,
                ),
                pattern=self.plan.trace_pattern,
            )
            return finish(raw)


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
