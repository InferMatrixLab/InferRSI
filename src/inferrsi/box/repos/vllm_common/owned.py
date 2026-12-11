"""Owned vLLM process domain and bounded control transport."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Identity, identifier


def remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Box operation expired")
    return seconds


def read_frame(stream):
    frame = stream.readline(MAX_MESSAGE_BYTES + 2)
    if not frame.endswith(b"\n") or len(frame) > MAX_MESSAGE_BYTES + 1:
        raise BoxError("malformed", "invalid Box control frame")
    return frame[:-1]


def write_ready(directory: Path, *, name: str = "ready.json", **details) -> None:
    temporary = directory / f"{name}.tmp"
    temporary.write_text(json.dumps({"pid": os.getpid(), **details}), encoding="utf-8")
    temporary.replace(directory / name)


class OwnedLab:
    def __init__(self, config, lease_id, launch):
        self.config = config
        self.lease_id = identifier(lease_id)
        self.launch = launch
        self.reset_items = config.reset_items
        self.launches = 0
        self.startup: dict[str, Any] | None = None
        self.observed_versions: dict[str, str | None] = {}
        self.observed_paths: dict[str, str | None] = {}
        self.cleanup_proof: dict[str, Any] | None = None
        self._temporary: TemporaryDirectory | None = None
        self._domain = self._process = self._owner = self._socket = None

    def _prepare(self, participant, **extras):
        if self._domain is not None or (
            self.cleanup_proof is not None and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "old frontend process domain has not been proven empty")
        expected = Identity(uuid4().hex, self.lease_id, participant, 0, uuid4().hex)
        self.launches += 1
        self.startup = None
        self._temporary = TemporaryDirectory(prefix="bx-")
        directory = Path(self._temporary.name)
        self._socket = directory / "control.sock"
        config = directory / "launch.json"
        config.write_text(
            json.dumps({"identity": asdict(expected), "config": self.config.to_dict(), **extras}),
            encoding="utf-8",
        )
        return expected, config

    def _launch(self, argv):
        domain = self.launch(argv, self.launches)
        self._process, self._owner = domain.__enter__()
        self._domain = domain

    def _verify_domain(self, pids, *, distinct=True):
        group = self._owner.get("process_group_id")
        return (
            group == self._process.pid
            and (not distinct or len(set(pids)) == len(pids))
            and all(type(pid) is int and pid > 0 and os.getpgid(pid) == group for pid in pids)
            and self._socket.is_socket()
        )

    def _verify_worker(self, worker, expected, *, rank, device_prefix=None):
        device = worker.get("device")
        prefix = worker.get("device_prefix") if device_prefix is None else device_prefix
        return (
            Identity.parse(worker["identity"]) == expected
            and worker.get("rank") == rank
            and isinstance(device, str)
            and isinstance(prefix, str)
            and device.split(":", 1)[0] == prefix
            and type(worker.get("device_sync_sequence")) is int
            and worker["device_sync_sequence"] >= 1
            and worker.get("prefix_cache_enabled") is self.config.prefix_caching_enabled
        )

    @staticmethod
    def _raise_if_error(value: dict[str, Any]) -> None:
        if "error" in value:
            raise BoxError(value["error"]["code"], value["error"]["reason"])

    def _wait_ready(self, ready: Path, deadline: float, accept, *, timeout_reason: str):
        while monotonic() < deadline:
            if ready.is_file():
                result = accept(json.loads(ready.read_text(encoding="utf-8")))
                if result is not None:
                    return result
            if self._process.poll() is not None:
                break
            sleep(0.02)
        raise BoxError("in_doubt", timeout_reason)

    def _record_startup(self, value, worker, process_group):
        self.startup = {**value, "process_group_id": process_group}
        self.observed_versions = dict(worker.get("observed_versions") or {})
        self.observed_paths = dict(worker.get("observed_paths") or {})

    def cleanup(self, deadline: float) -> bool:
        if self._domain is not None:
            try:
                self._domain.__exit__(None, None, None)
            finally:
                self.cleanup_proof = {
                    "pid": self._process.pid,
                    "process_group_id": self._owner.get("process_group_id"),
                    "domain_empty": self._owner.get("domain_empty") is True,
                    "domain_members": self._owner.get("domain_members"),
                    "returncode": self._process.poll(),
                }
                self._domain = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        return self.cleanup_proof is None or self.cleanup_proof["domain_empty"]

    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> bytes:
        def remaining() -> float:
            if (cancellation is not None and cancellation.is_set()) or monotonic() >= deadline:
                raise TimeoutError("Box control command expired")
            return deadline - monotonic()

        assert self._socket is not None
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(remaining())
            channel.connect(str(self._socket))
            channel.settimeout(remaining())
            channel.sendall(data + b"\n")
            result = bytearray()
            while not result.endswith(b"\n"):
                channel.settimeout(min(remaining(), 0.05))
                try:
                    block = channel.recv(min(65536, MAX_MESSAGE_BYTES + 2 - len(result)))
                except TimeoutError:
                    continue
                if not block:
                    raise OSError("Box response ended before the frame")
                result.extend(block)
                if len(result) > MAX_MESSAGE_BYTES + 1:
                    raise OSError("Box response exceeded the frame limit")
            return bytes(result[:-1])
