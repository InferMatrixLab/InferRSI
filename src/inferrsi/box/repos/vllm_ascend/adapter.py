"""Unified Box Lab for a vLLM-Ascend frontend inside an owned process domain."""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Identity, identifier
from .config import VllmAscendConfig


class VllmAscendLab:
    """Implement ``inferrsi.box.control.Lab`` for an owned vLLM-Ascend process domain.

    ``launch(argv, launch_number)`` is a context manager exposing the frontend process
    and its ownership receipt (including ``process_group_id`` and ``domain_empty`` on exit).
    """

    def __init__(
        self,
        config: VllmAscendConfig,
        lease_id: str,
        launch: Callable[[list[str], int], Any],
        *,
        runtime_module: str = "inferrsi.box.repos.vllm_ascend.runtime",
        require_distinct_worker_pid: bool = True,
    ):
        self.config = config
        self.lease_id = identifier(lease_id)
        self.launch = launch
        self.reset_items = config.reset_items
        self._runtime_module = runtime_module
        self._require_distinct_worker_pid = require_distinct_worker_pid
        self.launches = 0
        self.startup: dict[str, Any] | None = None
        self.observed_versions: dict[str, str | None] = {}
        self.observed_paths: dict[str, str | None] = {}
        self.cleanup_proof: dict[str, Any] | None = None
        self._temporary: TemporaryDirectory | None = None
        self._domain: Any = None
        self._process: Any = None
        self._owner: dict[str, Any] | None = None
        self._socket: Path | None = None

    def start(self, deadline: float) -> Identity:
        if self._domain is not None or (
            self.cleanup_proof is not None and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "old frontend process domain has not been proven empty")
        expected = Identity(uuid4().hex, self.lease_id, "npu-0", 0, uuid4().hex)
        self.launches += 1
        self.startup = None
        self._temporary = TemporaryDirectory(prefix="bx-")
        directory = Path(self._temporary.name)
        self._socket = directory / "control.sock"
        ready = directory / "ready.json"
        launch_config = directory / "launch.json"
        launch_config.write_text(
            json.dumps(
                {
                    "identity": asdict(expected),
                    "config": self.config.to_dict(),
                }
            ),
            encoding="utf-8",
        )
        argv = [sys.executable, "-m", self._runtime_module, str(launch_config)]
        domain = self.launch(argv, self.launches)
        self._process, self._owner = domain.__enter__()
        self._domain = domain
        while monotonic() < deadline:
            if ready.is_file():
                value = json.loads(ready.read_text(encoding="utf-8"))
                if value.get("pid") != self._process.pid or self._process.poll() is not None:
                    raise BoxError("in_doubt", "frontend readiness has the wrong process owner")
                if "error" in value:
                    raise BoxError(value["error"]["code"], value["error"]["reason"])
                worker = value["worker"]
                process_group = self._owner.get("process_group_id")
                worker_pid = worker.get("pid")
                distinct_ok = (
                    worker_pid != self._process.pid if self._require_distinct_worker_pid else True
                )
                if (
                    Identity.parse(worker["identity"]) != expected
                    or worker.get("rank") != 0
                    or not isinstance(worker.get("device"), str)
                    or not worker["device"].startswith("npu")
                    or type(worker.get("device_sync_sequence")) is not int
                    or worker["device_sync_sequence"] < 1
                    or worker.get("prefix_cache_enabled") is not self.config.prefix_caching_enabled
                    or type(worker_pid) is not int
                    or worker_pid <= 0
                    or not distinct_ok
                    or process_group != self._process.pid
                    or os.getpgid(self._process.pid) != process_group
                    or os.getpgid(worker_pid) != process_group
                    or not self._socket.is_socket()
                ):
                    raise BoxError("in_doubt", "startup did not prove the owned NPU worker")
                self.startup = {**value, "process_group_id": process_group}
                self.observed_versions = dict(worker.get("observed_versions") or {})
                self.observed_paths = dict(worker.get("observed_paths") or {})
                return expected
            if self._process.poll() is not None:
                break
            sleep(0.02)
        raise BoxError("in_doubt", "owned frontend failed to prove readiness")

    def cleanup(self, deadline: float) -> bool:
        if self._domain is not None:
            try:
                self._domain.__exit__(None, None, None)
            finally:
                self.cleanup_proof = {
                    "pid": self._process.pid,
                    "process_group_id": self._owner.get("process_group_id"),
                    "domain_empty": self._owner.get("domain_empty") is True,
                    "returncode": self._process.poll(),
                }
                self._domain = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        return self.cleanup_proof is None or self.cleanup_proof["domain_empty"]

    def exchange(
        self,
        data: bytes,
        deadline: float,
        cancellation: Event | None,
    ) -> bytes:
        def remaining() -> float:
            if (cancellation is not None and cancellation.is_set()) or monotonic() >= deadline:
                raise TimeoutError("Ascend control command expired")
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
                    raise OSError("Ascend response ended before the frame")
                result.extend(block)
                if len(result) > MAX_MESSAGE_BYTES + 1:
                    raise OSError("Ascend response exceeded the frame limit")
            return bytes(result[:-1])
