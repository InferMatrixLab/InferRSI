"""Owned vLLM process domain and bounded control transport."""

from __future__ import annotations

import json
import socket
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from typing import Any
from uuid import uuid4

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Identity, identifier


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
