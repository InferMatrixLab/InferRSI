"""Box Lab for a private Ascend frontend in an Executor-owned process domain."""

import json
import os
import socket
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Identity, identifier
from .profile import RESET_ITEMS, RuntimeProfile


class AscendEagerLab:
    """Start the adapter in the same PID namespace as its supplied supervisor.

    ``launch(argv, launch_number)`` is a context manager exposing the actual
    frontend process and its ``process_group_id``. The ownership receipt
    proves ``domain_empty`` on exit. Run the Lab and its process supervisor
    inside the owned container in that deployment.
    """

    reset_items = RESET_ITEMS

    def __init__(self, profile: RuntimeProfile, lease_id: str, launch, *, graph_probe=False):
        self.profile = profile
        self.lease_id = identifier(lease_id)
        self.launch = launch
        self.graph_probe = graph_probe
        self.source_hash = profile.parent_source_hash()
        self.launches = 0
        self.startup = None
        self.cleanup_proof = None
        self._temporary = self._domain = self._process = self._owner = None

    def start(self, deadline):
        if self._domain is not None or (
            self.cleanup_proof and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "old frontend process domain has not been proven empty")
        if self.profile.parent_source_hash() != self.source_hash:
            raise BoxError("binding_mismatch", "fixed Ascend parent source changed")
        expected = Identity(uuid4().hex, self.lease_id, "npu-0", 0, uuid4().hex)
        self.launches += 1
        self.startup = None
        self._temporary = TemporaryDirectory(prefix="bx-")
        directory = Path(self._temporary.name)
        self._socket = directory / "control.sock"
        ready = directory / "ready.json"
        config = directory / "launch.json"
        config.write_text(
            json.dumps(
                {
                    "identity": asdict(expected),
                    "profile": asdict(self.profile),
                    "source_hash": self.source_hash,
                    "graph_probe": self.graph_probe,
                }
            ),
            encoding="utf-8",
        )
        argv = [sys.executable, "-m", "inferrsi.box.repos.vllm_ascend.runtime", str(config)]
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
                if (
                    Identity.parse(worker["identity"]) != expected
                    or worker["source_hash"] != self.source_hash
                    or worker["versions"] != self.profile.versions
                    or worker["rank"] != 0
                    or worker["device"] != "npu:0"
                    or worker["device_sync_sequence"] != 1
                    or worker["worker"] != "NPUWorker"
                    or worker["runner"] != "NPUModelRunner"
                    or type(worker["pid"]) is not int
                    or worker["pid"] <= 0
                    or worker["pid"] == self._process.pid
                    or process_group != self._process.pid
                    or os.getpgid(self._process.pid) != process_group
                    or os.getpgid(worker["pid"]) != process_group
                    or not self._socket.is_socket()
                ):
                    raise BoxError("in_doubt", "startup did not prove the registered NPU worker")
                self.startup = {**value, "process_group_id": process_group}
                return expected
            if self._process.poll() is not None:
                break
            sleep(0.02)
        raise BoxError("in_doubt", "owned frontend failed to prove readiness")

    def cleanup(self, deadline):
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

    def exchange(self, data, deadline, cancellation):
        return exchange_on_socket(self._socket, data, deadline, cancellation)


def exchange_on_socket(path, data, deadline, cancellation):
    def remaining():
        if cancellation is not None and cancellation.is_set() or monotonic() >= deadline:
            raise TimeoutError("Ascend control command expired")
        return deadline - monotonic()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(remaining())
        channel.connect(str(path))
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
