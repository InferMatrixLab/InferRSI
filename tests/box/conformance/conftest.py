"""CPU-only Lab ownership via the existing foreground-service supervisor."""

import json
import os
import socket
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import pytest
from cpu_worker import State

from inferrsi.box.control import Box
from inferrsi.box.protocol import MAX_MESSAGE_BYTES, Identity
from inferrsi.harness.executor.local_process import supervised_service

SOURCE = """from __future__ import annotations

boot_events = []
marker = 0

def default():
    boot_events.append("default")
    return 1

def register(function):
    boot_events.append("decorator")
    return function

@register
def transform(value: UnknownAtRuntime = default()):
    return value + 1

class Model:
    def __init__(self):
        self.original = 9

    def step(self, value):
        return value * 2

def held(gate):
    gate.wait()

def read_global(value):
    global marker
    return marker + value

def read_namespace(value):
    namespace = globals()
    return len(namespace) + value
"""


class CPULab:
    reset_items = State.reset_items

    def __init__(self, source_root, control_root):
        self.source_root = source_root
        self.directory = control_root
        self.parent = (source_root / "fixture_model.py").read_bytes()
        self.domain = None
        self.launches = 0

    def start(self, deadline):
        if (self.source_root / "fixture_model.py").read_bytes() != self.parent:
            raise OSError("CPU worker parent source changed")
        self.launches += 1
        label = str(self.launches)
        self.channel = self.directory / (label + ".sock")
        expected = Identity(uuid4().hex, uuid4().hex, "cpu-worker", 0, uuid4().hex)
        command = [
            sys.executable,
            str(Path(__file__).with_name("cpu_worker.py")),
            str(self.source_root),
            str(self.channel),
            expected.instance_id,
            expected.lease_id,
            expected.activation_id,
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
        self.domain = supervised_service(
            command,
            self.source_root,
            environment,
            self.source_root / ("owner-" + label),
            {"kind": "box_cpu_conformance"},
        )
        self.process, self.owner = self.domain.__enter__()
        ready = self.channel.with_suffix(".ready")
        while monotonic() < deadline and self.process.poll() is None:
            if ready.is_file():
                value = json.loads(ready.read_text(encoding="utf-8"))
                if value.pop("pid") == self.process.pid and Identity.parse(value) == expected:
                    return expected
                break
            sleep(0.01)
        raise OSError("CPU worker readiness could not be verified")

    def cleanup(self, deadline):
        if self.domain is not None:
            self.process.poll()
            self.domain.__exit__(None, None, None)
            self.domain = None
        return not self.launches or self.owner["domain_empty"] is True

    def exchange(self, data, deadline, cancellation):
        def remaining():
            if cancellation is not None and cancellation.is_set():
                raise TimeoutError("control operation cancelled")
            time = deadline - monotonic()
            if time <= 0:
                raise TimeoutError("control operation expired")
            return time

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(remaining())
            channel.connect(str(self.channel))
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
                    raise OSError("worker response ended before the frame")
                result.extend(block)
                if len(result) > MAX_MESSAGE_BYTES + 1:
                    raise OSError("worker response exceeded the frame limit")
            return bytes(result[:-1])


@pytest.fixture
def launch(tmp_path):
    if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
        pytest.skip("the conformance process owner uses a POSIX private socket")
    with ExitStack() as stack:
        workers = []

        def create(source=SOURCE):
            root = tmp_path / f"fixture-{len(workers)}"
            root.mkdir()
            (root / "fixture_model.py").write_text(source, encoding="utf-8")
            socket_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="box-"))
            lab = CPULab(root, Path(socket_dir))
            box = Box(lab)
            stack.callback(box.close)
            workers.append(box)
            return box, lab

        yield create


@pytest.fixture
def managed(launch):
    return launch()
