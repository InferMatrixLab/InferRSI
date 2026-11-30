"""Exercise the existing eager frontend through an enrolled bridge without an NPU."""

import asyncio
import os
from dataclasses import asdict
from time import monotonic
from types import SimpleNamespace

import pytest

from inferrsi.box.protocol import BoxError, Command, Identity, decode, receipt
from inferrsi.box.repos.vllm_ascend import serving
from inferrsi.box.repos.vllm_ascend.profile import RUNNER_SOURCE, RuntimeProfile
from inferrsi.box.serving import exchange


class _Engine:
    def __init__(self):
        self.operations = []
        self.closed = False

    async def collective_rpc(self, method, *, args, timeout):
        self.operations.append(method)
        if method == "box_eager_boot":
            identity, profile, source_hash = args
            return [{
                "identity": identity, "source_hash": source_hash, "versions": profile["versions"],
                "pid": os.getpid() + 1, "rank": 0, "device": "npu:0",
                "device_sync_sequence": 1, "worker": "NPUWorker", "runner": "NPUModelRunner",
            }]
        if method == "box_eager_exchange":
            data, reset = args
            assert reset is False
            command = Command.parse(data)
            from inferrsi.box.protocol import encode

            return [encode(receipt(command, command.expected, "ok"))]
        raise AssertionError(method)

    async def add_request(self, external_id, prompt, params):
        self.operations.append("generate")
        chunks = iter([False, True])

        async def get():
            return SimpleNamespace(request_id=external_id, finished=next(chunks))

        return SimpleNamespace(
            get=get, request_id="internal-" + external_id, close=lambda: None,
        )

    async def abort(self, request_id, *, internal):
        assert internal and request_id.startswith("internal-")
        self.operations.append("abort")

    def shutdown(self):
        self.closed = True


@pytest.mark.skipif(os.name != "posix", reason="Unix socket frontend")
def test_ascend_bridge_routes_control_and_drains_final_application_output(tmp_path, monkeypatch):
    module = tmp_path / RUNNER_SOURCE
    module.parent.mkdir(parents=True)
    module.write_text("# synthetic worker source\n")
    # Use a short socket name relative to the process cwd for macOS sun_path limits.
    monkeypatch.chdir(tmp_path)
    socket = "bridge.sock"
    profile = RuntimeProfile("fixture", str(tmp_path), str(tmp_path), {})
    engine = _Engine()
    monkeypatch.setattr(serving, "_start_engine", lambda profile, graph: (engine, object()))
    monkeypatch.setattr(serving.os, "getpgid", lambda pid: os.getpgrp())
    identity = Identity("instance", "lease", "npu-0", 0, "parent-activation")
    bootstrap = {
        "loaded_root": str(tmp_path), "loaded_revision": "parent-revision",
        "parent_hash": profile.parent_source_hash(), "profile": "enrollment",
        "identity": asdict(identity), "socket": socket,
    }

    async def verify():
        deadline = monotonic() + 5

        async def control(message):
            return await asyncio.to_thread(exchange, socket, message, deadline)

        async with serving.serve_eager_box(
            profile, bootstrap, loaded_revision="parent-revision", deadline=deadline
        ) as app:
            startup = (await control({"action": "startup"}))["result"]
            assert startup.pop("pid") == os.getpid()
            command = Command("source", "source-op", "source-tx", deadline, identity, {})
            response = await control({"action": "transaction", "command": decode(command.wire())})
            assert response["result"]["operation_id"] == "source-op"
            await control({
                "action": "begin", "stage": {
                    "stage_id": "stage", "provenance": startup, "limit": 1, "deadline": deadline,
                },
            })
            emitted, final_started, final_delivered = [], asyncio.Event(), asyncio.Event()

            async def emit(output, lineage):
                emitted.append((output.request_id, lineage))
                if output.finished:
                    final_started.set()
                    await final_delivered.wait()

            generating = asyncio.create_task(app.generate("fixture", object(), emit,
                                                         stage_id="stage"))
            await final_started.wait()
            finishing = asyncio.create_task(control({
                "action": "finish", "stage_id": "stage", "deadline": deadline,
            }))
            await asyncio.sleep(0.01)
            assert not finishing.done()
            final_delivered.set()
            await generating
            result = (await finishing)["result"]
            assert result["requests"] == [emitted[-1][1]]
            assert len(emitted) == 2
            assert all(request_id == lineage["request_id"] for request_id, lineage in emitted)
            assert engine.operations == ["box_eager_boot", "box_eager_exchange", "generate"]

            async def cancelled(output, lineage):
                raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await app.generate("fixture", object(), cancelled)
            assert engine.operations[-2:] == ["generate", "abort"]
            with pytest.raises(BoxError, match="admission is closed"):
                await app.generate("fixture", object(), emit)
        assert engine.closed

    asyncio.run(verify())
