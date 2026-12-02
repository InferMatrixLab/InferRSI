"""Attach an enrolled single-NPU eager frontend to the managed serving bridge."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Command, Identity, decode
from ...serving import ServingAdmission
from .config import VllmAscendConfig
from .runtime import VllmAscendFrontend, _start_engine


class _EagerEndpoint:
    """Run Box operations on the same event loop that owns AsyncLLM."""

    def __init__(self, frontend, identity):
        self.frontend = frontend
        self.identity = identity
        self.loop = asyncio.get_running_loop()

    def handle(self, data):
        command = Command.parse(data)
        future = asyncio.run_coroutine_threadsafe(self._dispatch(command, data), self.loop)
        try:
            return future.result(timeout=self.frontend._remaining(command))
        finally:
            if not future.done():
                future.cancel()

    async def _dispatch(self, command, data):
        async with self.frontend.lock:
            if self.frontend.isolated:
                raise BoxError("in_doubt", "Ascend frontend is isolated")
            try:
                result = await self.frontend.handle(data)
                reply = decode(result)
                if (
                    reply.get("operation_id") != command.operation_id
                    or reply.get("transaction_id") != command.transaction_id
                ):
                    raise BoxError("in_doubt", "Ascend frontend returned a different operation")
                self.identity = Identity.parse(reply["identity"])
                if reply["code"] == "in_doubt":
                    self.frontend.isolated = True
                self.frontend._remaining(command)
                return result
            except BaseException:
                self.frontend.isolated = True
                raise


class EagerBoxServing:
    """Private Box endpoint and ordinary generation on one supervised AsyncLLM."""

    def __init__(self, frontend, admission, worker):
        self._frontend = frontend
        self._admission = admission
        self.worker = worker

    @property
    def loaded(self):
        return dict(self._admission.loaded)

    async def generate(self, prompt, sampling_params, emit, *, stage_id=None):
        """Send ordinary or streamed outputs with their live request lineage.

        The caller's awaited `emit(output, lineage)` owns delivery of each
        response chunk. In-flight ownership includes the final application send.
        """
        engine = self._frontend.engine
        with self._admission.request(stage_id) as request:
            collector = None
            try:
                external_id = request.lineage["request_id"]
                collector = await engine.add_request(external_id, prompt, sampling_params)
                while True:
                    output = await collector.get()
                    if output.request_id != external_id:
                        raise BoxError("in_doubt", "Ascend returned output for a different request")
                    await emit(output, request.lineage)
                    if output.finished:
                        request.complete()
                        return
            except BaseException:
                self._isolate()
                if collector is not None:
                    await engine.abort(collector.request_id, internal=True)
                raise
            finally:
                if collector is not None:
                    collector.close()

    def _isolate(self):
        self._frontend.isolated = True
        self._admission.isolate()

    async def _connection(self, reader, writer):
        try:
            frame = await reader.readline()
            if not frame.endswith(b"\n"):
                return
            transaction = asyncio.create_task(asyncio.to_thread(self._admission.handle, frame[:-1]))
            disconnected = asyncio.create_task(reader.read(1))
            try:
                completed, _ = await asyncio.wait(
                    (transaction, disconnected), return_when=asyncio.FIRST_COMPLETED
                )
                if disconnected in completed:
                    self._isolate()
                    return
                writer.write(transaction.result() + b"\n")
                await writer.drain()
            finally:
                for task in (transaction, disconnected):
                    task.cancel()
                await asyncio.gather(transaction, disconnected, return_exceptions=True)
        except (OSError, ValueError, BoxError):
            self._isolate()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                self._isolate()


def _verify_worker(worker, identity, config, module, source_root):
    worker_pid = worker.get("pid")
    device = worker.get("device")
    sequence = worker.get("device_sync_sequence")
    observed_root = worker.get("observed_paths", {}).get(module.split(".", 1)[0])
    if (
        Identity.parse(worker.get("identity")) != identity
        or worker.get("rank") != 0
        or worker.get("device_prefix") != "npu"
        or not isinstance(device, str) or device.split(":", 1)[0] != "npu"
        or type(sequence) is not int or sequence < 1
        or worker.get("prefix_cache_enabled") is not config.prefix_caching_enabled
        or type(worker_pid) is not int or worker_pid <= 0 or worker_pid == os.getpid()
        or os.getpgid(worker_pid) != os.getpgrp()
        or not observed_root or not Path(observed_root).resolve().is_relative_to(source_root)
    ):
        raise BoxError("in_doubt", "startup did not prove the enrolled Ascend worker")


async def _verify_parent(frontend, identity, module, parent_hash, deadline):
    command_id = uuid4().hex
    command = Command("source", command_id, command_id, deadline, identity, {"module": module})
    reply = decode(await frontend.handle(command.wire()))
    details = reply["details"]
    if (
        reply["code"] != "ok"
        or reply["operation_id"] != command_id or reply["transaction_id"] != command_id
        or Identity.parse(reply["identity"]) != identity
        or details.get("registered") is not True
        or details["module"] != module or details["source_hash"] != parent_hash
        or details["patch_stack"]
    ):
        raise BoxError("binding_mismatch", "worker did not load the recorded parent source")


@asynccontextmanager
async def serve_eager_box(
    config: VllmAscendConfig, bootstrap: dict, *, module: str, loaded_revision, deadline,
):
    """Start one eager engine for the enrolled module and open the private Box route."""
    loaded_root = Path(bootstrap["loaded_root"]).resolve(strict=True)
    parent_hash = bootstrap["parent_hash"]
    roots = config.source_roots or {}
    configured_root = roots.get(module) or roots.get(module.split(".", 1)[0])
    source_root = Path(configured_root).resolve(strict=True) if configured_root else None
    if (
        source_root is None or not source_root.is_relative_to(loaded_root)
        or loaded_revision != bootstrap["loaded_revision"]
        or monotonic() >= deadline
    ):
        raise BoxError("binding_mismatch", "serving startup did not load the recorded parent")
    identity = Identity.parse(bootstrap["identity"])
    engine, sampling_factory = _start_engine(config)
    try:
        frontend = VllmAscendFrontend(engine, config, sampling_params_factory=sampling_factory)
        remaining = deadline - monotonic()
        worker = await asyncio.wait_for(
            frontend.rpc("box_boot", asdict(identity), config.to_dict(), timeout=remaining),
            timeout=remaining,
        )
        if "error" in worker:
            error = worker["error"]
            raise BoxError(error["code"], error["reason"])
        _verify_worker(worker, identity, config, module, source_root)
        frontend.prefix_cache_enabled = worker["prefix_cache_enabled"]
        frontend.reset_items = config.reset_items
        await asyncio.wait_for(
            _verify_parent(frontend, identity, module, parent_hash, deadline),
            timeout=deadline - monotonic(),
        )
        admission = ServingAdmission(
            _EagerEndpoint(frontend, identity), profile=bootstrap["profile"],
            loaded_root=loaded_root, loaded_revision=loaded_revision, parent_hash=parent_hash,
        )
        service = EagerBoxServing(frontend, admission, worker)
        server = await asyncio.start_unix_server(
            service._connection, path=bootstrap["socket"], limit=MAX_MESSAGE_BYTES + 1,
        )
        async with server:
            yield service
    finally:
        engine.shutdown()
