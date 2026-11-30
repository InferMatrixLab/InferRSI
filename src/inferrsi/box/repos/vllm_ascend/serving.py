"""Attach an enrolled single-NPU eager frontend to the managed serving bridge."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from ...protocol import MAX_MESSAGE_BYTES, BoxError, Command, Identity, decode
from ...serving import ServingAdmission
from .profile import RuntimeProfile
from .runtime import _Frontend, _start_engine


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


def _verify_worker(worker, identity, profile, parent_hash):
    worker_pid = worker.get("pid")
    if (
        Identity.parse(worker.get("identity")) != identity
        or worker.get("source_hash") != parent_hash
        or worker.get("versions") != profile.versions
        or worker.get("rank") != 0
        or worker.get("device") != "npu:0"
        or worker.get("device_sync_sequence") != 1
        or worker.get("worker") != "NPUWorker"
        or worker.get("runner") != "NPUModelRunner"
        or type(worker_pid) is not int or worker_pid <= 0 or worker_pid == os.getpid()
        or os.getpgid(worker_pid) != os.getpgrp()
    ):
        raise BoxError("in_doubt", "startup did not prove the enrolled Ascend worker")


@asynccontextmanager
async def serve_eager_box(profile: RuntimeProfile, bootstrap: dict, *, loaded_revision, deadline):
    """Start one Stage 1 engine and expose its private managed serving context.

    The service launcher supplies the profile and loaded checkout revision. The
    Executor supplies the private socket and activation identity in its bootstrap.
    """
    loaded_root = Path(profile.ascend_root).resolve(strict=True)
    parent_hash = profile.parent_source_hash()
    if (
        loaded_root != Path(bootstrap["loaded_root"]).resolve(strict=True)
        or parent_hash != bootstrap["parent_hash"]
        or loaded_revision != bootstrap["loaded_revision"]
        or monotonic() >= deadline
    ):
        raise BoxError("binding_mismatch", "serving startup did not load the recorded parent")
    identity = Identity.parse(bootstrap["identity"])
    engine, parameters = _start_engine(profile, False)
    try:
        frontend = _Frontend(engine, parameters)
        worker = await asyncio.wait_for(
            frontend.rpc("box_eager_boot", asdict(identity), asdict(profile), parent_hash),
            timeout=deadline - monotonic(),
        )
        if "error" in worker:
            error = worker["error"]
            raise BoxError(error["code"], error["reason"])
        _verify_worker(worker, identity, profile, parent_hash)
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
