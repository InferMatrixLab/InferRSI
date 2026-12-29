"""Attach an enrolled single-NPU eager frontend to the managed serving bridge."""

import asyncio
import os
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ...protocol import (
    MAX_MESSAGE_BYTES,
    BoxError,
    Command,
    Identity,
    decode,
    identifier,
    runtime_manifest_digest,
    validate_receipt_header,
)
from ...serving import ServingAdmission
from ..vllm_common.config import source_payload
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


def _verify_worker(worker, identity, config, source_roots):
    worker_pid = worker.get("pid")
    device = worker.get("device")
    sequence = worker.get("device_sync_sequence")
    observed_paths = worker.get("observed_paths", {})
    if (
        Identity.parse(worker.get("identity")) != identity
        or worker.get("rank") != 0
        or worker.get("device_prefix") != "npu"
        or not isinstance(device, str) or device.split(":", 1)[0] != "npu"
        or type(sequence) is not int or sequence < 1
        or worker.get("prefix_cache_enabled") is not config.prefix_caching_enabled
        or type(worker_pid) is not int or worker_pid <= 0 or worker_pid == os.getpid()
        or os.getpgid(worker_pid) != os.getpgrp()
        or any(
            not observed_paths.get(package)
            or not Path(observed_paths[package]).resolve().is_relative_to(root)
            for package, root in source_roots.items()
        )
    ):
        raise BoxError("in_doubt", "startup did not prove the enrolled Ascend worker")


async def _verify_parent(frontend, identity, parent_modules, deadline):
    for module, parent_hash in parent_modules.items():
        command_id = uuid4().hex
        payload = source_payload(frontend.config, module)
        command = Command("source", command_id, command_id, deadline, identity, payload)
        raw = await frontend.handle(command.wire())
        reason = f"worker did not load the recorded parent source for {module!r}"
        try:
            reply, _ = validate_receipt_header(command, raw)
        except BoxError as exc:
            raise BoxError("binding_mismatch", reason) from exc
        details = reply["details"]
        if (
            reply["code"] != "ok" or details.get("registered") is not True
            or details.get("module") != module or details.get("source_hash") != parent_hash
            or details.get("patch_stack") != []
            or payload.get("delta") and "source" in details
        ):
            raise BoxError("binding_mismatch", reason)


def _compound_source_roots(config, modules, loaded_root):
    configured = config.source_roots or {}
    packages = {module.split(".", 1)[0] for module in modules}
    try:
        roots = {package: Path(configured[package]).resolve(strict=True) for package in packages}
        for module in modules:
            package = module.split(".", 1)[0]
            if module != package and module in configured:
                override = Path(configured[module]).resolve(strict=True)
                if not override.is_relative_to(roots[package]):
                    raise BoxError("binding_mismatch", "module root escapes its enrolled package")
    except (KeyError, OSError, RuntimeError) as exc:
        raise BoxError("binding_mismatch", "could not resolve enrolled source roots") from exc
    if any(not root.is_relative_to(loaded_root) for root in roots.values()):
        raise BoxError("binding_mismatch", "package root escapes the loaded checkout")
    return roots


@asynccontextmanager
async def serve_eager_box(
    config: VllmAscendConfig, bootstrap: dict, *, module: str | None = None,
    modules: Sequence[str] | None = None, loaded_revision, deadline,
):
    """Start the eager bridge for an enrolled module or an explicit module sequence.

    The sequence opts into compound edits and must match the bootstrap parent manifest.
    """
    if (module is None) == (modules is None):
        raise BoxError("invalid_request", "provide exactly one of module or modules")
    loaded_root = Path(bootstrap["loaded_root"]).resolve(strict=True)
    if loaded_revision != bootstrap["loaded_revision"] or monotonic() >= deadline:
        raise BoxError("binding_mismatch", "serving startup did not load the recorded parent")
    if modules is None:
        module = identifier(module)
        parent_hash = bootstrap["parent_hash"]
        parent_modules = {module: parent_hash}
        package = module.split(".", 1)[0]
        roots = config.source_roots or {}
        configured_root = roots.get(module) or roots.get(package)
        source_root = Path(configured_root).resolve(strict=True) if configured_root else None
        if source_root is None or not source_root.is_relative_to(loaded_root):
            raise BoxError("binding_mismatch", "serving startup did not load the recorded parent")
        source_roots = {package: source_root}
    else:
        if not isinstance(modules, Sequence) or isinstance(modules, (str, bytes)) or not modules:
            raise BoxError("invalid_request", "modules must be a nonempty sequence of module names")
        modules = tuple(identifier(name) for name in modules)
        names = set(modules)
        if len(names) != len(modules):
            raise BoxError("invalid_request", "modules repeats an enrolled module")
        manifest = bootstrap.get("parent_modules")
        try:
            parent_hash = runtime_manifest_digest(manifest)
        except BoxError as exc:
            raise BoxError("binding_mismatch", "invalid recorded parent manifest") from exc
        if manifest.keys() != names or parent_hash != bootstrap.get("parent_hash"):
            raise BoxError("binding_mismatch", "recorded parent module manifest does not match")
        parent_modules = {name: manifest[name] for name in modules}
        source_roots = _compound_source_roots(config, modules, loaded_root)
        if set(config.preload_modules) - names or config.preload_core_modules:
            raise BoxError("binding_mismatch", "worker preloads are outside the enrolled manifest")
        # Explicit role lists disable implicit worker module discovery.
        config = replace(config, preload_modules=modules, preload_core_modules=())
    identity = Identity.parse(bootstrap["identity"])
    engine, sampling_factory = _start_engine(config)
    try:
        frontend = VllmAscendFrontend(engine, config, sampling_params_factory=sampling_factory)
        boot_args = (asdict(identity), config.to_dict())
        if modules is not None:
            boot_args += (False, str(loaded_root))
        remaining = deadline - monotonic()
        worker = await asyncio.wait_for(
            frontend.rpc("box_boot", *boot_args, timeout=remaining),
            timeout=remaining,
        )
        if "error" in worker:
            error = worker["error"]
            raise BoxError(error["code"], error["reason"])
        _verify_worker(worker, identity, config, source_roots)
        if modules is not None and worker.get("managed_modules") != sorted(parent_modules):
            raise BoxError("binding_mismatch", "worker registry differs from the enrolled manifest")
        frontend.prefix_cache_enabled = worker["prefix_cache_enabled"]
        frontend.reset_items = config.reset_items
        await asyncio.wait_for(
            _verify_parent(frontend, identity, parent_modules, deadline),
            timeout=deadline - monotonic(),
        )
        admission = ServingAdmission(
            _EagerEndpoint(frontend, identity), profile=bootstrap["profile"],
            loaded_root=loaded_root, loaded_revision=loaded_revision, parent_hash=parent_hash,
            allow_compound=modules is not None,
            baseline_modules=parent_modules if modules is not None else None,
            worker_check_evidence=modules is not None,
        )
        service = EagerBoxServing(frontend, admission, worker)
        server = await asyncio.start_unix_server(
            service._connection, path=bootstrap["socket"], limit=MAX_MESSAGE_BYTES + 1,
        )
        async with server:
            yield service
    finally:
        engine.shutdown()
