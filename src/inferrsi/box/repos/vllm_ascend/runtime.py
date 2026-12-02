"""Private AsyncLLM frontend with generic checks, optional cache reset, and error tiers."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from time import monotonic
from typing import Any

from ...protocol import (
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    SCHEMA_VERSION,
    BoxError,
    Command,
    decode,
    encode,
    receipt,
    validate_receipt,
)
from ..vllm_common.core_hook import remaining as _remaining_seconds
from ..vllm_common.host import write_ready as _write_ready
from .config import VllmAscendConfig, parse_workload


def _structured_error(code: str, reason: str) -> bytes:
    return encode({"schema_version": SCHEMA_VERSION, "code": code, "reason": reason})


class VllmAscendFrontend:
    """Private request and Box control frontend owning one vLLM-Ascend AsyncLLM instance."""

    def __init__(
        self,
        engine: Any,
        config: VllmAscendConfig,
        *,
        sampling_params_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        prefix_cache_enabled: bool | None = None,
    ):
        self.engine = engine
        self.config = config
        self.prefix_cache_enabled = (
            config.prefix_caching_enabled
            if prefix_cache_enabled is None
            else bool(prefix_cache_enabled)
        )
        self.reset_items = (
            ("requests", "prefix_cache") if self.prefix_cache_enabled else ("requests",)
        )
        self.sampling_params_factory = sampling_params_factory
        self.isolated = False
        self.lock = asyncio.Lock()

    async def rpc(self, method: str, *args: Any, timeout: float | None = None) -> Any:
        responses = await self.engine.collective_rpc(method, args=args, timeout=timeout)
        if not isinstance(responses, list) or len(responses) != 1:
            raise BoxError("in_doubt", "RPC did not prove one worker response")
        return responses[0]

    def _error(
        self,
        command: Command,
        reason: str,
        *,
        code: str = "in_doubt",
        isolate: bool = True,
    ) -> bytes:
        if isolate:
            self.isolated = True
        phase = "in_doubt" if code == "in_doubt" else "rejected"
        return encode(
            receipt(command, command.expected, code, phase=phase, details={"reason": reason})
        )

    @staticmethod
    def _is_verified_rollback(command: Command, result_doc: Mapping[str, Any]) -> bool:
        details = result_doc.get("details")
        if (
            result_doc.get("phase") != "rolled_back"
            or not isinstance(details, Mapping)
            or details.get("restored_request_state") is not True
        ):
            return False
        if command.operation == "install":
            module = command.payload.get("module")
            targets = command.payload.get("targets")
            bindings = details.get("bindings")
            sources = details.get("source_hashes")
            if (
                not isinstance(module, str)
                or not isinstance(targets, list)
                or not isinstance(bindings, Mapping)
                or not isinstance(sources, Mapping)
                or not set(targets) <= set((bindings.get(module) or {}).keys())
                or sources.get(module) != command.payload.get("base_hash")
            ):
                return False
        return True

    @staticmethod
    def _remaining(command: Command) -> float:
        return _remaining_seconds(command.deadline)

    def _build_sampling_params(self, overrides: Mapping[str, Any]) -> Any:
        merged = {**self.config.default_sampling_params, **overrides}
        if self.sampling_params_factory is not None:
            return self.sampling_params_factory(merged)
        return merged

    async def _resume(self, command: Command, state: dict[str, Any], label: str) -> bytes | None:
        try:
            self._remaining(command)
            await self.engine.resume_generation()
            state["paused"] = False
            return None
        except Exception as exc:
            return self._error(command, f"failed to resume after {label}: {exc}")

    async def handle(self, data: bytes, *, state: dict[str, Any] | None = None) -> bytes:
        if state is None:
            state = {"commit_entered": False, "paused": False, "armed_data": None}
        command = Command.parse(data)
        if self.isolated:
            return self._error(command, "frontend is isolated")
        if command.operation == "check":
            return await self._check(command, data, state)
        if command.operation not in MUTATIONS:
            try:
                reply = await self.rpc(
                    "box_exchange", data, False, timeout=self._remaining(command)
                )
            except (TimeoutError, OSError, BoxError) as exc:
                return self._error(command, str(exc))
            if decode(reply)["code"] == "in_doubt":
                self.isolated = True
            return reply
        return await self._mutate(command, data, state)

    async def _mutate(
        self,
        command: Command,
        data: bytes,
        state: dict[str, Any],
    ) -> bytes:
        await self.engine.pause_generation(mode="wait", clear_cache=False)
        state["paused"] = True
        try:
            prepared = await self.rpc("box_prepare", data, timeout=self._remaining(command))
        except Exception as exc:
            return self._error(command, f"worker prepare failed: {exc}")
        if isinstance(prepared, dict) and set(prepared) == {"rejection"}:
            reply = prepared["rejection"]
            rejected, _ = validate_receipt(command, reply, {}, {}, self.reset_items)
            if rejected["phase"] not in {"rejected", "in_doubt"}:
                self.isolated = True
                raise BoxError("in_doubt", "worker preflight did not return a rejection")
            if rejected["code"] == "in_doubt":
                self.isolated = True
            else:
                self._remaining(command)
                await self.engine.resume_generation()
                state["paused"] = False
            return reply
        if prepared != {"authorized": command.transaction_id}:
            self.isolated = True
            raise BoxError("in_doubt", "worker prepared a different mutation")

        state["commit_entered"] = True
        cache_cleared = False
        if self.prefix_cache_enabled:
            self._remaining(command)
            if await self.engine.reset_prefix_cache() is not True:
                self.isolated = True
                raise BoxError("in_doubt", "scheduler did not clear its idle prefix cache")
            cache_cleared = True

        try:
            result = await self.rpc(
                "box_exchange", data, cache_cleared, timeout=self._remaining(command)
            )
            result_doc = decode(result)
            result_code = result_doc["code"]
        except Exception:
            result, result_doc, result_code = None, {}, "in_doubt"

        if result_code == "ok":
            return await self._resume(command, state, "commit") or result
        if (
            not cache_cleared
            and result is not None
            and result_code == "rolled_back"
            and self._is_verified_rollback(command, result_doc)
        ):
            return await self._resume(command, state, "rollback") or result
        reason = (
            "worker did not commit after scheduler cache clear"
            if cache_cleared
            else "worker mutation did not settle cleanly"
        )
        return self._error(command, reason)

    async def _abort_armed(
        self,
        command: Command,
        data: bytes,
        state: dict[str, Any],
        reason: str,
    ) -> bytes:
        try:
            reply = await self.rpc(
                "box_abort_arm", data, reason, timeout=self._remaining(command)
            )
            if decode(reply)["code"] == "in_doubt":
                self.isolated = True
            state["armed_data"] = None
            return reply
        except Exception as exc:
            return self._error(command, f"could not recover after workload failure: {exc}")

    async def _check(
        self,
        command: Command,
        data: bytes,
        state: dict[str, Any],
    ) -> bytes:
        try:
            name, parsed = parse_workload(command)
        except BoxError as exc:
            return self._error(command, str(exc), code=exc.code, isolate=False)
        try:
            armed = await self.rpc("box_arm", data, timeout=self._remaining(command))
        except Exception as exc:
            return self._error(command, f"worker arm failed: {exc}")
        if isinstance(armed, dict) and "rejection" in armed:
            reply = armed["rejection"]
            if decode(reply)["code"] == "in_doubt":
                self.isolated = True
            return reply
        if not isinstance(armed, dict) or not isinstance(armed.get("external_ids"), list):
            self.isolated = True
            raise BoxError("in_doubt", "worker arm returned malformed correlation IDs")

        external_ids = armed["external_ids"]
        state["armed_data"] = data
        try:
            if name == "tokenize":
                output = self._run_tokenize(external_ids, parsed["prompts"], parsed["multi"])
            else:
                output = await self._run_generate(
                    command,
                    external_ids,
                    parsed["prompts"],
                    parsed["multi"],
                    parsed["sampling_params"],
                )
        except (TimeoutError, asyncio.CancelledError) as exc:
            return self._error(command, str(exc) or "request timed out or cancelled")
        except BoxError as exc:
            if exc.code == "in_doubt":
                return self._error(command, str(exc))
            return await self._abort_armed(command, data, state, str(exc))
        except Exception as exc:
            return await self._abort_armed(command, data, state, str(exc))

        state["commit_entered"] = True
        try:
            reply = await self.rpc("box_finish", data, output, timeout=self._remaining(command))
        except Exception as exc:
            return self._error(command, f"worker finish failed: {exc}")
        state["armed_data"] = None
        if decode(reply)["code"] == "in_doubt":
            self.isolated = True
        return reply

    def _run_tokenize(
        self,
        external_ids: list[str],
        prompts: list[str],
        multi: bool,
    ) -> dict[str, Any]:
        tokenizer = self.engine.get_tokenizer()
        entries = [
            {
                "external_id": external_id,
                "internal_id": None,
                "token_ids": list(tokenizer.encode(prompt)),
                "text": "",
            }
            for external_id, prompt in zip(external_ids, prompts, strict=True)
        ]
        return {"outputs": entries} if multi else entries[0]

    async def _run_generate(
        self,
        command: Command,
        external_ids: list[str],
        prompts: list[str],
        multi: bool,
        sampling_overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        sampling_params = self._build_sampling_params(sampling_overrides)
        entries = [
            await self._generate_one(command, external_id, prompt, sampling_params)
            for external_id, prompt in zip(external_ids, prompts, strict=True)
        ]
        return {"outputs": entries} if multi else entries[0]

    async def _generate_one(
        self,
        command: Command,
        external_id: str,
        prompt: str,
        sampling_params: Any,
    ) -> dict[str, Any]:
        collector = None
        try:
            collector = await asyncio.wait_for(
                self.engine.add_request(external_id, prompt, sampling_params),
                timeout=self._remaining(command),
            )
            result = await asyncio.wait_for(collector.get(), timeout=self._remaining(command))
            while not result.finished:
                result = await asyncio.wait_for(collector.get(), timeout=self._remaining(command))
            if result.request_id != external_id or len(result.outputs) != 1:
                raise BoxError("in_doubt", "frontend observed a different request completion")
            completion = result.outputs[0]
            return {
                "external_id": result.request_id,
                "internal_id": getattr(collector, "request_id", None),
                "token_ids": list(completion.token_ids),
                "text": completion.text,
            }
        except BaseException:
            if collector is not None:
                remaining = command.deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Ascend command expired during request abort")
                try:
                    await asyncio.wait_for(
                        self.engine.abort(collector.request_id, internal=True),
                        timeout=remaining,
                    )
                except Exception as abort_exc:
                    raise BoxError(
                        "in_doubt",
                        f"failed to abort in-flight request: {abort_exc}",
                    ) from abort_exc
            raise
        finally:
            if collector is not None:
                collector.close()

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        state: dict[str, Any] = {"commit_entered": False, "paused": False, "armed_data": None}
        try:
            async with self.lock:
                frame = await reader.readline()
                if not frame or not frame.endswith(b"\n"):
                    return
                raw_frame = frame[:-1]
                try:
                    command = Command.parse(raw_frame)
                except BoxError as exc:
                    writer.write(_structured_error(exc.code, str(exc)) + b"\n")
                    await writer.drain()
                    return
                if self.isolated:
                    writer.write(self._error(command, "frontend is isolated") + b"\n")
                    await writer.drain()
                    return
                if monotonic() >= command.deadline:
                    reply = self._error(
                        command,
                        "command expired before admission",
                        code="deadline_exceeded",
                        isolate=False,
                    )
                    writer.write(reply + b"\n")
                    await writer.drain()
                    return

                operation = asyncio.create_task(self.handle(raw_frame, state=state))
                disconnected = asyncio.create_task(reader.read(1))
                try:
                    complete, _ = await asyncio.wait(
                        (operation, disconnected),
                        timeout=self._remaining(command),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if operation not in complete or disconnected in complete:
                        for task in (operation, disconnected):
                            task.cancel()
                        await asyncio.gather(operation, disconnected, return_exceptions=True)
                        if state["commit_entered"] or state["armed_data"] is not None:
                            self.isolated = True
                            return
                        try:
                            if command.operation in MUTATIONS:
                                await self.rpc("box_cancel_prepare", raw_frame, timeout=5.0)
                            if state["paused"]:
                                await self.engine.resume_generation()
                                state["paused"] = False
                        except Exception:
                            self.isolated = True
                        return
                    reply = operation.result()
                    if decode(reply)["code"] == "in_doubt":
                        self.isolated = True
                    if monotonic() >= command.deadline:
                        if state["commit_entered"]:
                            self.isolated = True
                        return
                    writer.write(reply + b"\n")
                    await writer.drain()
                finally:
                    for task in (operation, disconnected):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(operation, disconnected, return_exceptions=True)
        except (OSError, ValueError, BoxError):
            if state["commit_entered"] or state["armed_data"] is not None or state["paused"]:
                self.isolated = True
        except Exception:
            self.isolated = True
            raise
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                if state["commit_entered"]:
                    self.isolated = True


def _start_engine(config: VllmAscendConfig):
    for key, value in config.effective_env().items():
        os.environ[key] = value

    import vllm  # noqa: F401
    import vllm_ascend  # noqa: F401
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    config.check_versions()
    config.check_source_roots(sys.modules)

    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**config.effective_engine_args()))

    def make_sampling_params(overrides: Mapping[str, Any]):
        params = dict(overrides)
        params.setdefault("output_kind", RequestOutputKind.FINAL_ONLY)
        return SamplingParams(**params)

    return engine, make_sampling_params


async def _serve(config_path: Path) -> None:
    directory = config_path.parent
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = VllmAscendConfig.from_dict(raw["config"])
    engine = None
    try:
        try:
            engine, sampling_factory = _start_engine(config)
            frontend = VllmAscendFrontend(
                engine, config, sampling_params_factory=sampling_factory
            )
            worker = await frontend.rpc("box_boot", raw["identity"], config.to_dict())
            if isinstance(worker, dict) and "error" in worker:
                error = worker["error"]
                raise BoxError(error["code"], error["reason"])
            frontend.prefix_cache_enabled = bool(worker["prefix_cache_enabled"])
            frontend.reset_items = (
                ("requests", "prefix_cache")
                if frontend.prefix_cache_enabled
                else ("requests",)
            )
        except BoxError as exc:
            _write_ready(directory, error={"code": exc.code, "reason": str(exc)})
            await asyncio.Event().wait()
            return
        server = await asyncio.start_unix_server(
            frontend.connection,
            path=directory / "control.sock",
            limit=MAX_MESSAGE_BYTES + 1,
        )
        async with server:
            _write_ready(directory, worker=worker)
            await server.serve_forever()
    finally:
        if engine is not None:
            engine.shutdown()


if __name__ == "__main__":
    asyncio.run(_serve(Path(sys.argv[1])))
