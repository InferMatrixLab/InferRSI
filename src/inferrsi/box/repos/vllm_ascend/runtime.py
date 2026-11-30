"""Private AsyncLLM frontend started inside the owned process domain."""

import asyncio
import json
import os
import sys
from pathlib import Path
from time import monotonic

from ...protocol import (
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    BoxError,
    Command,
    decode,
    encode,
    receipt,
    validate_receipt,
)
from .profile import RESET_ITEMS, RuntimeProfile, workload

_WORKER_EXTENSION = "inferrsi.box.repos.vllm_ascend.worker.AscendEagerWorkerExtension"


class _Frontend:
    def __init__(self, engine, sampling_params):
        self.engine = engine
        self.sampling_params = sampling_params
        self.isolated = False
        self.lock = asyncio.Lock()

    async def rpc(self, method, *args, timeout=None):
        responses = await self.engine.collective_rpc(method, args=args, timeout=timeout)
        if not isinstance(responses, list) or len(responses) != 1:
            raise BoxError("in_doubt", "RPC did not prove one worker response")
        return responses[0]

    async def handle(self, data):
        command = Command.parse(data)
        if command.operation == "check":
            return await self._check(command, data)
        if command.operation not in MUTATIONS:
            return await self.rpc(
                "box_eager_exchange", data, False, timeout=self._remaining(command)
            )

        # This frontend is the only request issuer. Every previous command
        # holding the connection lock drained through its final output.
        await self.engine.pause_generation(mode="wait", clear_cache=False)
        prepared = await self.rpc("box_eager_prepare", data, timeout=self._remaining(command))
        if set(prepared) == {"rejection"}:
            reply = prepared["rejection"]
            rejected, _ = validate_receipt(command, reply, {}, {}, RESET_ITEMS)
            if rejected["phase"] not in {"rejected", "in_doubt"}:
                raise BoxError("in_doubt", "worker preflight did not return a rejection")
            if rejected["code"] == "in_doubt":
                self.isolated = True
            else:
                self._remaining(command)
                await self.engine.resume_generation()
            return reply
        if prepared != {"authorized": command.transaction_id}:
            raise BoxError("in_doubt", "worker prepared a different mutation")
        self._remaining(command)
        if await self.engine.reset_prefix_cache() is not True:
            raise BoxError("in_doubt", "scheduler did not clear its idle prefix cache")
        try:
            result = await self.rpc(
                "box_eager_exchange", data, True, timeout=self._remaining(command)
            )
            committed = decode(result)["code"] == "ok"
        except Exception:
            committed = False
        if not committed:
            # The prior cache contents cannot be recovered. Even a worker
            # rollback can attest only its already-cleared transaction input.
            self.isolated = True
            return encode(
                receipt(
                    command,
                    command.expected,
                    "in_doubt",
                    phase="in_doubt",
                    details={"reason": "worker did not commit after scheduler cache clear"},
                )
            )
        self._remaining(command)
        await self.engine.resume_generation()
        return result

    @staticmethod
    def _remaining(command):
        seconds = command.deadline - monotonic()
        if seconds <= 0:
            raise TimeoutError("Ascend command expired")
        return seconds

    async def _check(self, command, data):
        armed = await self.rpc("box_eager_arm", data, timeout=self._remaining(command))
        if "rejection" in armed:
            return armed["rejection"]
        name, prompt, _ = workload(command)
        external_id = armed["external_id"]
        if name == "tokenize":
            output = {
                "external_id": external_id,
                "internal_id": None,
                "token_ids": self.engine.get_tokenizer().encode(prompt),
                "text": "",
            }
        else:
            output = await self._generate(command, external_id, prompt)
        return await self.rpc("box_eager_finish", data, output, timeout=self._remaining(command))

    async def _generate(self, command, external_id, prompt):
        collector = None
        try:
            collector = await self.engine.add_request(external_id, prompt, self.sampling_params)
            result = await collector.get()
            while not result.finished:
                result = await collector.get()
            if result.request_id != external_id or len(result.outputs) != 1:
                raise BoxError("in_doubt", "frontend observed a different request completion")
            completion = result.outputs[0]
            return {
                "external_id": result.request_id,
                "internal_id": collector.request_id,
                "token_ids": list(completion.token_ids),
                "text": completion.text,
            }
        except BaseException:
            # Even if abort succeeds, the worker observation could still be
            # armed. Require verified process-domain cleanup before reuse.
            self.isolated = True
            remaining = command.deadline - monotonic()
            if collector is not None and remaining > 0:
                await asyncio.wait_for(
                    self.engine.abort(collector.request_id, internal=True),
                    timeout=remaining,
                )
            raise
        finally:
            if collector is not None:
                collector.close()

    async def connection(self, reader, writer):
        try:
            async with self.lock:
                if self.isolated:
                    return
                frame = await reader.readline()
                if not frame.endswith(b"\n"):
                    return
                command = Command.parse(frame[:-1])
                self._remaining(command)
                operation = asyncio.create_task(self.handle(frame[:-1]))
                disconnected = asyncio.create_task(reader.read(1))
                try:
                    complete, _ = await asyncio.wait(
                        (operation, disconnected),
                        timeout=self._remaining(command),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if operation not in complete or disconnected in complete:
                        self.isolated = True
                        return
                    reply = operation.result()
                    if decode(reply)["code"] == "in_doubt":
                        self.isolated = True
                    self._remaining(command)
                    writer.write(reply + b"\n")
                    await writer.drain()
                finally:
                    for task in (operation, disconnected):
                        task.cancel()
                    await asyncio.gather(operation, disconnected, return_exceptions=True)
        except (OSError, ValueError, BoxError):
            self.isolated = True
        except Exception:
            self.isolated = True
            raise
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                self.isolated = True


def _start_engine(profile, probe_graph):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    import vllm
    import vllm_ascend
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    profile.check_versions()
    profile.check_package("vLLM", vllm, profile.vllm_root)
    profile.check_package("vLLM-Ascend", vllm_ascend, profile.ascend_root)
    graph = (
        {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
        if probe_graph
        else {
            "cudagraph_mode": "NONE",
        }
    )
    engine_args = AsyncEngineArgs(
        model=profile.model,
        dtype="bfloat16",
        enforce_eager=not probe_graph,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        distributed_executor_backend="mp",
        worker_extension_cls=_WORKER_EXTENSION,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        gpu_memory_utilization=0.2,
        enable_prefix_caching=True,
        enable_lora=False,
        seed=1024,
        compilation_config={"mode": 0, **graph},
        additional_config={"ascend_compilation_config": {"enable_npugraph_ex": False}},
        disable_log_stats=True,
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=1,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    return AsyncLLM.from_engine_args(engine_args), params


def _write_ready(directory, **details):
    temporary = directory / "ready.tmp"
    temporary.write_text(json.dumps({"pid": os.getpid(), **details}), encoding="utf-8")
    temporary.replace(directory / "ready.json")


async def _serve(config_path):
    directory = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    profile = RuntimeProfile(**config["profile"])
    engine = None
    try:
        try:
            engine, params = _start_engine(profile, config["graph_probe"])
            frontend = _Frontend(engine, params)
            worker = await frontend.rpc(
                "box_eager_boot",
                config["identity"],
                config["profile"],
                config["source_hash"],
            )
            if "error" in worker:
                error = worker["error"]
                raise BoxError(error["code"], error["reason"])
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
