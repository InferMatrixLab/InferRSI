"""Private frontend and request ingress for an owned Ascend group."""

import asyncio
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

from ...group_protocol import GROUP_SCHEMA_VERSION, GroupCommand, Member, collect, group_receipt
from ...protocol import MAX_MESSAGE_BYTES, BoxError, Identity, decode, encode, fields
from .aclgraph_group import GRAPH_OPT_IN, graph_write
from .aclgraph_hot_qualification import configure_hot_qualification
from .admission_qualification import admission_request, frontend_admission
from .encoder_qualification import OUTPUT_TOKENS, encoder_request
from .group_engine import OPT_IN, UTILITY, WORKER_EXTENSION
from .group_profile import GroupProfile, verify_model_inputs
from .group_witness import completion_payload, external_id
from .triton_group import IHC_BOOT
from .triton_profile import IHC_PROMPT

_GRAPH_PROMPT = "Complete the phrase with a city: the capital of France is"


def frame(**kwargs):
    return encode({"schema_version": GROUP_SCHEMA_VERSION, **kwargs})


class Frontend:
    def __init__(
        self,
        engine,
        params,
        identity,
        members,
        *,
        aclgraph=False,
        triton=False,
        qualify_admission=False,
        image_request=None,
    ):
        self.engine = engine
        self.params = params
        self.identity = identity
        self.members = {member.participant: member for member in members}
        self.lock = asyncio.Lock()
        self.pending = self.last_phase = None
        self.isolated = False
        self.aclgraph = aclgraph
        self.triton = triton
        self.qualify_admission = qualify_admission
        self.image_request = image_request

    async def utility(self, data, output=None, *, action="exchange"):
        return await self.engine.engine_core.call_utility_async(
            UTILITY,
            frame(
                instance_id=self.identity.instance_id,
                action=action,
                data=data.decode("ascii"),
                output=output,
            ),
        )

    def same_transaction(self, command):
        if self.pending is None or replace(self.pending, phase=command.phase) != command:
            raise BoxError("in_doubt", "frontend operation differs from the active transaction")

    async def exchange(self, command):
        if command.expected != self.identity:
            raise BoxError("in_doubt", "frontend activation differs from the operation")
        phase = command.phase
        if phase == "observe":
            if self.pending is not None:
                raise BoxError(
                    "in_doubt", "frontend admission is closed for the active transaction"
                )
            if command.operation == "check":
                if self.qualify_admission and admission_request(command):
                    return await frontend_admission(self, command)
                return await self.generate(command)
        elif phase == "prepare":
            if self.pending is not None:
                raise BoxError("in_doubt", "frontend already holds an active transaction")
            self.pending = command
            await self.engine.pause_generation(mode="wait", clear_cache=False)
            if self.engine.get_num_unfinished_requests() != 0 or not await self.engine.is_paused():
                raise BoxError(
                    "in_doubt", "frontend could not prove that admitted requests drained"
                )
        else:
            self.same_transaction(command)
        rows = await self.utility(command.wire())
        proofs = collect(command, self.members, rows)
        success = all(row["code"] == "ok" for row in proofs.values())
        if success and (self.aclgraph or self.triton) and graph_write(command):
            if self.aclgraph:
                probes, name = await self.probe_graph(command), "aclgraph_probe"
            else:
                probes, name = await self.probe(command, "triton", IHC_PROMPT), "triton_probe"
            rows = [
                group_receipt(
                    command,
                    self.members[key],
                    row["code"],
                    {
                        **row["details"],
                        **({name: probes[key]} if key in probes else {}),
                    },
                )
                for key, row in proofs.items()
            ]
        if self.pending is not None and (phase == "prepare" or success):
            self.last_phase = phase
        return rows

    async def resume(self, command):
        self.same_transaction(command)
        if self.last_phase not in {"commit", "rollback", "discard"}:
            raise BoxError("in_doubt", "frontend cannot resume an unsettled group")
        await self.engine.resume_generation()
        if await self.engine.is_paused():
            raise BoxError("in_doubt", "EngineCore did not reopen its request ingress")
        if self.last_phase != "discard":
            self.identity = replace(
                self.identity,
                generation=self.identity.generation + 1,
                activation_id=command.activation_id,
            )
        self.pending = self.last_phase = None

    async def generate(self, command):
        request = fields(command.payload, {"workload", "input"})
        if encoder_request(command) and self.image_request is not None and request["input"] is None:
            prompt = {
                "prompt": self.image_request["prompt"],
                "multi_modal_data": {"image": self.image_request["image"].copy()},
            }
        else:
            prompt = fields(request["input"], {"prompt"})["prompt"]
            if (
                request["workload"] != "generate"
                or not isinstance(prompt, str)
                or not 1 <= len(prompt) <= 1024
            ):
                raise BoxError("invalid_request", "request is outside the frozen group workload")
        arm = replace(command, phase="arm")
        rows = collect(arm, self.members, await self.utility(arm.wire()))
        issued = external_id(command)
        if any(
            row["code"] != "ok"
            or row["details"]
            != {
                "external_id": issued,
                "request_id": command.operation_id,
            }
            for row in rows.values()
        ):
            raise BoxError("in_doubt", "some participants did not arm the actual request")
        output = await self.complete_request(issued, prompt)
        return await self.utility(command.wire(), output)

    async def probe_graph(self, command):
        return await self.probe(command, "graph", _GRAPH_PROMPT)

    async def probe(self, command, kind, prompt):
        await self.utility(command.wire(), action=f"{kind}_arm")
        # The socket lock and active transaction keep client admission closed.
        # Only this exact request may run while the scheduler is resumed.
        await self.engine.resume_generation()
        output = await self.complete_request(external_id(command), prompt)
        await self.engine.pause_generation(mode="wait", clear_cache=False)
        if (
            self.engine.get_num_unfinished_requests() != 0
            or not await self.engine.is_paused()
            or await self.engine.reset_prefix_cache() is not True
        ):
            raise BoxError("in_doubt", "private probe did not restore the clean request boundary")
        return await self.utility(command.wire(), output, action=f"{kind}_finish")

    async def complete_request(self, issued, prompt):
        collector = None
        try:
            collector = await self.engine.add_request(issued, prompt, self.params)
            result = await collector.get()
            while not result.finished:
                result = await collector.get()
            if result.request_id != issued or len(result.outputs) != 1:
                raise BoxError("in_doubt", "frontend received an unrelated request output")
            return completion_payload(result, collector.request_id)
        finally:
            if collector is not None:
                collector.close()

    async def route(self, action, command):
        if action == "exchange":
            rows = await self.exchange(command)
            return frame(rows=[row.decode("ascii") for row in rows])
        if action == "resume":
            await self.resume(command)
            return frame(resumed=True)
        raise BoxError("invalid_request", "unknown private group route")

    async def connection(self, reader, writer):
        try:
            async with self.lock:
                if self.isolated:
                    return
                line = await reader.readline()
                if not line.endswith(b"\n"):
                    return
                value = decode(line[:-1], schema_version=GROUP_SCHEMA_VERSION)
                fields(value, {"schema_version", "action", "data"})
                command = GroupCommand.parse(value["data"].encode("ascii"))
                command.require_live()
                operation = asyncio.create_task(self.route(value["action"], command))
                disconnected = asyncio.create_task(reader.read(1))
                try:
                    done, _ = await asyncio.wait(
                        (operation, disconnected),
                        timeout=command.deadline - monotonic(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if operation not in done or disconnected in done:
                        self.isolated = True
                        return
                    reply = operation.result()
                    command.require_live()
                    writer.write(reply + b"\n")
                    await writer.drain()
                finally:
                    for task in (operation, disconnected):
                        task.cancel()
                    await asyncio.gather(operation, disconnected, return_exceptions=True)
        except Exception:
            self.isolated = True
            raise
        finally:
            writer.close()
            await writer.wait_closed()


def start_engine(profile, identity, *, cold=False, cold_source=None, aclgraph_qualification=None):
    if (
        type(cold) is not bool
        or cold
        and profile.triton is None
        or not cold
        and cold_source is not None
    ):
        raise BoxError("invalid_request", "invalid independent iHC launch")
    if cold:
        profile.triton.cold_artifact(cold_source)
    elif profile.triton is not None and not profile.triton.references:
        raise BoxError("restart_required", "hot iHC profile requires frozen fresh outputs")
    configure_hot_qualification(
        profile, identity, independent=cold or aclgraph_qualification is not None
    )
    os.environ[OPT_IN] = identity.instance_id
    if profile.aclgraph:
        os.environ[GRAPH_OPT_IN] = identity.instance_id
    else:
        os.environ.pop(GRAPH_OPT_IN, None)
    if profile.triton is not None:
        os.environ[IHC_BOOT] = frame(
            instance_id=identity.instance_id,
            ascend_root=profile.ascend_root,
            triton=asdict(profile.triton),
            cold=cold,
            cold_source=cold_source,
        ).decode("ascii")
    else:
        os.environ.pop(IHC_BOOT, None)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if plugins := os.environ.get("VLLM_PLUGINS"):
        os.environ["VLLM_PLUGINS"] = ",".join(
            dict.fromkeys([*plugins.split(","), "inferrsi_box_ascend_group"])
        )
    worker_extension = WORKER_EXTENSION
    if aclgraph_qualification is not None:
        from .aclgraph_qualification import configure_launch

        worker_extension = configure_launch(profile, identity, aclgraph_qualification)

    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    profile.check_imports()
    required = {
        "model": profile.model,
        "dtype": "bfloat16",
        "enforce_eager": not profile.aclgraph,
        "tensor_parallel_size": profile.tensor_parallel_size,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": profile.expert_parallel,
        "enable_eplb": False,
        "distributed_executor_backend": "mp",
        "speculative_config": None,
        "enable_prefix_caching": True,
        "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"},
        "additional_config": {"ascend_compilation_config": {"enable_npugraph_ex": False}},
        "worker_extension_cls": worker_extension,
        "max_num_seqs": 1,
        "seed": 1024,
        "disable_log_stats": True,
    }
    if profile.aclgraph:
        required["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1],
            "max_decode_cudagraph_capture_tokens": 1,
            "cudagraph_mm_encoder": False,
        }
        required["additional_config"] = {
            "multistream_overlap_shared_expert": True,
            "ascend_compilation_config": {"enable_npugraph_ex": True},
        }
    if profile.controlled_config is not None:
        required.update(
            max_num_seqs=profile.controlled_config.runner_slots,
            max_num_active_seqs=profile.controlled_config.initial_active_reqs,
            async_scheduling=False,
            scheduler_cls=None,
            mm_processor_cache_gb=0,
        )
    if profile.qualify_encoder is not None:
        required.update(
            model_weights="",
            tokenizer=profile.model,
            hf_config_path=None,
            load_format="safetensors",
            trust_remote_code=False,
        )
    if set(required) & profile.engine_options.keys():
        raise BoxError("invalid_request", "engine options override a frozen group parameter")
    engine_args = AsyncEngineArgs(**profile.engine_options, **required)
    if profile.qualify_encoder is not None:
        model = engine_args.create_model_config()
        verify_model_inputs(profile.model, model)
        if model.is_moe or not model.supports_multimodal_inputs:
            raise BoxError(
                "restart_required", "image qualification requires a dense multimodal model"
            )
    engine = AsyncLLM.from_engine_args(engine_args)
    tokens = (
        OUTPUT_TOKENS if profile.qualify_encoder is not None else (2 if profile.aclgraph else 4)
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=tokens,
        min_tokens=tokens,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    return engine, params


def write_ready(directory, **details):
    temporary = directory / "ready.tmp"
    temporary.write_text(
        json.dumps({"pid": os.getpid(), **details}),
        encoding="utf-8",
    )
    temporary.replace(directory / "ready.json")


async def serve(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    profile = GroupProfile(**config["profile"])
    identity = Identity.parse(config["identity"])
    engine = None
    try:
        engine, params = start_engine(
            profile,
            identity,
            cold=config.get("cold", False),
            cold_source=config.get("cold_source"),
        )
        image_request = None
        if profile.qualify_encoder is not None:
            image_request = {
                "prompt": profile.qualify_encoder.prompt,
                "image": profile.qualify_encoder.load_image(),
            }
        boot = frame(**config)
        rows = await engine.engine_core.call_utility_async(
            UTILITY,
            frame(
                instance_id=identity.instance_id,
                action="boot",
                data=boot.decode("ascii"),
                output=None,
            ),
        )
        members = [
            Member.parse(decode(row, schema_version=GROUP_SCHEMA_VERSION)["member"]) for row in rows
        ]
        frontend = Frontend(
            engine,
            params,
            identity,
            members,
            aclgraph=profile.aclgraph,
            triton=profile.triton is not None,
            qualify_admission=profile.qualify_admission,
            image_request=image_request,
        )
        server = await asyncio.start_unix_server(
            frontend.connection,
            path=path.parent / "control.sock",
            limit=MAX_MESSAGE_BYTES + 1,
        )
        async with server:
            write_ready(path.parent, rows=[row.decode("ascii") for row in rows])
            await server.serve_forever()
    except BoxError as exc:
        write_ready(path.parent, error={"code": exc.code, "reason": str(exc)})
        raise
    finally:
        if engine is not None:
            engine.shutdown()


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1])))
