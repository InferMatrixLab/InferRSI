"""Frozen service-reuse protocol for the owned single-NPU eager qualification."""

import asyncio
import json
import os
import socket
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter_ns, sleep
from uuid import uuid4

from ascend_eager_attestation import eager_config, reject_model_redirect, verify_model_inputs

from inferrsi.box.protocol import MAX_MESSAGE_BYTES, decode, fields
from inferrsi.box.repos.vllm_ascend.runtime import _start_engine
from inferrsi.box.repos.vllm_ascend.serving import serve_eager_box
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json

RUNNER_MODULE = "vllm_ascend.worker.v2.model_runner"
TARGET = "NPUModelRunner.sample"
WITNESS = f"{RUNNER_MODULE}:{TARGET}"
RUNNER_SOURCE = Path(*RUNNER_MODULE.split(".")).with_suffix(".py")


@asynccontextmanager
async def generation(config, revision):
    if path := os.environ.get("INFERRSI_BOX_SERVICE"):
        bootstrap = service_io.read(Path(path))
        async with serve_eager_box(
            config, bootstrap, module=RUNNER_MODULE, loaded_revision=revision,
            deadline=bootstrap["startup_deadline"],
        ) as service:
            frontend = service._frontend
            verify_model_inputs(config.model, frontend.engine.model_config)
            yield service, frontend.sampling_params_factory(config.default_sampling_params)
        return

    engine, make_sampling_params = _start_engine(config)
    try:
        verify_model_inputs(config.model, engine.model_config)
        params = make_sampling_params(config.default_sampling_params)

        class Independent:
            async def generate(self, prompt, _, emit, *, stage_id=None):
                if stage_id is not None:
                    raise ValueError("independent service cannot receive a hot stage")
                request_id = uuid4().hex
                collector = await engine.add_request(request_id, prompt, params)
                try:
                    output = await collector.get()
                    while not output.finished:
                        output = await collector.get()
                    if output.request_id != request_id:
                        raise ValueError("independent service returned an unrelated request")
                    await emit(output, None)
                finally:
                    collector.close()

        yield Independent(), params
    finally:
        engine.shutdown()


def native_bytes(origin, expected):
    if not origin.is_file() or origin.is_symlink() or origin.stat().st_size != expected["size"]:
        raise ValueError("native Ascend input is missing or has a different size")
    content = origin.read_bytes()
    if sha256(content).hexdigest() != expected["sha256"]:
        raise ValueError("native Ascend input differs from the frozen artifact")
    return content


def precheck(workspace, plan):
    reject_model_redirect()
    for name, expected in plan["native_files"].items():
        origin = service_io.safe_path(Path(plan["native_root"]), name)
        target = service_io.safe_path(workspace, name)
        if target.exists():
            raise ValueError("native inputs cannot replace retained source")
        content = native_bytes(origin, expected)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        target.chmod(origin.stat().st_mode & 0o777)


async def serve(workspace, receipt, binding, plan):
    import torch

    reject_model_redirect()
    if torch.npu.device_count() != 1:
        raise ValueError("the eager Harness arm requires one visible leased NPU")
    config = replace(
        eager_config(
            plan["model"], plan["vllm_root"], workspace, plan["versions"],
            max_tokens=plan["max_tokens"],
        ),
        allowed_modules=(RUNNER_MODULE,), allowed_targets=(WITNESS,),
    )
    ready = {
        "ready": True,
        "ownership": "local_process_domain",
        "owner_pid": os.getpid(),
        "loaded_root": str(workspace.resolve()),
        "loaded_revision": binding["revision"],
    }
    async with generation(config, binding["revision"]) as (service, params):

        async def handle(reader, writer):
            async def send(value):
                writer.write(json.dumps(value, allow_nan=False).encode() + b"\n")
                await writer.drain()

            try:
                request = json.loads(await reader.readline())
                if request == {"action": "ready"}:
                    await send(ready)
                elif request == {"action": "stop"}:
                    await send({"cleanup_complete": True})
                elif set(request) == {"action", "stage_id"} and request["action"] == "generate":

                    async def emit(output, lineage):
                        if not output.finished or len(output.outputs) != 1:
                            raise ValueError("qualification expected one final completion")
                        completion = output.outputs[0]
                        await send(
                            {
                                "token_ids": list(completion.token_ids),
                                "text": completion.text,
                                "lineage": lineage,
                            }
                        )

                    await service.generate(
                        plan["prompt"], params, emit, stage_id=request["stage_id"]
                    )
                else:
                    raise ValueError("unknown qualification request")
            finally:
                writer.close()
                await writer.wait_closed()

        listener = await asyncio.start_server(handle, "127.0.0.1", 0, limit=MAX_MESSAGE_BYTES)
        async with listener:
            atomic_write_json(receipt, {"port": listener.sockets[0].getsockname()[1]})
            await listener.serve_forever()


def client(phase, receipt, result_path, binding, plan):
    timeout = plan["sampling"]["stage_timeout_seconds"]
    deadline = monotonic() + timeout
    while not receipt.is_file():
        if monotonic() >= deadline:
            raise TimeoutError("qualification did not publish a service endpoint")
        sleep(0.02)
    port = service_io.read(receipt)["port"]
    stage = os.environ.get("INFERRSI_BOX_STAGE")

    def request(action):
        data = {"action": action}
        if action == "generate":
            data["stage_id"] = stage
        begin = perf_counter_ns()
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as channel:
            channel.sendall(json.dumps(data).encode() + b"\n")
            with channel.makefile("rb") as reader:
                value = json.loads(reader.readline(MAX_MESSAGE_BYTES))
        return value, (perf_counter_ns() - begin) / 1_000_000

    document = {"status": "completed", "binding": binding}
    if phase in {"ready", "stop"}:
        document.update(request(phase)[0])
    else:
        scenario = plan["scenario"]
        quality = plan["quality"]
        count = {"warmup": 1, "measure": scenario["requests"], "quality": quality["samples"]}[phase]
        samples = [request("generate") for _ in range(count)]
        outputs = [{"token_ids": value["token_ids"], "text": value["text"]} for value, _ in samples]
        document["outputs"] = outputs
        if phase == "measure":
            document["scenarios"] = {
                scenario["id"]: {
                    "workload": scenario["workload"],
                    "requests": count,
                    "successes": count,
                    "latency_ms": mean(timing for _, timing in samples),
                    "units": {plan["objective"]: "ms"},
                }
            }
        if phase == "quality":
            document.update(
                dataset=quality["dataset"],
                scorer=quality["scorer"],
                unit=quality["unit"],
                samples=count,
                exact=int(all(output == plan["parent_output"] for output in outputs)),
            )
        if stage:
            document["box_requests"] = [value["lineage"] for value, _ in samples]
            # This is a frozen negative control. Each sample was first issued to the live
            # generation route. Only the final reactivation gets a stale collector receipt.
            cached = receipt.with_name("previous-activation.json")
            candidate = result_path.parents[2].name
            if phase == "measure" and candidate == "candidate-001" and not cached.exists():
                atomic_write_json(cached, {"requests": document["box_requests"]})
            if phase == "measure" and candidate == "candidate-003":
                document["box_requests"] = service_io.read(cached)["requests"]
    atomic_write_json(result_path, document)


def read_workload(path):
    # This is a frozen input manifest, so native file hashes are part of its schema.
    # Attempt requests, service receipts and stage results use service_io instead.
    if path.is_symlink() or not path.is_file():
        raise ValueError("frozen workload input must be a direct regular file")
    with path.open("rb") as stream:
        value = decode(stream.read(MAX_MESSAGE_BYTES + 1))
    return fields(
        value,
        {
            "schema_version",
            "model",
            "vllm_root",
            "native_root",
            "native_files",
            "versions",
            "prompt",
            "max_tokens",
            "parent_output",
            "scenario",
            "objective",
            "quality",
            "sampling",
        },
    )


def main():
    phase, workspace, receipt, result = sys.argv[1:]
    binding = service_io.read(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]))
    plan = read_workload(Path(__file__).with_name("workload.json"))
    if phase == "precheck":
        precheck(Path(workspace), plan)
        atomic_write_json(Path(result), {"status": "completed", "passed": True})
    elif phase == "service":
        asyncio.run(serve(Path(workspace), Path(receipt), binding, plan))
    else:
        client(phase, Path(receipt), Path(result), binding, plan)


if __name__ == "__main__":
    main()
