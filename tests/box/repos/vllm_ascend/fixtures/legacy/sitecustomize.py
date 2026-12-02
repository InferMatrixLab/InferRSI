"""Inject a synthetic activation failure only in this owned test container."""

import json
import os
from pathlib import Path

from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.protocol import Command, decode
from inferrsi.box.repos.vllm_common.worker_base import WorkerService as _WorkerService

target_module = "vllm.model_executor.models.qwen3"
target = "Qwen3ForCausalLM.forward"
patch_id = "supplemental-first-activation"
mode = os.environ["INFERRSI_ACTIVATION_FIXTURE_MODE"]
marker = Path("/result/activation-injected.json")
worker_reply = Path("/result/activation-worker-reply.json")
activate = ManagedModule.activate
exchange = _WorkerService.exchange
observed = []


def fail_first_activation(managed):
    if managed.module.__name__ != target_module or not observed:
        return activate(managed)
    if marker.exists():
        return activate(managed)
    binding = managed.bindings[target]
    assert binding.function.__code__ is binding.canonical_code
    observed[0] = binding
    if mode == "partial":
        binding.function.__code__ = binding.live_code
    marker.write_text(
        json.dumps(
            {
                "mode": mode,
                "worker_pid": os.getpid(),
                "wrote_partial_code": binding.function.__code__ is binding.live_code,
            }
        )
        + "\n"
    )
    raise RuntimeError("synthetic first-time activation failure")


def capture_worker_receipt(self, data, cache_cleared):
    command = Command.parse(data)
    if command.operation != "install" or command.payload.get("patch_id") != patch_id:
        return exchange(self, data, cache_cleared)
    observed[:] = [None]
    try:
        wire = exchange(self, data, cache_cleared)
        receipt = decode(wire)
        binding = observed[0]
        worker_reply.write_text(
            json.dumps(
                {
                    "code": receipt["code"],
                    "phase": receipt["phase"],
                    "worker_pid": os.getpid(),
                    "endpoint_isolated": self.endpoint._isolated,
                    "registered": target_module in self.endpoint.log.modules,
                    "canonical_restored": (
                        binding is not None and binding.function.__code__ is binding.canonical_code
                    ),
                    "cache_cleared": cache_cleared,
                }
            )
            + "\n"
        )
        return wire
    finally:
        observed.clear()


ManagedModule.activate = fail_first_activation
_WorkerService.exchange = capture_worker_receipt
