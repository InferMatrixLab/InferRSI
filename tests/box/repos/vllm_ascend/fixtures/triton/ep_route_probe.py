"""Report stock routed-expert counts only for explicitly armed private checks."""

import json
import os
from functools import wraps
from pathlib import Path

OBSERVE = Path("/result/output/ep-probe-arm.json")
TRACE = Path("/result/output/ep-probe-routing.jsonl")


def received_expert():
    return None


def install_probe():
    if (
        os.environ.get("BOX_TEST_EP_PROBE") != "1"
        or os.environ.get("VLLM_SERVER_DEV_MODE") != "1"
    ):
        return
    from inferrsi.box.repos.vllm_common.worker_base import WorkerExtension

    boot = WorkerExtension.box_boot

    @wraps(boot)
    def boot_and_register(self, *args, **kwargs):
        proof = boot(self, *args, **kwargs)
        if "error" not in proof:
            try:
                wrap_native()
            except (ImportError, AttributeError):
                pass
        return proof

    WorkerExtension.box_boot = boot_and_register


def wrap_native():
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedMC2CommImpl, MoECommMethod

    for cls in (MoECommMethod, FusedMC2CommImpl):
        original = cls.fused_experts
        cls.fused_experts = instrument(original)


def instrument(original):
    @wraps(original)
    def run(self, fused_experts_input, quant_method=None):
        result = original(self, fused_experts_input, quant_method)
        if OBSERVE.is_file():
            try:
                observe(fused_experts_input, result, json.loads(OBSERVE.read_text()))
            except (AttributeError, TypeError, ValueError, RuntimeError, OSError, IndexError):
                pass
        return result

    return run


def observe(inp, result, armed):
    layer = inp.layer
    label = layer.layer_name
    if not isinstance(label, str) or (armed["layer"] and label != armed["layer"]):
        return
    mapping = inp.routing.expert_map
    counts = result.expert_tokens
    if mapping is None or counts is None or counts.numel() != layer.local_num_experts:
        return
    expert = int(armed["expert"])
    local_slot = int(mapping[expert].item())
    if local_slot < 0 or local_slot >= layer.local_num_experts:
        return
    count = int(counts[local_slot].item())
    if result.group_list_type == 0 and local_slot:
        count -= int(counts[local_slot - 1].item())
    elif result.group_list_type not in (0, 1):
        return
    if count > 0:
        if armed["phase"] != "calibration":
            received_expert()
        event = {
            "phase": armed["phase"],
            "pid": os.getpid(),
            "layer": label,
            "expert": expert,
            "local_slot": local_slot,
            "native_received_tokens": count,
            "count_format": int(result.group_list_type),
        }
        with TRACE.open("a") as writer:
            writer.write(json.dumps(event) + "\n")
