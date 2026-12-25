"""CPU-only MindIE SDK entry point, invoked in the reviewed interpreter."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path


def compatible(conditions, identity):
    config = conditions["effective_config"]
    profile = config.get("hardware_profile", {})
    parallel = profile.get("parallelism", {})
    runtime = conditions["runtime"].casefold()
    model = profile.get("model", conditions["model"]).rsplit("/", 1)[-1]
    precision = conditions["precision"].casefold()
    return (runtime in {"cann", "ascend", "npu", "mindie", "vllm-ascend", "vllm_ascend"}
            and identity["model"].casefold() == model.casefold()
            and config.get("soc") == identity["sku"]
            and config.get("quantization") in (None, "none", precision)
            and config.get("kv_cache_dtype") in (None, "auto", precision)
            and parallel.get("tp", 1) == identity["tp"]
            and parallel.get("dp", 1) == parallel.get("pp", 1) == 1
            and profile.get("devices", identity["tp"]) == identity["tp"]
            and not parallel.get("expert_parallel"))


def resolve(sim, identity):
    conditions = identity["conditions"]
    config = conditions["effective_config"]
    dtype = conditions["precision"].casefold()
    dtype = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(dtype, dtype)
    if not compatible(conditions, identity) or dtype not in ("bf16", "fp16", "fp32"):
        raise ValueError("Unsupported MindIE deployment")
    tp = identity["tp"]
    env = sim.RuntimeEnv(cann_version=config["cann"]) if config.get("cann") else sim.RuntimeEnv()
    spec = sim.SimulationSpec(
        model=identity["model"], admission_tier="structural_probe", env=env,
        hardware=sim.HardwareTarget(sku=identity["sku"], num_devices=tp),
        parallel=sim.ParallelSpec(tp=tp, dp=1, pp=1),
        opt=sim.OptimizationSpec(quant=dtype, kv_cache_dtype=dtype),
    )
    scenario = sim.resolve_scenario(spec)
    quant = scenario.quant
    if (scenario.model_spec.name.casefold() != identity["model"].casefold()
            or scenario.hardware.sku != identity["sku"] or scenario.hardware.num_devices != tp
            or scenario.parallel.tp != tp or scenario.parallel.world_size != tp
            or scenario.parallel.dp != 1 or scenario.parallel.pp != 1
            or {quant.quant_method, quant.weight_dtype, quant.activation_dtype,
                quant.kv_cache_dtype} != {dtype}
            or (config.get("cann") and scenario.spec.env.cann_version != config["cann"])):
        raise ValueError("MindIE resolved a different deployment")
    return scenario


def predict(case):
    from mindie_agent import sim

    identity = case["identity"]
    if version("mindie-agent") != identity["version"]:
        raise ValueError("MindIE SDK changed")
    scenario = resolve(sim, identity)
    for shape in case["steps"]:
        lengths = tuple(shape["lengths"])
        prefix = shape.get("prefix", 0)
        if shape["phase"] == "prefill":
            request = sim.PrefillRequest(bs=len(lengths), prompt_len=max(lengths),
                                         prompt_lens=lengths, prefix_len=prefix)
        elif shape["phase"] == "decode":
            request = sim.DecodeRequest(bs=len(lengths), ctx=max(lengths),
                                        context_lens=lengths, kv_hit_tokens=prefix)
        else:
            raise ValueError("Expected prefill or decode")
        step = sim.predict(sim.resolve_step(scenario, request))
        yield {"phase": shape["phase"], "lengths": list(lengths), "prefix": prefix,
               "ms": step.span_ms, "bottleneck": step.dominant_bottleneck,
               "calibration": step.calibration.status}


if __name__ == "__main__":
    started = time.process_time()
    job, output = map(Path, sys.argv[1:])
    rows = list(predict(json.loads(job.read_bytes())))
    output.write_text(json.dumps({"table": rows, "cpu_seconds": time.process_time() - started},
                                 allow_nan=False), encoding="utf-8")
