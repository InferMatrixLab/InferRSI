"""CPU-only MindIE SDK entry point, invoked in the reviewed interpreter."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

_FLOATS = {"bf16", "fp16", "fp32"}
_A8_WEIGHTS = {
    "w4a8": "int4", "w4a8_dynamic": "int4",
    "w8a8": "int8", "w8a8_dynamic": "int8", "w8a8_static": "int8",
}
_C8 = {"w4a8c8": "w4a8", "w8a8c8": "w8a8"}


def _dtype(value, default=None):
    if value is None:
        return default
    name = value.casefold() if isinstance(value, str) else ""
    return {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(name, name)


def _deployment(conditions, identity):
    config = conditions["effective_config"]
    profile = config.get("hardware_profile", {})
    parallel = profile.get("parallelism", {})
    runtime = conditions["runtime"].casefold()
    model = profile.get("model", conditions["model"]).rsplit("/", 1)[-1].casefold()
    precision = _dtype(conditions["precision"])
    recipe = _dtype(config.get("quantization"), precision)
    if precision in _A8_WEIGHTS or precision in _C8:
        if recipe != precision:
            return None
        precision = "bf16"
    elif precision not in _FLOATS:
        return None
    method = precision if recipe == "none" else _C8.get(recipe, recipe)
    kv = _dtype(config.get("kv_cache_dtype"), "auto")
    if kv == "auto":
        kv = "int8" if recipe in _C8 else precision
    if method in _A8_WEIGHTS:
        if kv not in (precision, "int8") or (recipe in _C8 and kv != "int8"):
            return None
        model = model.removesuffix("-" + recipe)
    elif method != precision or kv != precision:
        return None
    if (runtime not in {"cann", "ascend", "npu", "mindie", "vllm-ascend", "vllm_ascend"}
            or identity["model"].casefold() != model or config.get("soc") != identity["sku"]
            or type(config.get("engram_cpu_offload", False)) is not bool
            or parallel.get("tp", 1) != identity["tp"]
            or parallel.get("dp", 1) != 1 or parallel.get("pp", 1) != 1
            or profile.get("devices", identity["tp"]) != identity["tp"]
            or parallel.get("expert_parallel")):
        return None
    return method, precision, kv


def compatible(conditions, identity):
    return _deployment(conditions, identity) is not None


def resolve(sim, identity):
    conditions = identity["conditions"]
    config = conditions["effective_config"]
    deployment = _deployment(conditions, identity)
    if not deployment:
        raise ValueError("Unsupported MindIE deployment")
    method, dtype, kv = deployment
    tp = identity["tp"]
    env = sim.RuntimeEnv(cann_version=config["cann"]) if config.get("cann") else sim.RuntimeEnv()
    options = dict(quant=method, kv_cache_dtype=kv)
    if "engram_cpu_offload" in config:
        options["engram_cpu_offload"] = config["engram_cpu_offload"]
    spec = sim.SimulationSpec(
        model=identity["model"], admission_tier="structural_probe", env=env,
        hardware=sim.HardwareTarget(sku=identity["sku"], num_devices=tp),
        parallel=sim.ParallelSpec(tp=tp, dp=1, pp=1),
        opt=sim.OptimizationSpec(**options),
    )
    scenario = sim.resolve_scenario(spec)
    quant = scenario.quant
    weight = _A8_WEIGHTS.get(method, dtype)
    if (scenario.model_spec.name.casefold() != identity["model"].casefold()
            or scenario.hardware.sku != identity["sku"] or scenario.hardware.num_devices != tp
            or scenario.parallel.tp != tp or scenario.parallel.world_size != tp
            or scenario.parallel.dp != 1 or scenario.parallel.pp != 1
            or quant.quant_method != method or quant.weight_dtype != weight
            or quant.activation_dtype != dtype or quant.kv_cache_dtype != kv
            or (method in _A8_WEIGHTS and (quant.quant_activation_dtype != "int8"
                                          or quant.expert_weight_dtype != weight))
            or ("engram_cpu_offload" in config
                and scenario.spec.opt.engram_cpu_offload is not config["engram_cpu_offload"])
            or (config.get("cann") and scenario.spec.env.cann_version != config["cann"])):
        raise ValueError("MindIE resolved a different deployment")
    return scenario


def predict(case):
    identity = case["identity"]
    if version("mindie-agent") != identity["version"]:
        raise ValueError("MindIE SDK changed")
    if "inferrsi_version" in identity and version("inferrsi") != identity["inferrsi_version"]:
        raise ValueError("InferRSI build changed")
    from mindie_agent import sim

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
