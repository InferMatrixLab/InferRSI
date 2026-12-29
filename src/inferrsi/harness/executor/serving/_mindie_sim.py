"""CPU-only MindIE SDK entry point, invoked in the reviewed interpreter."""

import json
import sys
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from inferrsi.harness.executor.serving.hardware import launch_parallelism, strict_parallel_flag
from inferrsi.harness.records.service_io import same_json

_FLOATS = {"bf16", "fp16", "fp32"}
_A8_WEIGHTS = {
    "w4a8": "int4", "w4a8_dynamic": "int4",
    "w8a8": "int8", "w8a8_dynamic": "int8", "w8a8_static": "int8",
}
_C8 = {"w4a8c8": "w4a8", "w8a8c8": "w8a8"}
_PARALLEL_FIELDS = {
    "tensor_parallel_size": ("tp", 1),
    "data_parallel_size": ("dp", 1),
    "pipeline_parallel_size": ("pp", 1),
    "enable_expert_parallel": ("expert_parallel", False),
}


def _dtype(value, default=None):
    if value is None:
        return default
    name = value.casefold() if isinstance(value, str) else ""
    return {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(name, name)


def _launch(args):
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("Expected a list of launch arguments")
    return launch_parallelism(args, strict=True)


def _canonical_engine_args(engine):
    if not isinstance(engine, dict):
        return False
    for key, value in engine.items():
        if not isinstance(key, str):
            return False
        field = key.replace("-", "_").removeprefix("no_")
        if key not in _PARALLEL_FIELDS and strict_parallel_flag("--" + field):
            return False
        tokens = value if isinstance(value, (list, tuple)) else (value,)
        if any(strict_parallel_flag(str(token)) for token in tokens):
            return False
    return True


def parallelism(config, *, adapter=None):
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict) or "prefill" in profile or "decode" in profile:
        return None
    parallel = profile.get("parallelism", {})
    if not isinstance(parallel, dict):
        return None
    launches = []
    native = adapter.get("native_serve") if isinstance(adapter, dict) else None
    try:
        if "serve_args" in profile:
            launches.append(_launch(profile["serve_args"]))
        if native is not None:
            if not isinstance(native, dict) or "pd" in native:
                return None
            engine = native.get("engine_args", {})
            if not _canonical_engine_args(engine):
                return None
            launches.append({**engine, **_launch(native.get("serve_args", []))})
    except ValueError:
        return None
    result = {}
    for field, (key, default) in _PARALLEL_FIELDS.items():
        value = parallel.get(key, config.get(field, default))
        if (type(value) is not type(default) or (key != "expert_parallel" and value < 1)
                or not same_json(config.get(field, value), value)
                or any(not same_json(launch.get(field, default), value) for launch in launches)):
            return None
        result[key] = value
    devices = profile.get("devices", result["tp"] * result["dp"])
    if result.pop("pp") != 1 or not same_json(devices, result["tp"] * result["dp"]):
        return None
    return result


def _deployment(conditions, identity, *, adapter=None):
    config = conditions["effective_config"]
    expected = {"tp": identity["tp"], "dp": identity.get("dp", 1),
                "expert_parallel": identity.get("expert_parallel", False)}
    if not same_json(parallelism(config, adapter=adapter), expected):
        return None
    profile = config.get("hardware_profile", {})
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
            or type(config.get("engram_cpu_offload", False)) is not bool):
        return None
    return method, precision, kv


def compatible(conditions, identity, *, adapter=None):
    return _deployment(conditions, identity, adapter=adapter) is not None


def resolve(sim, identity):
    conditions = identity["conditions"]
    config = conditions["effective_config"]
    deployment = _deployment(conditions, identity)
    if not deployment:
        raise ValueError("Unsupported MindIE deployment")
    method, dtype, kv = deployment
    tp, dp = identity["tp"], identity.get("dp", 1)
    devices = tp * dp
    ep = devices if identity.get("expert_parallel") else 1
    env = sim.RuntimeEnv(cann_version=config["cann"]) if config.get("cann") else sim.RuntimeEnv()
    options = dict(quant=method, kv_cache_dtype=kv)
    if "engram_cpu_offload" in config:
        options["engram_cpu_offload"] = config["engram_cpu_offload"]
    spec = sim.SimulationSpec(
        model=identity["model"], admission_tier="structural_probe", env=env,
        hardware=sim.HardwareTarget(sku=identity["sku"], num_devices=devices),
        parallel=sim.ParallelSpec(tp=tp, dp=dp, ep=ep, pp=1),
        opt=sim.OptimizationSpec(**options),
    )
    scenario = sim.resolve_scenario(spec)
    quant = scenario.quant
    weight = _A8_WEIGHTS.get(method, dtype)
    if (scenario.model_spec.name.casefold() != identity["model"].casefold()
            or scenario.hardware.sku != identity["sku"] or scenario.hardware.num_devices != devices
            or scenario.parallel.tp != tp or scenario.parallel.world_size != devices
            or scenario.parallel.dp != dp or scenario.parallel.ep != ep or scenario.parallel.pp != 1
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
        resolved = sim.resolve_step(scenario, request)
        dp = scenario.parallel.dp
        if dp > 1:
            if len(resolved.request_views) != len(lengths):
                raise ValueError("MindIE changed the global batch size")
            request = replace(request, request_views=resolved.request_views)
            resolved = sim.resolve_step(scenario, request)
            expected = tuple((rank, request.request_views[rank::dp]) for rank in range(dp))
            if resolved.requests_by_replica != expected:
                raise ValueError("MindIE changed the global batch placement")
        step = sim.predict(resolved)
        yield {"phase": shape["phase"], "lengths": list(lengths), "prefix": prefix,
               "ms": step.span_ms, "bottleneck": step.dominant_bottleneck,
               "calibration": step.calibration.status}


if __name__ == "__main__":
    started = time.process_time()
    job, output = map(Path, sys.argv[1:])
    rows = list(predict(json.loads(job.read_bytes())))
    output.write_text(json.dumps({"table": rows, "cpu_seconds": time.process_time() - started},
                                 allow_nan=False), encoding="utf-8")
