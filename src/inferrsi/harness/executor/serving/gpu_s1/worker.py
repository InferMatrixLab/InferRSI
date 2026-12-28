"""Parse one frozen GPU deployment and prepare CPU-only step costs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

from ..hardware import GPU_RUNTIMES, launch_parallelism
from .base_model import BackendUnavailableError, backend_available
from .contracts import (
    CalibrationProfile,
    DeploymentSpec,
    SchedulerSpec,
    StepSpec,
    is_positive_finite,
    normalize_dtype,
)
from .genz_adapter import ColdPhysics
from .specs import get_hardware_spec, needs_genz_model
from .step_oracle import StepCostOracle
from .surrogate import AdaptiveStepSurrogate

SCHEDULER_KEYS = {f.name for f in fields(SchedulerSpec)}
_QUANT = {
    "fp8",
    "w8a8",
    "w8a8_dynamic",
    "w8a8_static",
    "w4a8",
    "w4a8_dynamic",
    "w4a8c8",
    "w8a8c8",
    "w4a16",
    "awq",
    "gptq",
    "nvfp4",
    "int8",
    "int4",
}


def configured_sku(conditions):
    config = conditions.get("effective_config", {})
    profile = config.get("hardware_profile", {})
    for source in (config, profile, conditions, conditions.get("topology")):
        if isinstance(source, dict):
            for key in ("gpu_sku", "sku", "soc", "gpu"):
                if source.get(key):
                    return source[key]
    return None


def _launch_options(profile):
    args = profile.get("serve_args", [])
    options = launch_parallelism(args)
    argv = iter(args)
    for arg in argv:
        flag, sep, value = arg.partition("=")
        key = flag.removeprefix("--").replace("-", "_")
        switch = key.removeprefix("no_")
        if switch in (
            "enforce_eager",
            "enable_chunked_prefill",
            "enable_prefix_caching",
            "async_scheduling",
        ):
            if sep and value.casefold() not in ("true", "false"):
                raise ValueError("Invalid boolean launch option")
            options[switch] = (key == switch) != (value.casefold() == "false")
        elif key in (
            "max_num_seqs",
            "max_num_batched_tokens",
            "max_seq_prefill_tokens",
            "long_prefill_token_threshold",
        ):
            if key == "long_prefill_token_threshold":
                key = "max_seq_prefill_tokens"
            options[key] = int(value if sep else next(argv, ""))
        elif key in (
            "gpu_memory_utilization",
            "block_size",
            "quantization",
            "kv_cache_dtype",
        ):
            value = value if sep else next(argv, "")
            if key == "block_size":
                value = int(value)
            options[key] = value
    return options


def _model_key(name):
    key = name.rsplit("/", 1)[-1].strip().casefold()
    for suffix in _QUANT:
        if key.endswith("-" + suffix):
            return key[: -len(suffix) - 1]
    return key


def parse_deployment(identity, *, phase="prefill", custom_hw_path=None):
    """A PD plan has two independent parallel groups. Never infer TP from total devices."""
    conditions = identity.get("conditions", identity)
    runtime = conditions.get("runtime", "vllm_cuda" if conditions is identity else "").casefold()
    if runtime not in GPU_RUNTIMES:
        raise ValueError("Unsupported GPU runtime")
    config = conditions.get("effective_config", {} if conditions is not identity else identity)
    profile = config.get("hardware_profile", {})
    model, sku = identity["model"], identity["sku"]
    if not model.strip() or not sku.strip() or sku.casefold().startswith("ascend"):
        raise ValueError("Invalid GPU model or SKU")
    if _model_key(model) != _model_key(profile.get("model", conditions.get("model", model))):
        raise ValueError("Model mismatch")
    expected_sku = configured_sku(conditions)
    if expected_sku and expected_sku != sku:
        actual = get_hardware_spec(sku, custom_path=custom_hw_path)
        if actual.sku != get_hardware_spec(expected_sku, custom_path=custom_hw_path).sku:
            raise ValueError("SKU mismatch")
    pd = "prefill" in profile or "decode" in profile
    if pd:
        if phase not in ("prefill", "decode"):
            raise ValueError("Mixed PD steps require a single role")
        if profile["devices"] != profile["prefill"]["devices"] + profile["decode"]["devices"]:
            raise ValueError("PD device count mismatch")
        profile = profile[phase]
    launch = _launch_options(profile)
    if "long_prefill_token_threshold" in config and "max_seq_prefill_tokens" not in config:
        config = dict(config, max_seq_prefill_tokens=config["long_prefill_token_threshold"])
    config = {**launch, **config}
    parallel = profile.get("parallelism", {})
    sizes = {}
    for k, name in (("tp", "tensor"), ("pp", "pipeline"), ("dp", "data")):
        setting = name + "_parallel_size"
        val = parallel.get(k, config.get(setting, identity.get(k, 1)))
        if (
            type(val) is not int
            or val < 1
            or config.get(setting, val) != val
            or launch.get(setting, val) != val
        ):
            raise ValueError("Invalid parallelism")
        if type(identity.get(k, val)) is not int or (
            (not pd or phase == "prefill") and identity.get(k, val) != val
        ):
            raise ValueError("Parallelism mismatch")
        sizes[k] = val
    expert = parallel.get("expert_parallel", config.get("enable_expert_parallel"))
    ep = expert
    if type(expert) is bool:
        ep = sizes["tp"] * sizes["dp"] if expert else 1
    default_ep = 1 if pd else identity.get("ep", 1)
    sizes["ep"] = parallel.get("ep", default_ep if ep is None else ep)
    if (
        type(sizes["ep"]) is not int
        or type(identity.get("ep", 1)) is not int
        or sizes["ep"] < 1
        or (ep is not None and sizes["ep"] != ep)
        or config.get("enable_expert_parallel", expert) != expert
        or launch.get("enable_expert_parallel", expert) != expert
        or ((not pd or phase == "prefill") and identity.get("ep", sizes["ep"]) != sizes["ep"])
    ):
        raise ValueError("Invalid expert parallelism")
    expected = sizes["tp"] * sizes["pp"] * sizes["dp"]
    if (
        type(profile.get("devices", expected)) is not int
        or profile.get("devices", expected) != expected
    ):
        raise ValueError("Hardware profile device count mismatch")

    precision = normalize_dtype(conditions.get("precision", "bf16"), "bf16")
    quant = normalize_dtype(config.get("quantization"), "none")
    if precision in _QUANT:
        if quant not in ("none", precision):
            raise ValueError("Conflicting precision and quantization")
        precision, quant = "bf16", precision
    if quant == precision:
        quant = "none"
    if precision not in ("bf16", "fp16", "fp32") or quant not in _QUANT | {"none"}:
        raise ValueError("Unsupported GPU precision or quantization")
    c8 = quant in ("w4a8c8", "w8a8c8")
    kv = normalize_dtype(config.get("kv_cache_dtype") or None, "int8" if c8 else "auto")
    if kv not in ("auto", "fp16", "bf16", "fp32", "fp8", "int8") or (c8 and kv != "int8"):
        raise ValueError("Unsupported KV dtype")
    eager, graph = config.get("enforce_eager", False), config.get("cuda_graph", True)
    captures = config.get("cudagraph_capture_sizes", DeploymentSpec.cudagraph_capture_sizes)
    block = config.get("block_size", 16)
    util = float(config.get("gpu_memory_utilization", 0.90))
    if (
        type(eager) is not bool
        or type(graph) is not bool
        or not 0 < util <= 1
        or type(block) is not int
        or block < 1
        or not all(type(n) is int and n > 0 for n in captures)
    ):
        raise ValueError("Invalid GPU launch settings")
    return DeploymentSpec(
        model=model,
        sku=sku,
        **sizes,
        precision=precision,
        quantization=quant,
        kv_cache_dtype=kv,
        cuda_graph=graph and not eager,
        cudagraph_capture_sizes=tuple(captures),
        block_size=block,
        gpu_memory_utilization=util,
        runtime=runtime.replace("-", "_"),
        framework_version=str(config.get("vllm_version", "any")),
        scheduler=SchedulerSpec(**{k: config[k] for k in SCHEDULER_KEYS.intersection(config)}),
    )


def is_pd(identity):
    return "prefill" in identity["conditions"]["effective_config"].get("hardware_profile", {})


def warm_physics(dep, hw, hf, cache_path, deadline, *, steps=None):
    """Bound native imports by running only the frozen physics job in a killable process."""
    from .contracts import ModelSpec

    job = dict(deployment=dep.to_dict(), hardware=hw, config=hf, cache=cache_path)
    if steps is not None:
        job["steps"] = [step.to_dict() for step in steps]
    bootstrap = (
        "import sys; sys.path.insert(0,sys.argv[1]); "
        "from inferrsi.harness.executor.serving.gpu_s1.worker import _warm_job; _warm_job()"
    )
    payload = json.dumps(job, default=str).encode()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        output = subprocess.run(
            [sys.executable, "-I", "-c", bootstrap, str(Path(__file__).resolve().parents[5])],
            input=payload,
            stdout=subprocess.PIPE,
            timeout=remaining,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot prepare GenZ physics") from exc
    result = json.loads(output.stdout)
    if result.get("unavailable"):
        raise BackendUnavailableError("Cannot load the GenZ backend")
    return ModelSpec.from_dict(result["model"]), result["import_seconds"]


def _warm_job():
    from contextlib import redirect_stdout

    from .genz_adapter import genz_import_seconds

    job = json.load(sys.stdin)
    dep = DeploymentSpec.from_dict(job["deployment"])
    try:
        if not backend_available():
            raise BackendUnavailableError("GenZ is absent from the isolated interpreter")
        with redirect_stdout(sys.stderr):
            oracle = StepCostOracle(
                dep,
                custom_hw_path=Path(job["hardware"]) if job["hardware"] else None,
                hf_config_path=Path(job["config"]) if job["config"] else None,
                cache_path=Path(job["cache"]),
            )
            if dep.sku != "generic":
                oracle.kv_capacity_blocks()
            if "steps" in job:
                for step in job["steps"]:
                    oracle.predict_step_components(StepSpec.from_dict(step))
            else:
                AdaptiveStepSurrogate(oracle.backend)
    except BackendUnavailableError:
        json.dump({"unavailable": True}, sys.stdout)
        return
    json.dump(dict(model=oracle.model.to_dict(), import_seconds=genz_import_seconds()), sys.stdout)


def step_oracle(dep, steps, deadline, **options):
    """A cache miss must not import native code in a process that owns the round deadline."""
    cache = options.get("cache_path")
    if not cache or deadline is None or options.get("backend") or "GenZ" in sys.modules:
        return StepCostOracle(dep, **options)
    hw, hf = options.get("custom_hw_path"), options.get("hf_config_path")
    try:
        if options.get("model") is None and needs_genz_model(dep.model, hf):
            raise ColdPhysics
        oracle = StepCostOracle(dep, **options)
        oracle.backend.cache_only = True
        if dep.sku != "generic":
            oracle.kv_capacity_blocks()
        for step in steps:
            if time.monotonic() >= deadline:
                raise TimeoutError
            oracle.predict_step_components(step)
    except ColdPhysics:
        model, _ = warm_physics(dep, hw, hf, cache, deadline, steps=steps)
        oracle = StepCostOracle(dep, **dict(options, model=model))
        oracle.backend.cache_only = True
    return oracle


def predict_job(case):
    start = time.process_time()
    identity = case["identity"]
    hw = Path(case["custom_hw_path"]) if case.get("custom_hw_path") else None
    cache = Path(case["physics_cache_path"]) if case.get("physics_cache_path") else None
    rows = []
    oracles = {}
    steps = [StepSpec.from_dict(raw) for raw in case["steps"]]
    for step in steps:
        if step.phase not in oracles:
            dep = parse_deployment(identity, phase=step.phase, custom_hw_path=hw)
            oracle = step_oracle(
                dep,
                [s for s in steps if s.phase == step.phase],
                case.get("deadline"),
                calibration=CalibrationProfile.from_dict(case.get("calibration") or {}),
                custom_hw_path=hw,
                hf_config_path=Path(case["hf_config_path"]) if case.get("hf_config_path") else None,
                cache_path=cache,
            )
            if dep.sku != "generic" and oracle.kv_capacity_blocks() <= 0:
                raise ValueError("vram_oom_cliff")
            oracles[step.phase] = oracle
        oracle = oracles[step.phase]
        row = oracle.predict_step(step).to_inferrsi_row()
        if not is_positive_finite(row["ms"]):
            raise ValueError("Invalid GPU step latency")
        rows.append(row)
        if time.monotonic() >= case.get("deadline", float("inf")):
            raise TimeoutError("GPU preparation budget exhausted")
    return {"table": rows, "cpu_seconds": time.process_time() - start}
