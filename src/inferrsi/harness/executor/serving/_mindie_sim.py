"""CPU-only MindIE SDK entry point, invoked in the reviewed interpreter."""

import json
import re
import sys
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from inferrsi.harness.executor.serving import _mindie_ops
from inferrsi.harness.executor.serving._mindie_ops import step_key
from inferrsi.harness.executor.serving.hardware import MINDIE_SCHEMA as SCHEMA
from inferrsi.harness.executor.serving.hardware import (
    launch_options,
    launch_parallelism,
    strict_parallel_flag,
)
from inferrsi.harness.records.service_io import read, same_json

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
_LAUNCH_ENV = {
    "HCCL_BUFFSIZE", "HCCL_OP_EXPANSION_MODE", "HCCL_ALGO", "TASK_QUEUE_ENABLE",
    "PYTORCH_NPU_ALLOC_CONF", "CANN_VERSION",
}
_JSON_FIELDS = {
    "compilation_config": ("cudagraph_mode", "cudagraph_capture_sizes"),
    "additional_config": ("enable_shared_expert_dp", "multistream_overlap_shared_expert",
                          "enable_sequence_parallel"),
    "speculative_config": ("method", "num_speculative_tokens"),
    "engram_config": ("cpu_offload",),
}
_SERVICE_FIELDS = (
    "max_model_len", "max_num_seqs", "max_num_batched_tokens", "block_size",
    "enable_prefix_caching", "enable_chunked_prefill", "async_scheduling", "enforce_eager",
)
_LAUNCH_FIELDS = {*_SERVICE_FIELDS, "quantization", "kv_cache_dtype", *_JSON_FIELDS}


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
        if key in _PARALLEL_FIELDS and type(value) is not type(_PARALLEL_FIELDS[key][1]):
            return False
        field = key.replace("-", "_").removeprefix("no_")
        if key not in _PARALLEL_FIELDS and strict_parallel_flag("--" + field):
            return False
        tokens = value if isinstance(value, (list, tuple)) else (value,)
        if any(strict_parallel_flag(str(token)) for token in tokens):
            return False
    return True


def _native_engine_argv(native, conditions):
    from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig
    from inferrsi.box.repos.vllm_common.http_lab import native_engine_argv

    box = VllmAscendConfig(native.get("model", conditions["model"]),
                          engine_args=native.get("engine_args", {}))
    return native_engine_argv(box)


def parallelism(conditions, *, adapter=None):
    config = conditions["effective_config"]
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict) or "prefill" in profile or "decode" in profile:
        return None
    parallel = profile.get("parallelism", {})
    if not isinstance(parallel, dict):
        return None
    launches = []
    native = adapter.get("native_serve") if isinstance(adapter, dict) else None
    try:
        if "serve_args" in profile or "serve_args" in config:
            launches.append(_launch(profile.get("serve_args", config.get("serve_args"))))
        if native is not None:
            if not isinstance(native, dict) or "pd" in native:
                return None
            tail = native.get("serve_args", [])
            if (not isinstance(tail, list)
                    or not _canonical_engine_args(native.get("engine_args", {}))):
                return None
            launches.append(_launch(_native_engine_argv(native, conditions) + tail))
    except (TypeError, ValueError):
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


def _options(args, engine=None):
    options = {k.replace("-", "_"): v for k, v in (engine or {}).items()}
    rest = []
    options.update(launch_options(args, remaining=rest))
    argv = iter(rest)
    dotted = {}
    for arg in argv:
        if not arg.startswith("--"):
            continue
        key, sep, raw = arg.partition("=")
        key, _, field = key.removeprefix("--").replace("-", "_").partition(".")
        if field and field in _JSON_FIELDS.get(key, ()):
            value = raw if sep else next(argv, "")
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            dotted.setdefault(key, {})[field] = value
            options.setdefault(key, {})
        elif not field and key == "max_model_len":
            length = raw if sep else next(argv, "")
            options[key] = (length if re.fullmatch(r"\d+(?:\.\d+)?[kKmMgGtT]", length)
                            else int(length))
        elif not field and key in _JSON_FIELDS:
            options[key] = raw if sep else next(argv, "")
    result = {}
    for key in sorted(_LAUNCH_FIELDS & options.keys()):
        value = options[key]
        if key in _JSON_FIELDS:
            if isinstance(value, str):
                value = json.loads(value)
            if not isinstance(value, dict):
                raise ValueError(f"Invalid MindIE launch field {key}")
            value = {k: value[k] for k in _JSON_FIELDS[key] if k in value}
            value.update(dotted.get(key, {}))
            if not value:
                continue
        result[key] = value
    return result


def _normalize_eager(options):
    if options.get("enforce_eager") is True:
        options["compilation_config"] = {"cudagraph_mode": "NONE"}


def launch_inputs(conditions, adapter=None):
    if conditions["runtime"].casefold().replace("_", "-") != "vllm-ascend":
        return {}
    config = conditions["effective_config"]
    profile = config.get("hardware_profile", {})
    options = _options(profile.get("serve_args", config.get("serve_args", [])),
                       config.get("engine_args"))
    for key in _SERVICE_FIELDS:
        if key in config and not same_json(options.setdefault(key, config[key]), config[key]):
            raise ValueError(f"MindIE launch mismatch: {key}")
    _normalize_eager(options)
    env = {**config.get("env", {}), **profile.get("env", {})}
    native = adapter.get("native_serve") if isinstance(adapter, dict) else None
    if native is not None:
        model = config.get("model_path", profile.get("model", conditions["model"]))
        if native.get("model", model) != model:
            raise ValueError("MindIE native launch mismatch: model")
        engine = _options(_native_engine_argv(native, conditions))
        active = _options(native.get("serve_args", []), engine)
        active.setdefault("enforce_eager", False)
        _normalize_eager(active)
        for key, value in options.items():
            if not same_json(active.get(key), value):
                raise ValueError(f"MindIE native launch mismatch: {key}")
        options = active
        for key, value in native.get("env", {}).items():
            if key in _LAUNCH_ENV and env.setdefault(key, value) != value:
                raise ValueError(f"MindIE native launch mismatch: {key}")
    env = {k: v for k, v in env.items() if k in _LAUNCH_ENV}
    if config.get("cann"):
        env.setdefault("CANN_VERSION", config["cann"])
        if env["CANN_VERSION"] != config["cann"]:
            raise ValueError("MindIE launch mismatch: CANN_VERSION")
    if engram := options.pop("engram_config", None):
        if engram["cpu_offload"] is not config.get("engram_cpu_offload"):
            raise ValueError("MindIE launch mismatch: engram_cpu_offload")
    return {"options": options, "env": env}


def _deployment(conditions, identity, *, adapter=None):
    config = conditions["effective_config"]
    expected = {"tp": identity["tp"], "dp": identity.get("dp", 1),
                "expert_parallel": identity.get("expert_parallel", False)}
    if not same_json(parallelism(conditions, adapter=adapter), expected):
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
    if _deployment(conditions, identity, adapter=adapter) is None:
        return False
    if identity.get("schema", 2) in (1, 2):
        return True
    try:
        return (identity.get("schema") == SCHEMA
                and same_json(identity["launch"], launch_inputs(conditions, adapter)))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _launch_spec(sim, identity, hardware, options):
    launch = identity["launch"]
    args = ["vllm", "serve", identity["model"], f"--tensor-parallel-size={identity['tp']}",
            f"--data-parallel-size={identity['dp']}", "--pipeline-parallel-size=1"]
    if identity["expert_parallel"]:
        args.append("--enable-expert-parallel")
    for key, value in launch["options"].items():
        if key == "quantization" and value == "ascend":
            continue
        if key == "enforce_eager" and value is False:
            continue
        if key == "kv_cache_dtype" and value == "auto":
            continue
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            args.append("--" + ("" if value else "no-") + flag)
        else:
            raw = json.dumps(value) if isinstance(value, dict) else str(value)
            args.append(f"--{flag}={raw}")
    spec, receipt = sim.from_launch(args, hardware=hardware, env=launch["env"],
                                    admission_tier="structural_probe")
    if receipt.unconsumed_flags:
        raise ValueError("Unmodeled MindIE launch field: " + receipt.unconsumed_flags[0].flag)
    for key, value in options.items():
        actual = getattr(spec.opt, key)
        if actual is not sim.UNSET and actual != value:
            raise ValueError(f"MindIE launch mismatch: {key}")
    return replace(spec, opt=replace(spec.opt, **options))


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
    hardware = sim.HardwareTarget(sku=identity["sku"], num_devices=devices)
    sp = None
    if identity.get("schema") == SCHEMA and identity.get("launch"):
        spec = _launch_spec(sim, identity, hardware, options)
        additional = identity["launch"]["options"].get("additional_config", {})
        sp = additional.get("enable_sequence_parallel")
    else:
        spec = sim.SimulationSpec(
            model=identity["model"], admission_tier="structural_probe", env=env,
            hardware=hardware, parallel=sim.ParallelSpec(tp=tp, dp=dp, ep=ep, pp=1),
            opt=sim.OptimizationSpec(**options),
        )
    scenario = sim.resolve_scenario(spec)
    quant = scenario.quant
    weight = _A8_WEIGHTS.get(method, dtype)
    if (scenario.model_spec.name.casefold() != identity["model"].casefold()
            or scenario.hardware.sku != identity["sku"] or scenario.hardware.num_devices != devices
            or scenario.parallel.tp != tp or scenario.parallel.world_size != devices
            or scenario.parallel.dp != dp or scenario.parallel.ep != ep or scenario.parallel.pp != 1
            or (sp is not None and scenario.parallel.sp is not sp)
            or quant.quant_method != method or quant.weight_dtype != weight
            or quant.activation_dtype != dtype or quant.kv_cache_dtype != kv
            or (method in _A8_WEIGHTS and (quant.quant_activation_dtype != "int8"
                                          or quant.expert_weight_dtype != weight))
            or ("engram_cpu_offload" in config
                and scenario.spec.opt.engram_cpu_offload is not config["engram_cpu_offload"])
            or (config.get("cann") and scenario.spec.env.cann_version != config["cann"])):
        raise ValueError("MindIE resolved a different deployment")
    return scenario


def merge_step_gaps(result, previous, cached_rows, *, requested=()):
    if previous:
        gaps = {step_key(g): g for g in (*previous, *result.get("gaps", []))}
        for row in _mindie_ops.completed(result):
            gaps.pop(step_key(row), None)
        result["gaps"] = list(gaps.values())
    if cached_rows and result.get("unavailable") == "unsupported_steps":
        del result["unavailable"]
    if requested and result.get("unavailable") != "preparation_cleanup_unverified":
        covered = {step_key(r) for r in (*_mindie_ops.completed(result), *result.get("gaps", []))}
        reason = result.get("unavailable", "preparation_budget")
        if reason == "unsupported_steps":
            reason = "preparation_budget"
        for step in requested:
            key = step_key(step)
            if key not in covered:
                result.setdefault("gaps", []).append(dict(
                    _mindie_ops.request_fields(step), reason=reason))
                covered.add(key)


def _summary(sim, identity, resolved, step, row):
    summary = _mindie_ops.request_fields(row)
    if step is None:
        summary.update(logical=True, reason=row["reason"])
    try:
        summary["shape"] = _mindie_ops.resolved_shape(resolved)
        _mindie_ops.validate_shape(summary, identity)
    except (AttributeError, TypeError, ValueError):
        summary.pop("shape", None)
        summary["shape_gap"] = "missing_resolved_shape"
    try:
        if step is None:
            from mindie_agent.sim.frontend import build_logical_graph

            result = _mindie_ops.logical_summary(sim, build_logical_graph(resolved), summary)
            binding = {"gaps": [row]}
        else:
            result = dict(summary, **_mindie_ops.summarize(step, row))
            binding = {"verification" if row["phase"] == "verify" else "table": [row]}
        if "graph" in result:
            result = _mindie_ops.pack(result)
        _mindie_ops.validate(dict(binding, identity=identity, operator_table=[result]))
        return result
    except (AttributeError, TypeError, ValueError, LookupError, OverflowError, ImportError):
        return dict(summary, groups=[], reason="unsupported_plan")


def _resolve_step(sim, scenario, row):
    lengths = tuple(row["lengths"])
    prefix = row.get("prefix", 0)
    if row["phase"] == "prefill":
        request = sim.PrefillRequest(bs=len(lengths), prompt_len=max(lengths),
                                     prompt_lens=lengths, prefix_len=prefix)
    elif row["phase"] == "decode":
        request = sim.DecodeRequest(bs=len(lengths), ctx=max(lengths),
                                    context_lens=lengths, kv_hit_tokens=prefix)
    else:
        tokens = {k: row[k] for k in ("proposal_tokens", "accepted_tokens") if k in row}
        request = sim.VerifyRequest(bs=len(lengths), ctx=max(lengths),
                                    context_lens=lengths, **tokens)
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
    return resolved


def predict(case):
    return (row for row in _predict_steps(case) if "ms" in row)


def _predict_steps(case):
    identity = case["identity"]
    if version("mindie-agent") != identity["version"]:
        raise ValueError("MindIE SDK changed")
    if "inferrsi_version" in identity and version("inferrsi") != identity["inferrsi_version"]:
        raise ValueError("InferRSI build changed")
    from mindie_agent import sim

    scenario = resolve(sim, identity)
    if identity.get("schema") == SCHEMA and identity.get("launch"):
        spec = scenario.spec
        fields = {
            "workload": ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "prefix_cache",
                         "block_size", "chunked_prefill", "async_scheduling"),
            "parallel": ("tp", "dp", "pp", "ep", "shared_expert_dp", "sp"),
            "opt": ("graph_capture", "multistream_shared_expert", "engram_cpu_offload",
                    "quant", "kv_cache_dtype"),
            "speculation": ("method", "proposal_tokens"),
            "env": ("cann_version", "hccl_op_expansion_mode", "hccl_buffsize_mib",
                    "task_queue_level"),
        }
        case["resolved_launch"] = {
            f"{group}.{key}": value for group, keys in fields.items() for key in keys
            if (value := getattr(getattr(spec, group), key, sim.UNSET)) is not sim.UNSET
        }
    used = 0
    longest = 0
    for shape in {step_key(r): r for r in case["steps"]}.values():
        started = time.monotonic()
        if longest and started + longest >= case.get("deadline", float("inf")):
            break
        row = _mindie_ops.request_fields(shape)
        resolved = None
        try:
            resolved = _resolve_step(sim, scenario, row)
            step = sim.predict(resolved)
        except ValueError as error:
            if identity.get("schema") != SCHEMA or not isinstance(error, sim.ModelingError):
                raise
            reason, _, detail = str(error).partition(":")
            if reason not in _mindie_ops.STEP_ERRORS and not (
                    row["phase"] == "verify" and reason in _mindie_ops.DRAFT_GAPS
                    and scenario.speculation.method == "none"):
                raise
            step = None
            row["reason"] = reason
            if reason.endswith("_abi_unavailable"):
                symbol = (detail.partition(":")[0] if reason.startswith("vector")
                          else detail.rpartition(":")[2])
                if re.fullmatch(r"[a-zA-Z_][.a-zA-Z_0-9]{0,127}", symbol):
                    row["operator"] = symbol
            case.setdefault("gaps", []).append(row)
        else:
            row.update(bottleneck=step.dominant_bottleneck, calibration=step.calibration.status)
            if row["phase"] == "verify":
                row["span_ns"] = step.span_ns
                case.setdefault("verification", []).append(row)
            else:
                row["ms"] = step.span_ms
        if (resolved is not None and "operator_table" in case
                and len(case["operator_table"]) < _mindie_ops.STEP_LIMIT):
            summary = _summary(sim, identity, resolved, step, row)
            used = _mindie_ops.retain(case["operator_table"], summary, used)
        longest = max(longest, time.monotonic() - started)
        yield row


def worker_result(run, *, offline=False):
    """Only read completed rows after the caller verified process cleanup."""
    if run["status"] == "completed":
        return read(Path(run["result_path"]))
    if run["status"] != "timeout":
        reason = "simulation_unavailable" if offline else "simulation_" + run["status"]
        return {"unavailable": reason}
    path = run.get("result_path")
    result = read(Path(path)) if path and Path(path).is_file() else {}
    result["unavailable"] = "preparation_timeout" if offline else "simulation_timeout"
    return result


if __name__ == "__main__":
    from inferrsi.harness.records.atomic_json import atomic_write_json

    started = time.process_time()
    job, output = map(Path, sys.argv[1:])
    case = json.loads(job.read_bytes())
    rows = []
    for row in _predict_steps(case):
        if "ms" in row:
            rows.append(row)
        result = {"table": rows, "cpu_seconds": time.process_time() - started}
        for key in ("operator_table", "verification", "resolved_launch", "gaps"):
            if key in case:
                result[key] = case[key]
        if "gaps" in result and not _mindie_ops.completed(result):
            result["unavailable"] = "unsupported_steps"
        if not _mindie_ops.trim_receipt(result, result):
            if not output.exists():
                atomic_write_json(output, {"table": [], "unavailable": "preparation_receipt_limit"})
            break
        atomic_write_json(output, result, indent=None)
