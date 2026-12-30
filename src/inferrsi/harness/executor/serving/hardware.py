"""Resolve a task's hardware profile before freezing a service protocol."""

import os
from copy import deepcopy

GPU_RUNTIMES = {"vllm", "vllm_cuda", "vllm-cuda", "cuda", "gpu"}
MINDIE_SCHEMA = 3
_SIZES = {
    "tp": "tensor_parallel_size", "dp": "data_parallel_size", "pp": "pipeline_parallel_size",
}
_FLAGS = {
    flag: k for k, name in _SIZES.items() for flag in ("-" + k, "--" + name.replace("_", "-"))
}
_EP_FLAGS = {"--enable-expert-parallel": True, "-ep": True, "--no-enable-expert-parallel": False}
_ROLES = ("prefill", "decode")


def service_device_environment(settings, devices, *, error_cls=ValueError):
    """Keep the declared group intact without widening the host's visibility mask."""
    runtime = str(settings["conditions"].get("runtime", "")).casefold()
    cuda, ascend = "CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"
    keys = (cuda, ascend)
    if "mindie_screening" in settings or runtime in {
        "cann", "ascend", "npu", "mindie", "vllm-ascend", "vllm_ascend",
    }:
        keys = (ascend,)
    elif runtime in GPU_RUNTIMES:
        keys = (cuda,)
    visible = ",".join(devices)
    for key in keys:
        if key in os.environ:
            allowed = {part.strip() for part in os.environ[key].split(",")}
            if not allowed.issuperset(devices):
                raise error_cls(f"Device group outside {key}")
    return dict.fromkeys((*keys, "INFERRSI_SERVICE_DEVICES"), visible)


def service_environment(settings, devices):
    from .. import runtime_environment

    environment = runtime_environment()
    if devices:
        environment.update(service_device_environment(settings, devices))
    return environment


def supports_gpu_screening(settings):
    """Identify eligible deployments without loading a model or an optional backend."""
    if "mindie_screening" in settings:
        return False
    conditions = settings.get("conditions") or {}
    runtime = str(conditions.get("runtime", "")).casefold()
    if runtime not in GPU_RUNTIMES:
        return False
    config = conditions.get("effective_config", {})
    if not isinstance(config, dict):
        return False
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict):
        return False
    if "gpu_screening" in settings:
        raw = settings["gpu_screening"]
        return isinstance(raw, dict) and raw.get("enabled", True) is True
    return (
        runtime.startswith("vllm")
        or "vllm" in config
        or "vllm_version" in config
        or ("model" in profile and ("serve_args" in profile or "prefill" in profile))
    )


def normalize_pd_plan(plan, *, error_cls=ValueError) -> tuple[tuple[str, str, dict], ...]:
    """Normalize a 1P1D or xPyD plan into ordered ``(instance_name, role, row)`` tuples."""
    if not isinstance(plan, dict) or any(role not in plan for role in _ROLES):
        raise error_cls("invalid PD device or transport declaration")
    instances: list[tuple[str, str, dict]] = []
    for role in _ROLES:
        entry = plan[role]
        if isinstance(entry, dict):
            instances.append((role, role, entry))
        elif isinstance(entry, list) and entry and all(isinstance(item, dict) for item in entry):
            for idx, item in enumerate(entry):
                instances.append((f"{role}-{idx}", role, item))
        else:
            raise error_cls("invalid PD device or transport declaration")
    return tuple(instances)


def strict_parallel_flag(token):
    """Identify vLLM parallel options and reject launches that need further resolution."""
    if not token.startswith("-") or token == "-":
        return None
    flag = token.partition("=")[0].replace("_", "-")
    if flag in _FLAGS or flag in _EP_FLAGS:
        return flag
    if flag == "--disable-expert-parallel":
        return "--no-enable-expert-parallel"
    if flag == "--config" or any(option.startswith(flag) for option in (
        *_FLAGS, *_EP_FLAGS, "--disable-expert-parallel",
    )):
        raise ValueError("Ambiguous parallel launch arguments")
    return None


def launch_parallelism(args, *, strict=False, remaining=None):
    """Return only the parallel settings supplied by the launcher."""
    options = {}
    argv = iter(args)
    for arg in argv:
        flag, sep, value = (arg if strict else arg.replace("_", "-")).partition("=")
        if strict:
            # vLLM consumes a dotted option's next token even when it looks like a flag.
            if flag.startswith("--") and "." in flag and not sep:
                value = next(argv, "")
                if not value or (value.startswith("-") and not value[1:2].isdigit()):
                    raise ValueError("Ambiguous dotted launch option")
                if remaining is not None:
                    remaining.extend((arg, value))
                continue
            flag = strict_parallel_flag(flag)
        key = _FLAGS.get(flag)
        if key:
            options[_SIZES[key]] = int(value if sep else next(argv, ""))
        elif flag in _EP_FLAGS:
            options["enable_expert_parallel"] = _EP_FLAGS[flag]
        elif remaining is not None:
            remaining.append(arg)
    return options


_SWITCHES = {"enforce_eager", "enable_chunked_prefill", "enable_prefix_caching", "async_scheduling"}
_VALUES = {
    "max_num_seqs": int, "max_num_batched_tokens": int, "max_seq_prefill_tokens": int,
    "long_prefill_token_threshold": int, "block_size": int, "gpu_memory_utilization": float,
    "quantization": str, "kv_cache_dtype": str, "worker_extension_cls": str,
}
ENGINE_OPTIONS = {*_SIZES.values(), "enable_expert_parallel", *_SWITCHES, *_VALUES}


def launch_options(args, *, remaining=None):
    """Parse deployment flags shared by screening and native service launch."""
    rest = []
    options = launch_parallelism(args, strict=remaining is not None, remaining=rest)
    argv = iter(rest)
    for arg in argv:
        flag, sep, value = arg.partition("=")
        key = flag.removeprefix("--").replace("-", "_")
        if key == "disable_prefix_caching":
            key = "no_enable_prefix_caching"
        switch = key.removeprefix("no_")
        if flag.startswith("--") and switch in _SWITCHES:
            if sep and value.casefold() not in ("true", "false"):
                raise ValueError("Invalid boolean launch option")
            value = (key == switch) != (value.casefold() == "false")
            key = switch
        elif flag.startswith("--") and key in _VALUES:
            value = value if sep else next(argv, "")
            if not value or value.startswith("--"):
                raise ValueError("Missing native launch option value")
            value = _VALUES[key](value)
        else:
            if remaining is not None:
                remaining.append(arg)
            continue
        if remaining is not None and key in options and options[key] != value:
            raise ValueError("Conflicting native launch options")
        options[key] = value
    return options


def _service_topology(service):
    if not isinstance(service, dict):
        raise ValueError("Missing hardware profile service")
    devices, parallel = service.get("devices"), service.get("parallelism")
    if (type(devices) is not int or not isinstance(parallel, dict)
            or any(type(parallel.get(k)) is not int or parallel[k] < 1 for k in _SIZES)
            or type(parallel.get("expert_parallel")) is not bool
            or devices != parallel["tp"] * parallel["dp"] * parallel["pp"]):
        raise ValueError("Inconsistent hardware profile devices or parallelism")
    env, args = service.get("env", {}), service.get("serve_args")
    if (not isinstance(env, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items())
            or not isinstance(args, list) or any(not isinstance(v, str) for v in args)):
        raise ValueError("Invalid hardware profile env or serve_args")

    # Existing NPU profiles omit unit dimensions. Check the launcher's effective defaults
    # without rewriting its arguments or treating EP as another device multiplier.
    options = launch_parallelism(args)
    if (any(parallel[k] != options.get(name, 1) for k, name in _SIZES.items())
            or parallel["expert_parallel"] != options.get("enable_expert_parallel", False)):
        raise ValueError("Hardware profile parallelism differs from serve_args")
    return {"devices": devices, "parallelism": dict(parallel)}


def _topology(name, spec):
    if not isinstance(name, str) or not name.strip() or not isinstance(spec, dict):
        raise ValueError("Expected a named hardware profile")
    if not any(role in spec for role in _ROLES):
        return {"hardware_profile": name, **_service_topology(spec)}
    roles = {role: _service_topology(spec.get(role)) for role in _ROLES}
    devices = sum(row["devices"] for row in roles.values())
    if (type(spec.get("devices")) is not int or spec["devices"] != devices
            or any(spec.get(f"{r}_devices") != row["devices"] for r, row in roles.items())):
        raise ValueError("Inconsistent prefill and decode device counts")
    return {"hardware_profile": name, "devices": devices, **roles}


def configure_hardware(settings, task, *, profile=None, allow_unverified_profile=False):
    """Copy exactly one task deployment into the existing service conditions."""
    name = task.get("default_profile") if profile is None else profile
    profiles = task.get("hardware_profiles")
    if not isinstance(profiles, dict) or not isinstance(name, str) or name not in profiles:
        raise ValueError(f"Unknown hardware profile: {name!r}")
    spec = deepcopy(profiles[name])
    topology = _topology(name, spec)
    if spec.get("status") == "reserved_unverified" and allow_unverified_profile is not True:
        raise ValueError(f"Hardware profile {name!r} is reserved_unverified")
    conditions = settings["conditions"]
    conditions["topology"] = topology
    conditions["model"] = spec.get("model", task.get("model", conditions.get("model")))
    conditions["precision"] = spec.get(
        "precision", task.get("precision", conditions.get("precision"))
    )
    conditions.setdefault("effective_config", {})["hardware_profile"] = spec
    return settings


def validate_hardware(conditions, adapter=None):
    """Check the selected deployment without reopening the mutable task catalogue."""
    topology = conditions["topology"]
    if not isinstance(topology, dict) or "hardware_profile" not in topology:
        return
    config = conditions["effective_config"]
    spec = config.get("hardware_profile")
    if (_topology(topology["hardware_profile"], spec) != topology
            or spec.get("model", conditions["model"]) != conditions["model"]):
        raise ValueError("Hardware profile differs from service topology or model")
    if "parallelism" in topology:
        parallel = topology["parallelism"]
        for key, field in {**_SIZES, "expert_parallel": "enable_expert_parallel"}.items():
            if field in config and config[field] != parallel[key]:
                raise ValueError(f"Conflicting effective_config.{field} and hardware profile")
    native = adapter.get("native_serve") if isinstance(adapter, dict) else None
    if not isinstance(native, dict):
        return
    if ("pd" in native) != ("prefill" in topology):
        raise ValueError("Box deployment differs from the task hardware profile")
    args = native.get("engine_args", {})
    if not isinstance(args, dict):
        raise ValueError("Invalid Box engine arguments")
    if "pd" in native:
        instances = normalize_pd_plan(native["pd"])
        if len(instances) != len(_ROLES) or any(
            not isinstance(row.get("devices"), list) for _, _, row in instances
        ):
            raise ValueError("Task hardware profile requires one Box device list per PD role")
        groups = [(topology[role], len(row["devices"])) for _, role, row in instances]
    else:
        groups = [(topology, args.get("tensor_parallel_size", 1))]
    for group, tp in groups:
        parallel = group["parallelism"]
        engine = {**args, "tensor_parallel_size": tp}
        if (any(engine.get(key, 1) != parallel[k] for k, key in _SIZES.items())
                or engine.get("enable_expert_parallel", False) != parallel["expert_parallel"]):
            raise ValueError("Box parallelism differs from the task hardware profile")
