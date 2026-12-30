"""Resolve physical lease keys for Box admission and managed service launches."""

import os

from ...records import service_io
from .hardware import service_environment, validate_hardware

DEVICE_VISIBILITY = {
    "CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES",
    "ASCEND_VISIBLE_DEVICES",
}


def launch_environment(config, deployment, prefix):
    """Apply deployment and prefix visibility consistently for hot and cold admission."""
    from .box_search import _adapt_launch_prefix

    supported, overrides, unsets = _adapt_launch_prefix(prefix)
    if not supported or DEVICE_VISIBILITY.intersection(unsets):
        raise ValueError("Cannot determine device visibility for launch prefix")
    env = {}
    masks = {k: overrides[k] for k in DEVICE_VISIBILITY.intersection(overrides)}
    for source in (config.get("env", {}), deployment.get("env", {}), masks):
        if not isinstance(source, dict) or any(not isinstance(v, str) for v in source.values()):
            raise ValueError("Invalid native environment")
        if any(env[k] != source[k] for k in DEVICE_VISIBILITY.intersection(env, source)):
            raise ValueError("Conflicting service visibility")
        env.update(source)
    return env


def _device_assignment(backend, env, count, *, strict=False):
    """Resolve runtime-visible indices before acquiring host-wide device locks."""
    if type(count) is not int or count < 1:
        raise ValueError("Invalid device count")
    if strict:
        keys = (DEVICE_VISIBILITY - {"CUDA_VISIBLE_DEVICES"}
                if backend == "vllm_ascend" else {"CUDA_VISIBLE_DEVICES"})
        masks = [env[k] for k in keys.intersection(env)]
        if not masks or any(not mask.strip() or len(mask.split(",")) != count for mask in masks):
            raise ValueError("Ambiguous cold launch visibility")
    if backend == "vllm_ascend":
        try:
            from inferrsi.box.repos.vllm_ascend.zygote_campaign import (
                discover_ascend_container_devices,
                resolve_ascend_physical_devices,
            )

            mapped = discover_ascend_container_devices()
            devices = resolve_ascend_physical_devices(
                "", env, container_devices=mapped, tensor_parallel_size=count,
            )
        except (ImportError, KeyError) as error:
            raise ValueError("Cannot resolve Ascend devices") from error
        visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
        if mapped and not set(devices).issubset(mapped):
            raise ValueError("Device outside the Ascend container")
        prefix = "npu"
    else:
        visible = env.get("CUDA_VISIBLE_DEVICES")
        devices = range(count) if visible is None else tuple(map(int, visible.split(",")))
        prefix = "gpu"
    if len(devices) < count or min(devices) < 0 or len(set(devices)) != len(devices):
        raise ValueError("Device assignment cannot satisfy native launch")
    physical = tuple(f"{prefix}-{device}" for device in devices[:count])
    indices = tuple(map(str, range(count)))
    if visible:
        indices = tuple(part.strip() for part in visible.split(","))
    if not all(index.isdecimal() for index in indices):
        raise ValueError("Invalid launcher device index")
    return physical, indices[:count]


def _apply_visibility(env, overrides):
    for key in DEVICE_VISIBILITY.intersection(overrides):
        if key in env and not set(overrides[key].split(",")) <= set(env[key].split(",")):
            raise ValueError("Service visibility conflicts with the host allocation")
        env[key] = overrides[key]


def native_device_assignment(native):
    """Return physical identities and the corresponding legacy launcher keys."""
    if "pd" in native:
        from .pd_search import pd_lease_devices

        return pd_lease_devices(native["pd"]), ()
    count = native["engine_args"].get("tensor_parallel_size", 1)
    env = dict(os.environ)
    _apply_visibility(env, native["env"])
    return _device_assignment(native["backend"], env, count)


def _explicit_devices(root, settings, box):
    """Retain resident ownership even when the profile becomes unusable for hot reload."""
    if "lease_devices" in box:
        return tuple(box["lease_devices"])
    if "adapter" in box:
        spec = box["adapter"] or settings.get("box_adapter")
    elif service_io.safe_path(root, service_io.ROUND_PROFILE_PATH).is_file():
        spec = service_io.read_verified_round_profile_data(root, box.get("registration"))
    else:
        return ()
    if not isinstance(spec, dict):
        return ()
    native = spec.get("native_serve")
    if isinstance(native, dict) and "pd" in native:
        try:
            return native_device_assignment(native)[0]
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid explicit PD devices") from error
    device = spec.get("device")
    return (device,) if isinstance(device, str) and device.strip() else ()


def _cold_deployment(conditions, prefix):
    config = conditions.get("effective_config")
    deployment = config.get("hardware_profile", {}) if isinstance(config, dict) else None
    if (not isinstance(deployment, dict) or "pd" in config
            or "prefill" in deployment or "decode" in deployment):
        raise ValueError("Cannot verify cold device assignment")
    topology = conditions.get("topology")
    count = deployment.get("devices")
    if isinstance(topology, dict):
        validate_hardware(conditions)
        count = topology.get("devices", count)
    overrides = launch_environment(config, deployment, prefix)
    return count, {k: overrides[k] for k in DEVICE_VISIBILITY.intersection(overrides)}


def _cold_assignment(plan, conditions, runtime, group, env):
    prefix = plan["evaluation_prefix"]
    frozen = plan["evaluation_settings"]["conditions"]
    count, overrides = _cold_deployment(conditions, prefix)
    if conditions != frozen and (count, overrides) != _cold_deployment(frozen, prefix):
        raise ValueError("Cold allocation differs from the frozen deployment")
    native_count = plan["box_round"].get("native_tensor_parallel_size")
    if count is None:
        count = native_count if native_count is not None else len(group)
    if native_count is not None and native_count != count:
        raise ValueError("Cold allocation differs from the native device count")
    _apply_visibility(env, overrides)
    physical, indices = _device_assignment(runtime, env, count, strict=True)
    if group and indices != group:
        raise ValueError("Cold launch overrides the allocated group")
    return physical, indices


def service_launch(root, plan, devices, conditions):
    """Bind lease keys to the environment handed to the independent service."""
    settings = plan["evaluation_settings"]
    box = plan.get("box_round") or {}
    group = tuple(devices or ())
    env = service_environment(settings, group)
    if not box:
        return group, env

    runtime = str(conditions.get("runtime", "")).lower().replace("-", "_")
    supported = runtime in {"vllm_ascend", "vllm", "vllm_cuda"}
    local = box.get("enrollment_mode") == service_io.LOCAL_BOX_ROUND
    adapter = box.get("adapter") or {}
    native = adapter.get("native_serve") if local else None
    declared = () if local else _explicit_devices(root, settings, box)
    if local and (not supported or settings.get("cold_device_lease") or not (group or native)):
        raise ValueError("Cannot resolve physical devices for local Box")
    if conditions.get("runtime") != settings["conditions"].get("runtime"):
        raise ValueError("Cold runtime differs from the frozen deployment")
    if native and "pd" in native:
        physical, _ = native_device_assignment(native)
        if group and physical != _device_assignment(runtime, env, len(group))[0]:
            raise ValueError("Allocated group differs from the PD devices")
        return physical, env
    if not supported or "pd_ranks" in box:
        return tuple(dict.fromkeys(group + declared)), env

    physical, indices = _cold_assignment(plan, conditions, runtime, group, env)
    if native:
        if (adapter["device"] != ",".join(physical)
                or (physical, indices) != native_device_assignment(native)):
            raise ValueError("Cold allocation differs from the frozen native devices")
    for key in declared:
        if key.isdecimal() and key not in indices:
            raise ValueError("Declared launcher index outside the cold allocation")
        if key.startswith(("npu-", "gpu-")) and key not in (*physical, ",".join(physical)):
            raise ValueError("Declared physical device outside the cold allocation")
    return tuple(dict.fromkeys(declared + physical + indices)), env


def service_lease_devices(root, plan, group):
    keys, _ = service_launch(root, plan, group, plan["evaluation_settings"]["conditions"])
    return keys
