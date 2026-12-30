"""Resolve physical lease keys for Box admission and managed service launches."""

import os

from ...records import service_io
from .hardware import service_device_environment, validate_hardware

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
    for source in (config.get("env", {}), deployment.get("env", {})):
        if not isinstance(source, dict) or any(not isinstance(v, str) for v in source.values()):
            raise ValueError("Invalid native environment")
        env.update(source)
    for key in DEVICE_VISIBILITY.intersection(overrides):
        if key in env and env[key] != overrides[key]:
            raise ValueError("Conflicting service visibility")
        env[key] = overrides[key]
    return env


def _device_assignment(backend, env, count):
    """Resolve runtime-visible indices before acquiring host-wide device locks."""
    if type(count) is not int or count < 1:
        raise ValueError("Invalid device count")
    if backend == "vllm_ascend":
        from inferrsi.box.repos.vllm_ascend.zygote_campaign import (
            discover_ascend_container_devices,
            resolve_ascend_physical_devices,
        )

        visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
        devices = resolve_ascend_physical_devices(
            "", env, container_devices=discover_ascend_container_devices(),
            tensor_parallel_size=count,
        )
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


def _launch_assignment(backend, overrides, count):
    for key in DEVICE_VISIBILITY.intersection(os.environ, overrides):
        if not set(overrides[key].split(",")) <= set(os.environ[key].split(",")):
            raise ValueError("Service visibility conflicts with the host allocation")
    return _device_assignment(backend, {**os.environ, **overrides}, count)


def native_device_assignment(native):
    """Return physical identities and the corresponding legacy launcher keys."""
    if "pd" in native:
        from .pd_search import pd_lease_devices

        return pd_lease_devices(native["pd"]), ()
    count = native["engine_args"].get("tensor_parallel_size", 1)
    return _launch_assignment(native["backend"], native["env"], count)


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


def _cold_assignment(plan, runtime, group, env):
    """Resolve the independent launch from its allocation, never from a profile label."""
    conditions = plan["evaluation_settings"]["conditions"]
    config = conditions.get("effective_config", {})
    deployment = config.get("hardware_profile", {}) if isinstance(config, dict) else None
    if (not isinstance(deployment, dict) or "pd" in config
            or "prefill" in deployment or "decode" in deployment):
        raise ValueError("Cannot verify cold device assignment")
    topology = conditions.get("topology")
    count = plan["box_round"].get("native_tensor_parallel_size")
    if isinstance(topology, dict):
        validate_hardware(conditions)
        count = topology.get("devices", count)
    count = deployment.get("devices", count)
    overrides = launch_environment(config, deployment, plan["evaluation_prefix"])
    if not group:
        visibility = (DEVICE_VISIBILITY - {"CUDA_VISIBLE_DEVICES"}
                      if runtime == "vllm_ascend" else {"CUDA_VISIBLE_DEVICES"})
        masks = [overrides.get(key, os.environ.get(key)) for key in visibility]
        if not any(mask and mask.strip() and len(mask.split(",")) == count for mask in masks):
            raise ValueError("Ambiguous cold launch visibility")
        return _launch_assignment(runtime, overrides, count)
    if (count is not None and count != len(group)
            or any(overrides[k] != env[k] for k in DEVICE_VISIBILITY.intersection(env, overrides))):
        raise ValueError("Cold launch overrides the allocated group")
    assignment = _device_assignment(runtime, env, len(group))
    if assignment != _launch_assignment(runtime, {**env, **overrides}, len(group)):
        raise ValueError("Cold launch visibility differs from the allocated devices")
    return assignment


def service_lease_devices(root, plan, group):
    """Lock physical cards alongside the original group and declared resident keys."""
    settings = plan["evaluation_settings"]
    box = plan.get("box_round") or {}
    env = service_device_environment(settings, group) if group else {}
    runtime = str(settings["conditions"].get("runtime", "")).lower().replace("-", "_")
    supported = runtime in {"vllm_ascend", "vllm", "vllm_cuda"}
    if box.get("enrollment_mode") != service_io.LOCAL_BOX_ROUND:
        assigned = tuple(group or ())
        declared = _explicit_devices(root, settings, box) if box else ()
        keys = assigned + tuple(key for key in declared if key not in assigned)
        if (box and supported and "pd_ranks" not in box
                and any(key.isdecimal() for key in keys)):
            physical, indices = _cold_assignment(plan, runtime, group, env)
            keys += tuple(key for key in physical + indices if key not in keys)
        return keys
    native = (box.get("adapter") or {}).get("native_serve")
    if not group:
        if not native:
            return ()
        physical, indices = native_device_assignment(native)
    elif (settings.get("cold_device_lease") or not supported
          or not all(device.isdecimal() for device in group)):
        raise ValueError("Cannot resolve physical devices for local Box")
    elif not native:
        physical, indices = _cold_assignment(plan, runtime, group, env)
    else:
        physical, indices = _device_assignment(runtime, env, len(group))
        if "pd" in native or DEVICE_VISIBILITY.intersection(native["env"]):
            if physical != native_device_assignment(native)[0]:
                raise ValueError("Launch visibility differs from the allocated devices")
        if "pd" in native:
            return physical
    return physical + indices
