"""Resolve physical lease keys for Box admission and managed service launches."""

import os

from ...records import service_io
from .hardware import service_device_environment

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


def _physical_device_keys(backend, env, count):
    """Resolve runtime-visible indices before acquiring host-wide device locks."""
    if type(count) is not int or count < 1:
        raise ValueError("Invalid device count")
    if backend == "vllm_ascend":
        from inferrsi.box.repos.vllm_ascend.zygote_campaign import (
            discover_ascend_container_devices,
            resolve_ascend_physical_devices,
        )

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
    return tuple(f"{prefix}-{device}" for device in devices[:count])


def native_lease_devices(native):
    if "pd" in native:
        from .pd_search import pd_lease_devices

        return pd_lease_devices(native["pd"])
    backend = native["backend"]
    count = native["engine_args"].get("tensor_parallel_size", 1)
    env = {**os.environ, **native["env"]}
    for key in DEVICE_VISIBILITY.intersection(os.environ, native["env"]):
        if not set(env[key].split(",")) <= set(os.environ[key].split(",")):
            raise ValueError("Service visibility conflicts with the host allocation")
    return _physical_device_keys(backend, env, count)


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
            return native_lease_devices(native)
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid explicit PD devices") from error
    device = spec.get("device")
    return (device,) if isinstance(device, str) and device.strip() else ()


def service_lease_devices(root, plan, group):
    """Preserve existing group keys. Only local runtime admission maps physical IDs."""
    settings = plan["evaluation_settings"]
    box = plan.get("box_round") or {}
    if box.get("enrollment_mode") != service_io.LOCAL_BOX_ROUND:
        if group:
            service_device_environment(settings, group)
        assigned = tuple(group or ())
        declared = _explicit_devices(root, settings, box) if box else ()
        # Legacy groups and the resident may name the same card differently.
        return assigned + tuple(key for key in declared if key not in assigned)
    native = (box.get("adapter") or {}).get("native_serve")
    if not group:
        return native_lease_devices(native) if native else ()
    env = service_device_environment(settings, group)
    runtime = str(settings["conditions"].get("runtime", "")).lower().replace("-", "_")
    if (settings.get("cold_device_lease") or runtime not in {"vllm_ascend", "vllm", "vllm_cuda"}
            or not all(device.isdecimal() for device in group)):
        raise ValueError("Cannot resolve physical devices for local Box")
    devices = _physical_device_keys(runtime, env, len(group))
    if not native:
        config = settings["conditions"].get("effective_config", {})
        deployment = config.get("hardware_profile", {}) if isinstance(config, dict) else None
        if (not isinstance(deployment, dict) or "pd" in config
                or "prefill" in deployment or "decode" in deployment
                or deployment.get("devices", len(group)) != len(group)):
            raise ValueError("Cannot verify cold device assignment")
        overrides = launch_environment(config, deployment, plan["evaluation_prefix"])
        if any(overrides[k] != env[k] for k in DEVICE_VISIBILITY.intersection(env, overrides)):
            raise ValueError("Cold launch overrides the allocated group")
        if devices != _physical_device_keys(runtime, {**env, **overrides}, len(group)):
            raise ValueError("Cold launch visibility differs from the allocated devices")
    elif "pd" in native or DEVICE_VISIBILITY.intersection(native["env"]):
        if devices != native_lease_devices(native):
            raise ValueError("Launch visibility differs from the allocated devices")
    return devices
