"""Prepare native Box rounds from the retained service deployment."""

import os
from pathlib import Path

from inferrsi.box.repos.vllm_common.config import VllmConfig
from inferrsi.box.repos.vllm_common.http_lab import _MANAGED_OPTIONS

from ...records import service_io
from .hardware import (
    DEVICE_VISIBILITY,
    ENGINE_OPTIONS,
    launch_options,
    native_lease_devices,
    validate_hardware,
)


def _source_roots(baseline):
    roots = {}
    for directory in (baseline, baseline / "src"):
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if entry.is_dir() and (entry / "__init__.py").is_file():
                name, location = entry.name, entry
            elif entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py":
                name, location = entry.stem, directory
            else:
                continue
            if not name.isidentifier():
                continue
            if name in roots:
                raise ValueError("Ambiguous candidate package")
            roots[name] = (Path("{candidate}") / location.relative_to(baseline)).as_posix()
    return roots


def _launch_args(config, deployment):
    argv = deployment.get("serve_args", config.get("serve_args", []))
    engine = config.get("engine_args", {})
    if (not isinstance(engine, dict) or not isinstance(argv, list)
            or any(not isinstance(arg, str) for arg in argv)):
        raise ValueError("Invalid native launch")
    extra = []
    options = launch_options(argv, remaining=extra)
    engine = dict(engine)
    for source in (config, options):
        for key in ENGINE_OPTIONS.intersection(source):
            if key in engine and engine[key] != source[key]:
                raise ValueError("Conflicting native engine options")
            engine[key] = source[key]
    managed = _MANAGED_OPTIONS - {"--enable-prefix-caching", "--worker-extension-cls"}
    if (engine.get("enforce_eager") is not True
            or any(not key.isidentifier() or "--" + key.replace("_", "-") in managed
                   for key in engine)
            or engine.keys() & {"model", "kv_transfer_config"}
            or any(arg.partition("=")[0].replace("_", "-") in
                   _MANAGED_OPTIONS | {"--model", "--kv-transfer-config"} for arg in extra)):
        raise ValueError("Cannot reproduce native eager service")
    extension = engine.get("worker_extension_cls")
    if "worker_extension_cls" in engine and (
        not isinstance(extension, str) or not extension.strip()
    ):
        raise ValueError("Invalid worker extension")
    for key in ("enable_chunked_prefill", "async_scheduling"):
        if engine.get(key) is False:
            extra.append("--no-" + key.replace("_", "-"))
    return engine, extra


def _launch_env(config, deployment, prefix):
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


def derive_round_adapter(root, plan):
    settings = plan["evaluation_settings"]
    conditions = settings["conditions"]
    runtime = str(conditions.get("runtime", "")).lower().replace("-", "_")
    config = conditions.get("effective_config", {})
    deployment = config.get("hardware_profile", {}) if isinstance(config, dict) else None
    if not isinstance(deployment, dict):
        raise ValueError("Invalid hardware deployment")
    if runtime in ("vllm", "vllm_cuda"):
        backend = "vllm"
    elif runtime == "vllm_ascend":
        backend = runtime
    else:
        raise ValueError("Unsupported runtime")
    engine, extra = _launch_args(config, deployment)
    # The shared vLLM worker needs a concrete device backend. Ascend provides its own.
    if backend == "vllm" and not engine.get("worker_extension_cls"):
        raise ValueError("No native vLLM worker extension")
    env = _launch_env(config, deployment, plan["evaluation_prefix"])
    baseline = service_io.safe_path(root, plan["baseline_path"])
    roots = _source_roots(baseline)
    paths = ["{protocol}"]
    if (baseline / "src").is_dir():
        paths.insert(0, "{candidate}/src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [*paths, env.get("PYTHONPATH")]))
    native = {
        "backend": backend, "model": config.get("model_path", conditions["model"]),
        "executable": config.get("vllm", "vllm"), "engine_args": engine,
        "serve_args": extra, "env": env, "source_roots": roots,
    }
    if "pd" in config:
        from inferrsi.box.repos.vllm_common.pd_lab import DisaggregatedPDLab

        native["pd"] = config["pd"]
        reset = list(DisaggregatedPDLab.reset_items)
        device = participant = "pd"
    else:
        if "prefill" in deployment or "decode" in deployment:
            raise ValueError("Missing native PD deployment")
        device, participant = ",".join(native_lease_devices(native)), "worker"
        reset = list(VllmConfig(native["model"], engine_args=engine).reset_items)
    validate_hardware(conditions, {"native_serve": native})
    return {
        "id": settings["protocol_id"], "native_serve": native,
        "device": device, "participant": participant, "reset_items": reset,
        "warmup_requests": 1, "workload": "generate",
        "workload_input": {
            "prompt": config.get("prompt", "Hello"),
            "sampling_params": {"temperature": 0, "max_tokens": 2},
            "witness_policy": "all_ranks",
        },
    }
