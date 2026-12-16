"""Compose target identity, dependency metadata and platform facts."""

import json
import os
import platform
import sys
from collections.abc import Callable
from pathlib import Path

from ...resources.repository_packs import repository_pack
from .commands import probe_command
from .platforms import inspect_device
from .platforms.ascend import probe_firmware_version
from .targets import repository_identity

_MISSING_VERSION_VALUES = frozenset({"na", "n/a", "none", "unknown", "-"})
_CANN_VERSION_CODE = (
    "import json\n"
    "version=None\n"
    "try:\n"
    "    from torch_npu.npu.utils import get_cann_version\n"
    "    value=get_cann_version()\n"
    "    if isinstance(value,str):\n"
    "        version=value.strip() or None\n"
    "except Exception:\n"
    "    version=None\n"
    "print(json.dumps({'cann_version':version}))"
)


def _probe_cann_version(python: str, command: Callable[[list[str]], dict]) -> str | None:
    probe = command([python, "-c", _CANN_VERSION_CODE])
    if probe.get("returncode") != 0:
        return None
    stdout = probe.get("stdout", "")
    if not isinstance(stdout, str) or not stdout.strip():
        return None
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if not lines:
            return None
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("cann_version")
    if not isinstance(version, str):
        return None
    cleaned = version.strip()
    if not cleaned or cleaned.casefold() in _MISSING_VERSION_VALUES:
        return None
    return cleaned


def inspect_environment(
    repo: str,
    repo_type: str | None,
    backend: str,
    *,
    device_ids: tuple[str, ...] = (),
    device_model: str | None = None,
    python: str | None = None,
    command: Callable[[list[str]], dict] = probe_command,
    snapshot: Callable[[Path], dict] = repository_identity,
) -> dict:
    repository = snapshot(Path(repo).resolve())
    python = python or sys.executable
    package_code = (
        "import json,sys,importlib.metadata as m\n"
        "names=['torch','vllm','vllm-ascend','vllm-omni','vllm-afd-plugin','vllm-rlt',"
        "'torch-npu','nvidia-nccl-cu12','nvidia-nccl-cu13','nvidia-cuda-runtime-cu12',"
        "'nvidia-cuda-runtime-cu13','mlx','torch_musa','vllm-musa','mthreads-ml-py',"
        "'torchada','mate']\n"
        "packages={}\n"
        "for name in names:\n"
        "    try:\n"
        "        packages[name]=m.version(name)\n"
        "    except m.PackageNotFoundError:\n"
        "        packages[name]=None\n"
        "print(json.dumps({'python':sys.version,'packages':packages}))"
    )
    python_info = command([python, "-c", package_code])
    if python_info["returncode"] == 0:
        try:
            python_info["environment"] = json.loads(python_info["stdout"])
        except json.JSONDecodeError:
            python_info["parse_error"] = "Target Python did not emit a JSON environment"

    device = inspect_device(
        backend,
        device_ids=device_ids,
        device_model=device_model,
        command=command,
        python=python,
    )

    report = {
        "host": {"platform": platform.platform()},
        "repository": repository,
        "backend": backend,
        "requested_device_ids": list(device_ids),
        "requested_device_model": device_model,
        "visible_devices": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES",
                "MUSA_VISIBLE_DEVICES",
            )
        },
        "target_python": python_info,
        "device": device,
        "compatibility": "unverified",
    }
    if backend == "ascend":
        report["ascend"] = {
            "cann_version": _probe_cann_version(python, command),
            "firmware_version": probe_firmware_version(
                device, device_ids=device_ids, command=command
            ),
            "driver_version": device.get("driver_version"),
        }
    if backend == "musa":
        # Upstream reads these at import time; two arms that differ only here
        # produce different kernels, so the snapshot has to carry them.
        report["musa_switches"] = {
            key: os.environ.get(key)
            for key in (
                "MUSA_DEVICE_ORDER",
                "VLLM_MUSA_DFLASH_FULL_WRAP",
                "VLLM_MUSA_DEEPSEEK_V4_FUSED_MOE_GEMV",
            )
        }
    if repo_type is not None:
        report["repository_pack"] = repository_pack(repo_type)
    return report
