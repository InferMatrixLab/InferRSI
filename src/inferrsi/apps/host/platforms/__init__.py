"""Hardware-specific discovery and qualification; no performance claims."""

import platform
import re
from collections.abc import Callable
from typing import NamedTuple

from .ascend import (
    _HIGH_SPEED_TOPO_LINKS,
    _NPU_HEALTH_VALUES,
    _framed_cells,
    _is_npu_process_header,
    _npu_smi_records,
    derive_topology_device_groups,
)
from .ascend import build_confinement_view as build_ascend_confinement_view
from .ascend import inspect_devices as inspect_ascend
from .ascend import qualify_devices as qualify_ascend
from .ascend import validate_confinement_plan as validate_ascend_confinement_plan
from .cuda import inspect_devices as inspect_cuda
from .cuda import qualify_devices as qualify_cuda
from .mlx import inspect_devices as inspect_mlx
from .musa import inspect_devices as inspect_musa
from .musa import qualify_devices as qualify_musa


def logical_binding(declared, mask) -> bool:
    """True when the inherited visibility mask pins logical index L to `declared[L]`.

    Accelerator runtimes map their visibility variable positionally: entry L is
    the card the workload reaches as device ``L``. A set mask binds only when it
    lists exactly the declared ids in order; an *empty* mask binds nothing,
    because the workload sees no device. An *unset* mask is the runtime's
    implicit identity view -- every card is reachable under its own index -- so
    any integer selection names the card whose index it carries. That branch
    proves identity, not order: ``[1, 0]`` is bound as the pair of cards 1 and
    0, and nothing here derives a logical index from position. Callers use this
    to decide whether a recorded card identity can be compared across runs,
    never to guess.
    """
    requested = [str(item).strip() for item in declared]
    if not requested:
        return False
    if mask is None:
        return all(item.isdigit() for item in requested)
    if not isinstance(mask, str):
        return False
    entries = [item.strip() for item in mask.split(",") if item.strip()]
    return bool(entries) and entries == requested


def tool_facts(probe: dict) -> dict:
    return {
        "status": "tool_available" if probe["returncode"] == 0 else "unavailable",
        "probe": probe,
        "selection_verified": False,
        "note": "Raw tool output is not a model/backend compatibility certification",
    }


def _rocminfo_records(stdout: str) -> list[dict]:
    """Read one record per `Agent N` block that names a GPU."""
    blocks: list[dict] = []
    current: dict | None = None
    for line in stdout.splitlines():
        if line.startswith("Agent"):
            current = {}
            blocks.append(current)
        elif current is not None and ":" in line:
            key, _, value = line.partition(":")
            current[key.strip()] = value.strip()
    # Host CPU agents carry a Uuid and a marketing name too, so only an explicit
    # "Device Type: GPU" block names an accelerator.
    return [
        {"id": block["Uuid"], "name": block["Marketing Name"]}
        for block in blocks
        if block.get("Device Type", "").casefold() == "gpu"
        and block.get("Uuid")
        and block.get("Marketing Name")
    ]


def _normalized_model(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value.casefold()).removeprefix("ascend")


def parsed_tool_facts(
    probe: dict, *, device_ids, device_model, tokens, records
) -> dict:
    """Qualify a selection against parsed device records, never loose tokens."""
    device = tool_facts(probe)
    if probe["returncode"] != 0:
        return device
    devices = records(probe["stdout"])
    device["devices"] = devices
    if not devices:
        device["reason"] = f"No device records parsed from {tokens} output"
        return device
    reported = {item["id"] for item in devices}
    missing = [item for item in device_ids if item not in reported]
    if missing:
        device["reason"] = f"Requested device IDs absent from {tokens} output: {', '.join(missing)}"
        return device
    selected = [item for item in devices if not device_ids or item["id"] in device_ids]
    requested_model = _normalized_model(device_model or "")
    if device_model and not requested_model:
        device["status"] = "device_model_mismatch"
        device["reason"] = "Requested device model has no comparable token"
    elif requested_model and any(
        requested_model not in _normalized_model(item["name"]) for item in selected
    ):
        device["status"] = "device_model_mismatch"
        device["reason"] = (
            f"Requested device model absent from the selected {tokens} records: {device_model}"
        )
    else:
        device["status"] = "available"
        device["selection_verified"] = True
    return device


def inspect_cpu(**kwargs):
    return {
        "status": "available",
        "tool": "platform",
        "details": platform.processor(),
        "note": "CPU contract/smoke testing only; no accelerator validation",
    }


def inspect_rocm(*, command, device_ids=(), device_model=None, python=None, **kwargs):
    return parsed_tool_facts(
        command(["rocminfo"]),
        device_ids=device_ids,
        device_model=device_model,
        tokens="rocminfo",
        records=_rocminfo_records,
    )


# Extend platform discovery here; scheduling, process ownership and verdicts
# do not branch on backend names. Discovery does not certify compatibility.
PLATFORM_PROBES = {
    "cpu": inspect_cpu,
    "cuda": inspect_cuda,
    "rocm": inspect_rocm,
    "ascend": inspect_ascend,
    "musa": inspect_musa,
    "mlx": inspect_mlx,
}

# Qualification and exclusive-reservation registry, kept separate from PLATFORM_PROBES.
PLATFORM_QUALIFIERS = {
    "cuda": qualify_cuda,
    "ascend": qualify_ascend,
    "musa": qualify_musa,
}

# Official per-backend reservation environment variables (no legacy aliases).
PLATFORM_RESERVATION_ENV = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "ascend": "ASCEND_RT_VISIBLE_DEVICES",
    "musa": "MUSA_VISIBLE_DEVICES",
}


class ConfinementViewProvider(NamedTuple):
    """Per-backend confinement device-view builder and plan validator."""

    build: Callable[..., dict[str, object]]
    validate: Callable[..., None]


PLATFORM_CONFINEMENT_VIEWS = {
    "ascend": ConfinementViewProvider(
        build=build_ascend_confinement_view,
        validate=validate_ascend_confinement_plan,
    ),
}


def get_platform_qualifier(backend: str):
    if backend not in PLATFORM_QUALIFIERS:
        raise ValueError(f"Device qualification is not supported for backend: {backend}")
    return PLATFORM_QUALIFIERS[backend], PLATFORM_RESERVATION_ENV[backend]


def get_platform_confinement_view(backend: str) -> ConfinementViewProvider:
    if backend not in PLATFORM_CONFINEMENT_VIEWS:
        raise ValueError(f"Confinement device view is not supported for backend: {backend}")
    return PLATFORM_CONFINEMENT_VIEWS[backend]


def inspect_device(backend, *, device_ids, device_model, command, python=None):
    if backend not in PLATFORM_PROBES:
        raise ValueError(f"Unknown backend: {backend}")
    return PLATFORM_PROBES[backend](
        device_ids=device_ids,
        device_model=device_model,
        command=command,
        python=python,
    )


__all__ = [
    "ConfinementViewProvider",
    "PLATFORM_CONFINEMENT_VIEWS",
    "PLATFORM_PROBES",
    "PLATFORM_QUALIFIERS",
    "PLATFORM_RESERVATION_ENV",
    "_HIGH_SPEED_TOPO_LINKS",
    "_NPU_HEALTH_VALUES",
    "_framed_cells",
    "_is_npu_process_header",
    "_npu_smi_records",
    "build_ascend_confinement_view",
    "derive_topology_device_groups",
    "get_platform_confinement_view",
    "get_platform_qualifier",
    "inspect_ascend",
    "inspect_cpu",
    "inspect_cuda",
    "inspect_device",
    "inspect_mlx",
    "inspect_musa",
    "inspect_rocm",
    "parsed_tool_facts",
    "qualify_ascend",
    "qualify_cuda",
    "qualify_musa",
    "tool_facts",
    "validate_ascend_confinement_plan",
]
