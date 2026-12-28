"""Resolve GPU deployments and validate optional S1 settings before a campaign is frozen."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ....records import service_io
from ..hardware import supports_gpu_screening
from . import _sched_sandbox, worker
from .base_model import OP_FAMILIES, backend_available
from .contracts import SCHEMA_VERSION, CalibrationProfile, StepSpec
from .graph_diff import validate_trace
from .micro_probe import anchor_modes, probe_deployment
from .specs import get_hardware_spec, get_model_spec, needs_genz_model
from .workload import matrix_steps

_DEFAULT_AUTO_STEPS: tuple[dict[str, Any], ...] = (
    {"phase": "prefill", "lengths": [512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512, 512, 512], "prefix": 0},
)

INPUT_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    ArithmeticError,
    IndexError,
    AttributeError,
    RecursionError,
)


def resolve_policy(settings, *, plan=None, settlement=False):
    if not isinstance(settings, dict) or not settings.get("protocol_id"):
        return None
    if not supports_gpu_screening(settings):
        return None
    raw = settings.get("gpu_screening", {})
    conditions = settings["conditions"]
    config = conditions.get("effective_config", {})
    profile = config.get("hardware_profile", {})
    identity = raw.get("identity")
    if identity is None:
        identity = {
            "model": raw.get("model") or profile.get("model") or conditions.get("model"),
            "sku": raw.get("sku") or worker.configured_sku(conditions) or "generic",
            "conditions": conditions,
            "protocol_id": settings["protocol_id"],
            "schema": SCHEMA_VERSION,
            "version": "inferrsi-gpu-s1/auto",
            **{k: raw[k] for k in ("tp", "pp", "dp", "ep") if k in raw},
        }
    try:
        policy = dict(raw, auto_resolved="identity" not in raw)
        if not raw.get("hf_config_path") and config.get("model_path"):
            config_path = Path(config["model_path"]) / "config.json"
            if config_path.is_absolute() and config_path.is_file():
                policy["hf_config_path"] = str(config_path)
        hw, hf = resolve_paths(policy)
        dep = worker.parse_deployment(identity, custom_hw_path=hw)
        if worker.is_pd(identity):
            worker.parse_deployment(identity, phase="decode", custom_hw_path=hw)
        identity = {**identity, **{k: getattr(dep, k) for k in ("tp", "pp", "dp", "ep")}}
        policy["identity"] = identity
        if not settlement:
            get_hardware_spec(dep.sku, custom_path=hw)
        defer_model = (raw.get("window") or raw.get("vllm_driver")) and (
            "GenZ" not in sys.modules and needs_genz_model(dep.model, hf)
        )
        if not settlement and not defer_model and (hf is not None or backend_available()):
            get_model_spec(dep.model, hf_config_path=hf)
        policy.setdefault("history", {})
        policy.setdefault("preparation_seconds", 0.0)
        policy.setdefault("noise", 0.03)
        policy.setdefault("reuse", max(1, (plan or {}).get("round_limit") or 10))
        policy.setdefault("table", [])
        policy.pop("_matrix", None)
        if (
            not settlement
            and "steps" not in raw
            and not policy["table"]
            and not policy.get("window")
        ):
            config = settings.get("sampling", {}).get("s4", {})
            workload = matrix_steps(config)
            if workload:
                policy["_matrix"] = config
                policy["steps"] = [
                    step.to_dict()
                    for step in dict.fromkeys(s for group in workload.values() for s in group)
                ]
        policy.setdefault(
            "steps",
            policy["table"] or ([] if policy.get("window") else list(_DEFAULT_AUTO_STEPS)),
        )
        policy.setdefault("calibrate_on_baseline", True)
        return policy
    except INPUT_ERRORS:
        return None


def resolve_paths(policy: dict[str, Any]) -> tuple[Path | None, Path | None]:
    hw = Path(policy["custom_hw_path"]) if policy.get("custom_hw_path") else None
    hf = Path(policy["hf_config_path"]) if policy.get("hf_config_path") else None
    for path in (hw, hf):
        if path is not None and (not path.is_absolute() or ".." in path.parts):
            raise ValueError("GPU spec paths must be absolute and normalized")
    return hw, hf


def validate_gpu_screening(settings):
    """Check explicit or partial GPU S1 screening settings before any device use."""
    raw = settings["gpu_screening"]
    if not isinstance(raw, dict):
        raise ValueError("gpu_screening must be an object")
    if "enabled" in raw and type(raw["enabled"]) is not bool:
        raise ValueError("gpu_screening.enabled must be a bool")
    if raw.get("enabled") is False:
        return

    if "mindie_screening" in settings:
        raise ValueError("Cannot combine GPU and MindIE screening")
    # Support both lightweight override dicts (no manual prepare.py needed) and full prepared dicts.
    policy = resolve_policy(settings)
    if policy is None:
        raise ValueError("Invalid or incompatible GPU screening deployment")
    conditions = settings["conditions"]
    try:
        identity = policy["identity"]
        if (
            identity["conditions"] != conditions
            or not identity["version"]
            or identity["protocol_id"] != settings["protocol_id"]
            or not isinstance(identity["model"], str)
            or not isinstance(identity["sku"], str)
            or not identity["sku"].strip()
            or identity["sku"].strip().casefold().startswith("ascend")
            or type(identity["tp"]) is not int
            or identity["tp"] < 1
            or type(policy["reuse"]) is not int
            or policy["reuse"] < 1
            or not service_io.finite_number(policy["noise"])
            or policy["noise"] < 0
            or not service_io.finite_number(policy["preparation_seconds"])
            or policy["preparation_seconds"] < 0
            or not isinstance(policy["history"], dict)
            or any(
                mode not in ("cold", "warm")
                or not isinstance(samples, list)
                or not all(map(service_io.positive_number, samples))
                for mode, samples in policy["history"].items()
            )
            or type(policy.get("calibrate_on_baseline", True)) is not bool
            or type(policy.get("prewarm_scheduler", False)) is not bool
            or not isinstance(policy["table"], list)
            or not (
                policy["table"]
                or policy.get("steps")
                or policy.get("unavailable")
                or policy.get("window")
                or policy.get("vllm_driver")
            )
        ):
            raise ValueError("Invalid GPU screening deployment or cost table")
        CalibrationProfile.from_dict(policy.get("calibration", {}))
        if "step_anchors" in policy:
            if not {"identity", "calibration", "calibration_prior"} <= raw.keys():
                raise ValueError("Freeze GPU step_anchors with prepare.py before use")
            CalibrationProfile.from_dict(policy["calibration_prior"])
            hw, _ = resolve_paths(policy)
            anchor_modes(probe_deployment(identity, hw), policy["step_anchors"])
        if "vllm_driver" in policy:
            _sched_sandbox.dependencies(policy["vllm_driver"])
        for name in ("metric_steps", "bucket_steps"):
            for step in policy.get(name, {}).values():
                StepSpec.from_dict(step)
        for name in ("deployment", "kernel", "graph", "window"):
            if name not in policy:
                continue
            section = policy[name]
            if not isinstance(section, dict):
                raise ValueError("Invalid GPU screening section")
            if name == "graph" and "fake_tensor" in section:
                validate_trace(section["fake_tensor"])
            if name == "kernel" and "hotspot_family" in section:
                if section["hotspot_family"] not in OP_FAMILIES:
                    raise ValueError("Unknown kernel hotspot family")
            paths = (
                section["entries"]
                if name == "graph" and "entry" not in section
                else [section["entry"]]
            )
            if (
                not isinstance(paths, list)
                or not paths
                or any(
                    not isinstance(p, str)
                    or not p
                    or "\\" in p
                    or ":" in p
                    or Path(p).is_absolute()
                    or ".." in Path(p).parts
                    for p in paths
                )
            ):
                raise ValueError("Unsafe GPU screening entry")
        for row in policy["table"]:
            if not service_io.positive_number(row["ms"]):
                raise ValueError("Invalid GPU step cost table row")
            StepSpec.from_dict(row)
        for step in policy.get("steps", ()):
            StepSpec.from_dict(step)
        if "deferred" in policy:
            raise ValueError("Regenerate GPU settings with in-process step preparation")
        if "adaptive" in policy:
            adaptive = policy["adaptive"]
            if not isinstance(adaptive, dict) or set(adaptive) - {
                "aci_alpha",
                "aci_step",
                "lcb_z",
                "recency_decay",
                "lineage_decay",
                "epoch_decay",
            }:
                raise ValueError("Invalid adaptive GPU S1 configuration")
            for key, lo, hi in (
                ("aci_alpha", 0.0, 0.5),
                ("aci_step", 0.0, 0.5),
                ("lcb_z", 0.0, 5.0),
                ("recency_decay", 0.0, 1.0),
                ("lineage_decay", 0.0, 1.0),
                ("epoch_decay", 0.0, 1.0),
            ):
                if key in adaptive and (
                    not service_io.finite_number(adaptive[key]) or not lo <= adaptive[key] <= hi
                ):
                    raise ValueError(f"Out-of-range adaptive parameter: {key}")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete GPU screening settings") from exc
