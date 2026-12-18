"""Compose Harness parallel-round orchestration with Benchmark v0 gates.

Harness owns prepare / submit / serve / close scheduling. This package binds the
legacy assess port and backend-specific device qualification for the Manager.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

from inferrsi.apps.host.commands import probe_command
from inferrsi.apps.host.platforms import (
    _NPU_HEALTH_VALUES,
    PLATFORM_CONFINEMENT_VIEWS,
    PLATFORM_QUALIFIERS,
    PLATFORM_RESERVATION_ENV,
    derive_topology_device_groups,
    get_platform_confinement_view,
    get_platform_qualifier,
    inspect_device,
)
from inferrsi.apps.host.platforms.ascend import (
    _parse_npu_smi_devices,
    _validate_link_tiers,
)
from inferrsi.apps.host.platforms.cuda import qualify_devices
from inferrsi.apps.legacy.evaluation import run_rules
from inferrsi.benchmark.legacy_run_v0 import evaluate as _evaluate
from inferrsi.contracts import RunSpec

_JOINT_COMPOSITION = "joint-replica-pairs"
_TOPOLOGY_MODES = ("off", "ascend_hccs")


def _is_empty_confinement_field(
    plan: Mapping[str, object], key: str, expected_type: type
) -> bool:
    if key not in plan:
        return True
    value = plan[key]
    return type(value) is expected_type and len(value) == 0


def _has_confinement_fields(plan: Mapping[str, object]) -> bool:
    return not (
        _is_empty_confinement_field(plan, "device_paths", dict)
        and _is_empty_confinement_field(plan, "shared_device_paths", list)
        and _is_empty_confinement_field(plan, "runtime_paths", list)
    )


def _validate_backend_confinement(backend: str, plan: Mapping[str, object]) -> str | None:
    if backend not in PLATFORM_CONFINEMENT_VIEWS or not _has_confinement_fields(plan):
        return None
    _builder, validator = get_platform_confinement_view(backend)
    try:
        validator(plan)
    except ValueError as exc:
        return str(exc)
    return None


def _validate_spec_confinement(spec: object) -> None:
    if not isinstance(spec, Mapping):
        return
    raw_backend = spec.get("backend")
    if type(raw_backend) is not str:
        return
    backend = raw_backend.strip()
    if backend not in PLATFORM_CONFINEMENT_VIEWS or not _has_confinement_fields(spec):
        return
    _builder, validator = get_platform_confinement_view(backend)
    validator(spec)


def _resolve_qualification(round_dir: Path) -> tuple[Callable | None, str | None, str | None]:
    """Resolve ``(qualify_devices, device_env_var, rejection_reason)`` from ``round-plan.json``.

    Plans omitting ``backend`` or setting ``backend == "cuda"`` keep existing CUDA
    default semantics (including module-level ``qualify_devices`` monkeypatches).
    Non-CUDA plans must name a registered backend, declare ``device_model``, and
    bind ``env[device_env_var] == "{device}"`` so workers receive the exact reserved
    device map qualified by the coordinator; otherwise they fail closed before any
    device lease or ledger entry is allocated.
    """
    plan_path = round_dir / "round-plan.json"
    if not plan_path.is_file():
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    if not isinstance(plan, dict) or "backend" not in plan or plan["backend"] is None:
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None

    raw_backend = plan["backend"]
    if type(raw_backend) is not str or not raw_backend.strip():
        return None, None, "round plan backend must be a non-empty string"
    plan_backend = raw_backend.strip()
    if plan_backend == "cuda":
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    if plan_backend not in PLATFORM_QUALIFIERS:
        return None, None, f"Device qualification is not supported for backend: {plan_backend}"

    qualifier, device_env_var = get_platform_qualifier(plan_backend)
    device_model = plan.get("device_model")
    if not isinstance(device_model, str) or not device_model.strip():
        return None, None, f"{plan_backend} parallel-round plan requires device_model"
    env = plan.get("env")
    if not isinstance(env, dict) or env.get(device_env_var) != "{device}":
        return (
            None,
            None,
            f"{plan_backend} parallel-round plan must set env[{device_env_var!r}] = '{{device}}'",
        )
    confinement_error = _validate_backend_confinement(plan_backend, plan)
    if confinement_error is not None:
        return None, None, confinement_error
    return qualifier, device_env_var, None


def make_assess(spec: RunSpec) -> Callable:
    """Bind v0 gates for one ``RunSpec``; the returned port matches ``runner.run_experiment``."""
    rules = run_rules(spec)

    def assess(baseline, candidate, validation, integrity, error):
        return _evaluate(
            rules, baseline, candidate, validation, integrity, run_error=error
        )

    return assess


def _normalize_explicit_device_groups(
    raw_groups: object, device_ids: list[str]
) -> list[list[str]]:
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("device_groups must be a non-empty list of non-empty device id lists")
    allowed = set(device_ids)
    seen: set[str] = set()
    normalized: list[list[str]] = []
    for group in raw_groups:
        if not isinstance(group, list) or not group:
            raise ValueError("each device_groups entry must be a non-empty list of device ids")
        norm_group: list[str] = []
        for item in group:
            if type(item) is not str or not item.strip():
                raise ValueError("device_groups entries must contain non-empty string device ids")
            if item not in allowed:
                raise ValueError(f"device_groups references unknown device id: {item}")
            if item in seen:
                raise ValueError(
                    f"device_groups contains duplicate or overlapping device id: {item}"
                )
            seen.add(item)
            norm_group.append(item)
        normalized.append(norm_group)
    missing = [device for device in device_ids if device not in seen]
    if missing:
        raise ValueError(
            f"device_groups must partition device_ids exactly; missing: {', '.join(missing)}"
        )
    return normalized


def _verify_ascend_topology_identity(
    probe_stdout: str, topology_parsed: object, device_ids: list[str]
) -> None:
    parsed_devices = _parse_npu_smi_devices(probe_stdout)
    parsed_by_id = {item["id"]: item for item in parsed_devices}
    chips_per_npu: dict[str, int] = {}
    for item in parsed_devices:
        npu_id = item["npu_id"]
        chips_per_npu[npu_id] = chips_per_npu.get(npu_id, 0) + 1

    topo_devices = topology_parsed.get("devices") if isinstance(topology_parsed, Mapping) else None
    topo_device_set = (
        set(topo_devices)
        if isinstance(topo_devices, list) and all(type(item) is str for item in topo_devices)
        else set()
    )

    for dev_id in device_ids:
        record = parsed_by_id.get(dev_id)
        if record is None:
            raise ValueError(
                f"Requested Ascend device ID {dev_id!r} absent from parsed npu-smi "
                "physical devices"
            )
        if chips_per_npu.get(record["npu_id"], 0) > 1 or record["npu_id"] != dev_id:
            raise ValueError(
                f"Multi-chip or remapped Ascend Phy-ID {dev_id!r} "
                f"(NPU {record['npu_id']}, Chip {record['chip_id']}) cannot be unambiguously "
                f"mapped to npu-smi topology NPU IDs {sorted(topo_device_set)}"
            )

    present_phy_ids = {
        item["id"]
        for item in parsed_devices
        if item["health"].casefold() in _NPU_HEALTH_VALUES
    }
    if any(count > 1 for count in chips_per_npu.values()) and present_phy_ids != topo_device_set:
        raise ValueError("Multi-chip Ascend host Phy-IDs do not match npu-smi topology NPU IDs")


def prepare_round(
    spec: dict,
    incumbent: Path,
    round_dir: Path,
    *,
    device_groups: list[list[str]] | None = None,
    topology_mode: str = "off",
    link_tiers: Sequence[str] = ("HCCS", "SIO"),
    command: Callable[[list[str]], dict] = probe_command,
) -> dict:
    """Prepare one parallel round, optionally deriving Ascend HCCS/SIO device groups."""
    from inferrsi.harness.manager import prepare_parallel_round

    if type(topology_mode) is not str or topology_mode not in _TOPOLOGY_MODES:
        raise ValueError(
            f"Unsupported topology_mode: {topology_mode!r}; expected one of {_TOPOLOGY_MODES}"
        )
    if topology_mode == "off":
        _validate_spec_confinement(spec)
        return prepare_parallel_round(spec, incumbent, round_dir, device_groups=device_groups)

    _validate_link_tiers(link_tiers)
    if not isinstance(spec, dict):
        raise ValueError("round spec must be an object")
    if spec.get("backend") != "ascend":
        raise ValueError("ascend_hccs topology_mode requires spec['backend'] == 'ascend'")
    device_model = spec.get("device_model")
    if type(device_model) is not str or not device_model.strip():
        raise ValueError("ascend_hccs topology_mode requires a non-empty string device_model")
    device_ids = spec.get("device_ids")
    if (
        not isinstance(device_ids, list)
        or not device_ids
        or any(type(item) is not str or not item.strip() or "," in item for item in device_ids)
        or len(set(device_ids)) != len(device_ids)
    ):
        raise ValueError("ascend_hccs topology_mode requires non-empty distinct string device_ids")
    device_env_var = PLATFORM_RESERVATION_ENV["ascend"]
    env = spec.get("env")
    if not isinstance(env, dict) or env.get(device_env_var) != "{device}":
        raise ValueError(
            f"ascend_hccs topology_mode requires spec['env'][{device_env_var!r}] == '{{device}}'"
        )
    _validate_spec_confinement(spec)

    device = inspect_device(
        "ascend",
        device_ids=tuple(device_ids),
        device_model=device_model,
        command=command,
    )
    if device.get("status") != "available" or device.get("selection_verified") is not True:
        reason = device.get("reason") or device.get("status") or "unavailable"
        raise ValueError(f"Ascend device inspection did not verify selection: {reason}")

    probe = device.get("probe")
    if not isinstance(probe, Mapping) or not isinstance(probe.get("stdout"), str):
        raise ValueError("Ascend device inspection is missing raw npu-smi info stdout")
    _verify_ascend_topology_identity(probe["stdout"], device.get("topology_parsed"), device_ids)

    derived = derive_topology_device_groups(
        device.get("topology_parsed"),
        device_ids=device_ids,
        link_tiers=link_tiers,
    )

    if "device_groups" in spec:
        spec_groups = _normalize_explicit_device_groups(spec["device_groups"], device_ids)
        if spec_groups != derived:
            raise ValueError(
                f"Explicit spec['device_groups'] {spec_groups} conflicts with derived "
                f"Ascend topology groups {derived}"
            )
    if device_groups is not None:
        arg_groups = _normalize_explicit_device_groups(device_groups, device_ids)
        if arg_groups != derived:
            raise ValueError(
                f"Explicit device_groups {arg_groups} conflicts with derived "
                f"Ascend topology groups {derived}"
            )

    return prepare_parallel_round(spec, incumbent, round_dir, device_groups=derived)


def serve_ticket(
    round_dir: Path,
    ticket: str,
    incumbent: Path,
    *,
    backend,
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Serve one ticket with the v0 assess composition."""
    from inferrsi.harness.manager import serve_parallel_ticket

    qualifier, device_env_var, rejection = _resolve_qualification(round_dir)
    if rejection is not None:
        return {"ticket": ticket, "status": "rejected", "reason": rejection}
    return serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=backend,
        make_assess=make_assess,
        qualify_devices=qualifier,
        device_env_var=device_env_var,
        now=now,
        clock=clock,
    )


def close_round(
    round_dir: Path,
    incumbent: Path,
    *,
    backend,
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Close one round with the v0 assess composition."""
    from inferrsi.harness.manager import close_parallel_round

    qualifier, device_env_var, rejection = _resolve_qualification(round_dir)
    if rejection is not None:
        return {
            "status": "refused",
            "composition": _JOINT_COMPOSITION,
            "reason": rejection,
        }
    return close_parallel_round(
        round_dir,
        incumbent,
        backend=backend,
        make_assess=make_assess,
        qualify_devices=qualifier,
        device_env_var=device_env_var,
        now=now,
        clock=clock,
    )
