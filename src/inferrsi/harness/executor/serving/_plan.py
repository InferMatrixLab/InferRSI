"""Freeze service protocol settings and the declared candidate Git files."""

import io
import math
import os
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ...evaluator import _s4_matrix, _screening_evidence, mixed_task, s4
from ...evaluator.reference_guard import validate_reference_guard
from ...records import service_io
from ...records.atomic_json import atomic_write_json
from ..candidates import members, private_git_environment, retain, stage_frozen_inputs
from .hardware import validate_hardware

DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS = 300.0
DEFAULT_ZYGOTE_HBM_TOLERANCE_MB = 2048.0
DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS = 600.0
_BOX_ZYGOTE_DEFAULTS = {
    "enabled": True,
    "explicit": False,
    "physical_devices": None,
    "enable_forksafe_npu": True,
    "base_modules": None,
    "excluded_prefixes": None,
    "hbm_tolerance_mb": DEFAULT_ZYGOTE_HBM_TOLERANCE_MB,
    "hbm_timeout_seconds": 10.0,
    "startup_timeout_seconds": 120.0,
    "drain_seconds": None,
    "spawn_timeout_seconds": 30.0,
    "idle_timeout_seconds": DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS,
    "executable_module_map": None,
    "python_executable": None,
}
_BOX_ZYGOTE_KEYS = frozenset(_BOX_ZYGOTE_DEFAULTS) - {"explicit"}


def _zygote_finite_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    if (fval < 0.0) if allow_zero else (fval <= 0.0):
        raise ValueError(f"{label} must be {'non-negative' if allow_zero else 'positive'}")
    return fval


def resolve_resident_idle_timeout_seconds(settings: dict | None) -> float:
    """Resolve the resident Box idle timeout from ``evaluation_settings``.

    Precedence:
    1. Explicit ``box_resident.idle_timeout_seconds`` (positive finite number).
    2. Explicit ``box_zygote.idle_timeout_seconds`` when ``box_zygote`` is enabled.
    3. ``DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS`` (300.0s).
    """
    if not isinstance(settings, dict):
        return DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    raw_resident = settings.get("box_resident")
    if raw_resident is not None:
        if not isinstance(raw_resident, dict):
            raise ValueError("box_resident must be a JSON object")
        if "enabled" in raw_resident and type(raw_resident["enabled"]) is not bool:
            raise ValueError("box_resident.enabled must be a bool")
        raw_idle = raw_resident.get("idle_timeout_seconds")
        if raw_idle is not None:
            return _zygote_finite_float(raw_idle, "box_resident.idle_timeout_seconds")
    zcfg = parse_box_zygote_settings(settings)
    raw_zygote = settings.get("box_zygote")
    if (
        zcfg["enabled"]
        and isinstance(raw_zygote, dict)
        and raw_zygote.get("idle_timeout_seconds") is not None
    ):
        return zcfg["idle_timeout_seconds"]
    return DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS


def parse_box_zygote_settings(settings: dict | None) -> dict:
    """Parse ``evaluation_settings["box_zygote"]`` (pure stdlib, default ``enabled=True``)."""
    parsed = dict(_BOX_ZYGOTE_DEFAULTS)
    if not isinstance(settings, dict) or "box_zygote" not in settings:
        return parsed
    raw = settings["box_zygote"]
    if not isinstance(raw, dict):
        raise ValueError("box_zygote must be a JSON object")
    unknown = sorted(set(raw) - _BOX_ZYGOTE_KEYS)
    if unknown:
        raise ValueError(f"box_zygote contains unknown keys: {', '.join(unknown)}")
    parsed["explicit"] = True

    for key in ("enabled", "enable_forksafe_npu"):
        val = raw.get(key, parsed[key])
        if type(val) is not bool:
            raise ValueError(f"box_zygote.{key} must be a bool")
        parsed[key] = val

    if raw.get("physical_devices") is not None:
        raw_devs = raw["physical_devices"]
        if not isinstance(raw_devs, (list, tuple)) or not raw_devs:
            raise ValueError("box_zygote.physical_devices must be a non-empty list of ints")
        if any(type(d) is not int or d < 0 for d in raw_devs):
            raise ValueError("box_zygote.physical_devices must contain non-negative ints")
        parsed["physical_devices"] = tuple(dict.fromkeys(raw_devs))

    for key in ("base_modules", "excluded_prefixes"):
        items = raw.get(key)
        if items is None:
            continue
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"box_zygote.{key} must be a list of dotted module names")
        if any(
            not isinstance(item, str)
            or not item
            or not all(p.isidentifier() for p in item.split("."))
            for item in items
        ):
            raise ValueError(f"box_zygote.{key} entries must be valid dotted module identifiers")
        parsed[key] = tuple(items)

    parsed["hbm_tolerance_mb"] = _zygote_finite_float(
        raw.get("hbm_tolerance_mb", parsed["hbm_tolerance_mb"]),
        "box_zygote.hbm_tolerance_mb",
        allow_zero=True,
    )
    for key in ("hbm_timeout_seconds", "startup_timeout_seconds", "spawn_timeout_seconds"):
        parsed[key] = _zygote_finite_float(raw.get(key, parsed[key]), f"box_zygote.{key}")
    for key, fallback in (
        ("idle_timeout_seconds", DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS),
        ("drain_seconds", None),
    ):
        val = raw.get(key)
        parsed[key] = fallback if val is None else _zygote_finite_float(val, f"box_zygote.{key}")

    raw_map = raw.get("executable_module_map")
    if raw_map is not None:
        if not isinstance(raw_map, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in raw_map.items()
        ):
            raise ValueError(
                "box_zygote.executable_module_map must map non-empty executables to modules"
            )
        parsed["executable_module_map"] = dict(raw_map)

    raw_py = raw.get("python_executable")
    if raw_py is not None:
        if not isinstance(raw_py, str) or not raw_py.strip():
            raise ValueError("box_zygote.python_executable must be a non-empty string")
        parsed["python_executable"] = raw_py

    return parsed


def validate_service_conditions(conditions, *, adapter=None):
    if not isinstance(conditions, dict):
        raise ValueError("Explicit test conditions required")
    if not isinstance(conditions.get("id"), str) or not conditions["id"].strip():
        raise ValueError("Conditions require a nonempty string ID")
    for key in ("id", "workload", "model", "precision", "topology", "runtime", "timing_scope"):
        if not conditions.get(key):
            raise ValueError(f"conditions.{key} is required")
    if not isinstance(conditions.get("effective_config"), dict):
        raise ValueError("conditions.effective_config must be an object")
    validate_hardware(conditions, adapter)
    service_io.no_fingerprints(conditions)


def cold_device(settings):
    """A single attempt must own the device across the probe-to-service restart."""
    if "cold_device_lease" not in settings:
        return None
    device = settings["cold_device_lease"]
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Expected a cold device lease identity")
    for name in ("box_zygote", "box_resident"):
        option = settings.get(name)
        if not isinstance(option, dict) or option.get("enabled") is not False:
            raise ValueError(f"Cold device precheck requires explicit {name} opt-out")
    return device


def validate_mindie(settings):
    """Check prepared evidence against the service deployment before any device use."""
    policy = settings["mindie_screening"]
    conditions = settings["conditions"]
    config = conditions["effective_config"]
    try:
        identity = policy["identity"]
        if (identity["conditions"] != conditions or not identity["version"]
                or identity["protocol_id"] != settings["protocol_id"]
                or not isinstance(identity["model"], str)
                or not identity["sku"].startswith("Ascend")
                or type(identity["tp"]) is not int or identity["tp"] < 1
                or type(policy["reuse"]) is not int or policy["reuse"] < 1
                or not service_io.finite_number(policy["noise"]) or policy["noise"] < 0
                or not service_io.finite_number(policy["preparation_seconds"])
                or policy["preparation_seconds"] < 0
                or not isinstance(policy["history"], dict)
                or any(mode not in ("cold", "warm") or not isinstance(samples, list)
                       or not all(map(service_io.positive_number, samples))
                       for mode, samples in policy["history"].items())
                or type(policy.get("short_measurement", False)) is not bool
                or not isinstance(policy["table"], list)
                or not (policy["table"] or policy.get("deferred") or policy.get("unavailable"))
                or not all(service_io.positive_number(row["ms"])
                           and row["phase"] in ("decode", "prefill") and row["lengths"]
                           and all(type(n) is int and n > 0 for n in row["lengths"])
                           and type(row["prefix"]) is int and row["prefix"] >= 0
                           for row in policy["table"])):
            raise ValueError("Invalid MindIE deployment or cost table")
        if deferred := policy.get("deferred"):
            if (not Path(deferred["python"]).is_absolute() or not deferred["steps"]
                    or not service_io.finite_number(deferred["estimate_seconds"])
                    or deferred["estimate_seconds"] < 0):
                raise ValueError("Invalid deferred MindIE preparation")
        if policy.get("short_measurement"):
            hotspot = policy["hotspot"]
            if (settings["protocol_id"] != "ascend-hotspot-cold-v2"
                    or not settings.get("verify_cold_operator") or identity["tp"] != 1
                    or settings["cold_device_lease"] != config["lease"]
                    or hotspot["sku"] != identity["sku"] or not hotspot["occurrence"]
                    or ("occurrence_key" in config
                        and hotspot["occurrence"] != config["occurrence_key"])
                    or hotspot["driver"] != config["driver"] or hotspot["cann"] != config["cann"]
                    or hotspot["trace"] != config["trace"]
                    or hotspot["operator"] != config["operator"]
                    or not service_io.positive_number(hotspot["observed_us"])
                    or not service_io.positive_number(hotspot["predicted_us"])):
                raise ValueError("Incompatible MindIE short measurement")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete MindIE screening settings") from exc


def validate_gpu_screening(settings):
    """Check explicit or partial GPU S1 screening settings before any device use."""
    from . import _gpu_s1
    from .gpu_s1 import _sched_sandbox
    from .gpu_s1.base_model import OP_FAMILIES
    from .gpu_s1.contracts import CalibrationProfile, StepSpec
    from .gpu_s1.graph_diff import validate_trace
    from .gpu_s1.micro_probe import anchor_modes, probe_deployment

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
    policy = _gpu_s1.resolve_policy(settings)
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
            or type(policy.get("skip_hot_switch", True)) is not bool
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
            hw, _ = _gpu_s1._resolve_paths_from_policy(policy)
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


def validate_service_settings(
    settings, *, new_campaign=False, staged=False, require_reference_guard=False,
):
    service_io.no_fingerprints(settings)
    cold_device(settings)
    if "reference_guard" in settings:
        validate_reference_guard(settings["reference_guard"], allow_disabled_without_intake=True)
    elif require_reference_guard:
        raise ValueError("Sequential managed evaluation requires reference_guard in the config")
    for name in ("conditions", "commands", "sampling", "quality", "stagnation"):
        if not isinstance(settings.get(name), dict):
            raise ValueError(f"{name} must be an explicit object")
    if type(settings.get("schema_version")) is not int or settings["schema_version"] != 1:
        raise ValueError("Service evaluation schema_version must be 1")
    if not isinstance(settings.get("protocol_id"), str) or not settings["protocol_id"].strip():
        raise ValueError("Explicit protocol_id required")
    validate_service_conditions(settings.get("conditions"), adapter=settings.get("box_adapter"))
    commands = settings.get("commands", {})
    stages = ("precheck", "service", "ready", "warmup", "measure", "quality", "stop")
    if "profiler" in settings:
        from ...profiler.plan import ProfilerPlan

        ProfilerPlan.parse(settings["profiler"], settings)
        stages += ("profile_workload",)
    if "profile" in commands:
        stages += ("profile",)
    if "screening_checks" in commands:
        if not _s4_matrix.builtin(settings):
            raise ValueError("Task quality commands must report their own screening_checks")
        stages += ("screening_checks",)
    for name in stages:
        command = commands.get(name)
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(arg, str) or not arg for arg in command)
        ):
            raise ValueError(f"commands.{name} must be explicit argv")
        if not any("{protocol}" in arg for arg in command):
            raise ValueError(f"commands.{name} must use a retained protocol script")
        if name != "service" and not any("{result}" in arg for arg in command):
            raise ValueError(f"commands.{name} must write the supplied result")
    sampling = settings.get("sampling", {})
    if "mindie_screening" in settings:
        validate_mindie(settings)
    if "gpu_screening" in settings:
        validate_gpu_screening(settings)
    if not service_io.positive_number(sampling.get("stage_timeout_seconds")):
        raise ValueError("Positive stage timeout required")
    if "profile_timeout_seconds" in sampling and not service_io.positive_number(
        sampling["profile_timeout_seconds"]
    ):
        raise ValueError("Positive profiling timeout required")
    for role in ("baseline", "candidate", "final"):
        config = sampling.get(role, {})
        if not isinstance(config, dict):
            raise ValueError("Sampling policies must be objects")
        if type(config.get("repetitions")) is not int or config["repetitions"] < 1:
            raise ValueError(f"Positive {role} repetitions required")
        if type(config.get("warmups")) is not int or config["warmups"] < 0:
            raise ValueError(f"Nonnegative {role} warmups required")
        if config["warmups"] == 0 and not config.get("warmup_reason"):
            raise ValueError("Explain why no warmup is necessary")
    scenarios = settings.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Declare scenarios")
    ids = []
    for item in scenarios:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("Scenario must declare a string ID")
        if (
            not item.get("id")
            or not item.get("workload")
            or (type(item.get("requests")) is not int or item["requests"] < 1)
            or type(item.get("required_successes")) is not int
            or not (0 < item["required_successes"] <= item["requests"])
        ):
            raise ValueError("Declare scenario workload, request and success counts")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate scenario")
    objectives = settings.get("objectives")
    if not isinstance(objectives, list) or not objectives:
        raise ValueError("Declare objectives")
    names = []
    for obj in objectives:
        if not isinstance(obj, dict) or not isinstance(obj.get("domain"), dict):
            raise ValueError("Objective and domain must be objects")
        for key in ("id", "key", "unit"):
            if not isinstance(obj.get(key), str) or not obj[key].strip():
                raise ValueError(f"Objective {key} required")
        names.append(obj["id"])
        if obj.get("scenario") not in ids or obj.get("direction") not in ("minimize", "maximize"):
            raise ValueError("Invalid objective scenario or direction")
        if (
            obj.get("aggregate") not in ("median", "mean")
            or obj.get("threshold_type") not in ("relative_percent", "absolute", "percentage_point")
            or type(obj.get("gain")) is not bool
        ):
            raise ValueError("Declare aggregation, threshold type and gain participation")
        domain = obj.get("domain", {})
        if (
            not service_io.finite_number(domain.get("min"))
            or not service_io.finite_number(domain.get("max"))
            or (domain["min"] > domain["max"])
        ):
            raise ValueError("Finite ordered objective domain required")
        if obj["threshold_type"] == "percentage_point" and obj["unit"] != "%":
            raise ValueError("Percentage-point objectives use percent values and unit %")
        if obj["threshold_type"] == "relative_percent" and domain["min"] < 0:
            raise ValueError("Use absolute thresholds for negative-valued metrics")
        if "final_min_improvement_pct" in obj:
            minimum = obj["final_min_improvement_pct"]
            if not service_io.finite_number(minimum) or minimum < 0:
                raise ValueError(
                    f"Nonnegative finite final_min_improvement_pct required: {obj['id']}"
                )
        limits = ["gain_threshold", "parent_regression_limit"]
        if (new_campaign or not (staged or "staged_evaluation" in settings)
                or "cumulative_regression_limit" in obj):
            limits.append("cumulative_regression_limit")
        for key in limits:
            if not service_io.finite_number(obj.get(key)) or obj[key] < 0:
                raise ValueError(f"Nonnegative finite {key} required")
    ranking = settings.get("ranking")
    if len(set(names)) != len(names) or not any(obj["gain"] for obj in objectives):
        raise ValueError("Unique objectives and at least one gain objective required")
    if (
        not isinstance(ranking, list)
        or not ranking
        or any(not isinstance(name, str) for name in ranking)
        or len(set(ranking)) != len(ranking)
        or any(name not in names for name in ranking)
    ):
        raise ValueError("Declare an ordered, unique ranking of known objectives")
    quality = settings.get("quality", {})
    if (
        quality.get("mode") not in ("absolute", "baseline_comparison")
        or quality.get("direction") not in ("minimize", "maximize")
        or not all(
            isinstance(quality.get(key), str) and quality[key].strip()
            for key in ("key", "dataset", "scorer")
        )
    ):
        raise ValueError("Declare quality mode, direction, dataset, scorer and key")
    if new_campaign or "unit" in quality:
        from inferrsi.harness.evaluator import validate_quality_unit

        validate_quality_unit(quality.get("unit"))
    gate = "threshold" if quality["mode"] == "absolute" else "tolerance"
    if type(quality.get("samples")) is not int or quality["samples"] < 1:
        raise ValueError("Declare the required quality sample count")
    if not service_io.finite_number(quality.get(gate)) or (
        gate == "tolerance" and quality[gate] < 0
    ):
        raise ValueError("Explicit quality gate required")
    _s4_matrix.validate(settings)
    mixed_task.validate(settings, new_campaign=new_campaign)
    reminder = settings.get("stagnation", {})
    if reminder != {"disabled": True} and (
        type(reminder.get("rounds")) is not int
        or reminder["rounds"] < 1
        or reminder.get("action") not in ("advisory", "pause")
    ):
        raise ValueError("Explicit stagnation threshold/action or disabled required")
    screen = settings.get("screening")
    if screen is not None:
        if not isinstance(screen, dict) or (
            not isinstance(screen.get("command"), list)
            or not screen["command"]
            or any(not isinstance(arg, str) or not arg for arg in screen["command"])
            or not service_io.positive_number(screen.get("estimated_gain"))
        ):
            raise ValueError("Screening command and positive estimated_gain required")
        if not any("{result}" in arg for arg in screen["command"]) or not any(
            "{protocol}" in arg for arg in screen["command"]
        ):
            raise ValueError("Screening must use retained protocol and result")
    if "box_zygote" in settings:
        parse_box_zygote_settings(settings)
    if "box_resident" in settings:
        resolve_resident_idle_timeout_seconds(settings)


def is_private_service_snapshot(root, source):
    return source.is_relative_to(root) and source.name == "source-git"


def service_revision(source, includes):
    """Use an existing commit, never a file fingerprint, for retained project inputs."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != source.resolve():
        raise ValueError("Use the Git checkout root as the service-reuse project")
    commit = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[a-f0-9]{40,64}", commit):
        raise ValueError("Candidate requires an existing Git commit")
    selected = members(source, includes)
    tracked = set(git("ls-files", "-z").split("\0"))
    # Deleted tracked files are absent from members but still belong to the inputs.
    if any(name not in tracked for name in selected) or git(
        "status", "--porcelain", "--untracked-files=no", "--", *(includes or ["."])
    ):
        raise ValueError("Commit declared candidate inputs before service-reuse evaluation")
    return commit


_TREE_INCLUDE_BATCH_BYTES = 8 * 1024
_BLOB_BATCH_BYTES = 8 * 1024 * 1024


def _tree_include_batches(includes):
    batch = []
    size = 0
    for name in includes or ["."]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Candidate includes must be relative paths inside the project")
        path = relative.as_posix()
        # Git interprets colon-prefixed pathspecs. Let it resolve those individually.
        magic = path.startswith(":")
        cost = len(os.fsencode(path)) + 3  # Separators and possible argument quotes.
        if batch and (magic or size + cost > _TREE_INCLUDE_BATCH_BYTES):
            yield batch
            batch, size = [], 0
        if magic:
            yield [path]
        else:
            batch.append(path)
            size += cost
    if batch:
        yield batch


def _tree_entries_by_include(listing, includes):
    records = []
    for entry in listing.rstrip(b"\0").split(b"\0") if listing else ():
        metadata, path = entry.split(b"\t", 1)
        records.append((os.fsdecode(path), metadata))
    if len(includes) == 1:
        yield records
        return

    # Git lists the union in tree order. Restore in declared include order so
    # an existing path retains the same first file on case-insensitive volumes.
    groups = {name: [] for name in includes}
    root_group = groups.get(".")
    for record in records:
        path, _ = record
        if root_group is not None:
            root_group.append(record)
        while path:
            group = groups.get(path)
            if group is not None:
                group.append(record)
            path = path.rpartition("/")[0]
    yield from groups.values()


def _blob_batches(entries):
    batch = []
    size = 0
    for path, (mode, oid, length) in entries.items():
        if batch and (size + length > _BLOB_BATCH_BYTES or len(batch) >= 1024):
            yield batch
            batch, size = [], 0
        batch.append((path, mode, oid, length))
        size += length
    if batch:
        yield batch


def _restore_large_blob(git, destination, name, mode, oid, length):
    """Let Git write the raw blob to disk before publishing the checked file."""
    target = service_io.safe_path(destination, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "blob"
        with pending.open("wb") as output:
            git("cat-file", "blob", oid.decode("ascii"), stdout=output)
        if pending.stat().st_size != length:
            raise ValueError("Unexpected Git blob size while restoring the recorded revision")
        pending.chmod(mode)
        # Publish only if no earlier Git path resolved to this filesystem name.
        if os.name == "nt":
            pending.rename(target)  # Windows rename fails if the destination exists.
        else:
            os.link(pending, target)


def retain_service_revision(source, destination, includes, commit, *, deadline=None,
                            private_snapshot=False):
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40,64}", commit):
        raise ValueError("Candidate requires an existing Git commit")

    options = {"env": private_git_environment()} if private_snapshot else {}

    def git(*args, input_bytes=b"", stdout=subprocess.PIPE):
        timeout = None if deadline is None else deadline - time.monotonic()
        if timeout is not None and timeout <= 0:
            raise TimeoutError("Profiling timeout while restoring the recorded revision")
        try:
            return subprocess.run(
                ["git", "--no-replace-objects", "-C", str(source), *args],
                input=input_bytes, stdout=stdout, check=True, timeout=timeout, **options,
            ).stdout
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Profiling timeout while restoring the recorded revision") from error

    entries = {}
    for batch in _tree_include_batches(includes):
        listing = git("ls-tree", "-rlz", "--full-tree", commit, "--", *batch)
        for matches in _tree_entries_by_include(listing, batch):
            if not matches:
                raise ValueError("Declared candidate files are missing from the retained commit")
            for path, metadata in matches:
                mode, kind, oid, length = metadata.split()
                if kind != b"blob" or mode not in (b"100644", b"100755"):
                    raise ValueError("Candidate tree contains symbolic or special files")
                entries[path] = int(mode, 8) & 0o555, oid, int(length)
    destination.mkdir()
    for batch in _blob_batches(entries):
        # The batcher gives each oversized blob its own batch.
        if batch[0][3] > _BLOB_BATCH_BYTES:
            _restore_large_blob(git, destination, *batch[0])
            continue
        # Query object IDs so filenames and archive export attributes do not affect the bytes.
        query = b"".join(oid + b"\n" for _, _, oid, _ in batch)
        blobs = io.BytesIO(git("cat-file", "--batch", input_bytes=query))
        for name, mode, oid, length in batch:
            if blobs.readline().split() != [oid, b"blob", str(length).encode()]:
                raise ValueError("Unexpected Git blob header while restoring the recorded revision")
            content = blobs.read(length)
            if blobs.read(1) != b"\n":
                raise ValueError("Incomplete Git blob while restoring the recorded revision")
            target = service_io.safe_path(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(content)
            target.chmod(mode)


def validate_retained_service_protocol(root, plan, protocol_path):
    if service_io.read(root / "frozen/evaluation.json") != plan["evaluation_settings"]:
        raise ValueError("Retained protocol and plan disagree")
    members(service_io.safe_path(root, protocol_path))


def prepare_service(root, args, *, require_reference_guard=False, review_targets=None):
    from inferrsi import __version__

    settings = service_io.read(args.evaluation_config)
    level = _screening_evidence.level(
        getattr(args, "candidate_static_check", False), getattr(args, "candidate_pre_check", None),
        getattr(args, "multistage", False),
    )
    validate_service_settings(
        settings, new_campaign=True, require_reference_guard=require_reference_guard,
    )
    multistage = s4.mode(settings, level, new_campaign=True) is not None
    source, protocol = args.repo.resolve(), args.protocol.resolve()
    if args.repo.is_symlink() or args.protocol.is_symlink():
        raise ValueError("Project and protocol roots cannot be symbolic")
    if root.exists() or root.is_relative_to(source) or root.is_relative_to(protocol):
        raise ValueError("Use a new campaign directory outside project/protocol")
    from ._stage_plan import stages

    transitions = stages(settings, protocol, args.rounds)
    policies = {}
    if multistage:
        initial = settings["staged_evaluation"]["initial_stage_id"] if transitions else "initial"
        policies[initial] = _s4_matrix.sampling_policy(settings)
    for row in transitions:
        if level == _screening_evidence.LEVEL:
            _screening_evidence.validate_stage(settings, row["settings"])
        if s4.mode(row["settings"], level, new_campaign=True) is not None:
            policies[row["stage_id"]] = _s4_matrix.sampling_policy(row["settings"])
    if any("reference_guard" in row["settings"]
           and row["settings"]["reference_guard"] != settings.get("reference_guard")
           for row in transitions):
        raise ValueError("A stage cannot change the frozen reference guard")
    commit = service_revision(source, args.include)
    members(protocol)
    if not args.instructions.is_file() or args.instructions.is_symlink():
        raise ValueError("Regular task instructions required")
    with stage_frozen_inputs(root) as frozen:
        frozen.mkdir()
        retain_service_revision(source, frozen / "baseline", args.include, commit)
        if service_revision(source, args.include) != commit:
            raise ValueError("Candidate revision changed while retaining inputs")
        retain(protocol, frozen / "protocol", fingerprint=False)
        reviewed = ({"target_review": review_targets(
            settings["conditions"], commit, settings, frozen / "protocol",
        )} if review_targets is not None else {})
        (frozen / "TASK.md").write_bytes(args.instructions.read_bytes())
        atomic_write_json(frozen / "evaluation.json", settings)
        for path in frozen.rglob("*"):
            if path.is_file():
                path.chmod(path.stat().st_mode & ~0o222)
    return {
        "runtime_version": __version__,
        **reviewed,
        "evaluation_settings": settings,
        **({"baseline_rule": s4.BASELINE_RULE, "s4_policy": policies} if policies else {}),
        **({"profiler": settings["profiler"]} if "profiler" in settings else {}),
        **({"stage_transitions": transitions, "stage_refresh_final_baseline": True}
           if transitions else {}),
        "baseline_revision": commit,
        "baseline_path": "frozen/baseline",
        "candidate_name": "candidate",
        "candidate_kind": "directory",
        "candidate_includes": args.include,
        "working_candidate": str(source),
        "task_source": "project",
        "task": "project:" + source.name,
        "selection": {"ranking": settings["ranking"]},
    }
