"""Read and validate attempt-scoped service records."""

import json
import math
import re
import sys
from pathlib import Path

from .artifact_primitives import digest
from .evidence import validate_quality_unit

JSON_SIZE_LIMIT = 4 * 1024 * 1024
FIXED_REQUEST_SCHEMA = 2
LEGACY_PLAN_SCHEMA = 3
ATTEMPT_PLAN_SCHEMA = 5
LOCAL_BOX_ROUND = "local_runtime"
_LEGACY_MODE = "service_reuse"

# Schema 5 reads a versioned ranking document without loading the Knowledge registry.
_ATTEMPT_RANKING_VERSION = 1
_ATTEMPT_RANKING_WEIGHT_KEYS = frozenset({
    "title", "summary", "tags", "findings", "applicability", "body",
})


def execution_plan_view(record):
    return {key: record[key] for key in ("comparison", "service_lifetime") if key in record}


def attempt_execution_policy(guard=None):
    return {
        "comparison": {
            "protocol": "reference_then_candidate",
            **({"reference_guard": guard} if guard is not None else {}),
        },
        "service_lifetime": {"scope": "attempt"},
    }


def require_frozen_execution_policy(plan, manifest):
    if manifest.get("box_round") != plan.get("box_round"):
        raise ValueError("Incompatible service campaign records")
    execution_policy = execution_plan_view(plan)
    settings = plan["evaluation_settings"]
    if plan["schema_version"] == ATTEMPT_PLAN_SCHEMA:
        for record in (settings, plan["comparison"], manifest["comparison"]):
            if "reference_guard" in record:
                validate_reference_guard(
                    record["reference_guard"], allow_disabled_without_intake=True,
                )
    guard = settings.get("reference_guard")
    if execution_policy != execution_plan_view(manifest) or (
        (execution_policy or guard is not None)
        and execution_policy != attempt_execution_policy(guard)
    ):
        raise ValueError("Incompatible frozen service execution policy")


def is_attempt_execution(record: dict) -> bool:
    comparison = record.get("comparison")
    lifetime = record.get("service_lifetime")
    return (
        isinstance(comparison, dict) and comparison.get("protocol") == "reference_then_candidate"
        and isinstance(lifetime, dict) and lifetime.get("scope") == "attempt"
    )


def is_service_record(record: dict) -> bool:
    """Recognize candidates for validation, including incomplete records."""
    lifetime = record.get("service_lifetime")
    return (
        record.get("schema_version") in (LEGACY_PLAN_SCHEMA, ATTEMPT_PLAN_SCHEMA)
        or (isinstance(lifetime, dict) and lifetime.get("scope") == "attempt")
        or record.get("evaluation_mode") == _LEGACY_MODE
    )


def service_record_versions_match(plan: dict, state: dict, manifest: dict) -> bool:
    schema = plan.get("schema_version")
    state_schema = state.get("schema_version")
    if type(schema) is not int or type(state_schema) is not int or state_schema != 2:
        return False
    if schema == LEGACY_PLAN_SCHEMA:
        return plan.get("evaluation_mode") == manifest.get("evaluation_mode") == _LEGACY_MODE
    return (
        schema == ATTEMPT_PLAN_SCHEMA
        and manifest.get("managed_optimization") is True
        and "evaluation_mode" not in plan and "evaluation_mode" not in manifest
        and is_attempt_execution(plan)
        and all(manifest.get(key) == plan[key] for key in ("comparison", "service_lifetime"))
    )


def screening_workload_id(plan: dict) -> str:
    if existing := plan.get("workload_id"):
        return str(existing)
    # Retained pre-checks must keep their original input to the workload identity.
    execution = (
        {key: plan[key] for key in ("comparison", "service_lifetime")}
        if plan.get("schema_version") == ATTEMPT_PLAN_SCHEMA
        else {"evaluation_mode": plan.get("evaluation_mode")}
    )
    return digest({
        "task": plan.get("task"),
        **execution,
        "conditions": plan.get("conditions"),
        "evaluation_settings": plan.get("evaluation_settings"),
    })


def validate_fixed_requests(scenario):
    spec = scenario.get("fixed_requests")
    if not isinstance(spec, dict) or set(spec) != {"manifest", "timing_unit", "percentile"}:
        raise ValueError("Fixed requests require a manifest, timing unit and percentile rule")
    if (spec["timing_unit"] not in ("s", "ms", "us", "ns")
            or spec["percentile"] != "nearest_rank_p95"):
        raise ValueError("Unsupported fixed-request timing unit or percentile rule")
    manifest = spec["manifest"]
    if (
        not isinstance(manifest, dict)
        or len(manifest) != scenario["requests"]
        or any(not isinstance(key, str) or not key.strip()
               or not isinstance(group, str) or not group.strip()
               for key, group in manifest.items())
    ):
        raise ValueError("Fixed-request manifest must group every planned request ID")


def same_json(left, right):
    """Match JSON values recursively without Python's bool/number coercion."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            type(k) is str and same_json(v, right[k]) for k, v in left.items()
        ) and all(type(k) is str for k in right)
    if type(left) is list:
        return len(left) == len(right) and all(
            same_json(a, b) for a, b in zip(left, right, strict=True)
        )
    return (left is None or type(left) in (str, bool) or finite_number(left)) and left == right


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def positive_number(value):
    return finite_number(value) and value > 0


def validate_reference_guard(raw, *, allow_disabled_without_intake=False):
    if not isinstance(raw, dict):
        raise ValueError("reference_guard must be an explicit object")
    if "disabled" in raw:
        if (
            raw.keys() != {"disabled", "reason"} or raw["disabled"] is not True
            or not isinstance(raw["reason"], str) or not raw["reason"].strip()
        ):
            raise ValueError("Disabled reference_guard requires only disabled: true and a reason")
        if not allow_disabled_without_intake:
            raise ValueError("Disabling reference_guard requires explicit approval")
        return raw
    limits = {"max_age_seconds", "max_rounds_without_refresh"}
    if raw.keys() - (limits | {"short_check"}) or not (raw.keys() & limits):
        raise ValueError("reference_guard requires a maximum age or round count and known keys")
    if "max_age_seconds" in raw and not positive_number(raw["max_age_seconds"]):
        raise ValueError("reference_guard.max_age_seconds must be positive and finite")
    if "max_rounds_without_refresh" in raw and (
        type(raw["max_rounds_without_refresh"]) is not int or raw["max_rounds_without_refresh"] < 1
    ):
        raise ValueError("reference_guard.max_rounds_without_refresh must be a positive integer")
    if "short_check" in raw:
        check = raw["short_check"]
        required = {"command", "metric_key", "unit", "max_drift_pct", "check_point"}
        if not isinstance(check, dict) or check.keys() - {"timeout_seconds"} != required:
            raise ValueError("reference_guard.short_check must declare all required fields")
        command = check["command"]
        if (
            not isinstance(command, list) or not command
            or any(not isinstance(arg, str) or not arg.strip() for arg in command)
            or not all(any(token in arg for arg in command) for token in ("{protocol}", "{result}"))
        ):
            raise ValueError("short_check.command must use retained {protocol} and write {result}")
        if not isinstance(check["metric_key"], str) or not check["metric_key"].strip():
            raise ValueError("short_check.metric_key is required")
        validate_quality_unit(check["unit"])
        if not finite_number(check["max_drift_pct"]) or check["max_drift_pct"] < 0:
            raise ValueError("short_check.max_drift_pct must be nonnegative and finite")
        if check["check_point"] != "before_comparison":
            raise ValueError("short_check.check_point must be before_comparison")
        if "timeout_seconds" in check and not positive_number(check["timeout_seconds"]):
            raise ValueError("short_check.timeout_seconds must be positive and finite")
    return raw


def safe_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Expected a campaign-relative path")
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts:
        raise ValueError("Path must stay inside the campaign")
    target = root / part
    if any(
        p.is_symlink() for p in (target, *target.parents) if p.is_relative_to(root)
    ) or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Symbolic or escaping campaign path")
    return target


def no_fingerprints(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or any(
                name in key.lower() for name in ("sha256", "fingerprint", "digest")
            ):
                raise ValueError("File fingerprints are not part of the service-reuse protocol")
            no_fingerprints(item)
    elif isinstance(value, list):
        for item in value:
            no_fingerprints(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite JSON value")


def require_frozen_ranking_configuration(plan, manifest):
    for policy in (plan.get("ranking_policy"), manifest.get("ranking_policy")):
        if (
            not isinstance(policy, dict)
            or policy.keys() != {"id", "version", "weights"}
            or not isinstance(policy["id"], str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", policy["id"])
            or type(policy["version"]) is not int
            or policy["version"] != _ATTEMPT_RANKING_VERSION
            or not isinstance(policy["weights"], dict)
            or policy["weights"].keys() != _ATTEMPT_RANKING_WEIGHT_KEYS
            or not all(
                type(weight) in (int, float)
                and 0 <= weight <= sys.float_info.max
                and float(weight) == weight
                for weight in policy["weights"].values()
            )
        ):
            raise ValueError(
                "Frozen ranking policy changed or is incomplete, use its original runtime"
            )
    if plan["ranking_policy"] != manifest["ranking_policy"]:
        raise ValueError("Frozen ranking policy differs between campaign and plan")


def _read(path, *, allow_raw_sha256: bool = False):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > JSON_SIZE_LIMIT:
        raise ValueError(f"Missing, symbolic or oversized JSON: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Result must be a JSON object")
        if allow_raw_sha256:
            no_fingerprints({key: item for key, item in value.items() if key != "raw_sha256"})
        else:
            no_fingerprints(value)
    except RecursionError as error:
        raise ValueError(f"JSON nesting exceeds the supported depth: {path.name}") from error
    return value


def error_excerpt(message):
    return message if len(message) <= 1024 else message[:1021] + "..."


def read(path) -> dict:
    return _read(path)


def read_profile_artifact_ready(path) -> dict:
    return _read(path, allow_raw_sha256=True)


ROUND_PROFILE_PATH = "frozen/box-round-profile.json"


def box_profile_registration(payload: dict) -> str:
    import hashlib

    data = dict(payload)
    if data.get("worker_check_evidence") is False:
        del data["worker_check_evidence"]
    if data.get("round_qualification") is None:
        data.pop("round_qualification", None)
    encoded = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def read_verified_round_profile_data(root, registration: str) -> dict:
    if not isinstance(registration, str) or not registration:
        raise ValueError("Invalid Box round profile registration")
    path = safe_path(root, ROUND_PROFILE_PATH)
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("Invalid frozen Box round profile")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid frozen Box round profile")
    payload = dict(data)
    if payload.get("native_serve") is None:
        payload.pop("native_serve", None)
    if "modules" in payload:
        if type(payload.get("rebuild")) in (list, tuple) and not payload["rebuild"]:
            payload.pop("rebuild", None)
        if payload.get("sizes") is None:
            payload.pop("sizes", None)
        if payload.get("release_old") is False:
            payload.pop("release_old", None)
        if payload.get("drain_seconds") is None:
            payload.pop("drain_seconds", None)
    qualification = payload.get("round_qualification")
    if (
        not isinstance(qualification, str)
        or not qualification
        or box_profile_registration(payload) != registration
    ):
        raise ValueError("Frozen Box round profile differs from the approved registration")
    return data
