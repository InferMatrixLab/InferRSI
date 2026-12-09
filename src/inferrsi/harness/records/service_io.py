"""Read and validate attempt-scoped service records."""

import json
import math
from pathlib import Path

JSON_SIZE_LIMIT = 4 * 1024 * 1024
LEGACY_PLAN_SCHEMA = 3
ATTEMPT_PLAN_SCHEMA = 5
_LEGACY_MODE = "service_reuse"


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
        and isinstance(plan.get("ranking_policy"), dict)
        and "evaluation_mode" not in plan and "evaluation_mode" not in manifest
        and is_attempt_execution(plan)
        and all(manifest.get(key) == plan[key] for key in ("comparison", "service_lifetime"))
    )


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def positive_number(value):
    return finite_number(value) and value > 0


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
