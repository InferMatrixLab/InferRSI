"""Read and validate one enrolled Box search profile JSON file."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path


def _box_search_profile(path: Path):
    """Read and validate one enrolled BoxSearchProfile JSON file."""
    from ...harness.executor.serving.box_search import (
        BoxSearchProfile,
        CompoundBoxSearchProfile,
        compound_module_fields,
    )

    if path.is_symlink() or not path.is_file():
        raise ValueError("--box-profile must name a regular JSON file")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("--box-profile exceeds 64 KiB")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("--box-profile must contain a UTF-8 JSON object") from error
    if not isinstance(payload, dict):
        raise ValueError("--box-profile must contain a UTF-8 JSON object")
    compound = "modules" in payload
    cls = CompoundBoxSearchProfile if compound else BoxSearchProfile
    optional = {
        "create_module_roots",
        "companion_test_paths",
        "worker_check_evidence",
        "rebuild",
        "sizes",
        "release_old",
        "drain_seconds",
    }
    if not compound:
        optional = set()
    optional.update(("round_qualification", "native_serve"))
    expected = {field.name for field in fields(cls)}
    if set(payload) - expected or expected - optional - set(payload):
        missing = sorted(expected - optional - set(payload))
        extra = sorted(set(payload) - expected)
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if extra:
            detail.append("unexpected " + ", ".join(extra))
        raise ValueError("--box-profile fields do not match BoxSearchProfile ("
                         + "; ".join(detail) + ")")
    for key in (
        "id", "qualification", "device", "conditions_digest", "protocol_digest",
        "workload", "participant", *(() if compound else ("module", "module_path")),
    ):
        value = payload[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"--box-profile field {key!r} must be a non-empty string")
    if compound:
        payload.update(compound_module_fields(payload))
        if "rebuild" in payload:
            rebuild = payload["rebuild"]
            if not isinstance(rebuild, (list, tuple)) or any(
                not isinstance(item, str) or not item.strip() for item in rebuild
            ):
                raise ValueError("--box-profile field 'rebuild' must be a string list")
            payload["rebuild"] = tuple(rebuild)
        if "sizes" in payload and payload["sizes"] is not None:
            sizes = payload["sizes"]
            if not isinstance(sizes, (list, tuple)) or any(
                type(item) is not int or item <= 0 for item in sizes
            ):
                raise ValueError("--box-profile field 'sizes' must be a positive integer list")
            payload["sizes"] = tuple(sizes)
    else:
        targets = payload["targets"]
        if (
            not isinstance(targets, list)
            or not targets
            or any(not isinstance(item, str) or not item.strip() for item in targets)
        ):
            raise ValueError("--box-profile field 'targets' must be a non-empty string list")
        payload["targets"] = tuple(targets)
    reset_items = payload["reset_items"]
    if (
        not isinstance(reset_items, list)
        or any(not isinstance(item, str) or not item.strip() for item in reset_items)
    ):
        raise ValueError("--box-profile field 'reset_items' must be a string list")
    warmup = payload["warmup_requests"]
    if type(warmup) is not int or warmup < 0:
        raise ValueError("--box-profile field 'warmup_requests' must be a nonnegative integer")
    qualification = payload.get("round_qualification")
    if qualification is not None and (
        not isinstance(qualification, str) or not qualification.strip()
    ):
        raise ValueError("--box-profile round_qualification must name qualification evidence")
    return cls(**{**payload, "reset_items": tuple(reset_items)})
