"""Export the seven reported bottleneck observations as Chrome Trace instant events."""

import json
from pathlib import Path

from ..records.optimization_log import read_regular

_STEPS = ("objective", "hotspot", "scope", "metrics", "attribution", "kernel", "confirmation")


def diagnosis_trace(path: Path, diagnosis: dict) -> dict:
    raw = read_regular(path, 64 << 10)
    if len(raw) > 64 << 10:
        raise ValueError("--step-results exceeds 64 KiB")
    try:
        steps = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("--step-results must contain UTF-8 JSON") from exc
    if not isinstance(steps, list) or len(steps) != len(_STEPS):
        raise ValueError("--step-results requires all seven bottleneck steps in order")

    recorded_us = round(diagnosis["recorded_at"] * 1_000_000)
    events = []
    for index, (name, step) in enumerate(zip(_STEPS, steps), start=1):
        if not isinstance(step, dict) or step.get("step") != name:
            raise ValueError(f"--step-results entry {index} must report {name}")
        if step.get("status") not in ("recorded", "skipped", "pending"):
            raise ValueError(f"--step-results {name} status must be recorded, skipped or pending")
        result = step.get("result")
        if not isinstance(result, str) or not result.strip():
            raise ValueError(f"--step-results {name} requires a result or reason")
        events.append({
            "name": name, "cat": "bottleneck.diagnosis", "ph": "i", "s": "t",
            "pid": 1, "tid": index, "ts": recorded_us,
            "args": {"step": index, "status": step["status"], "result": result},
        })
    return {
        "schema_version": 1, "diagnosis_id": diagnosis["id"],
        "bottleneck": diagnosis["bottleneck"], "reference_epoch": diagnosis["reference_epoch"],
        "traceEvents": events,
    }
