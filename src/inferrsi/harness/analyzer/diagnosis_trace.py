"""Export the seven reported bottleneck observations as Chrome Trace instant events."""

import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

from ..records.optimization_log import read_regular
from ..records.service_io import safe_path

_STEPS = ("objective", "hotspot", "scope", "metrics", "attribution", "kernel", "confirmation")


def read_step_results(path: Path) -> list[dict]:
    raw = read_regular(path, 64 << 10)
    if len(raw) > 64 << 10:
        raise ValueError("--step-results exceeds 64 KiB")
    try:
        steps = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("--step-results must contain UTF-8 JSON") from exc
    return _validate_steps(steps)


def _validate_steps(steps):
    if not isinstance(steps, list) or len(steps) != len(_STEPS):
        raise ValueError("--step-results requires all seven bottleneck steps in order")
    results = []
    for index, (name, step) in enumerate(zip(_STEPS, steps), start=1):
        if not isinstance(step, dict) or step.get("step") != name:
            raise ValueError(f"--step-results entry {index} must report {name}")
        if step.get("status") not in ("recorded", "skipped", "pending"):
            raise ValueError(f"--step-results {name} status must be recorded, skipped or pending")
        result = step.get("result")
        if not isinstance(result, str) or not result.strip():
            raise ValueError(f"--step-results {name} requires a result or reason")
        results.append({"step": name, "status": step["status"], "result": result})
    return results


def _legacy_steps(root, diagnosis):
    relative = f"diagnosis-traces/{diagnosis['id']}.trace.json"
    if diagnosis["trace_path"] != relative:
        raise ValueError("Unexpected legacy diagnosis trace path")
    raw = read_regular(safe_path(root, relative), 256 << 10)
    if len(raw) > 256 << 10:
        raise ValueError("Oversized legacy diagnosis trace")
    trace = json.loads(raw)
    if (not isinstance(trace, dict) or trace.get("schema_version") != 1
            or trace.get("diagnosis_id") != diagnosis["id"]
            or trace.get("bottleneck") != diagnosis["bottleneck"]
            or trace.get("reference_epoch") != diagnosis["reference_epoch"]):
        raise ValueError("Legacy trace does not match its diagnosis")
    try:
        steps = [{**e["args"], "step": e["name"]} for e in trace["traceEvents"]]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid events in legacy diagnosis trace") from error
    return _validate_steps(steps)


def round_diagnoses(state: dict) -> dict:
    """Group distinct structured diagnoses by the round that actually used them."""
    structured = {d["id"]: d for d in state.get("diagnoses", ())
                  if "step_results" in d or d.get("trace_path")}
    if not structured:
        return {}
    groups = {}
    rounds = defaultdict(set)
    attempts = state.get("attempts", state.get("rounds", ()))
    for record in chain(attempts, state.get("unrun_attempts", ()), (state.get("pending") or {},)):
        if record.get("kind") == "round":
            number = record.get("round_number")
            if number is None:  # Packaged and AB/BA sessions identify rounds by candidate ID.
                number = int(record["candidate_id"].removeprefix("candidate-"))
            if type(number) is not int or number < 1:
                raise ValueError("Expected a positive optimization round number")
            groups.setdefault(number, [])
            if record.get("diagnosis_id") in structured:
                rounds[record["diagnosis_id"]].add(number)

    if not rounds:
        return {}
    for identity, diagnosis in structured.items():
        for number in rounds[identity]:
            groups[number].append(diagnosis)
    return groups


def _round_trace(root: Path, number: int, diagnoses: list[dict]) -> dict:
    summaries, events = [], []
    for pid, diagnosis in enumerate(diagnoses, start=1):
        steps = (diagnosis["step_results"] if "step_results" in diagnosis
                 else _legacy_steps(root, diagnosis))
        identity = diagnosis["id"]
        summaries.append({
            "diagnosis_id": identity, "bottleneck": diagnosis["bottleneck"],
            "reference_epoch": diagnosis["reference_epoch"], "pid": pid,
        })
        for index, step in enumerate(steps, start=1):
            events.append({
                "name": f"R{number} / {step['step']}",
                "cat": "bottleneck.diagnosis", "ph": "i", "s": "t",
                "pid": pid, "tid": index, "ts": round(diagnosis["recorded_at"] * 1_000_000),
                "args": {"diagnosis_id": identity, "round": number,
                         "step": index, "step_name": step["step"],
                         "status": step["status"], "result": step["result"]},
            })
    return {"schema_version": 3, "round": number, "diagnoses": summaries, "traceEvents": events}


def campaign_trace(root: Path, groups: dict) -> dict:
    """Each outer entry is a complete Chrome trace for one numeric round."""
    return {"schema_version": 4, "traceEvents": [
        _round_trace(root, number, groups[number]) for number in sorted(groups)
    ]}
