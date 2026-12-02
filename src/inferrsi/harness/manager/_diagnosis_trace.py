"""Publish all submitted rounds in a single diagnosis trace under the session lock."""

import json

from ..analyzer.diagnosis_trace import campaign_trace, round_diagnoses
from ..records.atomic_json import durable_write_json, sync_directory
from ..records.service_io import safe_path

_TRACE = "diagnosis.trace.json"
_PENDING = ".diagnosis.trace.pending"


def _bind_trace(groups):
    changed = False
    for number, diagnoses in groups.items():
        key = str(number)
        for diagnosis in diagnoses:
            paths = diagnosis.setdefault("trace_paths", {})
            if paths.get(key) != _TRACE:
                paths[key] = _TRACE
                changed = True
    return changed


def _publish(target, trace, marker):
    durable_write_json(target, trace)
    marker.unlink()
    sync_directory(target.parent)


def recover(root):
    """Rebuild an interrupted export from committed state, including older layouts."""
    if not (root / _PENDING).exists():
        return
    marker = safe_path(root, _PENDING)
    state = json.loads((root / "state.json").read_bytes())
    groups = round_diagnoses(state)
    if not groups:
        marker.unlink()
        sync_directory(root)
        return
    target = safe_path(root, _TRACE)
    trace = campaign_trace(root, groups)
    if _bind_trace(groups):
        durable_write_json(root / "state.json", state)
    _publish(target, trace, marker)


def save_state(root, state, writer):
    groups = round_diagnoses(state)
    changed = _bind_trace(groups)
    round_submission = (state.get("pending") or {}).get("kind") == "round"
    if not changed and not (groups and round_submission):
        writer(root / "state.json", state)
        return
    target = safe_path(root, _TRACE)
    marker = safe_path(root, _PENDING)
    trace = campaign_trace(root, groups)
    # A crash on either side of the state commit leaves a marker for recovery.
    durable_write_json(marker, {"schema_version": trace["schema_version"]})
    durable_write_json(root / "state.json", state)
    _publish(target, trace, marker)
