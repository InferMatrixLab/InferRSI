"""Publish a self-contained diagnosis trace for each submitted round under the session lock."""

import json

from ..analyzer.diagnosis_trace import round_diagnoses, round_trace, round_trace_path
from ..records.atomic_json import durable_write_json, sync_directory
from ..records.service_io import safe_path

_PENDING = ".diagnosis.trace.pending"


def _files(root, groups, numbers):
    return {safe_path(root, round_trace_path(n)): round_trace(root, n, groups[n])
            for n in numbers if n in groups}


def _publish(root, files):
    for path, trace in files.items():
        path.parent.mkdir(exist_ok=True)
        durable_write_json(path, trace)
    (root / _PENDING).unlink()
    sync_directory(root)


def recover(root):
    """Finish an interrupted publication using only committed round bindings."""
    if not (root / _PENDING).exists():
        return
    pending = safe_path(root, _PENDING)
    marker = json.loads(pending.read_bytes())
    state = json.loads((root / "state.json").read_bytes())
    if marker.get("schema_version") == 2:  # Interrupted campaign-wide export from an older runtime.
        save_state(root, state, durable_write_json)
        pending.unlink(missing_ok=True)
        return
    groups = round_diagnoses(state)
    _publish(root, _files(root, groups, marker["rounds"]))


def save_state(root, state, writer):
    groups = round_diagnoses(state)
    changed = []
    for number, diagnoses in groups.items():
        key, relative = str(number), round_trace_path(number)
        if any(d.get("trace_paths", {}).get(key) != relative for d in diagnoses):
            changed.append(number)
            for diagnosis in diagnoses:
                diagnosis.setdefault("trace_paths", {})[key] = relative
    if not changed:
        writer(root / "state.json", state)
        return
    files = _files(root, groups, changed)
    # Keep the affected round numbers until every file reflects the committed state.
    durable_write_json(safe_path(root, _PENDING), {"rounds": changed})
    durable_write_json(root / "state.json", state)
    _publish(root, files)
