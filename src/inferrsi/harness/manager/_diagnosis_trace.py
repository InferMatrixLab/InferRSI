"""Publish the campaign trace alongside the state that owns its observations."""

import json

from ..analyzer.diagnosis_trace import TRACE_PATH, campaign_trace
from ..records.atomic_json import durable_write_json, sync_directory
from ..records.service_io import safe_path

_PENDING = ".diagnosis.trace.pending"


def _has_trace(state):
    return any(d.get("trace_path") == TRACE_PATH for d in state.get("diagnoses", ()))


def recover(root):
    """Under the session lock, finish an interrupted publication from committed state."""
    if not (root / _PENDING).exists():
        return
    pending = safe_path(root, _PENDING)
    state = json.loads((root / "state.json").read_bytes())
    if _has_trace(state):
        durable_write_json(safe_path(root, TRACE_PATH), campaign_trace(root, state))
    pending.unlink()


def save_state(root, state, writer):
    pending_kind = (state.get("pending") or {}).get("kind")
    if pending_kind not in (None, "round") or not _has_trace(state):
        writer(root / "state.json", state)
        return
    target = safe_path(root, TRACE_PATH)
    pending = safe_path(root, _PENDING)
    # A crash on either side of the state commit leaves a recoverable marker.
    durable_write_json(pending, campaign_trace(root, state))
    durable_write_json(root / "state.json", state)
    pending.replace(target)
    sync_directory(root)
