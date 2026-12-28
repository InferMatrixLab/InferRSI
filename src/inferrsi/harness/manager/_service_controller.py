"""Bind a host controller to service sessions without importing its scheduling policy."""

from contextlib import ExitStack
from pathlib import Path

from ..records import service_io
from ..records.atomic_json import durable_write_json


def bind_service_sessions(sessions, search_id, journal):
    """Check the entire group under native locks before publishing any membership."""
    from ._state import _control, _locked, _require_writable_service

    owner = {"search_id": search_id, "journal": str(journal.resolve(strict=True))}
    with ExitStack() as locks:
        updates = {}
        for root in sorted(sessions):
            locks.enter_context(_locked(root))
            plan, state = _control(root)
            if not service_io.is_service_record(plan):
                raise ValueError("Expected a service session")
            _require_writable_service(plan)
            if state.get("service_controller") == owner:
                continue
            if (state.get("service_controller") or state["pending"] or state["rounds"]
                    or any(r["kind"] == "final" for r in state["attempts"])):
                raise ValueError("search_already_started")
            updates[root] = {**state, "service_controller": owner}
        for root, state in updates.items():
            durable_write_json(root / "state.json", state)


def admission(root, state, request):
    """Match the live reservation under the session lock, even after a host restart."""
    if request.action not in ("round", "final"):
        return None
    owner = state.get("service_controller")
    if not owner and request.dispatch_id is None:
        return None
    if not owner or not request.dispatch_id:
        raise ValueError("Only the registered service controller can dispatch this request")
    record = service_io.read(Path(owner["journal"]))
    dispatch = record.get("dispatch") or {}
    if (record.get("search_id") != owner["search_id"]
            or dispatch.get("session") != str(root)
            or dispatch.get("action") != request.action
            or dispatch.get("dispatch_id") != request.dispatch_id
            or any(row.get("dispatch_id") == request.dispatch_id for row in state["attempts"])):
        raise ValueError("Unrecognized service controller dispatch")
    if request.action == "final":
        target = dispatch["target"]
        if (state["best"] or {}).get("attempt_id") != target["holder_attempt_id"]:
            raise ValueError("target_changed")
        return target
    return None
