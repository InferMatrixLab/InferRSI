"""Bind a host controller to service sessions without importing its scheduling policy."""

from contextlib import ExitStack
from pathlib import Path

from ..records import service_io
from ..records.atomic_json import durable_write_json


def bind_service_sessions(sessions, search_id, journal):
    _update_sessions(sessions, search_id, journal, release=False)


def unbind_service_sessions(sessions, search_id, journal):
    """Release only unused sessions that still belong to this controller."""
    _update_sessions(sessions, search_id, journal, release=True)


def _update_sessions(sessions, search_id, journal, *, release):
    """Check the entire group under native locks before publishing any membership."""
    from ._state import _control, _locked, _require_writable_service

    journal = Path(journal).resolve(strict=not release)
    owner = {"search_id": search_id, "journal": str(journal)}
    with ExitStack() as locks:
        updates = {}
        for root in sorted(sessions):
            locks.enter_context(_locked(root))
            plan, state = _control(root)
            if not service_io.is_service_record(plan):
                raise ValueError("Expected a service session")
            _require_writable_service(plan)
            current = state.get("service_controller")
            if release and current != owner:
                continue
            if not release and current == owner:
                continue
            if ((current and not release) or state["pending"] or state["rounds"]
                    or any(r["kind"] in ("round", "final") for r in state["attempts"])):
                raise ValueError("search_already_started")
            if release:
                del state["service_controller"]
            else:
                state["service_controller"] = owner
            updates[root] = state
        if release and updates and journal.exists():
            record = service_io.read(journal)
            if record.get("search_id") != search_id or record.get("phase") != "abandoned":
                raise ValueError("controller_active")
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
