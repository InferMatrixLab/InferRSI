"""Admit and retain service search without creating a round or final receipt."""

import time
from contextlib import nullcontext
from uuid import uuid4

from .. import evaluator, executor
from ..evaluator import reference_guard
from ..indexer import ranking as indexer_ranking
from ..records import service_io
from ..records.atomic_json import durable_write_json
from . import _service_stages as stages


def cleanup_pending(root, *, allow_idle=False):
    from ..executor.serving.box_resident import (
        is_resident_record,
        read_owner_record,
        session_zygote_cleanup_pending,
    )

    if session_zygote_cleanup_pending(root, allow_active=allow_idle):
        return True
    if not (root / "service-search-owner.json").exists():
        return False
    if allow_idle:
        record = read_owner_record(root)
        return not (is_resident_record(record) and record.get("state") == "idle_ready")
    return True


def retire_idle_resident(root):
    """Retire a cleanly idle_ready resident Box and any active session Zygote."""
    from ..executor.serving.box_resident import (
        is_resident_record,
        read_owner_record,
        retire_resident_box,
        retire_session_zygote,
    )

    record = read_owner_record(root)
    resident_ok = True
    if record is not None and is_resident_record(record):
        resident_ok = retire_resident_box(root)
    zygote_ok = retire_session_zygote(root) if resident_ok else False
    return resident_ok and zygote_ok


def reconcile_resident_owner(root, cleanup_receipt):
    """Verify and clear an unverified_terminal resident record during explicit session recover."""
    from ..executor.serving.box_resident import reconcile_resident_cleanup

    return reconcile_resident_cleanup(root, cleanup_receipt)


def cleanup_status(root, status, *, read_only=False):
    from ..executor.serving.box_resident import (
        is_resident_record,
        read_owner_record,
        session_zygote_cleanup_pending,
    )
    from ._async_round import live_async_pending
    from ._state import _locked

    if live_async_pending(root) is not None:
        return {
            **status,
            "box_resident_state": "busy",
            "box_search_cleanup_pending": False,
            "box_search_cleanup_state": "running",
        }
    if not cleanup_pending(root):
        return None
    running = False
    try:
        with nullcontext() if read_only else _locked(root):
            if not cleanup_pending(root):
                return None
            record = read_owner_record(root)
            zygote_blocked = session_zygote_cleanup_pending(root, allow_active=True)
            zygote_active = (
                not zygote_blocked
                and session_zygote_cleanup_pending(root, allow_active=False)
            )
            if not zygote_blocked and record is None and zygote_active:
                return {
                    **status,
                    "box_zygote_state": "active",
                    "box_zygote_owner_record": "zygote/campaign-owner.json",
                    "box_search_cleanup_pending": False,
                }
            if (
                not zygote_blocked
                and is_resident_record(record)
                and record.get("state") == "idle_ready"
            ):
                return {
                    **status,
                    "box_resident_state": "idle_ready",
                    "box_resident_owner_record": "service-search-owner.json",
                    **(
                        {
                            "box_zygote_state": "active",
                            "box_zygote_owner_record": "zygote/campaign-owner.json",
                        }
                        if zygote_active
                        else {}
                    ),
                    "box_search_cleanup_pending": False,
                }
    except BlockingIOError:
        running = True
    return {
        **{key: value for key, value in status.items() if key != "retrieval_guidance"},
        "state": "blocked", "can_finalize": False, "can_continue": False,
        "box_search_cleanup_pending": True,
        "box_search_cleanup_state": "running" if running else "unverified_terminal",
        "next_action": "wait_for_service_search" if running else "retire_unverified_service_search",
        "box_search_owner_record": (
            "service-search-owner.json"
            if (root / "service-search-owner.json").exists()
            else "zygote/campaign-owner.json"
        ),
    }


def cleanup_error():
    return ValueError(
        "Managed service search cleanup requires reconciliation. This campaign cannot resume. "
        "Inspect service-search-owner.json and the retained process and cleanup receipts. "
        "Have the resource owner verify retirement before starting another campaign."
    )


def screen_candidates(root, sources, *, ranking_policy_for, profiles, lease, cancellation):
    from ..executor.serving.box_search import execute_service_search
    from . import _state as control

    if len(sources) < 1:
        raise ValueError("Provide at least one committed service candidate")
    with control._locked(root):
        from ..executor.serving.box_resident import (
            is_resident_record,
            read_owner_record,
            session_zygote_cleanup_pending,
        )
        from ._async_round import live_async_pending

        if pending := live_async_pending(root):
            raise ValueError(
                f"Pending async round {pending['attempt_id']} is still running; "
                "wait for settle first"
            )
        if session_zygote_cleanup_pending(root, allow_active=True):
            raise cleanup_error()
        existing_owner = read_owner_record(root)
        if existing_owner is not None and (
            not is_resident_record(existing_owner)
            or existing_owner.get("state") != "idle_ready"
        ):
            raise cleanup_error()
        plan, state = control._control(root)
        if error := state.get("integrity_error"):
            raise ValueError(error)
        plan, state = control._service_load(root, plan, state)
        indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        if "candidate_static_check" in plan:
            raise ValueError("Use session round for the frozen candidate static check")
        if state["state"] != "active" or state["pending"] is not None or stages.due(state):
            raise ValueError("Service search needs an active campaign with no pending transition")
        initial = state["initial_reference"]
        selected = state["comparison_parent"]
        if (
            selected is None or initial is None or selected["conditions"] != state["conditions"]
            or not plan.get("stage_parent_only") and initial["conditions"] != state["conditions"]
        ):
            raise ValueError("Service search needs compatible independent reference evidence")
        control._diagnosis_reference(plan, state)
        now = time.time()
        guard = plan.get("comparison", {}).get("reference_guard")
        reason = (
            state.get("reference_block_reason")
            or reference_guard.evaluate_reference_guard_precheck(
                guard, state.get("reference_guard_state"), now=now,
            )
        )
        if reason:
            raise ValueError(f"Service search is blocked by the frozen reference guard ({reason})")
        deadline = control._service_deadline(state) - plan["final_reserve_seconds"]
        if now >= deadline:
            raise ValueError("Campaign search budget is exhausted")
        relative = "search/batch-" + uuid4().hex
        directory = service_io.safe_path(root, relative)
        common = {
            "kind": "search", "conditions": state["conditions"], **stages.binding(state, plan),
            "protocol_path": state["protocol_path"],
            "reference_epoch": state["reference_epoch"],
        }
        parent = {
            **common, "attempt_id": uuid4().hex, "role": "baseline",
            "source_repo": selected["source_repo"], "revision": selected["revision"],
            "candidate_id": selected["candidate_id"],
        }
        jobs = []
        for index, path in enumerate(sources, start=1):
            if path.is_symlink() or not path.is_dir():
                raise ValueError("A service search candidate must be a Git checkout directory")
            path = path.resolve()
            revision = executor.service_revision(path, plan["candidate_includes"])
            jobs.append({
                **common, "attempt_id": uuid4().hex, "role": "candidate",
                "source_repo": str(path), "revision": revision,
                "candidate_id": f"search-candidate-{index:03d}",
                "initial": (
                    None if plan.get("stage_parent_only")
                    else evaluator.service_reference_snapshot(initial)
                ),
            })
        registration = plan["evaluation_settings"].get("box_search_profile")
        profile = (profiles or {}).get(registration) if isinstance(registration, str) else None
        if (
            profile is None
            and plan["evaluation_settings"].get("box_enrollment_mode")
            == "ad_hoc_local_search_only"
            and profiles
        ):
            profile = next(iter(profiles.values()))
        marker = root / "service-search-owner.json"

        def begin_ownership():
            durable_write_json(
                marker, {"path": relative, "started_at": time.time()}, exclusive=True,
            )

        def end_ownership():
            marker.unlink(missing_ok=True)

        return execute_service_search(
            root, directory, plan, parent, jobs, deadline, profile=profile, lease=lease,
            cancellation=cancellation, begin_ownership=begin_ownership, end_ownership=end_ownership,
        )
