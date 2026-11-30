"""Admit and retain service search without creating a round or final receipt."""

import time
from uuid import uuid4

from .. import evaluator, executor, indexer
from ..records import service_io
from ..records.atomic_json import durable_write_json
from . import _service_stages as stages


def cleanup_pending(root):
    return (root / "service-search-owner.json").exists()


def cleanup_status(status, *, running=False):
    return {
        **status, "state": "blocked", "can_finalize": False, "can_continue": False,
        "box_search_cleanup_pending": True,
        "box_search_cleanup_state": "running" if running else "unverified_terminal",
        "next_action": "wait_for_service_search" if running else "retire_unverified_service_search",
        "box_search_owner_record": "service-search-owner.json",
    }


def cleanup_error():
    return ValueError(
        "Managed service search cleanup requires reconciliation. This campaign cannot resume. "
        "Inspect service-search-owner.json and the retained process and cleanup receipts. "
        "Have the resource owner verify retirement before starting another campaign."
    )


def screen_candidates(root, sources, *, ranking_policy_for, profiles, lease, cancellation):
    from . import _state as control

    if len(sources) < 2:
        raise ValueError("Provide at least two committed service candidates")
    with control._locked(root):
        if cleanup_pending(root):
            raise cleanup_error()
        plan, state = control._load(root)
        indexer.resolve_frozen_ranking(plan, ranking_policy_for)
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
        active = stages.active_plan(root, plan, state)
        deadline = control._service_deadline(state) - plan["final_reserve_seconds"]
        if time.time() >= deadline:
            raise ValueError("Campaign search budget is exhausted")
        relative = "search/batch-" + uuid4().hex
        directory = service_io.safe_path(root, relative)
        common = {
            "kind": "search", "conditions": state["conditions"], **stages.binding(state, active),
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
        registration = active["evaluation_settings"].get("box_search_profile")
        profile = (profiles or {}).get(registration) if isinstance(registration, str) else None
        marker = root / "service-search-owner.json"

        def begin_ownership():
            durable_write_json(
                marker, {"path": relative, "started_at": time.time()}, exclusive=True,
            )

        def end_ownership():
            marker.unlink(missing_ok=True)

        return executor.execute_service_search(
            root, directory, active, parent, jobs, deadline, profile=profile, lease=lease,
            cancellation=cancellation, begin_ownership=begin_ownership, end_ownership=end_ownership,
        )
