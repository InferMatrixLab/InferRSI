"""Offer feedback only for the live, committed attempt of this command."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from ...harness.profiler import search
from ...harness.records import agent_trace, service_io
from ...harness.records.artifact_primitives import digest
from ...optimization import Observation, Settlement, advise
from . import evaluation_window
from .guidance import search_available
from .performance import operator_focus

_RUNTIME_RECOVERY = {"use_recorded_runtime_version", "restore_frozen_runtime"}


def _same_references(receipt, state):
    if receipt.get("requires_current_conditions_acceptance") != state.get(
            "requires_current_conditions_acceptance"):
        return False
    keys = ("best", "initial_reference", "comparison_parent")
    if state["schema_version"] != 2:
        return all(receipt.get(k) == state.get(k) for k in keys)
    # The service view expands parent and profile data. Compare reference identities and values.
    fields = ("attempt_id", "reference_epoch", "revision", "measurements", "conditions")
    return (receipt["conditions"] == state["conditions"]
            and all(isinstance(receipt.get(k), dict)
                    and all(receipt[k].get(f) == state[k][f] for f in fields) for k in keys))


def _public_attempt(root, action, state, raw):
    """Use the same read-only projection as the original settled response."""
    from ...harness.manager.static_round_view import public_static_round_record

    if state["schema_version"] == 2:
        from ...harness.records import service_observations

        raw = service_observations.display(root, raw)
        if action == "wait":
            return raw
        raw = service_observations.selection_view(state, [raw])["attempts"][-1]
    return public_static_round_record(raw)


def _precheck_rejected(state, record):
    """A terminal pre-check failure has different execution evidence by session type."""
    check = record.get("pre_check") or {}
    grade = record["assessment"]
    if (check.get("candidate_pre_check") != "multistage" or check.get("verdict") != "FAIL"
            or grade.get("verdict") != "FAIL"):
        return False
    if state["schema_version"] == 2:
        return (record.get("execution") or {}).get("status") == "not_started"
    return ("execution" in record and record["execution"] is None
            and grade.get("status") == "candidate_failure"
            and "score" in grade and grade["score"] is None)


def _current(root, action, expected, receipt, state):
    """A settled wait can legitimately name an earlier round or reference."""
    latest = receipt.get("latest_observation") or {}
    attempt = evaluation_window.round_id(latest)
    if not attempt or latest.get("kind") != "round":
        return None
    if action not in {"round", "wait"} or receipt.get("status") == "submitted":
        return None
    # A round can settle on its first poll. A failed multistage check,
    # however, commits directly before starting the requested async worker.
    wait_fields = ("authoritative", "reached", "wait_target", "observation")
    view = "wait" if any(k in receipt for k in wait_fields) else action
    if view == "round" and latest.get("async_round") and not _precheck_rejected(state, latest):
        return None
    if view == "wait":
        if (receipt.get("authoritative") is not True or receipt.get("reached") != "settled"
                or receipt.get("timed_out") or latest.get("async_round") is not True
                or receipt.get("exit_code", 0) != 0 or receipt.get("observation") != latest
                or receipt.get("attempt_id") != attempt
                or (expected is not None and expected != attempt)):
            return None

    verdict = latest["assessment"]["verdict"]
    rounds = state["rounds"]
    records = state.get("attempts", rounds)
    if (not rounds or not records or records[-1].get("kind") != "round"
            or records[-1].get("best_after") != state.get("best")
            or latest != _public_attempt(root, view, state, records[-1])
            or receipt.get("round_number", len(rounds)) != len(rounds)
            or receipt.get("verdict", verdict) != verdict
            or latest.get("round_number", len(rounds)) != len(rounds)
            or any(item["started_at"] >= latest["started_at"]
                   for item in state.get("unrun_attempts", ()))):
        return None
    if "attempts" in state:
        slot = rounds[-1]
        epoch = state["reference_epoch"]
        if (slot.get("terminal") is not True or slot["attempt_ids"][-1] != attempt
                or slot["number"] != len(rounds)
                or slot.get("round_number", len(rounds)) != len(rounds)
                or slot.get("reference_epoch", epoch) != epoch
                or type(epoch) is not int or latest["reference_epoch"] != epoch
                or receipt.get("reference_epoch") != epoch
                or state["best"]["reference_epoch"] != epoch
                or state.get("conditions") != latest.get("conditions")):
            return None
    elif receipt.get("reference_epoch") is not None or latest.get("reference_epoch") is not None:
        return None
    return attempt if _same_references(receipt, state) else None


def _service_metric(plan, state, receipt):
    from ...harness.manager import active_service_stage

    row = active_service_stage(plan, state)
    if row is None:
        if (receipt.get("stage_id") is not None
                or receipt.get("protocol_id", state["protocol_id"]) != state["protocol_id"]):
            return None
        return plan["selection"]["ranking"][0]
    latest = receipt["latest_observation"]
    if (state["rounds"][-1].get("stage_id") != state["stage_id"]
            or any(receipt.get(k) != state[k] or latest.get(k) != state[k]
                   for k in ("stage_id", "stage_protocol", "protocol_id"))):
        return None
    return row["settings"]["ranking"][0]


def _focus(state, receipt):
    profile = receipt.get("profiling")
    if not profile or not state.get("search_profiles") or profile != state["search_profiles"][-1]:
        return None
    binding = search.binding(state)
    if (profile["binding"] == binding and profile["capture_id"] == digest(binding)
            and profile["available"] is True and profile["formal_evidence"] is False):
        return operator_focus(profile)
    return None


def _measurement(plan, state, receipt):
    """Preserve native units and distinguish parent-relative from initial change."""
    latest = receipt["latest_observation"]
    best = receipt["best"]
    assessment = latest["assessment"]
    performance = assessment.get("performance") or {}
    if service_io.is_service_record(plan):
        # A service can have several objectives. Only copy the primary ranking dimension.
        metric = _service_metric(plan, state, receipt)
        if not metric:
            return None
        current = (performance.get("metrics") or {}).get(metric, {})
        return {"metric": metric, "value": current.get("value"), "unit": current.get("unit"),
                "initial_change": current.get("initial_change"),
                "parent_change": current.get("parent_change"),
                "change_basis": current.get("thresholds", {}).get("threshold_type"),
                "retained_value": best["measurements"]["values"].get(metric)}
    return {"metric": plan["selection"]["metric"], "value": assessment.get("score"),
            "unit": plan["evaluation_settings"].get("metric_unit"),
            "previous_value": latest["selection"].get("best_score_before"),
            "retained_value": best.get("score"),
            "change_basis": "relative_percent" if plan["schema_version"] == 4 else None,
            "parent_change": performance.get("parent_change"),
            "initial_change": performance.get("initial_change")}


@dataclass
class SearchWindow:
    """Check both the campaign snapshot and its clock across blocking journal writes."""

    cutoff: float | None = None
    is_current: Callable[[], bool] | None = None

    def changed(self) -> bool:
        try:
            return self.is_current is not None and not self.is_current()
        except Exception:
            return True

    def expired(self) -> bool:
        return self.cutoff is not None and time.time() >= self.cutoff


def _search_cutoff(plan, state):
    deadline = state["deadline"]
    if service_io.is_service_record(plan):
        # The service clock excludes time already credited for profiling.
        deadline += sum(row["elapsed_seconds"]
                        for row in state.get("profiling_accounting", {}).values())
    return deadline - plan["final_reserve_seconds"]


def _offer_keys(epoch, attempt, available):
    # Keep the original action key. An assessment without a next action can
    # be superseded once if the same attempt receives profiling credit.
    action = ("settlement", epoch, attempt)
    return (action,) if available else ((*action, "no_action"), action)


def _search_time_left(plan, state, receipt):
    if not search_available(receipt, settled_service=service_io.is_service_record(plan)):
        return 0
    remaining = _search_cutoff(plan, state) - time.time()
    return max(0, min(receipt["remaining_search_seconds"], remaining))


def _same_progress(state, receipt):
    """Compare current progress separately from the requested observation."""
    if not state or state.get("pending") is not None or state.get("reference_block_reason"):
        return False
    rounds = state["rounds"]
    completed = len(rounds)
    if "allocated_rounds" in receipt:
        # Services can reuse a nonterminal slot after a reference refresh.
        if receipt["allocated_rounds"] != len(rounds):
            return False
        completed = sum(row["terminal"] for row in rounds)
    return (receipt.get("completed_rounds") == completed
            and all(receipt.get(k) == state.get(k) for k in (
                "reference_epoch", "conditions", "requires_current_conditions_acceptance",
            )))


def current_settlement(root: Path, plan: dict, action: str, receipt: dict,
                       expected: str | None = None, *, offering: bool = False,
                       window: SearchWindow | None = None,
                       checked_runtime_identity=None) -> dict | None:
    if (plan.get("schema_version") not in {2, 4, service_io.ATTEMPT_PLAN_SCHEMA}
            or plan.get("task_source") not in {"benchmark", "project"}
            or plan.get("condition") == "plain" or receipt.get("state") != "active"
            or receipt.get("pending") is not None or receipt.get("blocked_action")
            or receipt.get("round_limit") != plan.get("round_limit")
            or receipt.get("read_only") or receipt.get("cleanup_unconfirmed")
            or receipt.get("next_action") in _RUNTIME_RECOVERY
            or receipt.get("reference_block_reason") or receipt.get("progress")):
        return None
    if window is not None:
        # Do not fall back to an obsolete round if the session has advanced
        # between producing the receipt and the first bounded snapshot.
        window.is_current = lambda: False
    state = evaluation_window.snapshot(root, plan)
    if not _same_progress(state, receipt):
        return None
    # An older wait may still produce ordinary guidance. Bind the live clock
    # even when the observation does not qualify for a new assessment.
    if window is not None:
        if search_available(receipt, settled_service=service_io.is_service_record(plan)):
            window.cutoff = _search_cutoff(plan, state)
        window.is_current = lambda: evaluation_window.snapshot(root, plan) == state
    attempt = _current(root, action, expected, receipt, state)
    if not attempt:
        return None
    return _assess_attempt(root, plan, receipt, state, attempt, offering,
                           checked_runtime_identity=checked_runtime_identity)


def _assess_attempt(root, plan, receipt, state, attempt, offering,
                    *, checked_runtime_identity=None):
    if plan["task_source"] == "benchmark" and receipt.get("authoritative") is True:
        # Wait can read a retained benchmark without checking the installed runtime.
        # The verdict remains visible. Only a matching runtime may offer a next step.
        from ...harness.manager import session_runtime_identity

        # Skip the full source scan on a repeated offer, never on a preview.
        if offering and agent_trace.enabled():
            available = search_available(
                receipt, settled_service=service_io.is_service_record(plan))
            keys = _offer_keys(state.get("reference_epoch"), attempt, available)
            if agent_trace.guidance_already_offered(root, *keys):
                return None
        # Only the CLI presentation that owns this bounded offer may pass the
        # private handoff. Independent previews always verify the current reader.
        if offering and checked_runtime_identity is not None:
            if checked_runtime_identity != plan.get("runtime_identity"):
                return None
        elif plan.get("runtime_identity") != session_runtime_identity():
            return None
        # A new attempt may have started while walking the installed runtime.
        if evaluation_window.snapshot(root, plan) != state:
            return None

    latest = receipt["latest_observation"]
    best = receipt["best"]
    grade = latest["assessment"]
    quality = grade.get("quality_passed")
    selection = latest.get("selection") or {}
    selected = latest.get("selected", selection.get("outcome") == "adopted")
    if (type(selected) is not bool or (quality is not None and type(quality) is not bool)
            or (selection and selected != (selection["outcome"] == "adopted"))
            or (selected and (grade["verdict"] != "PASS" or quality is False))):
        return None
    focus = _focus(state, receipt)
    try:
        metric = _measurement(plan, state, receipt)
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    if not metric:
        return None
    remaining = _search_time_left(plan, state, receipt)
    result = Settlement(selected, quality, metric["value"] is not None, focus is not None,
                        precheck_failed=_precheck_rejected(state, latest))
    assessment = advise(Observation((), remaining, settlement=result))
    return {"attempt_id": attempt, "reference_epoch": state.get("reference_epoch"),
            "round": len(state["rounds"]), "source": best.get("sha256") or best.get("revision"),
            "verdict": grade["verdict"], "quality_passed": quality,
            "requires_current_conditions_acceptance": bool(
                state.get("requires_current_conditions_acceptance")),
            "current_search_profile": focus is not None,
            "selected": selected, "measurement": metric, "search_available": bool(remaining),
            "focus": asdict(focus) if focus else None, **asdict(assessment)}


def _payload(review, hint_for):
    hint = hint_for(review["search_available"]) if hint_for else None
    payload = {**(hint or {}), "schema_version": 1, "optimization": review,
               "attempt_id": review["attempt_id"]}
    payload.setdefault("sources", ["plan", "receipt", "state.json"])
    payload.setdefault("suggestions", [])
    return payload


def retired(payload, hint_for=None):
    """Keep an admitted assessment even when its next step can no longer be shown."""
    review = {**payload["optimization"], "search_available": False, "advice": None}
    if payload["optimization"]["advice"] is not None:
        review["action_withdrawn"] = True
    try:
        return _payload(review, hint_for)
    except Exception:
        return _payload(review, None)


def offer(root, plan, action, receipt, expected=None, hint_for=None, *, window=None,
          checked_runtime_identity=None):
    """When recording is enabled, reserve the first offer without an extra state write."""
    try:
        window = window or SearchWindow()
        review = current_settlement(
            root, plan, action, receipt, expected, offering=True, window=window,
            checked_runtime_identity=checked_runtime_identity,
        )
        if not review:
            return None
        payload = _payload(review, hint_for)
        if not agent_trace.enabled():
            return payload if action == "round" else None
        keys = _offer_keys(review["reference_epoch"], review["attempt_id"],
                           review["search_available"])
        if window.expired() or not agent_trace.observe_guidance(
                root, action, payload, once_key=keys[0], expires_at=window.cutoff,
                unless_key=keys[1] if len(keys) > 1 else None, is_current=window.is_current):
            return None
        if review["search_available"] and window.expired():
            # Keep the reserved assessment, but retire the action before presentation.
            return retired(payload, hint_for)
        return payload
    except Exception:
        return None
