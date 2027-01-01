"""Assemble optional pre-edit advice from a validated command and its bounded snapshot."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from math import inf, nextafter
from pathlib import Path

from ...harness.evaluator.project import relative_target_delta
from ...harness.evaluator.reference_guard import evaluate_reference_guard_precheck
from ...harness.manager import proposal_boundary
from ...harness.records import agent_trace, knowledge_capture
from ...harness.records.evidence import bounded_record_bytes
from ...optimization import Assessment, Candidate, MethodEvidence, Observation, advise
from ..workflows.decision_guidance import delivered_method, guided_read
from . import evaluation_window


def _minimum_window(gap: Fraction) -> float:
    """Use the first decimal float that covers the gap, preserving exact ties."""
    if gap <= 0:
        return 0.0
    window = float(gap)
    return nextafter(window, inf) if Fraction(str(window)) < gap else window


def _savings(plan: dict, state: dict, *, current: bool = True) -> dict:
    """One-change lower bounds in measured seconds. Final is assessed independently."""
    settings = plan.get("evaluation_settings", {})
    target = plan.get("performance_target") or {}
    best = state["best"]
    sequential = plan.get("schema_version") == 4
    round_floor = final_gap = None
    if (current and plan["selection"]["direction"] == "minimize"
            and settings.get("metric_unit") == "s"
            and best.get("score") is not None
            and (sequential or plan.get("task_source") != "project")):
        score = Fraction(str(best["score"]))
        if target.get("target_kind") == "absolute":
            final_gap = _minimum_window(score - Fraction(str(target["target_value"])))
        if sequential:
            parent = Fraction(str(state["comparison_parent"]["score"]))
            initial = Fraction(str(state["initial_reference"]["score"]))
            parent_limit = parent - relative_target_delta(parent, settings["min_improvement_pct"])
            allowance = relative_target_delta(initial, settings["cumulative_regression_limit"])
            round_floor = _minimum_window(score - min(parent_limit, initial + allowance))
            if target.get("target_kind") == "relative_improvement_pct":
                delta = relative_target_delta(initial, target["target_value"])
                final_gap = _minimum_window(score - initial + delta)
    needed = max((x for x in (round_floor, final_gap) if x is not None), default=None)
    return {"required_saving_seconds": needed, "round_required_saving_seconds": round_floor,
            "final_target_gap_seconds": final_gap}


def _expired(plan: dict, state: dict, now: float) -> bool:
    if plan.get("schema_version") != 4:
        return False
    guard = plan["comparison"]["reference_guard"]
    progress = state.get("reference_guard_state")
    return (any(state[k]["reference_epoch"] != state["reference_epoch"]
                for k in ("initial_reference", "comparison_parent", "best"))
            or evaluate_reference_guard_precheck(guard, progress, now=now) is not None
            or (guard.get("short_check") is not None
                and not (progress or {}).get("short_check_anchor")))


def _read_candidates(summary: str, source: str, epoch: int | None) -> tuple[Candidate, ...] | None:
    """Preserve ordinary prose. Only a deliberately structured observation can rank trials."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Ambiguous measurement summary")
        return result

    try:
        value = json.loads(summary, object_pairs_hook=unique)
    except json.JSONDecodeError:
        return ()
    if not isinstance(value, dict) or "optimization" not in value:
        return ()
    evidence = value["optimization"]
    fields = {"schema_version", "source_sha256", "reference_epoch", "candidates"}
    if (set(value) != {"optimization"} or not isinstance(evidence, dict) or set(evidence) != fields
            or type(evidence["schema_version"]) is not int or evidence["schema_version"] != 1
            or not isinstance(evidence["source_sha256"], str)
            or not isinstance(evidence["candidates"], list)
            or (evidence["reference_epoch"] is not None
                and type(evidence["reference_epoch"]) is not int)):
        raise ValueError("Invalid optimization evidence")
    if evidence["source_sha256"] != source or evidence["reference_epoch"] != epoch:
        return None
    return tuple(Candidate(**item) for item in evidence["candidates"])


def _current(root: Path, plan: dict) -> dict | None:
    if (plan.get("schema_version") not in {2, 4} or plan.get("condition") == "plain"
            or plan.get("task_source") not in {"project", "benchmark"}):
        return None
    state = evaluation_window.snapshot(root, plan)
    if (not state or state.get("pending") is not None or not state.get("best")
            or not state.get("diagnoses") or state.get("reference_block_reason")):
        return None
    return state


def _assess(plan: dict, state: dict, knowledge: MethodEvidence | None = None) -> Assessment:
    diagnosis = state["diagnoses"][-1]
    epoch = state.get("reference_epoch")
    now = time.time()
    if diagnosis["reference_epoch"] != epoch or _expired(plan, state, now):
        return Assessment("stale_reference")
    best = state["best"]
    candidates = _read_candidates(diagnosis["measurement_summary"], best["sha256"], epoch)
    if candidates is None:
        return Assessment("stale_reference")
    remaining = state["deadline"] - now - plan["final_reserve_seconds"]
    _, number = proposal_boundary(plan, state)
    if number > plan["round_limit"] or remaining <= 0:
        return Assessment("budget_exhausted")
    needed = _savings(plan, state)["required_saving_seconds"]
    return advise(Observation(candidates, remaining, needed, knowledge))


def diagnosis_hint(root: Path, plan: dict, receipt: dict) -> dict | None:
    state = _current(root, plan)
    if not state or state["diagnoses"][-1] != receipt.get("diagnosis"):
        return None
    assessment = _assess(plan, state)
    return {
        "schema_version": 1, "sources": ["plan", "receipt"], "suggestions": [],
        "optimization": {
            "diagnosis_id": receipt["diagnosis"]["id"],
            "source_sha256": state["best"]["sha256"],
            "reference_epoch": state.get("reference_epoch"),
            "metric": plan["selection"]["metric"],
            "source": receipt["diagnosis"]["source"],
            **_savings(plan, state, current=assessment.reason != "stale_reference"),
            **asdict(assessment),
        },
    }


def _same_proposal(state: dict, result: dict, number: int) -> bool:
    reference = result["reference"]
    paths = (result["search_ref"], reference["path"])
    entries = [row for row in state["contexts"] if row["path"] in paths]
    if len(entries) != 2:
        return False
    find, read = entries
    active = state["diagnoses"][-1]
    attempts = state.get("attempts", state["rounds"])
    if attempts and active["recorded_at"] <= attempts[-1]["started_at"]:
        return False
    return (find["kind"] == "knowledge_search" and read["kind"] == "delivered_context"
            and read["search_ref"] == find["path"] == result["search_ref"]
            and reference.items() <= read.items()
            and all(row["round"] == number
                    and row["diagnosis_id"] == active["id"]
                    and row.get("reference_epoch") == state.get("reference_epoch")
                    for row in entries))


def _prior_material(root: Path, state: dict, result: dict, evidence: MethodEvidence,
                    number: int) -> bool:
    """Without trace, consider only first exposure to this material. Never assume adoption."""
    remaining = knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES
    current = state["diagnoses"][-1]["id"]
    for row in state["contexts"]:
        if row["path"] == result["reference"]["path"]:
            return False
        if (row["kind"] != "delivered_context" or row.get("diagnosis_id") != current
                or row["round"] != number
                or row.get("reference_epoch") != state.get("reference_epoch")):
            continue
        raw, _ = bounded_record_bytes(root, row["path"], remaining)
        if not raw or sha256(raw).hexdigest() != row["sha256"]:
            return True
        remaining -= len(raw)
        doc = json.loads(raw)
        if doc["request"].get("mode") != "decision_view":
            continue
        previous = knowledge_capture.scoped_response(doc, row, ".")
        if (previous["decision_receipt"]["binding"] == result["decision_receipt"]["binding"]
                and delivered_method(previous) == evidence
                and "agent_guidance" in guided_read(previous, evidence)):
            return True
    return True


def present_read(session: Path, result: dict) -> dict:
    """Only refine a check. Knowledge has already validated the current Read."""
    evidence = delivered_method(result)
    if evidence is None:
        return result
    root = session.resolve()
    raw, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
    plan = json.loads(raw) if raw else {}
    if not plan.get("knowledge_allowed"):
        return result
    state = _current(root, plan)
    if not state:
        return result
    _, number = proposal_boundary(plan, state)
    if not _same_proposal(state, result, number):
        return result
    update = _assess(plan, state, evidence)
    if not update.advice or update.advice.condition != "method_prerequisites":
        return result
    view = guided_read(result, evidence)
    if "agent_guidance" not in view:
        return result
    if not agent_trace.enabled():
        return result if _prior_material(root, state, result, evidence, number) else view
    binding = result["decision_receipt"]["binding"]
    key = ("read", state["diagnoses"][-1]["id"], number, state.get("reference_epoch"),
           binding["generation"], binding["target_sha256"], evidence.item_revision)
    hint = {"schema_version": 1, "sources": ["plan", "receipt", "state.json"],
            "suggestions": ["verify_method_prerequisites"]}
    return view if agent_trace.observe_guidance(root, "read", hint, once_key=key) else result
