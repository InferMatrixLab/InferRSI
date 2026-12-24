"""Adapt sequential evaluation evidence to the shared Dashboard views."""

import re
from datetime import datetime, timezone

from inferrsi.harness.manager.static_round_view import public_static_round_record
from inferrsi.harness.records.evidence import STAGES, relative_location, sanitized_text

from .dashboard_data import (
    _diagnosis_view,
    _managed_diagnoses,
    _managed_submission,
    _number,
    _optimization,
)
from .dashboard_experiments import project_experiments
from .retrieval_projection import cited_knowledge, managed_knowledge, public_value

_KNOWLEDGE_KINDS = {"knowledge_search", "delivered_context", "empty_context"}


def _objective_specs(settings):
    workloads = {item["id"]: item["workload"] for item in settings["scenarios"]}
    return {
        item["id"]: {"workload": workloads.get(item["scenario"]), "unit": item["unit"],
                     "aggregate": item["aggregate"], "direction": item["direction"]}
        for item in settings["objectives"]
    }


def service_inputs(plan, state, captures):
    settings = plan["evaluation_settings"]
    objectives = _objective_specs(settings)
    by_stage = {}
    if "stage_id" in state:
        by_stage[settings["staged_evaluation"]["initial_stage_id"]] = objectives
        by_stage.update({row["stage_id"]: _objective_specs(row["settings"])
                         for row in state["stage_transitions"]})
    diagnoses = [
        _diagnosis_view(d, {
            a["round_number"] for a in state["attempts"]
            if a.get("diagnosis_id") == d["id"] and a.get("round_number") is not None
        })
        for d in state.get("diagnoses", [])
    ]
    queries = []
    for reference in state.get("contexts", []):
        kind = reference.get("kind")
        if kind not in _KNOWLEDGE_KINDS:
            continue
        locator = {"round": reference.get("round"), "path": reference["path"]}
        if kind != "delivered_context":
            locator["kind"] = kind
        if reference.get("search_ref"):
            locator["search_ref"] = reference["search_ref"]
        record = captures.get(locator["path"]) or {}
        request, contexts = record.get("request"), record.get("contexts")
        items = record.get("items", contexts)
        if not (isinstance(request, dict) and isinstance(contexts, list) and isinstance(items, list)
                and all(isinstance(item, dict) and isinstance(item.get("ref"), str)
                        for group in (contexts, items) for item in group)):
            queries.append({**locator, "state": "unavailable"})
            continue
        delivered = {item["ref"] for item in contexts if item.get("resources")}
        if "decision_registration" in reference:
            # Observation has no authority to reopen Knowledge or issue a new grant.
            locator.update(prepared_not_consumed=True, source_recheck="unavailable_in_observation")
            delivered = {item["ref"] for item in contexts
                         if item.get("kind") == "decision_view" and item.get("content")}
        queries.append({**locator, **({"retained_only": True} if "items" not in record else {}),
                        "query": request.get("relevance") or request.get("query"),
                        "items": [{**{key: item.get(key) for key in ("ref", "title", "revision")},
                                   "delivered": item["ref"] in delivered}
                                  for item in items]})
    pending = public_static_round_record(state.get("pending"))
    return public_value({"service_objectives": objectives, "stage_objectives": by_stage,
                         "service_pending": pending,
                         "managed_diagnoses": diagnoses, "managed_retrievals": queries})


def sequential_inputs(root, plan, state, summary):
    settings = plan["evaluation_settings"]
    attempts = {attempt["attempt_id"]: attempt for attempt in state["attempts"]}
    submissions = [attempts[row["attempt_ids"][-1]] if row["attempt_ids"] else {}
                   for row in state["rounds"]]
    pending = state["pending"]
    if pending and pending["kind"] == "round":
        number = pending["round_number"]
        if number <= len(submissions):
            submissions[number - 1] = pending
        else:
            submissions.append(pending)
    retrievals, citations = managed_knowledge(root, state["contexts"], submissions)
    attempts = [*attempts.values(), *([pending] if pending else [])]
    return public_value({
        "comparison": plan["comparison"], "service_lifetime": plan["service_lifetime"],
        "sequential_optimization": summary, "service_pending": public_static_round_record(pending),
        "service_objectives": {settings["metric_key"]: {
            "unit": settings["metric_unit"], "direction": settings["direction"],
            "aggregate": "median", "workload": settings.get("scope"),
        }},
        "managed_retrievals": retrievals,
        "managed_diagnoses": _managed_diagnoses(
            state, [attempt for attempt in attempts if attempt["kind"] == "round"]),
        "attempt_knowledge": {attempt["attempt_id"]: cited_knowledge(attempt, citations)
                              for attempt in attempts},
    })


def _timestamp(value):
    seconds = _number(value)
    if seconds is not None:
        try:
            return datetime.fromtimestamp(seconds, timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            pass
    return None


def _step_roles(label):
    # Keep historical validation events, but count only emitted, non-parent step IDs.
    stage = "validation" if label.removeprefix("parent-").startswith("quality") else "execution"
    if label in ("quality", "quality-baseline", "quality-candidate"):
        return stage, "quality_validation"
    if re.fullmatch(r"measure(?:-[0-9]+)?|measurement-[0-9]+-(?:baseline|candidate)", label):
        return stage, "measurement"
    return stage, None


def _stages(attempt, refs):
    nodes, events = [], []
    grouped = {}
    for index, step in enumerate((attempt.get("execution") or {}).get("steps", []), start=1):
        label = step["id"]
        stage, kind = _step_roles(label)
        start, end = _timestamp(step.get("started_at")), _timestamp(step.get("ended_at"))
        status = step.get("status", "unknown")
        if kind:
            grouped.setdefault(kind, []).append(status)
        seconds = _number(step.get("elapsed_seconds"))
        nodes.append({"kind": "service_stage", "label": label, "state": status,
                      "start": start, "end": end, "seconds": seconds,
                      "source": "service_steps", "line": index})
        events.append({"source": "service_steps", "line": index, "stage": stage,
                       "phase": label, "time": end or start, "type": "service_stage",
                       "details": {"state": status, "summary": step.get("reason") or status},
                       "refs": refs})
    groups = []
    for kind, unit in (("measurement", "trials"), ("quality_validation", "checks")):
        if states := grouped.get(kind):
            groups.append({"kind": kind, "unit": unit, "state": states[-1],
                           "completed": states.count("completed"),
                           "total": None, "wall_seconds": None})
    return {"nodes": nodes, "groups": groups}, events


def _objective_rows(attempt, objectives, order, sequential):
    performance = attempt.get("assessment", {}).get("performance") or {}
    assessed = ({next(iter(objectives)): performance} if sequential and objectives and performance
                else performance.get("metrics", {}))
    execution = attempt.get("execution") or {}
    measured = (execution.get("measurements") or {}).get("values", {})
    measurement_times = [_timestamp(step.get("ended_at"))
                         for step in execution.get("steps", [])
                         if step.get("status") == "completed"
                         and _step_roles(step["id"])[1] == "measurement"]
    measured_at = max((time for time in measurement_times if time), default=None)
    rows, points = [], []
    for name in dict.fromkeys([*assessed, *measured]):
        metric, spec = assessed.get(name, {}), objectives.get(name, {})
        value = _number(metric.get("value", measured.get(name)))
        unit = metric.get("unit") or spec.get("unit")
        rows.append({"objective": name, "value": value, "unit": unit,
                     "parent_change": _number(metric.get("parent_change")),
                     "initial_change": _number(metric.get("initial_change"))})
        if value is None:
            continue
        points.append({"measurement_id": name, "value": value, "metric": name, "unit": unit,
                       "direction": spec.get("direction"), "statistic": spec.get("aggregate"),
                       "workload": spec.get("workload"), "order": order,
                       "scope": spec.get("workload") if sequential else
                       (attempt.get("conditions") or {}).get("timing_scope"),
                       "timestamp": measured_at})
    return rows, points


def _attempt_row(attempt, summary, objectives, order, pending, sequential):
    identity, kind = attempt["attempt_id"], attempt["kind"]
    number = attempt.get("round_number")
    assessment = attempt.get("assessment", {})
    execution = attempt.get("execution") or {}
    short_check = execution.get("short_check")
    verdict = assessment.get("verdict", "not_recorded")
    quality = assessment.get("quality_passed")
    selected = attempt.get("selected") is True
    accepted = (identity in summary["accepted_attempt_ids"]
                or (sequential and kind == "round" and verdict == "PASS"))
    decision = ("pending" if pending else "adopted" if selected else "accepted" if accepted
                else "rejected" if kind == "round" and verdict == "FAIL" else "not_recorded")
    path = relative_location(attempt.get("path"))
    refs = {} if pending or not path else {
        "assessment": {"state": "present", "kind": "assessment", "path": path + "/observation.json"}
    }
    profile = attempt.get("profiling")
    if profile and profile.get("available"):
        for index, item in enumerate([profile["result"], *profile["artifacts"]]):
            if item_path := relative_location(item):
                refs[f"profile_{index}"] = {"state": "present", "kind": "profile",
                                            "path": item_path}
    workflow, events = _stages(attempt, list(refs.values()))
    metrics, points = _objective_rows(attempt, objectives, order, sequential)
    epoch = attempt.get("reference_epoch")
    hypothesis = attempt.get("hypothesis")
    contexts = [ref["path"] for ref in attempt.get("contexts", [])
                if ref.get("kind") in _KNOWLEDGE_KINDS]
    title = (f"Round {number}" if number is not None else kind.capitalize())
    return {
        "candidate_id": attempt.get("candidate_id") or kind, "run_id": identity, "round": number,
        "title": title, "round_state": "recorded" if number is not None else "not_recorded",
        "state": ("pending" if pending else "interrupted" if attempt.get("recovery")
                  else execution.get("status", "not_recorded")),
        "verdict": verdict, "quality": ("passed" if quality is True else "failed"
                                        if quality is False else "not_recorded"),
        "outcome": assessment.get("status") or "not_recorded", "decision": decision,
        "improvement_pct": None, "candidate_median": None, "baseline_median": None,
        "noise_band_pct": None,
        "metric_key": next(iter(objectives), "Objective") if sequential else "Service objectives",
        "metric_unit": "",
        "candidate_metadata_state": "not_applicable", "events": events,
        "unlinked_agent_events": [], "artifacts": refs, "optimization_trace": None,
        "optimization": _optimization({"details": {"hypothesis": hypothesis}}),
        "managed_submission": _managed_submission(attempt),
        "run_workflow": workflow,
        "_plot_measurements": points,
        "_plot_comparison_signature": (
            ("task_protocol" if sequential else "attempt", epoch)
            if type(epoch) is int else None),
        "service_attempt": {"kind": kind, "reason": assessment.get("reason"), "metrics": metrics,
                            "stage_id": attempt.get("stage_id"),
                            "stage_protocol": attempt.get("stage_protocol"),
                            "quality_score": execution.get("quality_score"),
                            "revision": attempt.get("revision"), "reference_epoch": epoch,
                            "available_contexts": contexts,
                            "retry_of": attempt.get("retry_of"), "repair_reason": attempt.get(
                                "repair_reason"), "elapsed_seconds": attempt.get("elapsed_seconds"),
                            **({"short_check": {key: short_check[key] for key in (
                                "receipt_path", "value", "current", "anchor", "unit", "metric_key",
                                "measured_at", "drift_pct", "max_drift_pct",
                            ) if key in short_check}} if short_check else {}),
                            "capture_id": profile.get("capture_id") if profile else None,
                            "profile_available": bool(profile and profile.get("available"))},
    }


def service_dashboard_view(view):
    sequential = "sequential_optimization" in view
    summary = view["sequential_optimization" if sequential else "service_optimization"]
    pending = view.get("service_pending")
    attempts = summary["attempts"]
    by_stage = view.get("stage_objectives", {})
    rows = [_attempt_row(record, summary, by_stage.get(record.get("stage_id"),
                                                       view.get("service_objectives", {})),
                         index, False, sequential)
            for index, record in enumerate(attempts, start=1)]
    if pending and not any(row["run_id"] == pending["attempt_id"] for row in rows):
        rows.append(_attempt_row(pending, summary, {}, len(rows) + 1, True, sequential))
    rounds = sorted({row["round"] for row in rows if row["round"] is not None})
    story = {"state": "not_recorded", "versions": []}
    experiments = project_experiments(view.get("campaign_id", "Campaign"), rows, story)
    for row in rows:
        row.pop("_plot_comparison_signature", None)
        if sequential:
            row["knowledge_uses"] = view["attempt_knowledge"].get(row["run_id"], [])
    recorded = {event["stage"] for row in rows for event in row["events"]}
    if view.get("managed_diagnoses"):
        recorded.add("diagnosis")
    if view.get("managed_retrievals"):
        recorded.add("knowledge")
    public = {key: item for key, item in view.items()
              if key not in ("service_pending", "service_objectives", "stage_objectives",
                             "attempt_knowledge")}
    return {**public, "candidates": rows, "synthetic": False, "experiments": experiments,
            "rounds": [{"round": number} for number in rounds], "corrupt_round_lines": [],
            "stages": [{"name": stage, "state": "recorded" if stage in recorded
                        else "stage_not_recorded"} for stage in STAGES],
            "overview": {"comparison_state": "unverified", "best_improvement_pct": None,
                         "target_improvement_pct": None, "target_gap_pct": None},
            "integration": {"state": "connected"}, "diagnostics": [], "story": story,
            "chart_note": ("Sequential objective measurements" if sequential
                           else sanitized_text("Service objective measurements")),
            "knowledge_trace": {"retrievals": [], "searches": []}}
