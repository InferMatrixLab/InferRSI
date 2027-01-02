"""Project retained iterative records without invoking execution or assessment."""

import re
from pathlib import PurePosixPath

from ...harness.records import service_io
from ...harness.records.evidence import safe_argv, sequential_gate_rule
from ...harness.records.usage import normalize_usage
from ..storage.artifacts import digest
from .schema import gap, number, timestamp
from .snapshot import SnapshotChanged


def assessment(result, value, ref, *, scope=None, claim_id=None):
    if not isinstance(value, dict) or value.get("verdict") not in ("PASS", "FAIL", "INCONCLUSIVE"):
        gap(result, "ASSESSMENT_UNAVAILABLE", "acceptance", "No readable original assessment")
        return
    result["acceptance"].update(
        status="assessed",
        verdict=value["verdict"],
        assessment_ref=ref,
        claim_id=value.get("claim_id", claim_id),
        scope=value.get("scope", scope),
    )
    if any(result["acceptance"][key] is None for key in ("claim_id", "scope", "assessment_ref")):
        gap(
            result,
            "identity_incomplete",
            "acceptance",
            "The source did not record all claim identities; none were invented",
        )


def metric(value, *, phase, ref, protocol_ref, comparable=False):
    before, after = number(value.get("baseline")), number(value.get("candidate"))
    direction = value.get("direction")
    valid = (
        comparable
        and bool(value.get("unit"))
        and bool(value.get("statistic"))
        and direction in ("minimize", "maximize")
        and before is not None
        and after is not None
        and before > 0
        and after > 0
        and value.get("ratio_applicable", True)
    )
    speedup = improvement = None
    if valid:
        speedup = number(before / after if direction == "minimize" else after / before)
        improvement = number(
            (after - before) / before * 100 * (-1 if direction == "minimize" else 1)
        )
    reason = (
        None
        if speedup is not None and improvement is not None
        else (
            "Comparable protocol, workload, unit and statistic with positive finite values "
            "and an applicable ratio are required"
        )
    )
    return {
        "name": value.get("name"),
        "unit": value.get("unit"),
        "direction": direction,
        "scope": value.get("scope"),
        "workload_id": value.get("workload_id"),
        "configuration": value.get("configuration"),
        "statistic": value.get("statistic"),
        "baseline": before,
        "candidate": after,
        "sample_counts": value.get("sample_counts"),
        "repetitions": value.get("repetitions"),
        "phase": phase,
        "evidence_refs": [ref],
        "protocol_ref": protocol_ref,
        "comparability": {"comparable": comparable, "reason": reason},
        "speedup": speedup if reason is None else None,
        "improvement_pct": improvement if reason is None else None,
    }


def _metrics(value, plan, phase, ref):
    settings = plan.get("evaluation_settings", {})
    common = {
        "scope": value.get("scope", settings.get("scope")),
        "configuration": settings,
        "repetitions": settings.get("repetitions"),
    }
    if plan.get("task_source") == "project" and isinstance(value.get("metrics"), dict):
        raw = value["metrics"]
        samples = raw.get("samples", {})
        return [
            metric(
                {
                    **common,
                    **raw,
                    "statistic": "median",
                    "sample_counts": {
                        side: len(samples[side]) if side in samples else None
                        for side in ("baseline", "candidate")
                    },
                },
                phase=phase,
                ref=ref,
                protocol_ref="source:plan.json",
                comparable=True,
            )
        ]
    rows = []
    for case in value.get("case_metrics", []):
        samples = case.get("samples_ms", {})
        rows.append(
            metric(
                {
                    **common,
                    "name": "elapsed",
                    "unit": "ms",
                    "direction": "minimize",
                    "scope": "task_case",
                    "workload_id": case.get("id", case.get("case")),
                    "statistic": "median",
                    "baseline": case.get("baseline_median_ms"),
                    "candidate": case.get("candidate_median_ms"),
                    "sample_counts": {
                        side: len(samples[side]) if side in samples else None
                        for side in ("baseline", "candidate")
                    },
                },
                phase=phase,
                ref=ref,
                protocol_ref="source:plan.json",
                comparable=True,
            )
        )
    return rows


def _usage(records, source, scope):
    observed = [
        normalize_usage((record.get("observations") or {}).get("usage")) for record in records
    ]
    totals = {}
    counts = {}
    for field in ("input_tokens", "output_tokens", "cached_input_tokens"):
        values = [item[field] for item in observed if item and item.get(field) is not None]
        totals[field] = sum(values) if values else None
        counts[field] = len(values)
    # Only paired observations contribute to total_tokens; cache is an input subset.
    paired = [
        item["input_tokens"] + item["output_tokens"]
        for item in observed
        if item and item.get("input_tokens") is not None and item.get("output_tokens") is not None
    ]
    totals["total_tokens"] = sum(paired) if paired else None
    counts["total_tokens"] = len(paired)
    return {
        "value": totals if any(counts.values()) else None,
        "source": source,
        "coverage": "complete"
        if observed
        and all(n == len(records) for n in (counts["input_tokens"], counts["output_tokens"]))
        else "partial"
        if any(counts.values())
        else "unknown",
        "scope": scope,
        "observed_counts": counts,
        "record_count": len(records),
    }


def _binding(snapshot, selected, final, *, attempt_id, protocol_digest):
    """A fixed run/config pair can bind an exact revision without file fingerprints.

    The run must itself record the exact revision and the same configuration ref;
    matching two caller-supplied strings alone is insufficient.
    """
    if not selected or not final or selected != final:
        return False
    revision = selected.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
        return False
    refs = []
    documents = []
    for field in ("run_ref", "configuration_ref"):
        ref = selected.get(field)
        if not isinstance(ref, dict) or not re.fullmatch(r"[0-9a-f]{64}", ref.get("sha256", "")):
            return False
        document, identity = snapshot.object(ref["path"], field, ref["sha256"])
        documents.append(document)
        refs.append(identity)
    run, config = documents
    return bool(
        snapshot.verified(refs)
        and run
        and config
        and run.get("candidate_revision") == revision
        and config.get("candidate_revision") == revision
        and run.get("configuration_ref") == selected["configuration_ref"]
        and run.get("attempt_id") == attempt_id
        and run.get("protocol_digest") == protocol_digest
    )


def _service_stage_protocols(plan, state):
    initial = plan["evaluation_settings"]
    mandatory = plan.get("stage_transitions", [])
    rows = state.get("stage_transitions", [])
    if rows[:len(mandatory)] != mandatory or bool(mandatory) != ("stage_id" in state):
        raise ValueError("Staged service control differs from the frozen plan")
    if not mandatory:
        return {}
    initial_id = initial["staged_evaluation"]["initial_stage_id"]
    active = state["stage_index"]
    if (type(active) is not int or not 0 <= active <= len(rows)
            or state["stage_id"] != (rows[active - 1]["stage_id"] if active else initial_id)):
        raise ValueError("Active stage differs from the frozen stage order")
    protocols = {initial_id: (PurePosixPath("frozen/evaluation.json"), initial)}
    for index, row in enumerate(rows):
        path = (PurePosixPath("frozen/protocol") / row["evaluation_config"]
                if index < len(mandatory) else PurePosixPath(row["frozen_config"]))
        if row["stage_id"] in protocols:
            raise ValueError("Duplicate frozen evaluation stage")
        protocols[row["stage_id"]] = (path, row["settings"])
    return protocols


def _service_stage_ref(snapshot, protocols, record):
    if record.get("stage_id") not in protocols:
        raise ValueError("Unknown evaluation stage in service record")
    path, expected = protocols[record["stage_id"]]
    # Older sessions retained relative paths with an explicit ./ component.
    if (not isinstance(record.get("stage_protocol"), str)
            or PurePosixPath(record["stage_protocol"]) != path
            or record.get("protocol_id") != expected["protocol_id"]):
        raise ValueError("Service record differs from its frozen stage descriptor")
    protocol, ref = snapshot.object(path.as_posix(), "protocol", required=True)
    if protocol != expected:
        raise ValueError("Retained stage protocol differs from the frozen descriptor")
    return ref


def _service_final_attempts(snapshot, result, state, state_ref, protocols):
    history = []
    for index, attempt in enumerate(state["attempts"]):
        if attempt.get("kind") != "final":
            continue
        observation, ref = snapshot.object(attempt["path"] + "/observation.json", "assessment")
        retained = observation == attempt
        if not retained:
            gap(result, "CACHED_ASSESSMENT_UNVERIFIED", ref,
                "The retained final is unavailable or differs from committed service state")
        assessment_ref = ref if retained else state_ref
        value = attempt.get("assessment")
        verdict = value.get("verdict") if isinstance(value, dict) else None
        stage = {}
        if protocols or "stage_id" in attempt:
            frozen = _service_stage_ref(snapshot, protocols, attempt)
            stage = {key: attempt[key] for key in ("stage_id", "reference_epoch", "protocol_id",
                                                   "stage_protocol", "stage_scope")}
            stage["protocol_ref"] = frozen
        history.append({
            **stage,
            "attempt_id": attempt["attempt_id"],
            "candidate_id": attempt.get("candidate_id"),
            "revision": attempt.get("revision"),
            "verdict": verdict,
            "assessment_ref": assessment_ref,
            "assessment_provenance": {
                "kind": "retained_observation" if retained else "cached_state",
                "artifact_ref": assessment_ref,
                "json_pointer": "/assessment" if retained else f"/attempts/{index}/assessment",
                "verification": "verified" if retained else "unverified",
            },
            "current": attempt == state.get("final"),
        })
    return history


def _service_campaign(snapshot, result, plan, state, campaign, *, plan_ref, state_ref):
    """Report the service controller's retained assessment without re-running it."""
    settings = plan.get("evaluation_settings")
    protocol_id = settings.get("protocol_id") if isinstance(settings, dict) else None
    if (
        not service_io.service_record_versions_match(plan, state, campaign)
        or not isinstance(protocol_id, str) or not protocol_id
        or (not state.get("stage_index") and state.get("protocol_id") != protocol_id)
        or campaign.get("protocol_id") != protocol_id
        or campaign.get("ranking_policy") != plan.get("ranking_policy")
        or campaign.get("ranking_policy_source") != plan.get("ranking_policy_source")
        or campaign.get("diagnosis_required", False) != plan.get("diagnosis_required", False)
        or campaign.get("allow_final_continuation") != plan.get("allow_final_continuation")
    ):
        raise ValueError("Incompatible service campaign records")
    protocol, protocol_ref = snapshot.object("frozen/evaluation.json", "protocol", required=True)
    if protocol != settings:
        raise ValueError("Retained service protocol and plan disagree")
    if plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA:
        service_io.require_frozen_execution_policy(plan, campaign)
        service_io.require_frozen_ranking_configuration(plan, campaign)
    result["campaign"].update(
        id=campaign.get("campaign_id"), task_kind=plan.get("task_source"), task=plan.get("task"),
        plan_ref=plan_ref,
        acceptance_basis={"protocol_id": protocol_id, "protocol_ref": protocol_ref},
    )
    result["execution"] = {
        "namespace": "inferrsi.harness.optimization",
        "evaluation_mode": "service_reuse",
        "state": state.get("state"),
        "completed_rounds": sum(row.get("terminal") is True for row in state["rounds"]),
        "round_limit": plan.get("round_limit"),
        "stop_reason": state.get("stop_reason"),
        "started_at": timestamp(state.get("started_at")),
    }
    result["execution"].update(_reference_policy(plan, state))
    for field, candidate in (("baseline", state.get("initial_reference")),
                             ("selected_candidate", state.get("best"))):
        if candidate:
            result[field] = {
                key: candidate.get(key) for key in ("candidate_id", "revision", "kind")
            }
    if state.get("state") in ("completed", "blocked"):
        result["export"]["kind"] = "final"
    final = state.get("final")
    protocols = _service_stage_protocols(plan, state)
    result["final_attempts"] = _service_final_attempts(
        snapshot, result, state, state_ref, protocols
    )
    if protocols:
        protocol_ref = _service_stage_ref(snapshot, protocols, state)
        result["campaign"]["acceptance_basis"] = {
            "protocol_id": state["protocol_id"], "protocol_ref": protocol_ref,
        }
        remaining = state["stage_transitions"][state["stage_index"]:]
        reason = state.get("terminal_inconclusive")
        if not reason and remaining:
            reason = "mandatory_stage_pending"
        if not reason and (not final or final["stage_id"] != state["stage_id"]
                           or final["reference_epoch"] != state["reference_epoch"]
                           or state["state"] != "completed"):
            reason = "missing_current_stage_final"
        from datetime import datetime

        now = datetime.fromisoformat(snapshot.observed_at).timestamp()
        deadline = state["deadline"] + sum(
            entry["elapsed_seconds"] for entry in state.get("profiling_accounting", {}).values()
        )
        if reason == "missing_current_stage_final" and now >= deadline:
            reason = "deadline_exhausted"
        result["execution"].update(
            stage_id=state["stage_id"], reference_epoch=state["reference_epoch"],
            protocol_id=state["protocol_id"], final_block_reason=reason,
            remaining_rounds=plan["round_limit"] - len(state["rounds"]),
            pending_stage=(remaining[0]["stage_id"] if remaining and
                           result["execution"]["completed_rounds"] >=
                           remaining[0]["after_completed_rounds"] else None),
        )
        if reason:
            result["execution"]["retained_final_attempt_id"] = (
                final["attempt_id"] if final else None)
            if state.get("terminal_inconclusive"):
                result["execution"]["stage_outcome"] = "INCONCLUSIVE"
            for row in result["final_attempts"]:
                row["current"] = False
            gap(result, "FINAL_NOT_RUN", "final_acceptance", reason)
            return
    elif (reason := state.get("terminal_inconclusive")) or (
        final and final.get("reference_epoch", state.get("reference_epoch"))
        != state.get("reference_epoch")
    ):
        for row in result["final_attempts"]:
            row["current"] = False
        gap(result, "FINAL_NOT_RUN", "final_acceptance", reason or "missing_current_epoch_final")
        return
    if final is None:
        gap(result, "FINAL_NOT_RUN", "final_acceptance", state.get("reference_block_reason")
            or "Independent final evaluation is absent")
        return
    current = next((item for item in result["final_attempts"] if item["current"]), None)
    if current is None:
        raise ValueError("Service final is missing from committed attempts")
    scope = ("additional_constraints" if final.get("stage_scope") == "additional_constraints"
             else "independent_final")
    assessment(result, final.get("assessment"), current["assessment_ref"], scope=scope)
    provenance = (current["assessment_provenance"]
                  if result["acceptance"]["status"] == "assessed" else None)
    result["acceptance"]["assessment_provenance"] = provenance
    result["final"] = {
        "attempt_id": current["attempt_id"], "revision": current["revision"],
        "candidate_id": current["candidate_id"],
        "protocol_ref": protocol_ref, "assessment_ref": current["assessment_ref"],
        "assessment_provenance": provenance,
        "binding": {"verified": False, "kind": None},
    }
    gap(result, "CANDIDATE_BINDING_UNVERIFIED", "final_acceptance",
        "Delivery acceptance requires a digest-bound run and configuration")
    if (state.get("state") == "completed" and state.get("pending") is None
            and result["acceptance"]["verdict"] in ("PASS", "FAIL")):
        retained = provenance["verification"] == "verified"
        result["completion"] = {
            "status": "completed",
            "reason": "Service controller recorded a completed independent final" if retained else
            "Service controller recorded a completed independent final in unverified cached state",
        }


def _reference_policy(plan, state):
    policy = {
        **service_io.execution_plan_view(plan),
        **{key: state[key] for key in ("reference_epoch", "reference_guard_state",
                                      "reference_block_reason", "terminal_inconclusive")
           if key in state},
    }
    comparison = policy.get("comparison", {})
    guard = comparison.get("reference_guard", {})
    if probe := guard.get("short_check"):
        short_check = {**probe, "command": safe_argv(probe.get("command"))}
        policy["comparison"] = {
            **comparison, "reference_guard": {**guard, "short_check": short_check},
        }
    return policy


def _retained_attempt(snapshot, result, record):
    observation, ref = snapshot.object(record["path"] + "/observation.json", "assessment",
                                       record.get("observation_sha256"))
    if observation is not None and observation != {
        key: value for key, value in record.items() if key != "observation_sha256"
    }:
        gap(result, "ASSESSMENT_CONFLICT", ref, "Cached and retained observations disagree")
        return None, ref
    return observation, ref


def _iterative_assessment(record, result, ref):
    value = record.get("assessment")
    if (
        isinstance(value, dict)
        and value.get("status") in ("completed", "candidate_failure", "infrastructure_failure",
                                    "interrupted")
        and value.get("verdict") in ("PASS", "FAIL", "INCONCLUSIVE")
    ):
        return value
    gap(result, "ASSESSMENT_UNAVAILABLE", ref,
        "No readable assessment remains in the retained observation or committed state")
    return None


def _sequential_final_attempts(snapshot, result, state, state_ref, final):
    history = []
    for index, record in enumerate(state["attempts"]):
        if record["kind"] != "final":
            continue
        observation, ref = _retained_attempt(snapshot, result, record)
        value = _iterative_assessment(observation if observation is not None else record,
                                      result, ref)
        if value is not None and observation is None:
            gap(result, "CACHED_ASSESSMENT_UNVERIFIED", ref,
                "The retained final is unavailable or differs from committed state")
        assessment_ref = ref if observation is not None else state_ref
        row = {
            "attempt_id": record["attempt_id"], "candidate_id": record.get("candidate_id"),
            "reference_epoch": record["reference_epoch"],
            "verdict": (value or {}).get("verdict"), "current": record == final,
            "status": (value or {}).get("status"),
            "assessment_ref": assessment_ref,
            "assessment_provenance": {
                "kind": "retained_observation" if observation is not None else "cached_state",
                "artifact_ref": assessment_ref,
                "json_pointer": ("/assessment" if observation is not None
                                 else f"/attempts/{index}/assessment"),
                "verification": "verified" if observation is not None else "unverified",
            } if value is not None else None,
        }
        if recovery := record.get("recovery"):
            row["recovery_ref"] = snapshot.file(recovery["path"], "recovery", recovery["sha256"])
        history.append(row)
    return history


def _reference_files(snapshot, attempt):
    directory = attempt["path"]
    yield snapshot.file(directory + "/execution/execution.json", "execution",
                        attempt["execution_sha256"])
    for name, expected in attempt["assessment"]["evidence_files"].items():
        yield snapshot.file(directory + "/" + name, "measurement", expected)


def _refresh_results(snapshot, refresh, steps):
    """A result may itself declare attached evidence that must survive the merge."""
    assessment = refresh["assessment"]
    files = assessment["evidence_files"]
    parent = {}
    for step in steps:
        path = "execution/" + step["id"] + "/result.json"
        document, ref = snapshot.object(refresh["path"] + "/" + path, "measurement", files[path])
        if not files[path] or document is None or not snapshot.verified([ref]):
            return False
        evidence = {path: files[path]}
        for name, checksum in document.get("retained_evidence", {}).items():
            attached = str(PurePosixPath(path).parent / name)
            if not checksum or files.get(attached) != checksum:
                return False
            evidence[attached] = checksum
        if step["side"] == "candidate":
            parent.update(evidence)
    return bool(parent) and parent == assessment["parent_assessment"]["evidence_files"]


def _refresh_measurements(snapshot, plan, refresh):
    """Bind both sides of the actual execution to the frozen plan and retained assessment."""
    from ...harness.executor import _ordinary

    execution, ref = snapshot.object(refresh["path"] + "/execution/execution.json", "execution",
                                     refresh["execution_sha256"])
    if (not snapshot.verified([ref]) or not service_io.same_json(execution, refresh["execution"])
            or execution["status"] != "completed"):
        return False
    _, steps = _ordinary._project_execution_steps(plan["evaluation_settings"], refresh)
    if ([s["id"] for s in execution["steps"]] != [s["id"] for s in steps]
            or not _refresh_results(snapshot, refresh, steps)):
        return False
    files = refresh["assessment"]["evidence_files"]
    if plan["comparison"]["reference_guard"].get("short_check") is not None:
        probe = execution["short_check"]
        path = "execution/short-check/result.json"
        if (not service_io.same_json(probe, refresh["assessment"]["reference_guard"])
                or probe["receipt_path"] != refresh["path"] + "/" + path
                or not files[path] or probe["receipt_sha256"] != files[path]):
            return False
        steps.insert(0, {"id": "short-check", "phase": "short-check"})
    elif "short_check" in execution or "reference_guard" in refresh["assessment"]:
        return False

    # Legacy executions have neither the version marker nor the receipt.
    if "execution_receipt_version" not in refresh and "execution_receipt" not in execution:
        return True
    receipt = execution["execution_receipt"]
    binding = _ordinary._binding(plan, refresh)
    version = refresh.get("execution_receipt_version", _ordinary.RECEIPT_VERSION)
    if (not service_io.same_json(version, _ordinary.RECEIPT_VERSION)
            or not service_io.same_json({k: receipt[k] for k in binding}, binding)):
        return False
    for step, row in zip(steps, receipt["steps"], strict=True):
        path = "execution/" + step["id"] + "/result.json"
        if (step["id"] != row["id"] or step["phase"] != row["phase"]
                or row["result"]["path"] != path or row["result"]["sha256"] != files[path]
                or (step["id"] == "short-check" and row["result"]["state"] != "present")):
            return False
    return True


def _transition_evidence(snapshot, result, plan, record):
    observation, ref = _retained_attempt(snapshot, result, record)
    if (not record.get("observation_sha256") or not service_io.same_json(
            observation, {k: v for k, v in record.items() if k != "observation_sha256"})):
        return False
    if record["assessment"]["status"] == "interrupted":
        recovery = record["recovery"]
        refs = [snapshot.file(recovery["path"], "recovery", recovery["sha256"])]
    else:
        if not record.get("execution_sha256"):
            return False
        refs = list(_reference_files(snapshot, record))
    candidate = snapshot.candidate(record["path"] + "/" + plan["candidate_name"],
                                   record["candidate_sha256"])
    if record.get("parent_sha256"):
        parent = snapshot.candidate(record["path"] + "/parent", record["parent_sha256"])
        if not parent["verified"]:
            return False
    return candidate["verified"] and snapshot.verified([ref, *refs])


def _verified_retry_chain(snapshot, result, plan, attempts, index):
    from ...harness.evaluator.reference_guard import (
        REFERENCE_BLOCK_REASONS,
        REFERENCE_CHECK_UNAVAILABLE,
    )

    while "retry_of" in attempts[index]:
        current = attempts[index]
        if not index:
            return False
        index -= 1
        previous = attempts[index]
        assessment = previous["assessment"]
        if (previous["attempt_id"] != current["retry_of"]
                or assessment["verdict"] != "INCONCLUSIVE"
                or (current["kind"] == "final"
                    and assessment["reason"] != REFERENCE_CHECK_UNAVAILABLE)
                or any(not service_io.same_json(previous.get(k), current.get(k)) for k in (
                    "kind", "reference_epoch", "candidate_id", "candidate_sha256",
                    "initial", "parent", "parent_sha256",
                ))
                or not _transition_evidence(snapshot, result, plan, previous)):
            return False
    # A refresh starts a new epoch. Its first Final must not retry across that boundary.
    # Conversely, a failed refresh or a blocked probe cannot simply lose its retry link.
    if index and attempts[index - 1]["kind"] == attempts[index]["kind"]:
        prior = attempts[index - 1]
        return (prior["kind"] == "final" and prior["assessment"]["verdict"] == "INCONCLUSIVE"
                and prior["assessment"]["reason"] not in REFERENCE_BLOCK_REASONS)
    return True


def _verified_incumbent(snapshot, result, plan, attempts, index):
    """Walk back through remeasurements until the actual winning round is verified."""
    from ...harness.manager import _sequential_project as sequential

    while index:
        refresh = attempts[index]
        blocked = sequential._post_final_refresh_attempt(attempts[:index])
        if (blocked is None or not _refresh_measurements(snapshot, plan, refresh)
                or not _transition_evidence(snapshot, result, plan, blocked)
                or not _verified_retry_chain(snapshot, result, plan, attempts, index)
                or not _verified_retry_chain(snapshot, result, plan, attempts,
                                             attempts.index(blocked))
                or blocked["reference_epoch"] + 1 != refresh["reference_epoch"]
                or blocked["initial"] != refresh["initial"]
                or blocked["candidate_id"] != refresh["parent"]["candidate_id"]
                or blocked["candidate_sha256"] != refresh["parent_sha256"]):
            return False
        # A successful refresh replaces the comparison parent during Harness replay.
        # Its input must independently match the last selection before that replacement.
        for previous in reversed(range(index)):
            row = attempts[previous]
            if row["kind"] == "round":
                if row["selected"] is False and row["selection"]["outcome"] != "adopted":
                    continue
                break
            if row["kind"] in ("baseline", "refresh") and row["assessment"]["verdict"] == "PASS":
                break
        else:
            return False
        index = previous
        remeasured = row["kind"] == "refresh"
        if row["kind"] == "baseline":
            return False
        choice = sequential._choice(plan, row, parent=remeasured)
        if (not service_io.same_json(refresh["parent"], choice)
                or row["reference_epoch"] != blocked["reference_epoch"]
                or row["assessment"]["verdict"] != "PASS"
                or not _transition_evidence(snapshot, result, plan, row)):
            return False
        if not remeasured:
            return (row["selected"] is True and row["selection"]["outcome"] == "adopted"
                    and row["initial"] == blocked["initial"] and row["parent"] == blocked["parent"]
                    and service_io.same_json(row["best_after"], {
                        **choice, "parent_reference_at_acceptance": row["parent"],
                    }))
        initial = sequential._choice(plan, row)
        if (blocked["initial"] != initial or blocked["parent"] != initial
                or row["assessment"]["parent_assessment"]["verdict"] != "PASS"):
            return False
    return False


def _verified_post_final_refresh(snapshot, result, plan, state, index):
    """Verify the blocked Final and the transition that remeasured its incumbent."""
    from ...harness.manager import _sequential_project

    attempts, final = state["attempts"], state["final"]
    refresh, initial, best = attempts[index], state["initial_reference"], state["best"]
    try:
        # Replay selection from committed records only. A missing, unrelated search
        # observation can still use the labelled cache in the delivery history.
        _sequential_project._verify_selection(plan, state)
        assessment = final["assessment"]
        compared = assessment["verdict"] == "PASS" or "speedup" in assessment
        if (compared or "baseline_score" in assessment) and not service_io.same_json(
                assessment.get("baseline_score"), initial["score"]):
            return False
        if (state["requires_current_conditions_acceptance"] is not False
                or refresh["assessment"]["verdict"] != "PASS"
                or refresh["assessment"]["parent_assessment"]["verdict"] != "PASS"
                or final != attempts[-1] or final.get("selected_at_final", best) != best):
            return False
        if not (
            initial["sha256"] == plan["baseline_sha256"]
            and service_io.same_json(initial, _sequential_project._choice(plan, refresh))
            and service_io.same_json(best, _sequential_project._choice(plan, refresh, parent=True))
            and best["candidate_id"] == final["candidate_id"]
            and refresh["parent"]["sha256"] == best["sha256"]
            and best["sha256"] == final["candidate_sha256"]
            and all(row.get("observation_sha256") and row.get("execution_sha256")
                    for row in (refresh, final))
        ):
            return False
        return (_verified_incumbent(snapshot, result, plan, attempts, index)
                and _verified_retry_chain(snapshot, result, plan, attempts, len(attempts) - 1))
    except SnapshotChanged:
        raise  # Retry the entire snapshot if an input changed while it was being read.
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _sequential_final_references(snapshot, result, plan, state, final, indexes):
    initial, best = state["initial_reference"], state["best"] or {}
    parent = best.get("parent_reference_at_acceptance")
    if not initial or final["initial"] != initial:
        return False
    index = indexes.get(initial["attempt_id"])
    if index is None:
        return False
    source = state["attempts"][index]
    if (source["kind"] == "refresh" and source.get("parent_sha256") and
            (final["parent"] == initial or best.get("attempt_id") == initial["attempt_id"])):
        # The refresh remeasured B as its parent. Final gates B against A, but both
        # distinct snapshots from that refresh must verify.
        if (parent is not None or not service_io.same_json(final["parent"], initial)
                or len(indexes) != len(state["attempts"])
                or not _verified_post_final_refresh(snapshot, result, plan, state, index)):
            return False
        references = (initial, best)
    else:
        if final["parent"] != parent or (parent is None and best.get("kind") == "candidate"):
            return False
        references = (initial, parent)
    valid, refs = True, []
    for reference in (row for row in references if row is not None):
        index = indexes.get(reference["attempt_id"])
        if index is None or reference["reference_epoch"] != final["reference_epoch"]:
            return False
        attempt = state["attempts"][index]
        observation, ref = _retained_attempt(snapshot, result, attempt)
        refs.append(ref)
        parent = reference["path"] == attempt["path"] + "/parent"
        expected = {
            "path": attempt["path"] + "/" + ("parent" if parent else plan["candidate_name"]),
            "observation": attempt["path"] + "/observation.json",
            "sha256": attempt.get("parent_sha256" if parent else "candidate_sha256"),
            "score": (attempt["assessment"].get("parent_assessment") or {}).get("score")
            if parent else attempt["assessment"]["score"],
        }
        if any(reference.get(key) != value for key, value in expected.items()):
            return False
        candidate = snapshot.candidate(reference["path"], reference["sha256"])
        valid &= bool(observation is not None and candidate["verified"])
        refs.extend(_reference_files(snapshot, attempt))
    return valid and snapshot.verified(refs)


class SequentialHistoryMismatch(ValueError):
    """Only report the slot position, never source paths or attempt IDs."""

    def __init__(self, position=None):
        where = f" at round {position}" if type(position) is int and position > 0 else ""
        super().__init__(f"Sequential search history mismatch{where}. No output was published.")


def _sequential_slots(rounds):
    for position, slot in enumerate(rounds, 1):
        ids = slot.get("attempt_ids") if isinstance(slot, dict) else None
        if (not isinstance(ids, list) or not ids
                or any(type(slot.get(key)) is not int or slot[key] != position
                       for key in ("number", "round_number"))):
            raise SequentialHistoryMismatch(position)
        # Only an inconclusive attempt can be retried. Resume can leave a slot open.
        for offset, ident in enumerate(ids, 1):
            yield position, ident, slot.get("terminal") if offset == len(ids) else False


def _sequential_search_history(state):
    """Reconcile the committed rows before using slots for counts and attempts for usage."""
    rounds, attempts = state.get("rounds"), state.get("attempts")
    if not isinstance(rounds, list) or not isinstance(attempts, list):
        raise SequentialHistoryMismatch()
    slots = _sequential_slots(rounds)
    search, indexes = [], {}
    for index, record in enumerate(attempts):
        if not isinstance(record, dict) or record.get("kind") not in (
            "baseline", "refresh", "round", "final",
        ):
            raise SequentialHistoryMismatch()
        ident = record.get("attempt_id")
        previous = indexes.get(ident) if isinstance(ident, str) else None
        # A later reference or Final can conflict with a previously verified search slot.
        prior_round = None
        if previous is not None and attempts[previous]["kind"] == "round":
            prior_round = attempts[previous]["round_number"]
        position = None
        if record["kind"] == "round":
            slot = next(slots, None)
            if slot is None:
                raise SequentialHistoryMismatch(prior_round or len(rounds) + 1)
            position, expected, terminal = slot
            value = record.get("assessment")
            verdict = value.get("verdict") if isinstance(value, dict) else None
            if (ident != expected or type(record.get("round_number")) is not int
                    or record["round_number"] != position
                    or verdict not in ("PASS", "FAIL", "INCONCLUSIVE")
                    or terminal is not (verdict != "INCONCLUSIVE")):
                raise SequentialHistoryMismatch(position)
            search.append(record)
        if not isinstance(ident, str) or not ident.strip() or previous is not None:
            raise SequentialHistoryMismatch(position or prior_round)
        indexes[ident] = index
    if missing := next(slots, None):
        raise SequentialHistoryMismatch(missing[0])
    return search, indexes


def iterative(snapshot, result):
    plan, plan_ref = snapshot.object("plan.json", "plan", required=True)
    state, state_ref = snapshot.object("state.json", "control", required=True)
    campaign, campaign_ref = snapshot.object("campaign.json", "campaign", required=True)
    result["sources"] = [
        {"artifact_ref": ref, "type": kind, "revision": snapshot.entries[ref]["source_revision"]}
        for ref, kind in (
            (plan_ref, "plan"),
            (state_ref, "optimization_state"),
            (campaign_ref, "campaign"),
        )
    ]
    if service_io.is_service_record(plan) or service_io.is_service_record(campaign):
        _service_campaign(
            snapshot, result, plan, state, campaign, plan_ref=plan_ref, state_ref=state_ref,
        )
        return
    sequential = plan.get("schema_version") == 4
    if (type(plan.get("schema_version")) is not int or plan["schema_version"] not in (1, 2, 4)
            or type(state.get("schema_version")) is not int
            or state["schema_version"] != (3 if sequential else 1)):
        raise ValueError("Unsupported optimization record version")
    if sequential and (
        plan.get("task_source") != "project"
        or plan["comparison"].get("protocol") != "reference_then_candidate"
        or plan["service_lifetime"].get("scope") != "task_protocol"
        or any(campaign.get(key) != plan[key] for key in ("comparison", "service_lifetime"))
    ):
        raise ValueError("Incompatible sequential project campaign records")
    if sequential:
        sequential_gate_rule(plan["comparison"])
    if digest(plan) != state.get("plan_digest") or campaign.get("plan_digest") != digest(plan):
        raise ValueError("Frozen plan and committed state disagree")
    result["campaign"].update(
        id=campaign.get("campaign_id"),
        goal=plan.get("goal"),
        task_kind=plan["task_source"],
        acceptance_basis=plan.get("evaluation_settings"),
        plan_ref=plan_ref,
        task=plan.get("task"),
        instructions_ref="source:frozen/TASK.md",
    )
    frozen_refs = [
        snapshot.file("frozen/" + name, "protocol", expected)
        for name, expected in plan["frozen_files"].items()
    ]
    # A changed member set also invalidates the frozen task, even if known files match.
    frozen = snapshot.path("frozen")
    if frozen.is_dir():
        snapshot.watch_tree("frozen")
        actual = {p.relative_to(frozen).as_posix() for p in frozen.rglob("*") if p.is_file()}
        if actual != set(plan["frozen_files"]):
            gap(result, "FROZEN_INPUTS_CHANGED", "final_acceptance", "Frozen file set changed")
    for context in state.get("contexts", []):
        snapshot.file(context["path"], "knowledge", context.get("sha256"))
    final = state.get("final")
    if sequential and final and (state.get("terminal_inconclusive")
                                or final["reference_epoch"] != state["reference_epoch"]):
        final = None
    best = (final or {}).get("selected_at_final", state.get("best"))
    baseline = snapshot.candidate(plan["baseline_path"], plan.get("baseline_sha256"))
    result["baseline"] = {**baseline, "configuration": plan.get("evaluation_settings")}
    selected = None
    if best:
        selected = (
            snapshot.candidate(best["path"], best.get("sha256"))
            if best.get("path")
            else {"fingerprint": None, "verified": False}
        )
        result["selected_candidate"] = {
            **best,
            **selected,
            "configuration": plan.get("evaluation_settings"),
        }
    rounds = state.get("rounds", [])
    if sequential:
        search_records, attempt_indexes = _sequential_search_history(state)
        completed = sum(slot["terminal"] for slot in rounds)
    else:
        search_records, attempt_indexes = rounds, {}
        completed = len(rounds)
    keep_history = not sequential and plan.get("allow_final_continuation") is True
    final_records = state.get("final_attempts", ()) if keep_history else ([final] if final else [])
    if keep_history:
        result["final_attempts"] = []
    parsed = []
    final_value = None
    final_refs = []
    final_candidate = None
    final_assessment_verified = False
    latest_final_complete = False
    latest_final_verified = False
    result["rounds"], result["metrics"], result["checks"] = [], [], []
    records = [*search_records, *final_records]
    for index, record in enumerate(records):
        is_final = index >= len(search_records)
        phase = "final" if is_final else "search"
        directory = record["path"]
        attempt_id = record["attempt_id"] if sequential else directory.rsplit("/", 1)[-1]
        # Compare cached assessment with its independently retained original.
        observation, ref = _retained_attempt(snapshot, result, record)
        # Committed state retains history when the original is lost or conflicts;
        # this fallback is never current verification.
        historical = observation if observation is not None else record
        assessment_ref = ref if observation is not None else state_ref
        pointer = f"/rounds/{index}"
        if is_final:
            pointer = (f"/final_attempts/{index - len(search_records)}" if keep_history else
                       "/final")
        elif sequential:
            pointer = f"/attempts/{attempt_indexes[attempt_id]}"
        provenance = {
            "kind": "retained_observation" if observation is not None else "cached_state",
            "artifact_ref": assessment_ref,
            "json_pointer": ("" if observation is not None else pointer) + "/assessment",
            "verification": "verified" if observation is not None else "unverified",
        }
        value = _iterative_assessment(historical, result, ref)
        if value is not None and observation is None:
            gap(
                result,
                "CACHED_ASSESSMENT_UNVERIFIED",
                ref,
                "Cached historical assessment from state.json is retained for audit; "
                "the original observation is unavailable or conflicts. Current verification "
                "is not established by this cached record.",
            )
        candidate = (
            snapshot.candidate(
                directory + "/" + plan["candidate_name"], record.get("candidate_sha256")
            )
            if record.get("candidate_sha256")
            else None
        )
        interrupted = (value or {}).get("status") == "interrupted"
        execution = historical.get("execution") or {}
        if interrupted:
            recovery = historical.get("recovery")
            evidence_refs = []
            if (isinstance(recovery, dict) and isinstance(recovery.get("path"), str)
                    and isinstance(recovery.get("sha256"), str)):
                evidence_refs.append(snapshot.file(
                    recovery["path"], "recovery", recovery["sha256"]
                ))
            else:
                gap(result, "RECOVERY_EVIDENCE_MISSING", ref, "Recovery evidence is unavailable")
        else:
            evidence_refs = [snapshot.file(
                directory + "/execution/execution.json", "execution", record.get("execution_sha256")
            )]
        for name, expected in (value or {}).get("evidence_files", {}).items():
            evidence_refs.append(snapshot.file(directory + "/" + name, "measurement", expected))
        short_check_ref = None
        if sequential and (receipt := execution.get("short_check")) and receipt.get("receipt_path"):
            short_check_ref = snapshot.file(receipt["receipt_path"], "short_check",
                                            receipt.get("receipt_sha256"))
            evidence_refs.append(short_check_ref)
        if is_final:
            latest_final_verified = observation is not None and value is not None
            latest_final_complete = (
                value is not None
                and value["status"] in ("completed", "candidate_failure")
                and execution.get("status") in ("completed", "failed")
            )
        if is_final and keep_history:
            verdict = (value or {}).get("verdict")
            result["final_attempts"].append({
                "attempt_id": attempt_id,
                "candidate_id": record.get("candidate_id"),
                "candidate_fingerprint": record.get("candidate_sha256"),
                "verdict": verdict,
                "assessment_ref": assessment_ref,
                "assessment_provenance": provenance,
                "evidence_refs": evidence_refs,
                "current": record == final and verdict in ("PASS", "FAIL"),
            })
            if record != final:
                continue
        usage_source = (record.get("observations") or {}).get("usage_source")
        usage_record = observation or {}
        if usage_source:
            usage_ref = snapshot.file(
                directory + "/agent-usage.json", "usage", usage_source.get("sha256")
            )
            if not snapshot.verified([usage_ref]):
                usage_record = {}
        parsed.append(usage_record)
        metric_start = len(result["metrics"])
        if value:
            if observation is not None:
                result["metrics"].extend(_metrics(value, plan, phase, ref))
                if sequential:
                    performance = value.get("performance") or {}
                    for row in result["metrics"][metric_start:]:
                        row.update(reference_epoch=record["reference_epoch"],
                                   parent_change=number(performance.get("parent_change")),
                                   initial_change=number(performance.get("initial_change")))
            reported = value
            probe = value.get("reference_guard")
            if (sequential and isinstance(probe, dict)
                    and isinstance(process := probe.get("process"), dict)):
                process_view = {**process, "argv": safe_argv(process.get("argv"))}
                reported = {**value, "reference_guard": {**probe, "process": process_view}}
            result["checks"].append(
                {
                    "name": "frozen_assessment",
                    "required": True,
                    "phase": phase,
                    "execution_state": value.get("status"),
                    "gate_ref": plan_ref,
                    "observation": reported,
                    "verdict": value.get("verdict"),
                    "assessment_provenance": provenance,
                    "evidence_refs": list(dict.fromkeys([assessment_ref, ref, *evidence_refs])),
                }
            )
        if is_final:
            final_value, final_refs = value, [ref, *evidence_refs]
            final_candidate = candidate
            final_assessment_verified = latest_final_verified
            result["final"] = {
                "attempt_id": attempt_id,
                "fingerprint": record.get("candidate_sha256"),
                "protocol_ref": plan_ref,
                "assessment_ref": assessment_ref,
                "assessment_provenance": provenance if value else None,
                "execution": historical.get("execution"),
                "status": (value or {}).get("status"),
                "candidate_binding": record.get("candidate_binding"),
            }
            assessment(
                result,
                value,
                assessment_ref,
                scope=plan.get("evaluation_settings", {}).get("scope"),
            )
            if value:
                result["acceptance"]["assessment_provenance"] = provenance
        else:
            best_after = record.get("best_after", {})
            result["rounds"].append(
                {
                    "round": record["round_number"] if sequential else index + 1,
                    "attempt_id": attempt_id,
                    "candidate_fingerprint": record.get("candidate_sha256"),
                    "candidate_id": record.get("candidate_id"),
                    "assessment_status": (value or {}).get("status"),
                    "record_verified": bool(observation is not None and candidate
                                            and candidate.get("verified")
                                            and snapshot.verified([ref, *evidence_refs])),
                    "hypothesis": record.get("hypothesis"),
                    "strategy": record.get("strategy"),
                    "knowledge_refs": record.get("knowledge_refs"),
                    "knowledge_selection": (
                        record["knowledge_selection"]
                        if record.get("knowledge_selection") in ("selected", "abstained")
                        else "unknown"),
                    "knowledge_attribution": (
                        "agent_declared"
                        if record.get("knowledge_selection") in ("selected", "abstained")
                        else "unknown"),
                    "change_summary": record.get("change_summary"),
                    "execution_state": "interrupted" if interrupted else execution.get("status"),
                    "execution_returncode": execution.get("returncode"),
                    "assessment_ref": assessment_ref,
                    "assessment_provenance": provenance if value else None,
                    "verdict": (value or {}).get("verdict"),
                    "reason": (value or {}).get("reason"),
                    "score": (value or {}).get("score"),
                    "metric_refs": list(range(metric_start, len(result["metrics"]))),
                    "selection_decision": (
                        "interrupted" if interrupted else "retained"
                        if (record["selected"] if sequential
                            else best_after.get("candidate_id") == record.get("candidate_id"))
                        else "not_retained"
                    ),
                    "best_candidate": best_after,
                    "best_score": best_after.get("score"),
                    **({"reference_epoch": record["reference_epoch"],
                        "short_check_ref": short_check_ref} if sequential else {}),
                }
            )
    if sequential:
        result["final_attempts"] = _sequential_final_attempts(
            snapshot, result, state, state_ref, final)
    elif not keep_history:
        for record in state.get("final_attempts", []):
            directory = record["path"]
            recovery = record["recovery"]
            result.setdefault("final_attempts", []).append({
                "attempt_id": directory.rsplit("/", 1)[-1],
                "status": "interrupted",
                "assessment_ref": snapshot.file(
                    directory + "/observation.json", "assessment", record["observation_sha256"]
                ),
                "recovery_ref": snapshot.file(recovery["path"], "recovery", recovery["sha256"]),
            })
    if pending := state.get("pending"):
        result["rounds"].append(
            {
                "round": pending.get("round_number") if sequential else
                None if pending["kind"] == "final" else len(rounds) + 1,
                "attempt_id": pending["attempt_id"] if sequential else
                pending["path"].rsplit("/", 1)[-1],
                "phase": pending["kind"],
                "candidate_fingerprint": pending.get("candidate_sha256"),
                "hypothesis": pending.get("hypothesis"),
                "change_summary": None,
                "execution_state": "pending",
                "assessment_ref": None,
                "metric_refs": [],
                "selection_decision": None,
                "best_candidate": best,
            }
        )
    terminal = state.get("state") in ("completed", "blocked")
    result["export"]["kind"] = "final" if terminal else "progress"
    result["execution"] = {
        "namespace": "inferrsi.harness.optimization",
        **({"evaluation_mode": "abba"} if keep_history else {}),
        "state": state.get("state"),
        "budget": {
            "max_seconds": plan.get("max_seconds"),
            "final_reserve_seconds": plan.get("final_reserve_seconds"),
        },
        "completed_rounds": completed,
        "round_limit": plan.get("round_limit"),
        "round_mode": plan.get("round_mode"),
        "stop_reason": state.get("stop_reason"),
        "started_at": timestamp(state.get("started_at")),
        "ended_at": timestamp(state.get("settled_at")),
    }
    if sequential:
        result["execution"].update(_reference_policy(plan, state))
    if gate := state.get("cleanup_unconfirmed"):
        result["execution"]["cleanup_unconfirmed"] = snapshot.file(
            gate["path"], "recovery", gate["recovery_sha256"]
        )
    rounds_complete = (
        completed == plan["round_limit"]
        if plan["round_mode"] == "exact"
        else 0 < completed <= plan["round_limit"] and bool(state.get("stop_reason"))
    )
    finished = rounds_complete and latest_final_complete and state.get("pending") is None
    result["completion"] = {
        "status": "completed" if finished else "incomplete",
        "reason": "Required search and independent final assessment completed"
        if finished
        else "Required rounds or independent final assessment are incomplete",
    }
    if finished and not latest_final_verified:
        result["completion"]["reason"] = (
            "Required search and independent final assessment completed according to "
            "cached state; unverified against the retained final observation"
        )
    if not final:
        reason = None
        if sequential:
            reason = (state.get("terminal_inconclusive") or state.get("reference_block_reason")
                      or ("missing_current_conditions_acceptance"
                          if state.get("requires_current_conditions_acceptance") else None))
        gap(result, "FINAL_NOT_RUN", "final_acceptance",
            reason or "Independent final evaluation is absent")
    fingerprint_bound = bool(
        selected
        and final_candidate
        and selected["verified"]
        and final_candidate["verified"]
        and selected["fingerprint"] == final_candidate["fingerprint"]
    )
    # Substitute metadata cannot override a contradictory file fingerprint.
    substitute_bound = (
        not (best or {}).get("sha256")
        and not (final or {}).get("candidate_sha256")
        and _binding(
            snapshot,
            (best or {}).get("binding"),
            (final or {}).get("candidate_binding"),
            attempt_id=(final or {}).get("path", "").rsplit("/", 1)[-1],
            protocol_digest=state["plan_digest"],
        )
    )
    bound = fingerprint_bound or substitute_bound
    if result["final"] is not None:
        result["final"]["binding"] = {
            "verified": bound,
            "kind": "fingerprint"
            if fingerprint_bound
            else "exact_revision"
            if substitute_bound
            else None,
        }
        if not bound:
            gap(
                result,
                "CANDIDATE_BINDING_UNVERIFIED",
                "final_acceptance",
                "Neither file fingerprint nor exact revision/run/config binding verifies",
            )
    references_verified = True
    if sequential and final:
        references_verified = (_sequential_final_references(
            snapshot, result, plan, state, final, attempt_indexes)
            and any(row["current"] for row in result["final_attempts"]))
        if not references_verified:
            gap(result, "REFERENCE_EVIDENCE_UNVERIFIED", "final_acceptance",
                "The recorded initial or acceptance-parent evidence could not be verified")
    current = (
        bound
        and references_verified
        and final_assessment_verified
        and snapshot.verified(frozen_refs)
        and snapshot.verified(final_refs)
        and baseline["verified"]
        and not state.get("integrity_error")
        and not any(g["code"] == "FROZEN_INPUTS_CHANGED" for g in result["gaps"])
    )
    result["acceptance"]["delivery_accepted"] = bool(
        finished and current and result["acceptance"]["verdict"] == "PASS"
    )
    optimization_speedup = None
    if best and best.get("kind") == "baseline":
        result["outcome"] = {
            "kind": "baseline_retained",
            "reason": "Controller retained the baseline",
        }
        # A final without a usable score (paired statistics unavailable) shows no speedup.
        if (finished and current and final_value.get("status") == "completed"
                and number(final_value.get("score")) is not None):
            optimization_speedup = 1.0
    elif result["acceptance"]["delivery_accepted"]:
        selection = plan.get("selection", {})
        score = number(final_value.get("score"))
        baseline_score = number(final_value.get("baseline_score", selection.get("initial_score")))
        improved = (
            score is not None
            and baseline_score is not None
            and (
                score < baseline_score
                if selection.get("direction") == "minimize"
                else score > baseline_score
            )
        )
        if improved and final_value.get("eligible", True):
            result["outcome"] = {
                "kind": "improved",
                "reason": "Selected code passed independent final",
            }
            optimization_speedup = number(final_value.get("speedup"))
            if optimization_speedup is None and selection.get("metric") == "speedup":
                optimization_speedup = score
    result["outcome"]["optimization_speedup"] = optimization_speedup
    result["usage"]["tokens"] = _usage(parsed[: len(search_records)], state_ref,
                                       "search_attempts" if sequential else "settled_search_rounds")
    if final:
        # A final caller export observes the whole session; never add it to round usage.
        result["usage"]["session_tokens"] = _usage(
            parsed[-1:], final_refs[0], "caller_session_export"
        )
        result["usage"]["session_tokens"]["coverage"] = "unknown"
    if plan.get("task_source") == "benchmark":
        from ...benchmark.summary import single

        result["benchmark_metrics"] = single(
            plan.get("report_metadata", {}).get("benchmark_metrics"),
            result["rounds"], final_value, best or {}, selection=plan.get("selection"),
            final_verified=bool(finished and current and final_value
                                and final_value.get("status") == "completed"
                                and (final_value.get("quality_passed") is True
                                     or final_value.get("verdict") == "PASS")),
            usage=result["usage"].get("session_tokens", result["usage"].get("tokens")),
        )
    start = number(state.get("started_at"))
    end = number(state.get("settled_at"))
    if end is None:
        from datetime import datetime

        end = datetime.fromisoformat(result["export"]["snapshot_at"]).timestamp()
    if start is not None and end >= start:
        result["usage"]["wall_seconds"] = {
            "value": end - start,
            "source": state_ref,
            "coverage": "complete" if terminal else "partial",
        }
