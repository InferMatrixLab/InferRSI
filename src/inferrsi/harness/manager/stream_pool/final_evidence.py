"""Public native evidence and synthetic checks for the one-round CPU rehearsal."""

import math

from ...records.stream_pool.observation import epoch
from ...records.stream_pool.receipts import content, identifier, sequence

NOTICE = "Synthetic contract data, not a hardware result"


class Conflict(ValueError):
    """An incompatible observation must survive subsequent redelivery."""


def require(condition, reason):
    if not condition:
        raise Conflict(reason)


def seconds(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "invalid_duration")
    return value


def _steps(execution):
    steps = {step["id"]: step for step in execution["steps"]}
    require(len(steps) == len(execution["steps"]), "duplicate_execution_step")
    return steps


def cleanup(execution):
    stop = _steps(execution).get("stop", {})
    receipt = stop.get("result") or {}
    return (isinstance(receipt, dict) and execution.get("cleanup_verified") is True
            and execution.get("external_cleanup_verified") is True
            and execution.get("client_cleanup_verified", True) is True
            and stop.get("status") == receipt.get("status") == "completed"
            and receipt.get("cleanup_complete") is True
            and content(receipt.get("binding")) == content(execution["binding"]))


def _passed(row):
    assessment = row["assessment"]
    return (row["execution"]["status"] == assessment["status"] == "completed"
            and content(row["execution"]["assessment"]) == content(assessment)
            and row["admission_failure"] is None
            and assessment["verdict"] == "PASS" and assessment["eligible"] is True
            and assessment["quality_passed"] is True
            and assessment["performance"]["passed"] is True)


def admission(state, source, holder):
    """Admit only the exact settled 2.2 chain and retain its unverified pool gates."""
    job, result = source["job"], source.get("result") or {}
    if state["pending"] is not None:
        return "operation_pending"
    if state["final_attempts"] != [] or state["final"] is not None:
        return "prior_final"
    if holder is None:
        return "no_holder"
    if isinstance(holder, dict):
        # The CPU adapter retains the complete submission identity. Compare all
        # fields, including the actual revision and protocol, on both reads.
        expected = {k: v for k, v in job.items()
                    if k not in ("root", "session_id", "candidate", "round_number")}
        if content(holder) != content(expected):
            return "holder_changed"
        holder = holder["operation_id"]
    if holder != job["operation_id"]:
        return "holder_changed"
    if (epoch(state) != epoch(job) or state["requires_current_conditions_acceptance"] is not False
            or state["reference_block_reason"] is not None):
        return "reference_unavailable"
    if (result.get("status") != "settled" or result["slot"] != "released"
            or result["cleanup_verified"] is not True or result["charge_pending"] is not False
            or source["conflicts"] != []):
        return "round_unresolved"
    if (result["native_selected"] is not True or state["no_candidate_selected"] is not False
            or not state["best"] or state["accepted_attempt_ids"] != [result["attempt_id"]]):
        return "no_current_candidate"
    if (state["can_finalize"] is not True or state["final_block_reason"] is not None
            or state["state"] != "active" or seconds(state["remaining_seconds"]) <= 0):
        return "final_blocked"
    gaps = result["pool_gaps"]
    if (result["promotion_allowed"] is not False or result["gaps"] != []
            or result["record_gaps"] != [] or type(result["collect_exit"]) is not int
            or result["collection"] != "observed" or result["service"] != "stopped"
            or result["collect_exit"] != 0 or result["native_cleanup_verified"] is not True
            or len(gaps) != 3 or {g["field"] for g in gaps} != {"S0", "S2", "same_window_canary"}
            or any(g["reason_kind"] != "unverified" or g["reason"] != "no_pool_evidence"
                   or g["source"] != "native_session" for g in gaps)):
        return "round_evidence_changed"
    row, best = state["latest_observation"], state["best"]
    parent = best["parent_reference_at_acceptance"]
    initial = state["initial_reference"]
    attempt = identifier(result, "attempt_id")
    if (state["evaluation_mode"] != "service_reuse" or len(state["rounds"]) != 1
            or any(sequence(state, k) != 1 for k in ("completed_rounds", "allocated_rounds",
                                                      "round_limit"))):
        return "round_mismatch"
    summary = state["rounds"][0]
    if not (row["kind"] == "round" and row["role"] == best["kind"] == "candidate"
            and row["selected"] is True and row["retry_of"] is None
            and sequence(row, "round_number") == sequence(summary, "round_number") == 1
            and row["hypothesis"] == source["hypothesis"]
            and row["diagnosis_id"] == source["diagnosis_id"]
            and summary["verdict"] == result["verdict"] == result["reported_verdict"] == "PASS"
            and attempt == summary["attempt_id"] == row["attempt_id"] == best["attempt_id"]
            == result["charge_attempt"] == source["binding"]["attempt_id"]
            and row["candidate_id"] == best["candidate_id"] == result["native_candidate_id"]
            and row["source_repo"] == best["source_repo"] == job["candidate"]
            and row["revision"] == job["revision"] == best["revision"]
            == source["binding"]["revision"]
            and row["protocol_path"] == best["protocol_path"] == "frozen/protocol"
            and identifier(source["binding"], "run_id") == result["run_id"]
            and content(source["binding"]) == content(row["execution"]["binding"])
            == content(best["binding"])
            and content(row["conditions"]) == content(state["conditions"])
            == content(source["binding"]["conditions"])
            and epoch(best) == epoch(row) == epoch(job) == epoch(parent)
            and content(best) == content(row["best_after"]) == content(state["comparison_parent"])
            and initial["attempt_id"] == source["baseline_attempt"] != attempt
            and initial["revision"] == job["baseline_revision"]
            and content(initial) == content(row["parent"]) == content(row["initial"])
            and "parent_reference_at_acceptance" not in parent
            and content({**parent, "parent_reference_at_acceptance": None}) == content(initial)
            and native_check(row, source["binding"]) == "PASS" and cleanup(row["execution"])):
        return "invalid_acceptance_chain"
    return None


def check_target(state, before):
    keys = ("session", "working_candidate", "evaluation_mode", "best", "comparison_parent",
            "accepted_attempt_ids", "initial_reference", "reference_epoch", "conditions",
            "requires_current_conditions_acceptance", "no_candidate_selected", "completed_rounds",
            "allocated_rounds", "round_limit", "reference_block_reason")
    require(all(content(state[k]) == content(before[k]) for k in keys), "target_changed")
    if "rounds" in state:
        require(content(state["rounds"]) == content(before["rounds"]), "round_history_changed")


def check_final_receipt(state, row, summary):
    assessment = row.get("assessment") or {}
    require(content(state["latest_observation"]) == content(row)
            and summary["observation"] == row["path"] + "/observation.json"
            and summary["candidate_id"] == row["candidate_id"]
            and summary["revision"] == row["revision"]
            and summary["verdict"] == assessment.get("verdict")
            and summary["reason"] == assessment.get("reason"), "inconsistent_final_history")


def check_attempt(row, record):
    target, before = record["selection"], record["before"]
    best = before["best"]
    require(row["kind"] == row["role"] == "final" and row["retry_of"] is None
            and row["hypothesis"] == record["reason"] and row["round_number"] is None
            and row["path"] == "final/attempt-" + row["attempt_id"]
            and row["candidate_id"] == best["candidate_id"]
            and row["source_repo"] == best["source_repo"]
            and epoch(row) == target["reference_epoch"]
            and content(row["conditions"]) == content(before["conditions"])
            and content(row["parent"]) == content(best["parent_reference_at_acceptance"])
            and content(row["initial"]) == content(before["initial_reference"]),
            "final_identity_mismatch")


def execution_proof(row, source):
    """Distinguish a started service from an allocated attempt or a precheck skip."""
    execution = row["execution"]
    binding = execution["binding"]
    steps = _steps(execution)
    service = steps["service"]
    require(binding["attempt_id"] == row["attempt_id"]
            and identifier(binding, "run_id") != source["run_id"]
            and identifier(binding, "service_id") != source["service_id"]
            and sequence(service, "pid") and seconds(service["started_at"]) > 0
            and service["status"] in ("completed", "failed")
            and seconds(execution["elapsed_seconds"]) == seconds(row["elapsed_seconds"]),
            "execution_unconfirmed")
    return binding


def _measurement_complete(execution, steps):
    """Cross-check the single sample in the CPU exercise against the service receipt."""
    scenario, = steps["measure-001"]["result"]["scenarios"].values()
    measurements = execution["measurements"]
    metric, = measurements["values"]
    value = seconds(scenario["seconds"])
    quality = steps["quality"]["result"]
    return (sequence(scenario, "requests") == sequence(scenario, "successes")
            and content(measurements["values"][metric]) == content(value)
            and content(measurements["samples"]) == content({metric: [value]})
            and sequence(quality, "samples") > 0
            and all(identifier(quality, key) for key in ("dataset", "scorer", "unit"))
            and type(quality["quality"]) in (int, float)
            and content(quality["quality"]) == content(execution["quality_score"]))


def native_check(row, source):
    execution = row["execution"]
    steps, binding = _steps(execution), execution["binding"]
    if (row["revision"] != binding["revision"]
            or content(binding["conditions"]) != content(source["conditions"])
            or content(binding["effective_config"]) != content(source["effective_config"])):
        return "INCONCLUSIVE"
    assessment = row.get("assessment") or {}
    if content(execution.get("assessment")) != content(assessment):
        return "INCONCLUSIVE"
    if assessment.get("verdict") == "FAIL":
        return "FAIL"
    service = steps["service"]
    ready = steps["ready"]["result"]
    precheck = steps["precheck"]
    if (precheck["status"] != "completed" or precheck["result"]["status"] != "completed"
            or precheck["result"]["passed"] is not True
            or type(service.get("returncode")) is not int or service["returncode"] != 0
            or service["status"] != "completed"
            or ready["ready"] is not True or ready["loaded_revision"] != binding["revision"]
            or sequence(ready, "owner_pid") != sequence(service, "pid")
            or not _passed(row) or not _measurement_complete(execution, steps)):
        return "INCONCLUSIVE"
    for name in ("ready", "measure-001", "quality"):
        step = steps[name]
        if (step["status"] != "completed" or step["result"]["status"] != "completed"
                or content(step["result"]["observed_config"]) != content(ready["observed_config"])
                or content(step["result"]["binding"]) != content(binding)):
            return "INCONCLUSIVE"
    return "PASS"
