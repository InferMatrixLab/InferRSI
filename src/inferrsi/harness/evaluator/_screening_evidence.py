"""Check retained screening obligations without loading candidate admission or device probes."""

from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io

LEVEL = "multistage"


def outstanding(record):
    check = record.get("pre_check") or {}
    return (check.get("candidate_pre_check") == LEVEL
            and check.get("verdict") in ("INCONCLUSIVE", "timeout"))


def incomplete(record, assessment, *, task_checks=()):
    if not outstanding(record):
        return False
    observed = assessment.get("screening_checks", {})
    if (task_checks and assessment.get("quality_passed") is True and isinstance(observed, dict)
            and all(observed.get(name) is True for name in task_checks)):
        return False
    if assessment.get("verdict") == "FAIL":
        return (assessment.get("quality_passed") is not False and assessment.get("reason") in (
            "performance_gate_not_met", "cumulative_regression_limit_exceeded", "s4_early_stop",
        ))
    return assessment.get("status") == "completed" or assessment.get("verdict") == "PASS"


def service_incomplete(root, record, task_checks=None):
    if not outstanding(record):
        return False
    assessment = record["assessment"]
    if assessment.get("quality_passed") is True:
        try:
            if task_checks is None:
                # Public observations omit the obligations retained in the private S2 decision.
                attempt = record["attempt_id"]
                path = service_io.safe_path(root, f".private/precheck-{attempt}.json")
                audit = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
                if audit["attempt_id"] != attempt or audit["basis"] != "task_checks_pending":
                    return True
                task_checks = audit["l1_plan"]["task_checks"]
            if not task_checks:
                return incomplete(record, assessment)
            if not isinstance(task_checks, list):
                return True
            execution = record["execution"]
            directory = service_io.safe_path(root, record["path"])

            def receipt(name):
                step, = (s for s in execution["steps"] if s["id"] == name)
                path = service_io.safe_path(directory, f"execution/{name}/result.json")
                result = service_io.read(path)
                if (step["status"] != "completed" or result["status"] != "completed"
                        or result != step["result"] or result["binding"] != execution["binding"]
                        or result["binding"]["attempt_id"] != record["attempt_id"]):
                    raise ValueError("Unbound screening evidence")
                return result

            evidence = receipt("quality")
            if execution.get("s4_mode") == "matrix" and evidence.get("scorer") == "s4-v1":
                evidence = receipt("screening_checks")
            assessment = {**assessment, "screening_checks": evidence.get("screening_checks")}
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return True
    return incomplete(record, assessment, task_checks=task_checks)
