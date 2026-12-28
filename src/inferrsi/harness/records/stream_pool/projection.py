"""Version-one audit fields. The index retains native decisions but cannot promote a candidate."""

from __future__ import annotations

from pathlib import Path

from .. import service_io
from .observation import gap
from .receipts import content


def fields(record: dict, *names: str) -> dict:
    """Preserve absent fields as absent, including optional evidence in older service records."""
    return {name: record[name] for name in names if name in record}


def reference(record: dict | None) -> dict | None:
    if record is None:
        return None
    return fields(record, "kind", "attempt_id", "candidate_id", "revision", "reference_epoch",
                  "protocol_path", "conditions", "measurements", "quality_score")


def _execution(execution: dict) -> dict:
    projected = fields(
        execution, "status", "qualification", "binding", "measurements", "cleanup_verified",
        "quality_score", "external_cleanup_verified", "client_cleanup_verified",
    )
    if isinstance(execution.get("checkpoint"), dict):
        projected["checkpoint"] = {
            "measurement_results": execution["checkpoint"].get("measurement_results")
        }
    if "steps" in execution:
        projected["steps"] = [
            fields(step, "id", "status", "reason", "result", "owner_path", "cleanup_verified")
            for step in execution["steps"]
        ]
    return projected


def _required(record: dict, types: dict, prefix: str, source: str, gaps: list) -> None:
    """Keep unavailable observations distinct from negative findings in the v1 projection."""
    for name, expected in types.items():
        if name not in record:
            record[name] = None
            gaps.append(gap(prefix + name, "missing", "missing_field", source))
        elif record[name] is None:
            gaps.append(gap(prefix + name, "unverified", "unknown_value", source))
        elif type(record[name]) is not expected:
            gaps.append(gap(prefix + name, "invalid", "unexpected_type", source))


def classify(row: dict, *, unrun: bool) -> str:
    if unrun:
        return "unrun"
    if row["kind"] == "refresh":
        return "stage_refresh" if row.get("switch_target") else "refresh"
    if row["kind"] != "round":
        return row["kind"]
    if row["assessment"].get("reason") in (
        "performance_reference_refreshed", "references_refreshed_not_candidate_acceptance",
    ):
        return "reference_measurement"
    if row["execution"].get("qualification") == "search_only":
        return "search_only"
    return "round"


def _receipt(root: Path, path: str, field: str, gaps: list) -> dict | None:
    try:
        target = service_io.safe_path(root, path)
        if not target.is_file():
            gaps.append(gap(field, "missing", "missing_receipt", path))
            return None
        return service_io.read(target)
    except ValueError:
        gaps.append(gap(field, "invalid", "invalid_receipt", path))
    except OSError:
        gaps.append(gap(field, "unverified", "unreadable_receipt", path))
    return None


def _check_steps(
    root: Path, row: dict, sampling: dict, gaps: list, *, check_measurements: bool,
) -> None:
    """Locate the precise missing receipt even when native verification gives a group reason."""
    execution = row["execution"]
    steps = {step["id"]: step for step in execution.get("steps", [])}
    if len(steps) != len(execution.get("steps", [])):
        gaps.append(gap("steps", "conflict", "duplicate_step", row["path"]))
    passing = row["assessment"].get("verdict") == "PASS"

    def check(name: str) -> None:
        step = steps.get(name, {})
        retained = step.get("result")
        path = f"{row['path']}/execution/{name}/result.json"
        receipt = _receipt(root, path, name, gaps)
        if retained is None:
            gaps.append(gap(name, "missing", "missing_step_receipt", row["path"]))
        elif receipt is not None and content(receipt) != content(retained):
            gaps.append(gap(name, "mismatch", "step_receipt_mismatch", row["path"]))
        elif passing and (step.get("status") != "completed"
                          or retained.get("status") != "completed"
                          or (name == "precheck" and retained.get("passed") is not True)):
            gaps.append(gap(name, "mismatch", "step_did_not_pass", row["path"]))

    # A rejected precheck terminates execution before any measurement is expected.
    if (check_measurements or row["assessment"].get("reason") == "functional_check_rejected"
            or ("precheck" in steps and steps["precheck"].get("status") != "skipped")):
        check("precheck")
    if not check_measurements:
        return
    count, warmups = sampling["repetitions"], sampling["warmups"]
    if count + warmups > len(steps):
        gaps.append(gap("steps", "missing", "insufficient_measurement_steps", row["path"]))
        return
    expected = [f"measure-{i + 1:03d}" for i in range(count)]
    check("ready")
    for i in range(warmups):
        check(f"warmup-{i + 1:03d}")
    for name in expected:
        check(name)
    if passing or steps.get("quality", {}).get("status") == "completed":
        check("quality")
    measurements = execution.get("measurements") or {}
    samples = measurements.get("samples")
    values = measurements.get("values")
    if not isinstance(values, dict) or not values:
        gaps.append(gap("measurements.values", "missing", "missing_aggregates", row["path"]))
    if (not isinstance(samples, dict) or not samples or not isinstance(values, dict)
            or samples.keys() != values.keys()
            or any(not isinstance(series, list) or len(series) != count
                   for series in samples.values())):
        gaps.append(gap("measurements.samples", "missing", "incomplete_samples", row["path"]))
    if isinstance(execution.get("checkpoint"), dict):
        checkpoint = execution["checkpoint"]
        paths = [f"{row['path']}/execution/{name}/result.json" for name in expected]
        if "measurement_results" not in checkpoint:
            gaps.append(gap("checkpoint.measurement_results", "missing",
                            "missing_field", row["path"]))
        elif paths != checkpoint["measurement_results"]:
            gaps.append(gap("checkpoint", "mismatch", "measurement_references", row["path"]))
        for name in ("binding", "measurements", "quality_score"):
            if name in checkpoint and content(checkpoint[name]) != content(execution.get(name)):
                gaps.append(gap(f"checkpoint.{name}", "mismatch",
                                "checkpoint_conflict", row["path"]))


def _cleanup(root: Path, row: dict, state: dict, gaps: list, *, unrun: bool) -> dict:
    execution = row.get("execution") or {}
    cleanup: dict = {
        "inspections": [
            fields(event, "stage", "path", "attempt_id")
            for event in state.get("recovery_events", [])
            if event["kind"] == "cleanup_inspection" and event["attempt_id"] == row["attempt_id"]
        ],
    }
    steps = {step["id"]: step for step in execution.get("steps", [])}
    service = steps.get("service", {})
    if (unrun or execution.get("status") == "not_started" or service.get("status") == "skipped"
            or service.get("launch_status") == "not_spawned"):
        cleanup["service"] = "not_performed"
        if not unrun and row["assessment"].get("verdict") == "PASS":
            gaps.append(gap("service", "mismatch", "service_not_started", row["path"]))
        return cleanup
    if not service and (row["kind"] == "refresh" or row["assessment"].get("verdict") != "PASS"):
        return cleanup
    if row["assessment"].get("verdict") == "PASS":
        result = service.get("result", {})
        if (service.get("status") != "completed" or not isinstance(result, dict)
                or ("result" in service and result.get("status") != "completed")):
            gaps.append(gap("service", "mismatch", "service_not_completed", row["path"]))
    if service.get("owner_path") != "service/owner.json":
        gaps.append(gap("cleanup", "unverified", "unverified_service_owner", row["path"]))
        return cleanup
    binding = execution.get("binding") or {}
    path = f"{row['path']}/service/owner.json"
    cleanup["domain_empty"] = None
    owner = _receipt(root, path, "cleanup", gaps)
    if owner is not None:
        if not binding or content(fields(owner, *binding)) != content(binding):
            gaps.append(gap("cleanup", "mismatch", "owner_binding_mismatch", path))
        else:
            cleanup["domain_empty"] = owner.get("domain_empty")
            if owner.get("domain_empty") is not True:
                gaps.append(gap("cleanup", "unverified", "domain_not_empty", path))
    path = f"{row['path']}/execution/stop/result.json"
    stop = _receipt(root, path, "cleanup", gaps)
    if stop is not None:
        step = steps.get("stop", {})
        if (content(stop.get("binding")) != content(binding)
                or content(step.get("result")) != content(stop)):
            gaps.append(gap("cleanup", "mismatch", "stop_receipt_mismatch", path))
        elif step.get("status") != "completed" or stop.get("status") != "completed":
            gaps.append(gap("cleanup", "mismatch", "stop_not_completed", path))
        elif stop.get("cleanup_complete") is not True:
            gaps.append(gap("cleanup", "unverified", "stop_unconfirmed", path))
    return cleanup


def project(root: Path, plan: dict, state: dict, row: dict, *, unrun: bool) -> dict:
    """Extract a bounded set of service facts without copying commands, logs or model inputs."""
    kind = classify(row, unrun=unrun)
    result = fields(
        row, "attempt_id", "kind", "role", "path", "candidate_id", "revision", "reference_epoch",
        "conditions", "protocol_path", "round_number", "selected", "assessment",
        "assessment_before_settlement", "switch_target",
    )
    result.update(
        category=kind, parent=reference(row.get("parent")), initial=reference(row.get("initial")),
        current_epoch=(row["reference_epoch"] == state["reference_epoch"]
                       if "reference_epoch" in row else None),
        in_acceptance_list=row["attempt_id"] in state["accepted_attempt_ids"],
        current_best=row["attempt_id"] == (state.get("best") or {}).get("attempt_id"),
        gaps=[],
    )
    gaps = result["gaps"]
    if row.get("revision") is None:
        result["revision"] = None
        gaps.append(gap("revision", "missing", "no_evaluated_revision", row["path"]))
    if kind == "round":
        _required(result, {"round_number": int, "selected": bool, "reference_epoch": int},
                  "", row["path"], gaps)
        result["assessment"] = dict(row["assessment"])
        required = {"status": str, "verdict": str, "reason": str, "eligible": bool}
        if row["assessment"].get("verdict") == "PASS":
            required.update(quality_passed=bool, performance=dict)
        _required(result["assessment"], required, "assessment.", row["path"], gaps)
    if not unrun and isinstance(row.get("execution"), dict):
        execution = row["execution"]
        result["execution"] = _execution(execution)
        if kind not in ("refresh", "stage_refresh"):
            required = {"status": str, "cleanup_verified": bool}
            if "qualification" in execution:
                required["qualification"] = str
            if kind == "round" and row["assessment"].get("verdict") == "PASS":
                required["external_cleanup_verified"] = bool
            if "client_cleanup_verified" in execution:
                required["client_cleanup_verified"] = bool
            _required(result["execution"], required, "execution.", row["path"], gaps)
        sampling = plan["evaluation_settings"]["sampling"]
        if kind in ("round", "baseline", "final"):
            result["sampling"] = sampling["candidate" if kind == "round" else kind]
            # Precheck receipts belong to the execution, independently of candidate eligibility.
            check_measurements = kind == "round" and (
                row["assessment"].get("verdict") == "PASS" or bool(execution.get("measurements"))
            )
            review = sampling.get("mixed_review")
            adaptive = plan.get("baseline_rule") and sampling.get("adaptive") and kind != "baseline"
            if (adaptive or review and review["policy"].get("ci_half_width_pct") is not None) and (
                check_measurements or execution.get("measurements")
            ):
                field = "measurements" if adaptive else "mixed_review"
                measurements = execution.get(field) or {}
                ci = measurements.get("median_ci", {})
                early = measurements.get("early_rejection", {})
                rejected = (kind == "round" and sampling.get("early_reject") is True
                            and row["assessment"]["verdict"] == "FAIL" and not ci
                            and early.get("n") == 3)
                count = 3 if rejected else ci.get("n")
                if (not (rejected or ci.get("converged") is True) or type(count) is not int
                        or not 0 < count <= result["sampling"]["repetitions"]):
                    gaps.append(gap(f"{field}.median_ci", "invalid", "invalid_window",
                                    row["path"]))
                else:
                    result["sampling"] = {**result["sampling"], "repetitions": count}
            _check_steps(root, row, result["sampling"], gaps, check_measurements=check_measurements)
            if check_measurements:
                measurements = dict(execution.get("measurements") or {})
                measurements.setdefault("samples", None)
                measurements.setdefault("values", None)
                result["execution"]["measurements"] = measurements
        elif kind == "search" and row.get("role") in sampling:
            result["sampling"] = sampling[row["role"]]
        if kind in ("refresh", "stage_refresh"):
            # A refresh owns its child runs. None constitutes a separate candidate attempt.
            if "references" in execution:
                result["execution"]["references"] = [
                    reference(ref) for ref in execution["references"]
                ]
            if "runs" in execution:
                result["execution"]["runs"] = [
                    {**_execution(run), **fields(run, "assessment")} for run in execution["runs"]
                ]
    result["cleanup"] = _cleanup(root, row, state, gaps, unrun=unrun)
    return result
