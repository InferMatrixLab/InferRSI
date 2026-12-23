"""Read-only offline replay for retained project attempts and v1 delivery bundles."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from ..executor import candidates
from ..executor._ordinary import inspect_short_reference_check, validate_frozen_files
from ..records import service_io
from ..records.artifact_primitives import digest, sha256
from ..records.evidence import bounded_record_bytes
from .project import assess_project, assess_project_baseline, assess_project_sequential
from .reference_guard import REFERENCE_CHECK_UNAVAILABLE

_DELIVERY_SCHEMA_ID = "inferrsi.campaign-delivery"
_DELIVERY_INDEX_ID = "inferrsi.delivery-artifacts"
_DELIVERY_FIELDS = frozenset({
    "schema_id",
    "schema_version",
    "export",
    "campaign",
    "sources",
    "execution",
    "completion",
    "outcome",
    "baseline",
    "selected_candidate",
    "final",
    "acceptance",
    "metrics",
    "checks",
    "rounds",
    "usage",
    "gaps",
    "artifacts_ref",
})
_REQUIRED_BUNDLE_FILES = frozenset({"report.md", "report.html", "campaign-result.json"})
_OUTPUT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RESERVED_NAMES = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.IGNORECASE)
_RECOVERY_LIMIT = 1024 * 1024
_STATIC_ALLOW = frozenset({"clear", "no_change", "warning", "timeout"})
_STATIC_STOPPED = frozenset({"session_ended", "cancelled", "input_changed", "version_changed"})
_PRE_CHECK_UNRUN_VERDICTS = frozenset({"PASS", "INCONCLUSIVE", "timeout"})


def _refuse_attempt(reason: str, attempt_path: object) -> dict:
    return {
        "status": "refused",
        "reason": reason,
        "attempt_path": attempt_path if isinstance(attempt_path, str) else None,
    }


def _read_regular_bytes(root: Path, relative: str) -> bytes:
    path = service_io.safe_path(root, relative)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Missing or symbolic retained file: {relative}")
    return path.read_bytes()


def _read_json_object(root: Path, relative: str) -> tuple[dict, bytes]:
    raw = _read_regular_bytes(root, relative)
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid retained JSON in {relative}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {relative}")
    return value, raw


def _verify_file_digest(root: Path, relative: str, expected: object) -> Path:
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"Missing expected digest for {relative}")
    path = service_io.safe_path(root, relative)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Retained evidence missing or symbolic: {relative}")
    if sha256(path) != expected:
        raise ValueError(f"Retained evidence changed: {relative}")
    return path


def _verify_recovery_reference(root: Path, reference: object, attempt_path: str) -> None:
    if not isinstance(reference, dict):
        raise ValueError("Retained recovery reference is missing")
    relative = reference.get("path")
    expected = reference.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected, str):
        raise ValueError("Retained recovery reference is invalid")
    service_io.safe_path(root, relative)
    raw, _ = bounded_record_bytes(root, relative, _RECOVERY_LIMIT)
    if raw is None or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Retained recovery record changed")
    try:
        record = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid retained recovery JSON") from exc
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != 1
        or record.get("session") != root.name
        or record.get("attempt") != attempt_path
    ):
        raise ValueError("Retained recovery record belongs to another attempt")


def _load_project_control(root: Path) -> tuple[dict, dict, bool]:
    plan, _ = _read_json_object(root, "plan.json")
    state, _ = _read_json_object(root, "state.json")
    manifest, _ = _read_json_object(root, "campaign.json")
    if state.get("integrity_error"):
        raise ValueError(str(state["integrity_error"]))
    if plan.get("schema_version") == 4:
        comparison = plan.get("comparison")
        if (
            state.get("schema_version") != 3
            or plan.get("task_source") != "project"
            or "evaluation_mode" in plan
            or not isinstance(comparison, dict)
            or comparison.get("protocol") != "reference_then_candidate"
            or not isinstance(comparison.get("reference_guard"), dict)
            or plan.get("service_lifetime") != {"scope": "task_protocol"}
            or manifest.get("managed_optimization") is not True
            or manifest.get("campaign_id") != root.name
            or manifest.get("comparison") != comparison
            or manifest.get("service_lifetime") != plan["service_lifetime"]
            or digest(plan) != state.get("plan_digest")
            or manifest.get("plan_digest") != state.get("plan_digest")
        ):
            raise ValueError("Incompatible or changed frozen sequential project records")
        return plan, state, True
    if "service_lifetime" in plan and not isinstance(plan["service_lifetime"], dict):
        raise ValueError("Invalid service_lifetime policy")
    uses_service = service_io.is_service_record(plan) or service_io.is_service_record(manifest)
    if uses_service or plan.get("task_source") != "project":
        raise ValueError("Unsupported session type for project attempt replay")
    if plan.get("schema_version") not in (1, 2) or state.get("schema_version") != 1:
        raise ValueError("Unsupported optimization session schema")
    if digest(plan) != state.get("plan_digest"):
        raise ValueError("Frozen optimization plan changed")
    if manifest.get("plan_digest") != state.get("plan_digest"):
        raise ValueError("Campaign and optimization plan disagree")
    return plan, state, False


def _validate_frozen_inputs(root: Path, plan: dict) -> None:
    frozen = service_io.safe_path(root, "frozen")
    if not frozen.is_dir():
        raise ValueError("Frozen task resources missing")
    validate_frozen_files(frozen, plan["frozen_files"])
    baseline = service_io.safe_path(root, plan["baseline_path"])
    if candidates.identity(baseline) != plan["baseline_sha256"]:
        raise ValueError("Frozen baseline changed")


def _find_attempt(state: dict, attempt_path: str, *, sequential: bool) -> tuple[dict, bool]:
    matches: list[tuple[dict, bool]] = []
    for unrun in state.get("unrun_attempts", ()):
        if isinstance(unrun, dict) and unrun.get("path") == attempt_path:
            matches.append((unrun, True))
    if sequential:
        records = state.get("attempts", ())
    else:
        finals = list(state.get("final_attempts", ()))
        if state.get("final") is not None and state["final"] not in finals:
            finals.append(state["final"])
        records = [*state.get("rounds", ()), *finals]
    for record in records:
        if isinstance(record, dict) and record.get("path") == attempt_path:
            matches.append((record, False))
    if not matches:
        raise ValueError(f"Unknown attempt path: {attempt_path}")
    if len(matches) > 1:
        raise ValueError(f"Duplicate attempt path in session state: {attempt_path}")
    return matches[0]


def _verify_attempt_integrity(
    root: Path,
    directory: Path,
    plan: dict,
    record: dict,
    attempt_path: str,
    *,
    sequential: bool,
    is_unrun: bool,
) -> tuple[dict, dict | None]:
    obs_raw = _read_regular_bytes(root, f"{attempt_path}/observation.json")
    if hashlib.sha256(obs_raw).hexdigest() != record.get("observation_sha256"):
        raise ValueError("Retained assessment record changed")
    try:
        observation = json.loads(obs_raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid retained observation JSON") from exc
    if not isinstance(observation, dict) or observation != {
        key: item for key, item in record.items() if key != "observation_sha256"
    }:
        raise ValueError("Attempt differs from the retained observation")

    recorded = record.get("assessment")
    if not isinstance(recorded, dict):
        raise ValueError("Retained assessment is malformed")

    candidate_path = service_io.safe_path(directory, plan["candidate_name"])
    if candidates.identity(candidate_path) != record.get("candidate_sha256"):
        raise ValueError("Retained round candidate changed")
    if sequential and record.get("parent_sha256") is not None:
        parent_path = service_io.safe_path(directory, "parent")
        if candidates.identity(parent_path) != record["parent_sha256"]:
            raise ValueError("Retained project snapshot changed")

    if not sequential and (
        record.get("mechanism") is not None or record.get("mechanism_sha256") is not None
    ):
        bound = record.get("mechanism_sha256")
        mechanism_doc, _ = _read_json_object(directory, "mechanism.json")
        if (
            not isinstance(bound, str)
            or digest(record.get("mechanism")) != bound
            or digest(mechanism_doc) != bound
        ):
            raise ValueError("Declared mechanism changed")

    execution = record.get("execution")
    if is_unrun:
        if (
            execution is not None
            or observation.get("execution") is not None
            or record.get("execution_sha256") is not None
        ):
            raise ValueError("Unrun attempt has unexpected execution evidence")
        if not (
            isinstance(record.get("static_check"), dict)
            or isinstance(record.get("pre_check"), dict)
        ):
            raise ValueError("Unrun attempt is missing static or pre-check evidence")
    elif execution is None:
        if recorded.get("status") == "interrupted":
            if (
                observation.get("execution") is not None
                or record.get("execution_sha256") is not None
                or observation.get("recovery") != record.get("recovery")
            ):
                raise ValueError("Interrupted attempt differs from its retained observation")
            if not sequential or record.get("recovery") is not None:
                _verify_recovery_reference(root, record.get("recovery"), attempt_path)
        elif record.get("static_check") is not None or record.get("pre_check") is not None:
            if (
                observation.get("execution") is not None
                or record.get("execution_sha256") is not None
            ):
                raise ValueError("Static-only attempt has unexpected execution evidence")
            if not (
                isinstance(record.get("static_check"), dict)
                or isinstance(record.get("pre_check"), dict)
            ):
                raise ValueError("Static-only attempt check record is malformed")
        else:
            raise ValueError("Retained execution record is missing")
    else:
        if not isinstance(execution, dict):
            raise ValueError("Retained execution record is malformed")
        exec_doc, exec_raw = _read_json_object(directory, "execution/execution.json")
        if hashlib.sha256(exec_raw).hexdigest() != record.get("execution_sha256"):
            raise ValueError("Retained execution record changed")
        if exec_doc != execution:
            raise ValueError("Retained execution record differs from state")
        steps = execution.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, dict):
                    raise ValueError("Retained execution step is malformed")
                if isinstance(step.get("id"), str) and step["id"]:
                    service_io.safe_path(directory, f"execution/{step['id']}/result.json")

    if sequential and record.get("recovery") is not None and execution is not None:
        _verify_recovery_reference(root, record["recovery"], attempt_path)

    observations = record.get("observations")
    if not isinstance(observations, dict):
        raise ValueError("Retained observations block is malformed")
    if source := observations.get("usage_source"):
        if not isinstance(source, dict):
            raise ValueError("Retained usage source metadata is malformed")
        _verify_file_digest(directory, "agent-usage.json", source.get("sha256"))

    evidence_files = recorded.get("evidence_files")
    if evidence_files is not None:
        if not isinstance(evidence_files, dict):
            raise ValueError("Retained evidence file map is malformed")
        for name, expected in evidence_files.items():
            if not isinstance(name, str):
                raise ValueError("Retained evidence file name must be a string")
            _verify_file_digest(directory, name, expected)

    if sequential and plan["comparison"]["reference_guard"].get("short_check") is not None:
        service_io.safe_path(directory, "execution/short-check/result.json")

    return recorded, execution


def _sequential_inconclusive(reason: str, *, status: str = "infrastructure_failure") -> dict:
    return {
        "status": status,
        "verdict": "INCONCLUSIVE",
        "reason": reason,
        "score": None,
        "quality_passed": None,
        "evidence_files": {},
    }


def _replay_sequential_assessment(
    root: Path, directory: Path, plan: dict, record: dict, execution: dict | None,
) -> dict:
    if execution is None:
        return _sequential_inconclusive(
            "interrupted_execution_requires_full_retry", status="interrupted",
        )
    guard_reason = record.get("reference_block_reason")
    check = plan["comparison"]["reference_guard"].get("short_check")
    probe = None
    if not guard_reason and check is not None:
        recorded_probe = execution.get("short_check")
        if recorded_probe is not None:
            probe = inspect_short_reference_check(
                root, directory, check, recorded_probe, anchor=record.get("short_check_anchor"),
            )
        guard_reason = (
            probe["reason"]
            if probe is not None and probe == recorded_probe
            else REFERENCE_CHECK_UNAVAILABLE
        )
    kind = record["kind"]
    if guard_reason:
        result = _sequential_inconclusive(guard_reason)
    elif kind in ("baseline", "refresh"):
        result = assess_project_baseline(directory, plan["evaluation_settings"], execution)
        if result["verdict"] == "PASS" and record.get("parent_sha256") is not None:
            parent = assess_project_baseline(
                directory, plan["evaluation_settings"], execution,
                side="candidate", prefix="parent-",
            )
            verdict = "PASS" if parent["verdict"] == "PASS" else "INCONCLUSIVE"
            result.update(verdict=verdict, reason=parent["reason"], parent_assessment=parent)
            result["evidence_files"].update(parent["evidence_files"])
    elif kind in ("round", "final"):
        settings = plan["evaluation_settings"]
        result = assess_project_sequential(
            directory,
            settings,
            execution,
            parent_value=record["parent"]["score"] if record.get("parent") else None,
            initial_value=record["initial"]["score"],
            cumulative_regression_limit=settings["cumulative_regression_limit"],
            final_target=plan.get("performance_target") if kind == "final" else None,
        )
    else:
        raise ValueError(f"Unsupported sequential attempt kind: {kind}")
    if probe is not None:
        result["reference_guard"] = probe
        if probe["receipt_sha256"] is not None:
            result["evidence_files"]["execution/short-check/result.json"] = probe["receipt_sha256"]
    return result


def _ordinary_failure(error_type: str, message: str) -> dict:
    return {
        "status": "infrastructure_failure",
        "score": None,
        "verdict": "INCONCLUSIVE",
        "reason": f"{error_type}: {message}",
    }


def _replay_ordinary_assessment(
    root: Path, directory: Path, plan: dict, record: dict, execution: dict | None,
) -> dict:
    if execution is None:
        return {
            "status": "interrupted",
            "verdict": "INCONCLUSIVE",
            "score": None,
            "reason": "Coordinator stopped before retaining an execution receipt",
        }
    if execution.get("coordinator_error"):
        error_type = execution.get("coordinator_error_type") or "ValueError"
        return _ordinary_failure(error_type, str(execution["coordinator_error"]))
    if (
        execution.get("status") not in ("completed", "failed")
        or type(execution.get("returncode")) is not int
        or execution["returncode"] < 0
    ):
        return _ordinary_failure(
            "ValueError",
            "Execution did not finish normally; candidate result cannot resume search",
        )
    is_final = directory.parent == root / "final"
    final_target = plan.get("performance_target") if is_final else None
    replayed = assess_project(
        directory,
        plan["evaluation_settings"],
        execution,
        mechanism=record.get("mechanism"),
        final_target=final_target,
    )
    if not isinstance(replayed, dict) or replayed.get("status") not in (
        "completed", "candidate_failure", "infrastructure_failure",
    ):
        raise ValueError("Unknown task assessment status")
    score = replayed.get("score")
    if replayed["status"] == "completed":
        if execution["status"] != "completed" or execution["returncode"] != 0:
            return _ordinary_failure(
                "ValueError", "Completed assessment requires successful execution",
            )
        scoreless = (
            score is None
            and replayed.get("eligible") is False
            and plan["evaluation_settings"].get("decision") == "paired"
        )
        if not scoreless and (
            type(score) not in (int, float) or not math.isfinite(score) or score <= 0
        ):
            return _ordinary_failure(
                "ValueError", "Completed assessment requires a finite positive score",
            )
    replayed["score"] = score if replayed["status"] == "completed" else None
    return replayed


def _replay_unrun_assessment(record: dict, recorded: dict) -> dict:
    budget = "Stage" if "evaluation_deadline" in record else "Search"
    deadline_reason = f"{budget} deadline reached before runtime evaluation"
    if "pre_check" in record:
        check = record["pre_check"]
        if not isinstance(check, dict):
            raise ValueError("Unrun attempt pre-check record is malformed")
        feedback = check.get("feedback")
        verdict = check.get("verdict")
        if (
            not isinstance(feedback, str)
            or not feedback
            or verdict not in _PRE_CHECK_UNRUN_VERDICTS
        ):
            raise ValueError("Unrun attempt pre-check verdict is invalid")
        if "allow_downstream" in check:
            if type(check["allow_downstream"]) is not bool:
                raise ValueError("Unrun attempt pre-check allow_downstream must be a boolean")
            expected_reasons = {deadline_reason if check["allow_downstream"] else feedback}
        elif verdict == "PASS":
            expected_reasons = {deadline_reason}
        else:
            expected_reasons = {feedback, deadline_reason}
    else:
        check = record.get("static_check")
        if not isinstance(check, dict):
            raise ValueError("Unrun attempt static check record is malformed")
        feedback = check.get("feedback")
        status = check.get("status")
        if not isinstance(feedback, str) or not feedback:
            raise ValueError("Unrun attempt static check feedback is invalid")
        if status in _STATIC_ALLOW:
            expected_reasons = {deadline_reason}
        elif status in _STATIC_STOPPED:
            expected_reasons = {feedback}
        else:
            raise ValueError("Unrun attempt static check status is invalid")
    reason = recorded.get("reason")
    if reason not in expected_reasons:
        raise ValueError("Unrun attempt reason differs from pre-check record")
    return {"status": "not_started", "score": None, "reason": reason}


def _replay_static_rejection_assessment(record: dict, *, sequential: bool) -> dict:
    if "pre_check" in record:
        check = record["pre_check"]
        if not isinstance(check, dict) or check.get("verdict") != "FAIL":
            raise ValueError("Static-only attempt lacks a failing pre-check verdict")
        feedback = check.get("feedback")
    else:
        check = record.get("static_check")
        if not isinstance(check, dict) or check.get("status") != "rejected":
            raise ValueError("Static-only attempt lacks a rejected static check")
        feedback = check.get("feedback")
    if not isinstance(feedback, str) or not feedback:
        raise ValueError("Static-only rejection feedback is missing")
    if sequential:
        return {
            "status": "candidate_failure",
            "verdict": "FAIL",
            "reason": feedback,
            "score": None,
            "quality_passed": None,
            "evidence_files": {},
        }
    return {
        "status": "candidate_failure",
        "score": None,
        "verdict": "FAIL",
        "reason": feedback,
    }


def replay_project_attempt_evidence(session_root: Path, attempt_path: str) -> dict:
    """Replay one retained ordinary or sequential project attempt offline without writes."""
    # The static scanner also imports the evaluator package in every fresh worker.
    from . import _screening

    try:
        root = Path(session_root)
        if root.is_symlink() or not root.is_dir():
            return _refuse_attempt("Session directory missing or symbolic", attempt_path)
        root = root.resolve()
        if (
            not isinstance(attempt_path, str)
            or not attempt_path
            or PurePosixPath(attempt_path).as_posix() != attempt_path
            or attempt_path == "."
        ):
            return _refuse_attempt("Invalid attempt path", attempt_path)
        directory = service_io.safe_path(root, attempt_path)
        if not directory.is_dir():
            return _refuse_attempt("Attempt directory missing", attempt_path)
        plan, state, sequential = _load_project_control(root)
        _validate_frozen_inputs(root, plan)
        if not sequential:
            best = state.get("best")
            if not isinstance(best, dict):
                raise ValueError("Selected candidate record is malformed")
            best_path = service_io.safe_path(root, best["path"])
            if candidates.identity(best_path) != best.get("sha256"):
                raise ValueError("Selected candidate changed")
        record, is_unrun = _find_attempt(state, attempt_path, sequential=sequential)
        recorded, execution = _verify_attempt_integrity(
            root,
            directory,
            plan,
            record,
            attempt_path,
            sequential=sequential,
            is_unrun=is_unrun,
        )
        task_checks = ()
        if plan.get("candidate_pre_check") == _screening.LEVEL and record["kind"] == "round":
            from .screening_replay import replay_screening_attempt_evidence

            check = replay_screening_attempt_evidence(root, attempt_path)
            if check["status"] != "verified":
                raise ValueError("Project screening evidence could not be verified")
            if check["basis"] == "task_checks_pending":
                task_checks = check["l1_plan"]["task_checks"]
        if is_unrun:
            replayed = _replay_unrun_assessment(record, recorded)
            replayed_verdict = "INCONCLUSIVE"
        elif execution is None and recorded.get("status") != "interrupted":
            replayed = _replay_static_rejection_assessment(record, sequential=sequential)
            replayed_verdict = replayed.get("verdict")
        else:
            replayed = (
                _replay_sequential_assessment(root, directory, plan, record, execution)
                if sequential
                else _replay_ordinary_assessment(root, directory, plan, record, execution)
            )
            replayed = _screening.finalize(record, replayed, sequential=sequential,
                                           task_checks=task_checks)
            replayed_verdict = replayed.get("verdict")
    except (
        OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError,
        RecursionError, MemoryError,
    ) as exc:
        return _refuse_attempt(str(exc), attempt_path)

    if replayed_verdict not in ("PASS", "FAIL", "INCONCLUSIVE"):
        return _refuse_attempt("Replayed assessment produced an invalid verdict", attempt_path)
    if replayed != recorded:
        return _refuse_attempt("Recorded assessment differs from replayed evidence", attempt_path)
    return {
        "status": "verified",
        "schema_version": plan["schema_version"],
        "mode": "sequential" if sequential else "ordinary",
        "kind": record["kind"],
        "attempt_path": attempt_path,
        "verdict": replayed_verdict,
        "reason": replayed["reason"],
        "assessment_status": replayed["status"],
        "score": replayed.get("score"),
        "assessment": replayed,
        "recorded_verdict": recorded.get("verdict"),
        "recorded_reason": recorded.get("reason"),
        "verified_evidence_files": len(recorded.get("evidence_files") or {}),
    }


def _safe_bundle_root(path: Path) -> Path:
    resolved = Path(path).absolute()
    if any(parent.is_symlink() for parent in (resolved, *resolved.parents)):
        raise ValueError("Delivery paths cannot traverse symbolic links")
    return resolved


def _delivery_encode(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _delivery_decode(raw: bytes) -> object:
    def constant(_: str) -> object:
        raise ValueError("Nonfinite JSON number")

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    value = json.loads(raw, parse_constant=constant, object_pairs_hook=pairs)
    _delivery_encode(value)
    return value


def _delivery_number(value: object) -> int | float | None:
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _delivery_timestamp(value: object) -> str | None:
    if _delivery_number(value) is not None:
        try:
            return datetime.fromtimestamp(value, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                return parsed.isoformat()
        except ValueError:
            pass
    return None


def _delivery_relative_path(name: object) -> PurePosixPath:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or name.startswith("/")
    ):
        raise ValueError("Unsafe delivery source path")
    path = PurePosixPath(name)
    if ".." in path.parts or path.as_posix() != name or name == ".":
        raise ValueError("Unsafe delivery source path")
    return path


def _validate_output_id(output_id: object) -> None:
    if (
        not isinstance(output_id, str)
        or not _OUTPUT_ID.fullmatch(output_id)
        or output_id.endswith(".")
        or _RESERVED_NAMES.fullmatch(output_id.split(".", 1)[0])
    ):
        raise ValueError("output_id must be a portable directory name")


def _validate_delivery_result(value: object) -> None:
    if not isinstance(value, dict) or not _DELIVERY_FIELDS <= value.keys():
        raise ValueError("Missing delivery contract fields")
    if (
        value["schema_id"] != _DELIVERY_SCHEMA_ID
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
    ):
        raise ValueError("Unsupported delivery schema or version")
    for key in ("export", "campaign", "execution", "completion", "outcome", "acceptance", "usage"):
        if not isinstance(value[key], dict):
            raise ValueError("Invalid delivery object field")
    for key in ("baseline", "selected_candidate", "final"):
        if value[key] is not None and not isinstance(value[key], dict):
            raise ValueError("Invalid optional delivery object")
    for key in ("sources", "gaps", "metrics", "checks", "rounds", "final_attempts"):
        rows = value.get(key)
        if rows is None and key not in ("sources", "gaps"):
            continue
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Invalid delivery collection")
    if value["completion"].get("status") not in ("completed", "incomplete"):
        raise ValueError("Invalid workflow completion")
    if value["outcome"].get("kind") not in (
        "improved",
        "baseline_retained",
        "no_valid_candidate",
        "undetermined",
    ):
        raise ValueError("Invalid selection outcome")
    acceptance = value["acceptance"]
    if (
        (acceptance.get("status") == "not_assessed" and acceptance.get("verdict") is not None)
        or (
            acceptance.get("status") == "assessed"
            and acceptance.get("verdict") not in ("PASS", "FAIL", "INCONCLUSIVE")
        )
        or acceptance.get("status") not in ("assessed", "not_assessed")
    ):
        raise ValueError("Invalid assessment semantics")
    if type(acceptance.get("delivery_accepted")) is not bool:
        raise ValueError("Invalid delivery acceptance flag")
    if acceptance["delivery_accepted"] and (
        acceptance["verdict"] != "PASS"
        or value["completion"]["status"] != "completed"
        or not value["final"]
        or value["final"].get("binding", {}).get("verified") is not True
        or (
            acceptance.get("assessment_provenance") is not None
            and acceptance["assessment_provenance"].get("verification") != "verified"
        )
    ):
        raise ValueError("Delivery acceptance requires a completed final with verified binding")
    for measure in value["usage"].values():
        if (
            not isinstance(measure, dict)
            or measure.get("coverage") not in ("complete", "partial", "unknown")
            or not {"value", "source"} <= measure.keys()
        ):
            raise ValueError("Invalid usage coverage")
    if value["export"].get("kind") not in ("progress", "final"):
        raise ValueError("Invalid snapshot kind")
    for key in ("generated_at", "snapshot_at"):
        if _delivery_timestamp(value["export"].get(key)) is None:
            raise ValueError("Invalid export timestamp")
    if value["artifacts_ref"] != "artifacts.json":
        raise ValueError("Invalid artifact index reference")
    _delivery_encode(value)


def _read_v1_delivery_bundle(directory: Path) -> tuple[dict, dict, dict[str, dict]]:
    root = _safe_bundle_root(directory)
    index = _delivery_decode(_safe_bundle_root(root / "artifacts.json").read_bytes())
    if (
        not isinstance(index, dict)
        or index.get("schema_id") != _DELIVERY_INDEX_ID
        or type(index.get("schema_version")) is not int
        or index["schema_version"] != 1
    ):
        raise ValueError("Unsupported delivery artifact index")
    entries = index.get("artifacts", [])
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("Invalid delivery artifact index")
    identities: set[str] = set()
    for entry in entries:
        artifact_id = entry.get("id")
        if not isinstance(artifact_id, str):
            raise ValueError("Invalid delivery artifact ID")
        if artifact_id in identities:
            raise ValueError("Duplicate delivery artifact ID")
        identities.add(artifact_id)
    bundled: dict[str, dict] = {}
    for entry in entries:
        location_kind = entry["location_kind"]
        if location_kind == "source":
            _delivery_relative_path(entry["location"])
            if entry.get("source_root") is not None:
                _validate_output_id(entry["source_root"])
        if location_kind != "bundle":
            continue
        name = entry["location"]
        if not isinstance(name, str) or name in bundled:
            raise ValueError("Duplicate delivery bundle location")
        bundled[name] = entry
    if set(bundled) != _REQUIRED_BUNDLE_FILES:
        raise ValueError("Incomplete delivery bundle")
    bundled_raw: dict[str, bytes] = {}
    for name, entry in bundled.items():
        raw = _safe_bundle_root(root / name).read_bytes()
        if (
            hashlib.sha256(raw).hexdigest() != entry.get("sha256")
            or type(entry.get("size_bytes")) is not int
            or len(raw) != entry["size_bytes"]
        ):
            raise ValueError("Delivery file integrity mismatch")
        bundled_raw[name] = raw
    result = _delivery_decode(bundled_raw["campaign-result.json"])
    _validate_delivery_result(result)
    if result["export"]["id"] != index["export_id"]:
        raise ValueError("Delivery export IDs disagree")
    if any(source.get("artifact_ref") not in identities for source in result["sources"]):
        raise ValueError("Delivery source does not resolve in its artifact index")
    return index, result, bundled


def _missing_bundle_evidence(index: dict, result: dict) -> list[dict]:
    missing: list[dict] = []
    external_roles: set[str] = set()
    for entry in index.get("artifacts", ()):
        location_kind = entry.get("location_kind")
        if location_kind == "bundle":
            continue
        role = entry.get("role")
        if isinstance(role, str):
            external_roles.add(role)
        availability = entry.get("availability")
        integrity = entry.get("integrity")
        if availability not in ("available", None):
            reason = f"source_artifact_{availability}"
        elif integrity not in ("verified", None):
            reason = f"source_artifact_integrity_{integrity}"
        else:
            reason = "external_not_bundled"
        missing.append({
            "artifact_id": entry["id"],
            "location": entry.get("location"),
            "role": role,
            "location_kind": location_kind,
            "availability": availability,
            "integrity": integrity,
            "reason": reason,
        })
    for required_role in ("execution", "measurement"):
        if required_role not in external_roles:
            missing.append({
                "artifact_id": None,
                "location": None,
                "role": required_role,
                "location_kind": "missing",
                "availability": "missing",
                "integrity": "unverified",
                "reason": f"missing_{required_role}_evidence",
            })
    if result["final"] is None:
        missing.append({
            "artifact_id": None,
            "location": None,
            "role": "final",
            "location_kind": "missing",
            "availability": "missing",
            "integrity": "unverified",
            "reason": "FINAL_NOT_RUN",
        })
    return missing


def replay_delivery_bundle_evidence(bundle_dir: Path) -> dict:
    """Validate a v1 delivery bundle offline and report missing formal-replay evidence."""
    try:
        index, result, bundled = _read_v1_delivery_bundle(Path(bundle_dir))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        return {
            "status": "refused",
            "bundle_verified": False,
            "replayable": False,
            "reason": str(exc),
            "bundle_dir": str(bundle_dir),
            "missing_evidence": [],
        }

    missing = _missing_bundle_evidence(index, result)
    return {
        "status": "incomplete" if missing else "verified",
        "bundle_verified": True,
        "replayable": not missing,
        "reason": "formal_replay_inputs_not_bundled" if missing else "ok",
        "bundle_dir": str(bundle_dir),
        "schema_id": result["schema_id"],
        "schema_version": result["schema_version"],
        "export_id": index["export_id"],
        "campaign_id": result["campaign"].get("id"),
        "bundled_files": sorted(bundled),
        "recorded_verdict": result["acceptance"]["verdict"],
        "delivery_accepted": result["acceptance"]["delivery_accepted"],
        "completion": result["completion"],
        "outcome": result["outcome"],
        "acceptance": result["acceptance"],
        "gaps": list(result["gaps"]),
        "missing_evidence": missing,
    }
