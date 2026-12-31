"""Pure read-only offline replay for retained L0 and L1 candidate screening evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path, PurePosixPath

from ..executor import candidates
from ..executor._ordinary import validate_frozen_files
from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from ..records.artifact_primitives import digest
from ..records.evidence import sequential_gate_rule
from . import (
    _diagnostics,
    _l1_gate,
    _l1_legacy,
    _screening,
    _screening_evidence,
    _static_check,
    service_evidence,
)
from . import _l1_timing as timing
from .project_replay import _replay_project_attempt

_L0_ALLOW = frozenset({"clear", "no_change", "warning", "timeout"})
_L0_STOPPED = frozenset({"session_ended", "cancelled", "input_changed", "version_changed"})
_L0_TERMINAL = _L0_ALLOW | _L0_STOPPED | frozenset({"rejected"})
_PRECHECK_INTEGRITY_ERRORS = {
    "input_changed": "Retained pre-check inputs changed",
    "version_changed": "Static check worker does not match the frozen rule version",
}
_L1_FINISHED_STATUSES = frozenset({"finished", "timeout", "expired", "input_changed"})
_L1_MANIFEST_PATH = ".private/l1-probes/manifest.json"
_STATIC_CHECK_RECORD = "static-check.json"
_PRE_CHECK_REPORT = "pre_check_report.json"
_CANCELLATION_RECORD = "static-cancellation.json"
_L1_ACCEPTED_RECORD = "l1-accepted.json"
_L1_FINISHED_RECORD = "l1-finished.json"


def _refuse(reason: str, attempt_path: object) -> dict:
    return {
        "status": "refused",
        "reason": reason,
        "attempt_path": attempt_path if isinstance(attempt_path, str) else None,
    }


def _read_regular_bytes(root: Path, relative: str, *, limit: int | None = None) -> bytes:
    path = service_io.safe_path(root, relative)
    if path.is_symlink():
        raise ValueError(f"Symbolic retained file: {relative}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Non-regular retained file: {relative}")
        if limit is not None and info.st_size > limit:
            raise ValueError(f"Oversized retained file: {relative}")
        raw = stream.read(limit + 1) if limit is not None else stream.read()
    if limit is not None and len(raw) > limit:
        raise ValueError(f"Oversized retained file: {relative}")
    return raw


def _read_json_object(root: Path, relative: str) -> tuple[dict, bytes]:
    raw = _read_regular_bytes(root, relative)
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid retained JSON in {relative}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {relative}")
    return value, raw


def _read_service_io_object(path: Path) -> dict:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Missing or symbolic retained file: {path.name}")
    return service_io.read(path)


def _read_strict_private_object(
    path: Path, *, limit: int = service_io.JSON_SIZE_LIMIT,
) -> dict:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Missing or symbolic private record: {path.name}")
    data = loads_strict(read_regular(path, limit))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def _hash_regular_file(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"Symbolic retained file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Non-regular retained file: {path.name}")
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _path_present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _load_control(root: Path) -> tuple[dict, dict, str]:
    plan, _ = _read_json_object(root, "plan.json")
    state, _ = _read_json_object(root, "state.json")
    manifest, _ = _read_json_object(root, "campaign.json")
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
        sequential_gate_rule(plan["comparison"])
        return plan, state, "sequential"

    if "service_lifetime" in plan and not isinstance(plan["service_lifetime"], dict):
        raise ValueError("Invalid service_lifetime policy")
    if service_io.is_service_record(plan) or service_io.is_service_record(manifest):
        settings = plan.get("evaluation_settings")
        if (
            not service_io.service_record_versions_match(plan, state, manifest)
            or not isinstance(settings, dict)
            or manifest.get("protocol_id") != settings.get("protocol_id")
            or (
                not state.get("stage_index")
                and state.get("protocol_id") != manifest.get("protocol_id")
            )
            or manifest.get("profiler") != plan.get("profiler")
            or plan.get("profiler") != settings.get("profiler")
            or manifest.get("diagnosis_required", False) != plan.get("diagnosis_required", False)
            or manifest.get("allow_final_continuation") != plan.get("allow_final_continuation")
            or manifest.get("candidate_static_check") != plan.get("candidate_static_check")
            or manifest.get("candidate_pre_check") != plan.get("candidate_pre_check")
        ):
            raise ValueError("Incompatible service campaign records")
        if plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA:
            service_io.require_frozen_execution_policy(plan, manifest)
            service_io.require_frozen_ranking_configuration(plan, manifest)
            if manifest.get("ranking_policy_source") != plan.get("ranking_policy_source"):
                raise ValueError("Frozen ranking policy source differs between campaign records")
        service_io.no_fingerprints(plan)
        service_io.no_fingerprints(state)
        service_io.no_fingerprints(manifest)
        return plan, state, "service"

    if plan.get("schema_version") not in (1, 2) or state.get("schema_version") != 1:
        raise ValueError("Unsupported optimization session schema")
    if digest(plan) != state.get("plan_digest"):
        raise ValueError("Frozen optimization plan changed")
    if manifest.get("plan_digest") != state.get("plan_digest"):
        raise ValueError("Campaign and optimization plan disagree")
    return plan, state, "ordinary"


def _effective_level(plan: dict) -> tuple[str, dict]:
    if "candidate_pre_check" in plan:
        level = plan["candidate_pre_check"]
        if level not in ("l0", "l1", _screening.LEVEL, None):
            raise ValueError(f"Unsupported candidate_pre_check level in plan: {level!r}")
    else:
        level = "l0" if plan.get("candidate_static_check") else None
    if level is None:
        raise ValueError("Session does not enable candidate pre-check")
    config = plan.get("candidate_static_check")
    if not isinstance(config, dict):
        raise ValueError("Frozen candidate_static_check configuration is missing")
    if (
        not isinstance(config.get("rules_version"), str)
        or not config["rules_version"]
        or not service_io.positive_number(config.get("timeout_seconds"))
    ):
        raise ValueError("Invalid frozen static check configuration")
    if level in ("l1", _screening.LEVEL):
        if (
            not isinstance(config.get("l1_rules_version"), str)
            or not config["l1_rules_version"]
            or not service_io.positive_number(config.get("l1_timeout_seconds"))
        ):
            raise ValueError("Invalid frozen L1 pre-check configuration")
        if "l1_manifest_id" in config:
            if not isinstance(config["l1_manifest_id"], str) or not config["l1_manifest_id"]:
                raise ValueError("Invalid frozen L1 manifest identity")
        elif not isinstance(config.get("probe_thresholds"), dict):
            raise ValueError("Missing frozen L1 probe thresholds")
    return level, config


def _target_entry_name(plan: dict) -> str:
    if plan.get("candidate_kind") != "file":
        return "candidate.py"
    return plan.get("candidate_target_path") or "candidate.py"


def _candidate_files_for(directory: Path, plan: dict, *, allow_missing: bool = False) -> set[str]:
    try:
        candidate = service_io.safe_path(directory, plan["candidate_name"])
        info = candidate.lstat()
        if stat.S_ISREG(info.st_mode):
            return {_target_entry_name(plan)}
        if stat.S_ISDIR(info.st_mode):
            return set(candidates.members(candidate))
        raise ValueError("Retained candidate snapshot is missing or symbolic")
    except (OSError, ValueError):
        if allow_missing:
            return set()
        raise


def _find_settled_attempt(
    state: dict, attempt_path: str, *, mode: str,
) -> tuple[dict, bool]:
    pending = state.get("pending")
    if isinstance(pending, dict) and pending.get("path") == attempt_path:
        raise ValueError("Pending attempt is not settled")
    unrun_items = state.get("unrun_attempts", ())
    if not isinstance(unrun_items, (list, tuple)):
        raise ValueError("Invalid unrun_attempts collection in state")
    matches: list[tuple[dict, bool]] = []
    for item in unrun_items:
        if isinstance(item, dict) and item.get("path") == attempt_path:
            matches.append((item, True))
    if mode in ("sequential", "service"):
        settled_items = state.get("attempts", ())
        if not isinstance(settled_items, (list, tuple)):
            raise ValueError("Invalid attempts collection in state")
    else:
        rounds = state.get("rounds", ())
        final_attempts = state.get("final_attempts", ())
        if not isinstance(rounds, (list, tuple)) or not isinstance(final_attempts, (list, tuple)):
            raise ValueError("Invalid rounds collection in state")
        finals = list(final_attempts)
        if state.get("final") is not None and state["final"] not in finals:
            finals.append(state["final"])
        settled_items = [*rounds, *finals]
    for item in settled_items:
        if isinstance(item, dict) and item.get("path") == attempt_path:
            matches.append((item, False))
    if not matches:
        raise ValueError(f"Unknown attempt path: {attempt_path}")
    if len(matches) > 1:
        raise ValueError(f"Duplicate attempt path in session state: {attempt_path}")
    record, is_unrun = matches[0]
    if record.get("kind") != "round":
        raise ValueError("Attempt does not carry screening pre-check evidence")
    return record, is_unrun


def _verify_observation(
    root: Path, record: dict, attempt_path: str, *, mode: str,
) -> dict:
    obs_doc, obs_raw = _read_json_object(root, f"{attempt_path}/observation.json")
    if mode == "service":
        service_io.no_fingerprints(obs_doc)
        if obs_doc != record:
            raise ValueError("Attempt differs from the retained observation")
    else:
        if hashlib.sha256(obs_raw).hexdigest() != record.get("observation_sha256"):
            raise ValueError("Retained assessment record changed")
        expected_obs = {k: v for k, v in record.items() if k != "observation_sha256"}
        if obs_doc != expected_obs:
            raise ValueError("Attempt differs from the retained observation")
    recorded = record.get("assessment")
    if not isinstance(recorded, dict):
        raise ValueError("Retained assessment is malformed")
    return recorded


def _verify_snapshots_and_frozen(
    root: Path,
    directory: Path,
    plan: dict,
    state: dict,
    config: dict,
    record: dict,
    *,
    mode: str,
    allow_input_changed: bool,
    allow_version_changed: bool,
) -> str | None:
    integrity_error = state.get("integrity_error")
    if allow_input_changed or allow_version_changed:
        if not integrity_error:
            raise ValueError("Pre-check integrity status lacks session integrity_error")
        if (
            allow_version_changed
            and integrity_error != _PRECHECK_INTEGRITY_ERRORS["version_changed"]
        ):
            raise ValueError(str(integrity_error))
        if allow_input_changed and mode == "service" and (
            integrity_error != _PRECHECK_INTEGRITY_ERRORS["input_changed"]
        ):
            raise ValueError(str(integrity_error))
    elif integrity_error:
        raise ValueError(str(integrity_error))
    if allow_input_changed:
        return None
    if mode in ("ordinary", "sequential"):
        frozen = service_io.safe_path(root, "frozen")
        if not frozen.is_dir():
            raise ValueError("Frozen task resources missing")
        validate_frozen_files(frozen, plan["frozen_files"])
        baseline = service_io.safe_path(root, plan["baseline_path"])
        if candidates.identity(baseline) != plan["baseline_sha256"]:
            raise ValueError("Frozen baseline changed")
        candidate_path = service_io.safe_path(directory, plan["candidate_name"])
        snapshot_id = candidates.identity(candidate_path)
        if snapshot_id != record.get("candidate_sha256"):
            raise ValueError("Retained round candidate changed")
        if mode == "sequential" and record.get("parent_sha256") is not None:
            parent_path = service_io.safe_path(directory, "parent")
            if candidates.identity(parent_path) != record["parent_sha256"]:
                raise ValueError("Retained project snapshot changed")
        return snapshot_id
    baseline = service_io.safe_path(root, plan["baseline_path"])
    expected_baseline = config.get("baseline_id")
    if not isinstance(expected_baseline, str) or candidates.identity(baseline) != expected_baseline:
        raise ValueError("Frozen service baseline changed")
    candidate_path = service_io.safe_path(directory, plan["candidate_name"])
    if not _path_present(candidate_path) or candidate_path.is_symlink():
        raise ValueError("Retained round candidate is missing or symbolic")
    return candidates.identity(candidate_path)


def _read_cancellation_at(directory: Path, attempt_id: str) -> float | None:
    path = service_io.safe_path(directory, _CANCELLATION_RECORD)
    if not _path_present(path):
        return None
    receipt = _read_service_io_object(path)
    at = receipt.get("at")
    if (
        receipt.get("attempt_id") != attempt_id
        or not service_io.finite_number(at)
        or not isinstance(receipt.get("reason"), str)
    ):
        raise ValueError("Static cancellation receipt does not match the attempt")
    return float(at)


def _pre_check_stage_label(level: str, value: str) -> str:
    if level == "l0":
        if value in ("clear", "warning", "no_change"):
            return "预检通过"
        if value == "rejected":
            return "预检未通过"
        if value == "timeout":
            return "预检超时"
        if value == "waiting":
            return "预检进行中"
        return "预检未形成结论"
    if value == "PASS":
        return "预检通过"
    if value == "FAIL":
        return "预检未通过"
    if value == "timeout":
        return "预检超时"
    if value == "waiting":
        return "预检进行中"
    return "预检未形成结论"


def _downstream_stage_label(record: dict, level: str, value: str) -> str:
    execution = record.get("execution")
    assessment = record.get("assessment") or {}
    if execution is None or (
        isinstance(execution, dict) and execution.get("status") == "not_started"
    ):
        return "未执行"
    verdict = assessment.get("verdict")
    status = assessment.get("status")
    passed = value in ("clear", "warning", "no_change") if level == "l0" else value == "PASS"
    if verdict == "PASS":
        return "下游评测通过"
    if verdict == "FAIL":
        return "下游验证失败" if passed else "下游评测失败"
    if verdict == "INCONCLUSIVE":
        return "下游评测未形成结论"
    if status == "completed":
        return "下游评测通过"
    if status == "candidate_failure":
        return "下游验证失败" if passed else "下游评测失败"
    return "下游评测未形成结论"


def _verify_settled_outcome(
    record: dict,
    recorded_assessment: dict,
    *,
    mode: str,
    is_unrun: bool,
    verdict: str,
    feedback: str,
    allow_downstream: bool,
    basis: str,
    integrity_error: object,
) -> None:
    execution = record.get("execution")
    if verdict == "FAIL":
        if is_unrun:
            raise ValueError("Rejected pre-check attempt cannot reside in unrun_attempts")
        if mode == "service":
            if (
                not isinstance(execution, dict)
                or execution.get("status") != "not_started"
                or recorded_assessment.get("verdict") != "FAIL"
                or recorded_assessment.get("reason") != feedback
            ):
                raise ValueError("Service pre-check rejection assessment differs from screening")
        else:
            if execution is not None or record.get("execution_sha256") is not None:
                raise ValueError("Static-only rejection has unexpected execution evidence")
            if (
                recorded_assessment.get("status") != "candidate_failure"
                or recorded_assessment.get("verdict") != "FAIL"
                or recorded_assessment.get("reason") != feedback
                or recorded_assessment.get("score") is not None
            ):
                raise ValueError("Pre-check rejection assessment differs from screening verdict")
        return

    if not allow_downstream:
        if is_unrun:
            if execution is not None or record.get("execution_sha256") is not None:
                raise ValueError("Unrun attempt has unexpected execution evidence")
            expected = {"status": "not_started", "score": None, "reason": feedback}
            if recorded_assessment != expected:
                raise ValueError("Unrun attempt assessment differs from screening decision")
        elif basis == "input_changed" and integrity_error:
            if recorded_assessment.get("verdict") != "INCONCLUSIVE":
                raise ValueError("Frozen-input refusal attempt must record INCONCLUSIVE")
        else:
            raise ValueError("Blocked screening attempt cannot settle outside unrun_attempts")
        return

    if is_unrun:
        if execution is not None or record.get("execution_sha256") is not None:
            raise ValueError("Unrun attempt has unexpected execution evidence")
        budget = "Stage" if "evaluation_deadline" in record else "Search"
        expected = {
            "status": "not_started",
            "score": None,
            "reason": f"{budget} deadline reached before runtime evaluation",
        }
        if recorded_assessment != expected:
            raise ValueError("Unrun deadline-expired attempt assessment differs from screening")
    elif execution is None:
        if recorded_assessment.get("status") != "interrupted" and not integrity_error:
            raise ValueError("Downstream-admitted attempt is missing execution evidence")


def _verify_l0_counts_and_reports(
    directory: Path,
    check: dict,
    *,
    status: str,
    attempt_id: str,
    snapshot_id: str,
) -> None:
    for key in ("blocks", "warnings", "coverage_gaps"):
        if key in check and (type(check[key]) is not int or check[key] < 0):
            raise ValueError(f"Invalid L0 static check {key} count")
    if status == "rejected" and "blocks" in check and check["blocks"] <= 0:
        raise ValueError("Rejected L0 static check cannot record zero blocks")
    if status == "warning":
        if "blocks" in check and check["blocks"] != 0:
            raise ValueError("Warning L0 static check cannot record blocking findings")
        if "warnings" in check and check["warnings"] <= 0:
            raise ValueError("Warning L0 static check cannot record zero warnings")
    if status in ("clear", "no_change"):
        if ("blocks" in check and check["blocks"] != 0) or (
            "warnings" in check and check["warnings"] != 0
        ):
            raise ValueError("Clear L0 static check cannot record blocks or warnings")
    for path in sorted(directory.glob("static-report-*.json")):
        safe = service_io.safe_path(directory, path.name)
        receipt = _read_service_io_object(safe)
        report = receipt.get("report")
        if (
            receipt.get("attempt_id") != attempt_id
            or receipt.get("snapshot_id") != snapshot_id
            or not service_io.finite_number(receipt.get("received_at"))
            or not isinstance(report, dict)
        ):
            raise ValueError("Retained L0 scan receipt does not match attempt bindings")
        report_status = report.get("status")
        if report_status == "rejected" and status in ("clear", "warning", "no_change"):
            raise ValueError("Retained L0 rejection receipt disagrees with recorded status")
        if status in ("rejected", "clear", "warning", "no_change") and report_status == status:
            for key in ("blocks", "warnings", "coverage_gaps"):
                if key in report and check.get(key) != report[key]:
                    raise ValueError(
                        f"Retained L0 scan receipt {key} disagrees with recorded check"
                    )


def _replay_l0(
    root: Path,
    directory: Path,
    plan: dict,
    state: dict,
    config: dict,
    record: dict,
    recorded_assessment: dict,
    attempt_path: str,
    *,
    mode: str,
    is_unrun: bool,
) -> dict:
    if "pre_check" in record:
        raise ValueError("L0 session attempt unexpectedly carries L1 pre_check data")
    check = record.get("static_check")
    if not isinstance(check, dict):
        raise ValueError("L0 attempt is missing static_check record")
    status = check.get("status")
    if status not in _L0_TERMINAL:
        raise ValueError(f"Non-terminal or invalid L0 static check status: {status!r}")

    verified_snapshot = _verify_snapshots_and_frozen(
        root, directory, plan, state, config, record,
        mode=mode,
        allow_input_changed=status == "input_changed",
        allow_version_changed=status == "version_changed",
    )

    attempt_id = record.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("L0 attempt is missing attempt_id")
    expected_baseline = plan.get("baseline_sha256") or config.get("baseline_id")
    if mode == "service":
        expected_snapshot = (
            verified_snapshot if verified_snapshot is not None else check.get("snapshot_id")
        )
    else:
        expected_snapshot = record.get("candidate_sha256") or record.get("revision")
    if not isinstance(expected_baseline, str) or not isinstance(expected_snapshot, str):
        raise ValueError("L0 attempt is missing baseline or snapshot identity")
    started_at = record.get("started_at")
    if not service_io.finite_number(started_at):
        raise ValueError("L0 attempt has invalid started_at")
    if (
        check.get("candidate_pre_check") != "l0"
        or check.get("attempt_id") != attempt_id
        or check.get("candidate_id") != record.get("candidate_id")
        or check.get("baseline_id") != expected_baseline
        or check.get("snapshot_id") != expected_snapshot
        or check.get("workload_id") != service_io.screening_workload_id(plan)
        or check.get("rules_version") != config["rules_version"]
        or not _l1_gate._deadlines_match(config["timeout_seconds"], check.get("timeout_seconds"))
        or not _l1_gate._deadlines_match(float(started_at), check.get("started_at"))
    ):
        raise ValueError("L0 static check bindings disagree with frozen plan or attempt")

    candidate_deadline = check.get("candidate_deadline")
    evaluation_deadline = check.get("evaluation_deadline")
    search_deadline = check.get("search_deadline")
    deadline = check.get("deadline")
    if (
        not all(
            service_io.finite_number(val)
            for val in (candidate_deadline, evaluation_deadline, search_deadline, deadline)
        )
        or not _l1_gate._deadlines_match(
            float(started_at) + float(config["timeout_seconds"]), candidate_deadline,
        )
        or not _l1_gate._deadlines_match(
            min(float(candidate_deadline), float(evaluation_deadline)), deadline,
        )
    ):
        raise ValueError("L0 static check deadlines disagree with attempt budget")
    if "elapsed_seconds" in check and (
        not service_io.finite_number(check["elapsed_seconds"]) or check["elapsed_seconds"] < 0
    ):
        raise ValueError("L0 static check elapsed_seconds is invalid")

    sidecar = _read_service_io_object(service_io.safe_path(directory, _STATIC_CHECK_RECORD))
    if sidecar != check:
        raise ValueError("Retained static-check.json differs from state")

    _verify_l0_counts_and_reports(
        directory, check, status=status, attempt_id=attempt_id, snapshot_id=expected_snapshot,
    )

    cand_files = _candidate_files_for(directory, plan, allow_missing=status == "input_changed")
    feedback = check.get("feedback")
    if not isinstance(feedback, str) or not feedback:
        raise ValueError("L0 static check feedback is missing")
    if status in _static_check.FEEDBACK:
        if feedback != _static_check.FEEDBACK[status]:
            raise ValueError("L0 fixed-status feedback differs from canonical message")
    elif not _diagnostics.is_allowed_feedback(
        feedback, fixed_set=_static_check.FIXED_FEEDBACK, candidate_files=cand_files,
    ):
        raise ValueError("L0 feedback is outside the allowed diagnostic vocabulary")

    cancelled_at = _read_cancellation_at(directory, attempt_id)
    if status == "cancelled":
        if cancelled_at is None or cancelled_at >= float(deadline):
            raise ValueError("Cancelled L0 attempt is missing a timely cancellation receipt")

    expected_report = _l1_gate.build_public_report("l0", check)
    actual_report = _read_service_io_object(service_io.safe_path(directory, _PRE_CHECK_REPORT))
    if actual_report != expected_report:
        raise ValueError("Retained pre_check_report.json differs from replayed L0 report")

    if status == "rejected":
        verdict = "FAIL"
        allow_downstream = False
    elif status == "timeout":
        verdict = "timeout"
        allow_downstream = True
    elif status in ("clear", "no_change", "warning"):
        verdict = "PASS"
        allow_downstream = True
    else:
        verdict = "INCONCLUSIVE"
        allow_downstream = False

    _verify_settled_outcome(
        record,
        recorded_assessment,
        mode=mode,
        is_unrun=is_unrun,
        verdict=verdict,
        feedback=feedback,
        allow_downstream=allow_downstream,
        basis=status,
        integrity_error=state.get("integrity_error"),
    )
    return {
        "status": "verified",
        "mode": mode,
        "level": "l0",
        "attempt_path": attempt_path,
        "attempt_id": attempt_id,
        "verdict": verdict,
        "feedback": feedback,
        "allow_downstream": allow_downstream,
        "basis": status,
        "device_executed": False,
        "public_report": expected_report,
        "assessment_status": recorded_assessment.get("status"),
        "recorded_verdict": recorded_assessment.get("verdict"),
        "hard_gate_reasons": None,
        "l1_plan": None,
    }


def _handoff_bindings_match(
    doc: dict,
    *,
    attempt_id: str,
    baseline_id: str,
    snapshot_id: str,
    workload_id: str,
    rules_version: str,
    deadline: float,
    started_at: float,
) -> bool:
    return (
        doc.get("attempt_id") == attempt_id
        and doc.get("baseline_id") == baseline_id
        and doc.get("snapshot_id") == snapshot_id
        and doc.get("workload_id") == workload_id
        and doc.get("rules_version") == rules_version
        and _l1_gate._deadlines_match(deadline, doc.get("deadline"))
        and _l1_gate._valid_completed_at(doc.get("completed_at"), started_at=started_at) is not None
    )


def _should_have_l0_receipt(
    handoff: object,
    *,
    multistage: bool,
    attempt_id: str,
    baseline_id: str,
    snapshot_id: str,
    workload_id: str,
    rules_version: str,
    deadline: float,
    started_at: float,
) -> bool:
    return (
        isinstance(handoff, dict)
        and handoff.get("handoff_version") == _l1_gate.HANDOFF_VERSION
        and not (
            not multistage and handoff.get("raw_status") == "INCOMPLETE"
            and not _l1_gate.handoff_has_block(handoff)
        )
        and _handoff_bindings_match(
            handoff,
            attempt_id=attempt_id,
            baseline_id=baseline_id,
            snapshot_id=snapshot_id,
            workload_id=workload_id,
            rules_version=rules_version,
            deadline=deadline,
            started_at=started_at,
        )
    )


def _read_l0_receipt(
    root: Path,
    *,
    attempt_id: str,
    baseline_id: str,
    snapshot_id: str,
    workload_id: str,
    rules_version: str,
    deadline: float,
    started_at: float,
    exact: bool,
) -> dict | None:
    path = service_io.safe_path(root, f".private/precheck-l0-{attempt_id}.json")
    if not _path_present(path):
        return None
    receipt = _read_strict_private_object(path)
    inner = receipt.get("handoff")
    if (
        not isinstance(inner, dict)
        or not _handoff_bindings_match(
            receipt,
            attempt_id=attempt_id,
            baseline_id=baseline_id,
            snapshot_id=snapshot_id,
            workload_id=workload_id,
            rules_version=rules_version,
            deadline=deadline,
            started_at=started_at,
        )
        or not _handoff_bindings_match(
            inner,
            attempt_id=attempt_id,
            baseline_id=baseline_id,
            snapshot_id=snapshot_id,
            workload_id=workload_id,
            rules_version=rules_version,
            deadline=deadline,
            started_at=started_at,
        )
        or (exact and not receipt["deadline"] == inner["deadline"] == deadline)
        or not math.isclose(
            float(receipt["completed_at"]), float(inner["completed_at"]),
            rel_tol=0.0, abs_tol=0.0 if exact else 1e-6,
        )
    ):
        raise ValueError("Retained L0 handoff receipt failed binding verification")
    return inner


def _read_l1_worker_record(
    directory: Path, name: str, attempt_id: str, snapshot_id: str,
) -> dict | None:
    path = service_io.safe_path(directory, name)
    if not _path_present(path):
        return None
    record = _read_service_io_object(path)
    if record.get("attempt_id") != attempt_id:
        raise ValueError(f"L1 probe receipt {name} belongs to another attempt")
    if record.get("snapshot_id") != snapshot_id:
        raise ValueError(f"L1 probe receipt {name} does not match retained snapshot")
    timestamp_key = "finished_at" if name == _L1_FINISHED_RECORD else "accepted_at"
    if not service_io.finite_number(record.get(timestamp_key)):
        raise ValueError(f"L1 probe receipt {name} missing valid {timestamp_key}")
    if name == _L1_FINISHED_RECORD and (
        record.get("status") not in _L1_FINISHED_STATUSES
        or not isinstance(record.get("evidence"), dict)
    ):
        raise ValueError("Invalid finished L1 probe receipt")
    return record


def _read_l1_device_measurement(
    root: Path, attempt_id: str, snapshot_id: str,
) -> dict | None:
    work = service_io.safe_path(root, f".private/l1-device-{attempt_id}")
    path = service_io.safe_path(root, f".private/l1-device-{attempt_id}/result.json")
    if not _path_present(path):
        return None
    result = _read_strict_private_object(path)
    if (
        result.get("attempt_id") != attempt_id
        or result.get("snapshot_id") != snapshot_id
        or not service_io.finite_number(result.get("finished_at"))
        or not isinstance(result.get("evidence"), dict)
    ):
        raise ValueError("Invalid attempt-bound L1 device measurement")
    if "details_id" in result:
        details = service_io.safe_path(work, "full-evidence.json")
        if (
            not isinstance(result["details_id"], str)
            or not _path_present(details)
            or _hash_regular_file(details) != result["details_id"]
        ):
            raise ValueError("L1 device measurement details changed after completion")
    return result


def _load_l1_thresholds(root: Path, config: dict):
    if "l1_manifest_id" not in config:
        return config["probe_thresholds"], None, None
    try:
        path = service_io.safe_path(root, _L1_MANIFEST_PATH)
        frozen = _read_strict_private_object(path)
        if digest(frozen) != config["l1_manifest_id"] or not isinstance(
            frozen.get("thresholds"), dict
        ):
            raise ValueError("Frozen L1 probe manifest changed or is missing")
        return frozen["thresholds"], frozen, None
    except (OSError, ValueError, RecursionError) as exc:
        return None, None, str(exc)


def _replay_settlement(
    root, plan, state, attempt_path, admitted, admission, raw, audit, cancellation,
    manifest, manifest_error, **inputs,
):
    attempt_id = admission["attempt_id"]
    facts = timing.read_evidence(root, attempt_id, "settlement")
    manager_at, observed = timing.saved_times(facts)
    raw.check_retained(facts)
    proof = None
    if timing.needs_cleanup(raw):
        proof = timing.cleanup_proof(root, state, attempt_id, attempt_path)
    computed, result, receipt = timing.resolve(
        admitted, admission, raw, manager_at=manager_at, observed_at=observed,
        cancellation=cancellation, cleanup=proof, manifest=manifest,
        entry=(plan.get("candidate_target_path") or "candidate.py")
        if plan.get("candidate_kind") == "file" else None,
        manifest_error=manifest_error is not None, **inputs,
    )
    timing.match(facts, computed, "settlement")
    if result["basis"] == "input_changed" and (
        state.get("integrity_error") != _PRECHECK_INTEGRITY_ERRORS["input_changed"]
    ):
        raise timing.Refusal("conflicting_l1_input_changed")
    fields = timing.audit_fields(computed, result, receipt)
    if not fields.keys() <= audit.keys():
        raise timing.Refusal("missing_l1_audit")
    if audit["settlement_id"] != fields["settlement_id"]:
        raise timing.Refusal("conflicting_l1_settlement_id")
    if digest(audit["probe_receipt"]) != digest(receipt):
        raise timing.Refusal("conflicting_l1_probe_receipt")
    if "device_checks" in computed:
        result["device_checks"] = computed["device_checks"]
    return result


def _replay_l1(
    root: Path,
    directory: Path,
    plan: dict,
    state: dict,
    config: dict,
    record: dict,
    recorded_assessment: dict,
    attempt_path: str,
    *,
    mode: str,
    is_unrun: bool,
) -> dict:
    if "static_check" in record:
        raise ValueError("L1 session attempt unexpectedly carries L0 static_check data")
    pc = record.get("pre_check")
    if not isinstance(pc, dict):
        raise ValueError("L1 attempt is missing pre_check record")
    attempt_id = record.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("L1 attempt is missing attempt_id")
    expected_baseline = plan.get("baseline_sha256") or config.get("baseline_id")
    started_at = record.get("started_at")
    outer_deadline = record.get("evaluation_deadline")
    if (
        not service_io.finite_number(started_at)
        or not service_io.finite_number(outer_deadline)
        or float(outer_deadline) < float(started_at)
    ):
        raise ValueError("L1 attempt has invalid started_at or evaluation_deadline")
    started_at_f = float(started_at)
    outer_deadline_f = float(outer_deadline)
    l0_deadline = min(started_at_f + float(config["timeout_seconds"]), outer_deadline_f)
    workload_id = service_io.screening_workload_id(plan)

    audit = _read_strict_private_object(
        service_io.safe_path(root, f".private/precheck-{attempt_id}.json"),
    )
    modern = timing.versioned(config)
    admission = timing.read_admission(root, attempt_id, audit) if modern else None
    recorded_basis = audit.get("basis")
    if not isinstance(recorded_basis, str) or not recorded_basis:
        raise ValueError("Private L1 audit record is missing basis")

    changed = (state.get("integrity_error") == _PRECHECK_INTEGRITY_ERRORS["input_changed"]
               if admission is not None else recorded_basis == "input_changed")
    verified_snapshot = _verify_snapshots_and_frozen(
        root, directory, plan, state, config, record,
        mode=mode,
        allow_input_changed=changed,
        allow_version_changed=admission is None and recorded_basis == "version_changed",
    )
    if mode == "service":
        expected_snapshot = (
            verified_snapshot if verified_snapshot is not None else audit.get("snapshot_id")
        )
    else:
        expected_snapshot = record.get("candidate_sha256") or record.get("revision")
    if not isinstance(expected_baseline, str) or not isinstance(expected_snapshot, str):
        raise ValueError("L1 attempt is missing baseline or snapshot identity")
    if audit.get("attempt_id") != attempt_id or audit.get("snapshot_id") != expected_snapshot:
        raise ValueError("Private L1 audit record does not match attempt bindings")

    cand_files = _candidate_files_for(
        directory, plan, allow_missing=changed,
    )
    cancelled_at = _read_cancellation_at(directory, attempt_id)
    effective_cancelled_at = (
        cancelled_at if cancelled_at is not None and cancelled_at < outer_deadline_f else None
    )

    l0_receipt_handoff = _read_l0_receipt(
        root,
        attempt_id=attempt_id,
        baseline_id=expected_baseline,
        snapshot_id=expected_snapshot,
        workload_id=workload_id,
        rules_version=config["rules_version"],
        deadline=l0_deadline,
        started_at=started_at_f,
        exact=modern,
    )
    audit_handoff = audit.get("handoff")
    if l0_receipt_handoff is not None:
        if audit_handoff is not None and audit_handoff != l0_receipt_handoff:
            raise ValueError("Private L1 audit handoff differs from write-once L0 receipt")
        handoff = l0_receipt_handoff
    else:
        if _should_have_l0_receipt(
            audit_handoff, multistage=plan.get("candidate_pre_check") == _screening.LEVEL,
            attempt_id=attempt_id,
            baseline_id=expected_baseline,
            snapshot_id=expected_snapshot,
            workload_id=workload_id,
            rules_version=config["rules_version"],
            deadline=l0_deadline,
            started_at=started_at_f,
        ):
            raise ValueError("Missing retained write-once L0 handoff receipt")
        handoff = audit_handoff

    accepted_receipt = _read_l1_worker_record(
        directory, _L1_ACCEPTED_RECORD, attempt_id, expected_snapshot,
    )
    finished_receipt = _read_l1_worker_record(
        directory, _L1_FINISHED_RECORD, attempt_id, expected_snapshot,
    )
    device_result = _read_l1_device_measurement(root, attempt_id, expected_snapshot)

    raw = timing.Receipts(accepted_receipt, finished_receipt, device_result)
    if modern and admission is None and (
        any(item is not None for item in (accepted_receipt, finished_receipt, device_result))
        or _path_present(timing.evidence_path(root, attempt_id, "settlement"))
    ):
        raise timing.Refusal("missing_l1_admission")
    probe_status, receipt = (None, None) if modern else _l1_legacy.project(raw)
    expected_audit_receipt = timing.audit_receipt(receipt)

    admitted = None
    completed_at = None
    if admission is not None:
        admitted, expected = timing.admission(
            l0_receipt_handoff, attempt_id=attempt_id, snapshot_id=expected_snapshot,
            baseline_id=expected_baseline, workload_id=workload_id, config=config,
            started_at=started_at_f, outer=outer_deadline,
            at=timing.clock(admission, "admitted_at"),
            retained_files=None if changed else cand_files,
        )
        timing.check_admission(admission, expected, audit)
    elif handoff is not None:
        admitted = _screening.admit(
            config, handoff,
            retained_files=None if changed else cand_files,
            attempt_id=attempt_id,
            baseline_id=expected_baseline,
            snapshot_id=expected_snapshot,
            workload_id=workload_id,
            rules_version=config["rules_version"],
            deadline=l0_deadline,
            started_at=started_at_f,
            now=None,
        )
        completed_at = admitted.get("completed_at")
        if "scan_completed_at" in audit and completed_at is not None and not math.isclose(
            float(audit["scan_completed_at"]), float(completed_at), rel_tol=0.0, abs_tol=1e-6,
        ):
            raise ValueError("Private L1 audit scan_completed_at differs from L0 handoff")

    timely_l0_block = (
        admitted is not None
        and admitted["action"] == "settle"
        and admitted["verdict"] == "FAIL"
        and admitted["basis"] == "l0_reject"
        and completed_at is not None
        and completed_at < l0_deadline
        and completed_at < outer_deadline_f
        and (effective_cancelled_at is None or completed_at < effective_cancelled_at)
    )

    recomputed_l1_plan: dict | None = None
    thresholds, manifest, manifest_error = _load_l1_thresholds(root, config)
    if manifest_error is not None and not changed:
        raise ValueError(manifest_error)

    inverted = False
    if admission is not None:
        recomputed_l1_plan = admitted["l1_plan"]
        recomputed = _replay_settlement(
            root, plan, state, attempt_path, admitted, admission, raw, audit,
            effective_cancelled_at, manifest, manifest_error,
            candidate_files=cand_files, candidate_root=directory / plan["candidate_name"],
            thresholds=thresholds,
        )
    elif (
        recorded_basis in _PRECHECK_INTEGRITY_ERRORS
        and audit.get("l1_plan") is None
        and accepted_receipt is None
        and finished_receipt is None
    ):
        expected_err = _PRECHECK_INTEGRITY_ERRORS[recorded_basis]
        actual_err = state.get("integrity_error")
        if (
            not actual_err
            or (
                (recorded_basis == "version_changed" or is_unrun or mode == "service")
                and actual_err != expected_err
            )
        ):
            raise ValueError("Pre-check integrity refusal disagrees with session integrity_error")
        if timely_l0_block:
            raise ValueError("Timely L0 hard failure cannot be downgraded to integrity refusal")
        recomputed = {
            "verdict": "INCONCLUSIVE",
            "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
            "basis": recorded_basis,
            "private_reason": recorded_basis,
            "device_executed": False,
            "allow_downstream": False,
        }
    elif timely_l0_block:
        if accepted_receipt is not None or finished_receipt is not None:
            raise ValueError("Timely L0 rejection should not carry L1 worker receipts")
        if audit.get("l1_plan") is not None or audit.get("probe_receipt") is not None:
            raise ValueError("Timely L0 rejection should not carry L1 plan or probe receipt")
        recomputed = {
            "verdict": admitted["verdict"],
            "feedback": admitted["feedback"],
            "basis": admitted["basis"],
            "private_reason": admitted["private_reason"],
            "device_executed": admitted["device_executed"],
            "allow_downstream": False,
        }
    elif (
        recorded_basis == "cancelled"
        and audit.get("l1_plan") is None
        and accepted_receipt is None
        and finished_receipt is None
    ):
        if effective_cancelled_at is None:
            raise ValueError("Cancelled L1 attempt is missing a timely cancellation receipt")
        if audit.get("probe_receipt") is not None:
            raise ValueError("L0-cancelled attempt unexpectedly carries a probe receipt")
        recomputed = {
            "verdict": "INCONCLUSIVE",
            "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "cancelled",
            "private_reason": "cancelled",
            "device_executed": False,
            "allow_downstream": False,
        }
    elif (
        recorded_basis == "session_ended"
        and audit.get("l1_plan") is None
        and accepted_receipt is None
        and finished_receipt is None
    ):
        if effective_cancelled_at is not None:
            raise ValueError("Cancelled L1 attempt disagrees with session_ended basis")
        if audit.get("probe_receipt") is not None:
            raise ValueError("L0 session_ended attempt unexpectedly carries a probe receipt")
        recomputed = {
            "verdict": "INCONCLUSIVE",
            "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "session_ended",
            "private_reason": "session_ended",
            "device_executed": False,
            "allow_downstream": False,
        }
    elif recorded_basis == "l0_timeout":
        if effective_cancelled_at is not None:
            raise ValueError("Cancelled L1 attempt disagrees with l0_timeout basis")
        if (
            audit.get("l1_plan") is not None
            or audit.get("probe_receipt") is not None
            or accepted_receipt is not None
            or finished_receipt is not None
        ):
            raise ValueError("L0 timeout attempt unexpectedly carries L1 probe artifacts")
        if admitted is not None and admitted.get("private_reason") == "l0_late_handoff":
            expected_reason = "l0_late_handoff"
        elif (
            admitted is None
            or admitted["action"] in ("wait", "run_probes")
            or (
                admitted["action"] == "settle"
                and (admitted.get("basis") in ("no_change", "static_only", "unmappable_warn")
                     or (config.get("level") == _screening.LEVEL
                         and admitted.get("basis") in ("s0_coverage", "missing_evidence")))
            )
        ):
            expected_reason = "l0_timeout"
        else:
            raise ValueError("L0 timeout basis disagrees with handoff admission")
        recomputed = {
            "verdict": "timeout",
            "feedback": _l1_gate.L1_FEEDBACK["TIMEOUT_L0"],
            "basis": "l0_timeout",
            "private_reason": expected_reason,
            "device_executed": False,
            "allow_downstream": True,
        }
    elif modern and admitted and admitted.get("l1_plan") is not None:
        raise timing.Refusal("missing_l1_admission")
    elif admitted is not None and admitted["action"] == "settle":
        if (
            accepted_receipt is not None
            or finished_receipt is not None
            or audit.get("probe_receipt") is not None
        ):
            raise ValueError("L0-settled attempt unexpectedly carries L1 worker receipts")
        recomputed_l1_plan = admitted.get("l1_plan")
        if audit.get("l1_plan") != recomputed_l1_plan:
            raise ValueError("Private L1 audit l1_plan differs from recomputed plan_l1")
        recomputed = {
            "verdict": admitted["verdict"],
            "feedback": admitted["feedback"],
            "basis": admitted["basis"],
            "private_reason": admitted["private_reason"],
            "device_executed": admitted["device_executed"],
            "allow_downstream": admitted["allow_downstream"],
        }
    elif admitted is not None and admitted["action"] == "run_probes":
        recomputed_l1_plan = admitted["l1_plan"]
        if audit.get("l1_plan") != recomputed_l1_plan:
            raise ValueError("Private L1 audit l1_plan differs from recomputed plan_l1")
        if probe_status == "input_changed" or (
            manifest_error is not None and recorded_basis == "input_changed"
        ):
            if state.get("integrity_error") != _PRECHECK_INTEGRITY_ERRORS["input_changed"]:
                raise ValueError("L1 input_changed refusal disagrees with session integrity_error")
            if audit.get("probe_receipt") is not None:
                raise ValueError("L1 input_changed refusal unexpectedly carries a probe receipt")
            recomputed = {
                "verdict": "INCONCLUSIVE",
                "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                "basis": "input_changed",
                "private_reason": "input_changed",
                "device_executed": False,
                "allow_downstream": False,
            }
        else:
            if manifest_error is not None:
                raise ValueError(manifest_error)
            if audit.get("probe_receipt") != expected_audit_receipt:
                raise ValueError("Private L1 audit probe_receipt differs from retained receipts")
            if timing.needs_cleanup(raw) and not timing.cleanup_proof(
                root, state, attempt_id, attempt_path,
            ):
                raise ValueError("Settled L1 probe receipt lacks confirmed cleanup")
            inverted = accepted_receipt is not None and (
                accepted_receipt["accepted_at"] < completed_at
            )
            inputs = dict(
                candidate_files=cand_files, candidate_root=directory / plan["candidate_name"],
                thresholds=thresholds,
            )
            if inverted:
                # Only this historical class retains the prior audit comparison.
                # No inference about time or new permission follows from it.
                cutoff = outer_deadline_f
                if recorded_basis == "l1_timeout":
                    cutoff = min(cutoff, completed_at + config["l1_timeout_seconds"])
                recomputed = timing.decide(
                    recomputed_l1_plan, receipt, deadline=cutoff, outer=outer_deadline_f,
                    manager_at=(outer_deadline_f if recorded_basis == "session_ended"
                                else started_at_f),
                    observed_at=None, cancellation=effective_cancelled_at, **inputs,
                )
            else:
                recomputed = _l1_legacy.replay(
                    recomputed_l1_plan, raw, receipt, completed=completed_at, deadline=l0_deadline,
                    budget=config["l1_timeout_seconds"], outer=outer_deadline_f,
                    cancellation=effective_cancelled_at, **inputs,
                )
    else:
        raise ValueError("Unable to replay L1 screening decision from retained artifacts")

    if (
        audit.get("basis") != recomputed["basis"]
        or audit.get("private_reason") != recomputed["private_reason"]
        or audit.get("device_executed") is not recomputed["device_executed"]
        or audit.get("hard_gate_reasons") != recomputed.get("hard_gate_reasons")
    ):
        raise ValueError("Private L1 audit fields disagree with recomputed verdict")

    verdict = recomputed["verdict"]
    feedback = recomputed["feedback"]
    if verdict not in _l1_gate.L1_VERDICTS:
        raise ValueError(f"Invalid recomputed L1 verdict: {verdict!r}")
    if not isinstance(feedback, str) or not _diagnostics.is_allowed_feedback(
        feedback, fixed_set=_l1_gate.L1_FIXED_FEEDBACK, candidate_files=cand_files,
    ):
        raise ValueError("L1 feedback is outside the allowed diagnostic vocabulary")

    expected_pc = {
        "candidate_pre_check": plan["candidate_pre_check"],
        "verdict": verdict,
        "feedback": feedback,
        "pre_check_status": _pre_check_stage_label("l1", verdict),
        "downstream_status": _downstream_stage_label(record, "l1", verdict),
    }
    if pc != expected_pc:
        raise ValueError("Recorded pre_check summary differs from recomputed L1 decision")

    expected_report = None
    if plan["candidate_pre_check"] == _screening.LEVEL:
        if _path_present(directory / _PRE_CHECK_REPORT):
            raise ValueError("Unexpected legacy pre_check_report.json in multistage attempt")
        tasks = (recomputed_l1_plan["task_checks"]
                 if recomputed["basis"] == "task_checks_pending" else ())
        if audit.get("coverage_gaps") != recomputed.get("coverage_gaps"):
            raise ValueError("Retained coverage gaps differ from screening replay")
        if mode == "service" and not is_unrun:
            if recorded_assessment.get("verdict") != "PASS" and record.get("selected"):
                raise ValueError("Failed or unresolved screening cannot select a candidate")
            if recomputed["allow_downstream"]:
                _verify_s4(root, plan, state, record, tasks)
        if not is_unrun and _screening_evidence.outstanding(record):
            if mode == "service":
                incomplete = _screening_evidence.service_incomplete(root, record, tasks)
            else:
                incomplete = _screening_evidence.incomplete(
                    record, recorded_assessment, task_checks=tasks,
                )
            choice = (record.get("selection") or {}).get("outcome")
            selected = record.get("selected") or choice == "adopted"
            if incomplete or (recorded_assessment.get("verdict") != "PASS" and selected):
                raise ValueError("Incomplete screening cannot qualify a candidate")
    else:
        expected_report = _l1_gate.build_public_report(
            "l1", {"verdict": verdict, "feedback": feedback},
        )
        actual_report = _read_service_io_object(service_io.safe_path(directory, _PRE_CHECK_REPORT))
        if actual_report != expected_report:
            raise ValueError("Retained pre_check_report.json differs from replayed L1 report")

    _verify_settled_outcome(
        record,
        recorded_assessment,
        mode=mode,
        is_unrun=is_unrun,
        verdict=verdict,
        feedback=feedback,
        allow_downstream=recomputed["allow_downstream"],
        basis=recomputed["basis"],
        integrity_error=state.get("integrity_error"),
    )
    return {
        "status": "verified",
        "mode": mode,
        "level": plan["candidate_pre_check"],
        "attempt_path": attempt_path,
        "attempt_id": attempt_id,
        **({"snapshot_id": verified_snapshot} if "dispatch_id" in record else {}),
        "verdict": verdict,
        "feedback": feedback,
        "allow_downstream": recomputed["allow_downstream"] and not inverted,
        **({"timing": "unproven"} if inverted else {}),
        "basis": recomputed["basis"],
        "device_executed": recomputed["device_executed"],
        "public_report": expected_report,
        "assessment_status": recorded_assessment.get("status"),
        "recorded_verdict": recorded_assessment.get("verdict"),
        "hard_gate_reasons": recomputed.get("hard_gate_reasons"),
        "l1_plan": recomputed_l1_plan,
        **({"device_checks": recomputed["device_checks"]} if "device_checks" in recomputed else {}),
    }


def _stage_plan(root, plan, state, record):
    """Recover the protocol bound to the retained screening workload."""
    settings = plan["evaluation_settings"]
    mandatory = plan["stage_transitions"]
    transitions = state["stage_transitions"]
    if transitions[:len(mandatory)] != mandatory:
        raise ValueError("Changed mandatory stage protocol")
    if record["stage_id"] != settings["staged_evaluation"]["initial_stage_id"]:
        stage, = (row for row in transitions if row["stage_id"] == record["stage_id"])
        settings = stage["settings"]
    if settings != service_io.read(service_io.safe_path(root, record["stage_protocol"])):
        raise ValueError("Changed retained stage protocol")
    return {**plan, "evaluation_settings": settings, "selection": {"ranking": settings["ranking"]}}


def _verify_s4(root, plan, state, record, tasks):
    """Replay a round against its own protocol and the references available at admission."""
    matrix = "s4" in plan["evaluation_settings"]["sampling"]
    if not matrix and not plan.get("baseline_rule"):
        return
    execution = record["execution"]
    assessment = execution["assessment"]
    if assessment["verdict"] == "INCONCLUSIVE" and record["assessment"] == assessment:
        if not service_evidence.unsettled_s4_window(plan, record):
            return
    elif assessment["verdict"] not in ("PASS", "FAIL"):
        raise ValueError("Missing S4 execution decision")
    if assessment["reason"] in (
        "functional_check_rejected", "cold_operator_mismatch", "cold_operator_incorrect",
    ):
        if (("s4_mode" in execution and assessment["reason"] != "cold_operator_incorrect")
                or "s4_stop" in execution
                or assessment["verdict"] != "FAIL"):
            raise ValueError("Functional rejection conflicts with S4 evidence")
    elif execution.get("s4_mode") != ("matrix" if matrix else "task"):
        raise ValueError("Missing S4 execution")

    # A subsequent refresh may have changed both the stage and the reference epoch.
    history = {k: record[k] for k in ("conditions", "reference_epoch", "stage_id",
                                       "stage_protocol", "protocol_id") if k in record}
    history["attempts"] = state["attempts"][:state["attempts"].index(record)]
    original = {**record, "assessment": assessment}
    operator = None
    if plan["evaluation_settings"].get("verify_cold_operator"):
        from . import _cold_operator as operator

    reason = service_evidence.service_settlement_reason(
        root, plan, history, original, task_checks=tasks, operator=operator,
    )
    if reason == "incomplete_screening":
        if (record["assessment"].get("reason") != "incomplete_screening"
                or record["assessment"].get("verdict") != "INCONCLUSIVE"
                or record.get("assessment_before_settlement") != assessment):
            raise ValueError("Missing S4 screening deferral")
    elif reason:
        raise ValueError(reason)
    elif record["assessment"] != assessment:
        raise ValueError("Inconsistent S4 settlement")
    choice, selected = service_evidence.service_round_choice(plan, record, record["parent"])
    if (record.get("selected") is not selected
            or record.get("best_after") != (choice if selected else record["parent"])):
        raise ValueError("Inconsistent S4 selection")


def replay_multistage_project_attempt_evidence(session_root: Path, attempt_path: str) -> dict:
    def screening(root, path, record, replayed, sequential):
        check = replay_screening_attempt_evidence(root, path)
        if check["status"] != "verified" or check["attempt_id"] != record["attempt_id"]:
            raise ValueError("Project screening evidence could not be verified")
        tasks = check["l1_plan"]["task_checks"] if check["basis"] == "task_checks_pending" else ()
        return _screening.finalize(record, replayed, sequential=sequential, task_checks=tasks)

    return _replay_project_attempt(session_root, attempt_path, screening=screening)


def replay_screening_attempt_evidence(session_root: Path, attempt_path: str) -> dict:
    """Replay one retained L0 or L1 screening attempt offline without execution or writes."""
    try:
        root = Path(session_root)
        if root.is_symlink() or not root.is_dir():
            return _refuse("Session directory missing or symbolic", attempt_path)
        root = root.resolve()
        if (
            not isinstance(attempt_path, str)
            or not attempt_path
            or PurePosixPath(attempt_path).as_posix() != attempt_path
            or attempt_path == "."
        ):
            return _refuse("Invalid attempt path", attempt_path)
        directory = service_io.safe_path(root, attempt_path)
        if not directory.is_dir():
            return _refuse("Attempt directory missing", attempt_path)
        plan, state, mode = _load_control(root)
        level, config = _effective_level(plan)
        pending = state.get("pending")
        if (level in ("l1", _screening.LEVEL) and timing.versioned(config) and pending
                and pending.get("path") == attempt_path):
            attempt_id = pending["attempt_id"]
            path = service_io.safe_path(root, f".private/precheck-{attempt_id}.json")
            if _path_present(path):
                timing.read_admission(root, attempt_id, _read_strict_private_object(path))
        record, is_unrun = _find_settled_attempt(state, attempt_path, mode=mode)
        recorded_assessment = _verify_observation(root, record, attempt_path, mode=mode)
        if mode == "service" and "stage_transitions" in plan:
            plan = _stage_plan(root, plan, state, record)
        if level == "l0":
            return _replay_l0(
                root, directory, plan, state, config, record, recorded_assessment, attempt_path,
                mode=mode, is_unrun=is_unrun,
            )
        return _replay_l1(
            root, directory, plan, state, config, record, recorded_assessment, attempt_path,
            mode=mode, is_unrun=is_unrun,
        )
    except (
        OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError,
        RecursionError, MemoryError,
    ) as exc:
        return _refuse(str(exc), attempt_path)
