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
from . import _diagnostics, _l1_gate, _static_check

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
        return plan, state, "sequential"

    if "service_lifetime" in plan and not isinstance(plan["service_lifetime"], dict):
        raise ValueError("Invalid service_lifetime policy")
    service_lifetime = plan.get("service_lifetime")
    uses_service = (
        (isinstance(service_lifetime, dict) and service_lifetime.get("scope") == "attempt")
        or plan.get("evaluation_mode") == "service_reuse"
        or plan.get("schema_version") == 3
        or manifest.get("evaluation_mode") == "service_reuse"
    )
    if uses_service:
        settings = plan.get("evaluation_settings")
        if (
            plan.get("evaluation_mode") != "service_reuse"
            or plan.get("schema_version") != 3
            or state.get("schema_version") != 2
            or not isinstance(settings, dict)
            or manifest.get("evaluation_mode") != "service_reuse"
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
        if level not in ("l0", "l1", None):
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
    if level == "l1":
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


def _workload_id(plan: dict) -> str:
    if existing := plan.get("workload_id"):
        return str(existing)
    return digest({
        "task": plan.get("task"),
        "evaluation_mode": plan.get("evaluation_mode"),
        "conditions": plan.get("conditions"),
        "evaluation_settings": plan.get("evaluation_settings"),
    })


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
        or check.get("workload_id") != _workload_id(plan)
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
            handoff.get("raw_status") == "INCOMPLETE" and not _l1_gate.handoff_has_block(handoff)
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
        or not math.isclose(
            float(receipt["completed_at"]), float(inner["completed_at"]),
            rel_tol=0.0, abs_tol=1e-6,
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


def _load_l1_thresholds(root: Path, config: dict) -> tuple[dict | None, str | None]:
    if "l1_manifest_id" not in config:
        return config["probe_thresholds"], None
    try:
        path = service_io.safe_path(root, _L1_MANIFEST_PATH)
        frozen = _read_strict_private_object(path)
        if digest(frozen) != config["l1_manifest_id"] or not isinstance(
            frozen.get("thresholds"), dict
        ):
            raise ValueError("Frozen L1 probe manifest changed or is missing")
        return frozen["thresholds"], None
    except (OSError, ValueError, RecursionError) as exc:
        return None, str(exc)


def _has_l1_cleanup_confirmation(
    root: Path, state: dict, attempt_id: str, attempt_path: str,
) -> bool:
    confirmed = False
    events = state.get("recovery_events", ())
    if not isinstance(events, (list, tuple)):
        raise ValueError("Invalid recovery_events collection in state")
    for event in events:
        if (
            isinstance(event, dict)
            and event.get("kind") == "cleanup_inspection"
            and event.get("attempt_id") == attempt_id
            and event.get("stage") == "l1"
        ):
            proof_path = event.get("path")
            if not isinstance(proof_path, str) or not proof_path:
                raise ValueError("Retained L1 cleanup inspection is missing proof path")
            proof = _read_service_io_object(service_io.safe_path(root, proof_path))
            if proof.get("attempt_id") != attempt_id or proof.get("cleanup_complete") is not True:
                raise ValueError("Retained L1 cleanup inspection proof is incomplete")
            confirmed = True
    confirmations = state.get("recovery_confirmations", ())
    if not isinstance(confirmations, (list, tuple)):
        raise ValueError("Invalid recovery_confirmations collection in state")
    for ref in confirmations:
        if isinstance(ref, dict) and ref.get("attempt") == attempt_path:
            rel = ref.get("path")
            expected_sha = ref.get("sha256")
            if (
                not isinstance(rel, str)
                or not rel
                or not isinstance(expected_sha, str)
                or not expected_sha
            ):
                raise ValueError("Retained recovery confirmation reference is malformed")
            raw = _read_regular_bytes(root, rel, limit=1024 * 1024)
            if hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ValueError("Retained recovery record changed")
            doc = json.loads(raw)
            if (
                not isinstance(doc, dict)
                or doc.get("schema_version") != 1
                or doc.get("session") != root.name
                or doc.get("attempt") != attempt_path
            ):
                raise ValueError("Retained recovery record belongs to another attempt")
            confirmed = True
    return confirmed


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
    workload_id = _workload_id(plan)

    audit = _read_strict_private_object(
        service_io.safe_path(root, f".private/precheck-{attempt_id}.json"),
    )
    recorded_basis = audit.get("basis")
    if not isinstance(recorded_basis, str) or not recorded_basis:
        raise ValueError("Private L1 audit record is missing basis")

    verified_snapshot = _verify_snapshots_and_frozen(
        root, directory, plan, state, config, record,
        mode=mode,
        allow_input_changed=recorded_basis == "input_changed",
        allow_version_changed=recorded_basis == "version_changed",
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
        directory, plan, allow_missing=recorded_basis == "input_changed",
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
    )
    audit_handoff = audit.get("handoff")
    if l0_receipt_handoff is not None:
        if audit_handoff is not None and audit_handoff != l0_receipt_handoff:
            raise ValueError("Private L1 audit handoff differs from write-once L0 receipt")
        handoff = l0_receipt_handoff
    else:
        if _should_have_l0_receipt(
            audit_handoff,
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

    probe_status: str | None = None
    receipt: dict | None = None
    expected_audit_receipt: dict | None = None
    if finished_receipt is not None:
        if "measurement_id" in finished_receipt["evidence"]:
            expected_id = finished_receipt["evidence"]["measurement_id"]
            if device_result is None or digest(device_result) != expected_id:
                raise ValueError("L1 device measurement changed after completion")
            receipt = {
                **finished_receipt,
                "measurement_id": expected_id,
                "evidence": device_result["evidence"],
            }
            expected_audit_receipt = {k: v for k, v in receipt.items() if k != "evidence"}
        else:
            receipt = finished_receipt
            expected_audit_receipt = finished_receipt
        probe_status = finished_receipt["status"]
    elif accepted_receipt is not None:
        if device_result is not None:
            ev_status = device_result["evidence"].get("status")
            probe_status = (
                ev_status if ev_status in ("timeout", "expired", "input_changed") else "finished"
            )
            receipt = {
                **device_result,
                "measurement_id": digest(device_result),
                "status": probe_status,
                "cleanup_verified": False,
            }
            expected_audit_receipt = {k: v for k, v in receipt.items() if k != "evidence"}
        else:
            probe_status = "unconfirmed_cleanup"
    elif device_result is not None:
        raise ValueError("Orphaned L1 device measurement without worker receipt")

    admitted = None
    completed_at = None
    if handoff is not None:
        admitted = _l1_gate.admit_handoff(
            handoff,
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
    thresholds, manifest_error = _load_l1_thresholds(root, config)
    if manifest_error is not None and recorded_basis != "input_changed":
        raise ValueError(manifest_error)

    if (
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
                and admitted.get("basis") in ("no_change", "static_only", "unmappable_warn")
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
            if receipt is not None:
                if (
                    receipt.get("cleanup_verified") is not True
                    and not _has_l1_cleanup_confirmation(root, state, attempt_id, attempt_path)
                ):
                    raise ValueError("Settled L1 probe receipt lacks confirmed cleanup")
                finished_at = float(receipt["finished_at"])
                earliest_l1_deadline = (
                    max(started_at_f, float(completed_at or started_at_f))
                    + float(config["l1_timeout_seconds"])
                )
                if finished_at >= outer_deadline_f:
                    evidence = {"status": "expired"}
                elif recorded_basis == "l1_timeout" and finished_at >= earliest_l1_deadline:
                    evidence = {"status": "timeout"}
                else:
                    evidence = dict(receipt["evidence"])
                    if probe_status in ("timeout", "expired"):
                        evidence["status"] = probe_status
            elif probe_status == "unconfirmed_cleanup":
                if not _has_l1_cleanup_confirmation(root, state, attempt_id, attempt_path):
                    raise ValueError("Interrupted L1 probe lacks confirmed cleanup record")
                evidence = {
                    "status": "inconclusive",
                    "reason": "l1_probe_interrupted_cleanup_confirmed",
                }
            elif recorded_basis == "session_ended":
                evidence = {"status": "expired"}
            elif recorded_basis == "l1_timeout":
                evidence = {"status": "timeout"}
            elif recorded_basis == "cancelled" and effective_cancelled_at is not None:
                evidence = {
                    "status": "inconclusive",
                    "reason": "l1_probe_interrupted_cleanup_confirmed",
                }
            else:
                raise ValueError("Settled L1 probe attempt is missing worker receipts")

            recomputed = _l1_gate.evaluate_probe_evidence(
                recomputed_l1_plan,
                evidence,
                candidate_files=cand_files,
                candidate_root=directory / plan["candidate_name"],
                thresholds=thresholds,
            )
            timely_failure = (
                recomputed["verdict"] == "FAIL"
                and receipt is not None
                and (
                    effective_cancelled_at is None
                    or float(receipt["finished_at"]) < effective_cancelled_at
                )
            )
            if not timely_failure:
                if effective_cancelled_at is not None:
                    recomputed = {
                        "verdict": "INCONCLUSIVE",
                        "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                        "basis": "cancelled",
                        "private_reason": "cancelled",
                        "allow_downstream": False,
                        "device_executed": evidence.get("device_executed") is True,
                    }
                elif (
                    recorded_basis == "session_ended"
                    and audit.get("private_reason") == "session_ended"
                ):
                    recomputed = {
                        "verdict": "INCONCLUSIVE",
                        "feedback": _l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                        "basis": "session_ended",
                        "private_reason": "session_ended",
                        "allow_downstream": False,
                        "device_executed": evidence.get("device_executed") is True,
                    }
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
        "candidate_pre_check": "l1",
        "verdict": verdict,
        "feedback": feedback,
        "pre_check_status": _pre_check_stage_label("l1", verdict),
        "downstream_status": _downstream_stage_label(record, "l1", verdict),
    }
    if pc != expected_pc:
        raise ValueError("Recorded pre_check summary differs from recomputed L1 decision")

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
        "level": "l1",
        "attempt_path": attempt_path,
        "attempt_id": attempt_id,
        "verdict": verdict,
        "feedback": feedback,
        "allow_downstream": recomputed["allow_downstream"],
        "basis": recomputed["basis"],
        "device_executed": recomputed["device_executed"],
        "public_report": expected_report,
        "assessment_status": recorded_assessment.get("status"),
        "recorded_verdict": recorded_assessment.get("verdict"),
        "hard_gate_reasons": recomputed.get("hard_gate_reasons"),
        "l1_plan": recomputed_l1_plan,
    }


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
        record, is_unrun = _find_settled_attempt(state, attempt_path, mode=mode)
        recorded_assessment = _verify_observation(root, record, attempt_path, mode=mode)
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
