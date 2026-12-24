"""Record a bounded pre-check decision (L0 or L0->L1) before handing the same attempt to runtime."""

import json
import math
import time
from pathlib import Path

from ..evaluator import _diagnostics, _screening
from ..evaluator import _l1_gate as l1_gate
from ..evaluator import _static_check as checker
from ..executor import _git_worker, candidates
from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from ..records.artifact_primitives import file_lock
from ..records.atomic_json import durable_write_json
from ._round_worker import LOCK as RUNTIME_LOCK
from ._round_worker import child_command, child_directory

CONFIG = "candidate_static_check"
LEVEL_KEY = "candidate_pre_check"
RECORD = "static-check.json"
REPORT = "pre_check_report.json"
PRE_CHECK = "pre_check"
SCAN_LOCK = ".static-scan.lock"
ALLOW = {"clear", "no_change", "warning", "timeout"}
L0_TERMINAL = {
    "rejected", "clear", "no_change", "warning", "timeout",
    "session_ended", "cancelled", "input_changed", "version_changed",
}
_PRIVATE_DIR = ".private"
_PRIVATE_PRE_CHECK_KEYS = frozenset({
    "handoff", "l1_plan", "probe_receipt", "private_reason",
    "basis", "device_executed", "hard_gate_reasons", "scan_completed_at",
})


def private_audit_path(root: Path, attempt_id: str) -> Path:
    return service_io.safe_path(root, f"{_PRIVATE_DIR}/precheck-{attempt_id}.json")


def private_l0_handoff_path(root: Path, attempt_id: str) -> Path:
    return service_io.safe_path(root, f"{_PRIVATE_DIR}/precheck-l0-{attempt_id}.json")


def private_static_cache_path(root: Path) -> Path:
    return service_io.safe_path(root, f"{_PRIVATE_DIR}/static-cache")


def _handoff_bindings_match(pending: dict, record: dict) -> bool:
    check = pending[PRE_CHECK]
    return (
        record.get("attempt_id") == pending["attempt_id"]
        and record.get("baseline_id") == check["baseline_id"]
        and record.get("snapshot_id") == check["snapshot_id"]
        and record.get("workload_id") == check["workload_id"]
        and record.get("rules_version") == check["rules_version"]
        and l1_gate._deadlines_match(check["deadline"], record.get("deadline"))
        and l1_gate._valid_completed_at(
            record.get("completed_at"), started_at=check.get("started_at")
        ) is not None
    )


def persist_l0_handoff(root: Path, pending: dict, handoff: object) -> bool:
    """Persist a write-once attempt-bound L0 scan receipt with its completion timestamp."""
    if (
        not isinstance(handoff, dict)
        or handoff.get("handoff_version") != l1_gate.HANDOFF_VERSION
        or (handoff.get("raw_status") == "INCOMPLETE" and not l1_gate.handoff_has_block(handoff)
            and pending[PRE_CHECK].get("candidate_pre_check") != _screening.LEVEL)
        or not _handoff_bindings_match(pending, handoff)
    ):
        return False
    check = pending[PRE_CHECK]
    path = private_l0_handoff_path(root, pending["attempt_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "attempt_id": pending["attempt_id"],
        "baseline_id": check["baseline_id"],
        "snapshot_id": check["snapshot_id"],
        "workload_id": check["workload_id"],
        "rules_version": check["rules_version"],
        "deadline": check["deadline"],
        "completed_at": float(handoff["completed_at"]),
        "handoff": handoff,
    }
    try:
        durable_write_json(path, receipt, exclusive=True)
    except FileExistsError:
        return True
    return True


def read_l0_handoff(root: Path, pending: dict, *, exact=False) -> dict | None:
    """Load the persisted attempt-bound L0 scan receipt, failing closed on corruption."""
    path = private_l0_handoff_path(root, pending["attempt_id"])
    if not path.exists() and not path.is_symlink():
        return None
    receipt = _read_private_object(path)
    inner = receipt.get("handoff")
    if (
        not isinstance(inner, dict)
        or not _handoff_bindings_match(pending, receipt)
        or not _handoff_bindings_match(pending, inner)
        or (exact and not (
            receipt["deadline"] == inner["deadline"] == pending[PRE_CHECK]["deadline"]
        ))
        or not math.isclose(
            float(receipt["completed_at"]), float(inner["completed_at"]),
            rel_tol=0.0, abs_tol=0.0 if exact else 1e-6,
        )
    ):
        return {}
    return inner


def _read_private_object(path: Path) -> dict:
    # Route maps use candidate filenames as keys, including names such as digest.py.
    try:
        data = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def read_private_audit(root: Path, attempt_id: str) -> dict:
    return _read_private_object(private_audit_path(root, attempt_id))


def write_private_audit(root: Path, attempt_id: str, updates: dict) -> dict:
    path = private_audit_path(root, attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = read_private_audit(root, attempt_id)
    merged = {**current, **updates}
    durable_write_json(path, merged)
    return merged


def admit_handoff(pending, handoff, *, now):
    check = pending[PRE_CHECK]
    return _screening.admit(
        {"level": check.get("candidate_pre_check"), "s2": check.get("s2")}, handoff,
        attempt_id=pending["attempt_id"], baseline_id=check["baseline_id"],
        snapshot_id=check["snapshot_id"], workload_id=check["workload_id"],
        rules_version=check["rules_version"], deadline=check["deadline"],
        started_at=check.get("started_at"), now=now,
    )


def cancellation_at(directory: Path, attempt_id: str) -> float | None:
    path = service_io.safe_path(directory, "static-cancellation.json")
    if not path.exists():
        return None
    receipt = service_io.read(path)
    at = receipt.get("at")
    if receipt.get("attempt_id") != attempt_id or not service_io.finite_number(at):
        raise ValueError("Static cancellation receipt does not match the pending attempt")
    return at


def committed_probe_plan(root: Path, pending: dict) -> dict | None:
    check = pending[PRE_CHECK]
    audit = read_private_audit(root, pending["attempt_id"])
    if (audit.get("attempt_id") != pending["attempt_id"]
            or audit.get("snapshot_id") != check["snapshot_id"]):
        return None
    admitted = admit_handoff(pending, audit.get("handoff"), now=None)
    if admitted["action"] != "run_probes" or admitted["l1_plan"] != audit.get("l1_plan"):
        return None
    return admitted["l1_plan"]


def configuration(enabled, timeout, *, pre_check=None, l1_timeout=None):
    if type(enabled) is not bool:
        raise ValueError("Candidate static check must be explicitly enabled")
    if pre_check is not None and (
        type(pre_check) is not str or pre_check not in ("l0", "l1", _screening.LEVEL)
    ):
        raise ValueError("Candidate pre-check level must be 'l0', 'l1' or 'multistage'")
    if enabled and pre_check is not None:
        raise ValueError("Use either --candidate-pre-check or --candidate-static-check, not both")
    level = pre_check if pre_check is not None else ("l0" if enabled else None)
    if timeout is not None and (level is None or not service_io.positive_number(timeout)):
        raise ValueError(
            "A positive static-check timeout requires --candidate-pre-check "
            "or --candidate-static-check"
        )
    if l1_timeout is not None and (
        level not in ("l1", _screening.LEVEL) or not service_io.positive_number(l1_timeout)
    ):
        raise ValueError(
            "A positive L1 probe timeout requires --candidate-pre-check=l1 or multistage"
        )
    if level is None:
        return None
    config = {
        "level": level,
        "timeout_seconds": timeout or checker.DEFAULT_TIMEOUT,
        "rules_version": checker.rules_version(),
    }
    if level in ("l1", _screening.LEVEL):
        config.update({
            "l1_timeout_seconds": l1_timeout or l1_gate.DEFAULT_L1_TIMEOUT,
            "timing_version": 1,
            "l1_rules_version": l1_gate.rules_version(),
            "probe_thresholds": dict(l1_gate.DEFAULT_PROBE_THRESHOLDS),
        })
    return config


def effective_level(plan: dict) -> str | None:
    if LEVEL_KEY in plan:
        level = plan[LEVEL_KEY]
        if level not in ("l0", "l1", _screening.LEVEL, None):
            raise ValueError(f"Unsupported candidate_pre_check level in plan: {level!r}")
        return level
    return "l0" if plan.get(CONFIG) else None


def enabled(plan: dict) -> bool:
    return effective_level(plan) is not None


def has_check(record: dict | None) -> bool:
    return bool(record and ("static_check" in record or PRE_CHECK in record))


def binding(pending: dict) -> dict:
    return pending[PRE_CHECK] if PRE_CHECK in pending else pending["static_check"]


def target_entry_name(plan: dict) -> str:
    if plan.get("candidate_kind") != "file":
        return "candidate.py"
    return plan.get("candidate_target_path") or "candidate.py"


def candidate_files_for(root: Path, plan: dict, pending: dict) -> set[str]:
    directory = service_io.safe_path(root, pending["path"])
    candidate = service_io.safe_path(directory, plan["candidate_name"])
    return _candidate_files_from_path(candidate, target_entry_name(plan))


def begin(root, plan, pending, search_deadline, *, snapshot_id=None):
    if pending["kind"] != "round":
        return
    directory = root / pending["path"]
    level = effective_level(plan)
    if level is None:
        durable_write_json(directory / RECORD, {
            "status": "disabled", "candidate_id": pending["candidate_id"],
            "attempt_id": directory.name.removeprefix("attempt-"),
            "snapshot_id": pending.get("candidate_sha256") or pending["revision"],
        })
        return
    config = plan[CONFIG]
    started = pending["started_at"]
    candidate_deadline = started + config["timeout_seconds"]
    evaluation_deadline = min(search_deadline, pending.get("evaluation_deadline", search_deadline))
    baseline_id = plan.get("baseline_sha256") or config["baseline_id"]
    snap_id = pending.get("candidate_sha256") or snapshot_id
    w_id = service_io.screening_workload_id(plan)
    if level == "l0":
        pending["static_check"] = {
            **config,
            "candidate_pre_check": "l0",
            "status": "waiting",
            "feedback": checker.FEEDBACK["waiting"],
            "candidate_id": pending["candidate_id"],
            "attempt_id": pending["attempt_id"],
            "baseline_id": baseline_id,
            "snapshot_id": snap_id,
            "workload_id": w_id,
            "started_at": started,
            "deadline": min(candidate_deadline, evaluation_deadline),
            "candidate_deadline": candidate_deadline,
            "evaluation_deadline": evaluation_deadline,
            "search_deadline": search_deadline,
        }
        return
    # Issue #883: L0 + L1 total time belongs to the candidate's per-attempt evaluation budget.
    candidate_budget = started + plan["evaluation_timeout_seconds"]
    evaluation_deadline = min(evaluation_deadline, candidate_budget)
    pending["evaluation_deadline"] = evaluation_deadline
    pending[PRE_CHECK] = {
        "candidate_pre_check": level,
        **({"s2": config["s2"]} if level == _screening.LEVEL else {}),
        "phase": "l0_waiting",
        "verdict": "waiting",
        "feedback": checker.FEEDBACK["waiting"],
        "candidate_id": pending["candidate_id"],
        "attempt_id": pending["attempt_id"],
        "baseline_id": baseline_id,
        "snapshot_id": snap_id,
        "workload_id": w_id,
        "rules_version": config["rules_version"],
        "l1_rules_version": config["l1_rules_version"],
        "timeout_seconds": config["timeout_seconds"],
        "l1_timeout_seconds": config["l1_timeout_seconds"],
        "started_at": started,
        "deadline": min(candidate_deadline, evaluation_deadline),
        "candidate_deadline": candidate_deadline,
        "l1_deadline": None,
        "evaluation_deadline": evaluation_deadline,
        "search_deadline": search_deadline,
        "allow_downstream": False,
        "probe_cleanup_verified": True,
    }


def inputs(root, plan, pending):
    directory = service_io.safe_path(root, pending["path"])
    base = service_io.safe_path(root, plan["baseline_path"])
    candidate = service_io.safe_path(directory, plan["candidate_name"])
    baseline_id = plan.get("baseline_sha256") or plan[CONFIG]["baseline_id"]
    check = binding(pending)
    return base, candidate, baseline_id, check["snapshot_id"], check["rules_version"]


def freeze_precision(root: Path, plan: dict) -> None:
    """Bind a new multistage plan to the task owner's retained authorization scope."""
    from ..evaluator import _s0_precision

    task = root / "frozen"
    if plan["task_source"] == "project":
        task = task / "protocol"
    path = task / "s0-precision.json"
    policy = {"version": _s0_precision.VERSION, "allow": []}
    if path.exists() or path.is_symlink():
        policy = loads_strict(read_regular(path, 8192))
    _s0_precision.validate_policy(policy)
    plan[CONFIG].update(precision_policy=policy, rules_version=_s0_precision.rules_version())


def scan_options(plan: dict, pending: dict, *, root: Path | None = None) -> dict:
    level = effective_level(plan)
    options = {
        "mode": "l1" if level == _screening.LEVEL else level,
        "single_file_name": target_entry_name(plan),
    }
    if level == _screening.LEVEL:
        options["require_cleanup"] = True
        if "precision_policy" in plan[CONFIG]:
            options["precision_policy"] = plan[CONFIG]["precision_policy"]
    if level in ("l1", _screening.LEVEL):
        options.update(workload_id=pending[PRE_CHECK]["workload_id"],
                       attempt_id=pending["attempt_id"])
    if root is not None and "precision_policy" not in options:
        options["cache_dir"] = str(private_static_cache_path(root))
    return options


def require_version(plan):
    level = effective_level(plan)
    if level is None:
        return
    if level == _screening.LEVEL and "precision_policy" in plan[CONFIG]:
        from ..evaluator import _s0_precision

        _s0_precision.validate_policy(plan[CONFIG]["precision_policy"])
        expected = _s0_precision.rules_version()
    else:
        expected = checker.rules_version()
    if plan[CONFIG]["rules_version"] != expected:
        raise ValueError("Static check rules changed; use the frozen runtime to recover")
    if (level in ("l1", _screening.LEVEL)
            and plan[CONFIG].get("l1_rules_version") != l1_gate.rules_version()):
        raise ValueError("L1 pre-check rules changed; use the frozen runtime to recover")


class _Cancellation:
    def __init__(self, path):
        self.path = path

    def is_set(self):
        return self.path.exists()


def _candidate_files_from_path(candidate: Path, single_file_name: str = "candidate.py") -> set[str]:
    if candidate.is_file():
        return {single_file_name}
    if candidate.is_dir():
        return set(candidates.members(candidate))
    return set()


def _session_cache_for_scan(inputs, cancellation: Path) -> Path | None:
    try:
        attempt = cancellation.parent
        round_dir = attempt.parent
        rounds_dir = round_dir.parent
        root = rounds_dir.parent
        if (
            rounds_dir.name != "rounds"
            or not round_dir.name.startswith("round-")
            or not attempt.name.startswith("attempt-")
        ):
            return None
        if any(path.is_symlink() for path in (attempt, round_dir, rounds_dir, root)):
            return None
        plan_file = root / "plan.json"
        state_file = root / "state.json"
        if (
            plan_file.is_symlink()
            or not plan_file.is_file()
            or state_file.is_symlink()
            or not state_file.is_file()
        ):
            return None
        resolved_root = root.resolve()
        resolved_attempt = attempt.resolve()
        if (
            not Path(inputs[0]).resolve().is_relative_to(resolved_root)
            or not Path(inputs[1]).resolve().is_relative_to(resolved_attempt)
        ):
            return None
        return private_static_cache_path(root)
    except (OSError, ValueError, IndexError, TypeError):
        return None


def _run_scan(inputs, deadline, cancellation, *, options=None, candidate_files=None):
    """Kill a slow scanner and its Git children without involving the runtime evaluator."""
    effective_options = dict(options) if options else {}
    worker = "_s0_worker" if "precision_policy" in effective_options else "_static_check"
    if worker == "_static_check" and "cache_dir" not in effective_options:
        cache_path = _session_cache_for_scan(inputs, cancellation)
        if cache_path is not None:
            effective_options["cache_dir"] = str(cache_path)
    extra = (json.dumps(effective_options, ensure_ascii=True),) if effective_options else ()
    handoff = effective_options.get("mode") == "l1"
    if not handoff and candidate_files is None:
        candidate_files = _candidate_files_from_path(
            Path(inputs[1]), effective_options.get("single_file_name", "candidate.py")
        )
    with _git_worker.scratch(cancellation.parent, _git_worker.SCAN_PREFIX) as directory:
        run = _git_worker.run(
            child_command(f"inferrsi.harness.evaluator.{worker}", *inputs, deadline,
                          directory / "inputs", *extra),
            child_directory(), directory, deadline,
            cancellation=_Cancellation(cancellation),
        )
        if (effective_options.get("require_cleanup") and run["pid"] is not None
                and run["domain_empty"] is not True):
            return {"status": "cleanup_unverified"}
        if run["status"] == "completed":
            if handoff:
                result = _read_private_object(directory / "result.txt")
                if worker == "_s0_worker" and "handoff_version" in result:
                    result["cleanup_verified"] = run["domain_empty"] is True
                if (
                    result.get("handoff_version") == l1_gate.HANDOFF_VERSION
                    and not service_io.finite_number(result.get("completed_at"))
                ):
                    result["completed_at"] = time.time()
                return result
            try:
                report = service_io.read(directory / "result.txt")
                feedback = report.get("feedback")
                if report.get("status") in checker.REPORT_STATUSES and (
                    (isinstance(feedback, str) and _diagnostics.is_allowed_feedback(
                        feedback, fixed_set=checker.FIXED_FEEDBACK, candidate_files=candidate_files
                    ))
                    or report["status"] in checker.REFUSALS
                ):
                    return report
            except (OSError, ValueError):
                pass
        if run.get("cancellation_source") == "keyboard_interrupt":
            return {"cancel": True}
        return None if handoff else {"status": "waiting", "coverage_gaps": 1}


def scan(inputs, deadline, cancellation):
    """Run the 3-arg L0 scan entrypoint (compatible with monkeypatched callers)."""
    return _run_scan(inputs, deadline, cancellation)


_DEFAULT_SCAN = scan


def scan_l0(inputs, deadline, cancellation, *, options=None, candidate_files=None):
    """Run L0 scan, preserving 3-arg scan() when monkeypatched without a custom target."""
    if scan is not _DEFAULT_SCAN and (
        not options or options.get("single_file_name", "candidate.py") == "candidate.py"
    ):
        return scan(inputs, deadline, cancellation)
    return _run_scan(
        inputs, deadline, cancellation, options=options, candidate_files=candidate_files,
    )


def scan_handoff(inputs, deadline, cancellation, *, options):
    """Run L0 gatekeeper in handoff mode for L1 admission without writing static sidecars."""
    result = _run_scan(inputs, deadline, cancellation, options=options)
    if result is not None or not options.get("require_cleanup"):
        return result
    base, candidate, baseline_id, snapshot_id, version = inputs
    try:
        if (candidates.identity(base) != baseline_id
                or candidates.identity(candidate) != snapshot_id):
            return {"status": "input_changed"}
    except (OSError, ValueError):
        return {"status": "input_changed"}
    receipt = {
        "handoff_version": l1_gate.HANDOFF_VERSION, "raw_status": "INCOMPLETE",
        "attempt_id": options["attempt_id"], "workload_id": options["workload_id"],
        "baseline_id": baseline_id, "snapshot_id": snapshot_id, "rules_version": version,
        "deadline": deadline, "completed_at": time.time(), "findings": [],
        "status": "scan_incomplete", "cleanup_verified": True,
    }
    if "precision_policy" in options:
        receipt.update(passed=False, coverage_errors=["scan_incomplete", "s0_precision_unresolved"])
    return receipt


def reap_abandoned(root):
    for prefix, lock in ((_git_worker.SCAN_PREFIX, SCAN_LOCK),
                         (_git_worker.SEAL_PREFIX, RUNTIME_LOCK)):
        paths = {p.parent for p in root.glob(f"rounds/round-*/attempt-*/{prefix}*")}
        for path in paths:
            try:
                attempt = service_io.safe_path(root, path.relative_to(root).as_posix())
                with file_lock(service_io.safe_path(attempt, lock)):
                    _git_worker.reap(attempt, prefix)
            except (BlockingIOError, FileNotFoundError, ValueError):
                continue


def persist(root, state, pending, status, now, *, report=None, cancel=None, candidate_files=None):
    previous = pending["static_check"]
    feedback = checker.FEEDBACK.get(status)
    if feedback is None and report is not None:
        raw_feedback = report.get("feedback")
        if isinstance(raw_feedback, str) and _diagnostics.is_allowed_feedback(
            raw_feedback, fixed_set=checker.FIXED_FEEDBACK, candidate_files=candidate_files
        ):
            feedback = raw_feedback
        else:
            feedback = checker.RISK["comparison"]
    check = {**previous, "status": status,
             "feedback": feedback,
             "elapsed_seconds": max(0, now - previous["started_at"])}
    for key in ("blocks", "warnings", "coverage_gaps"):
        if report and report.get("status") == status and key in report:
            check[key] = report[key]
    if cancel:
        # Operator text stays in the audit record. It is not generation feedback.
        path = root / pending["path"] / "static-cancellation.json"
        if not path.exists():
            durable_write_json(path, {
                "reason": cancel, "attempt_id": pending["attempt_id"], "at": now,
            }, exclusive=True)
    # State is the commit point. A later reader repairs the sidecar from this record.
    pending["static_check"] = check
    durable_write_json(root / "state.json", state)
    retain_record(root, pending, candidate_files=candidate_files)


def persist_pre_check(
    root, state, pending, *, now=None, cancel=None, candidate_files=None, **updates
):
    """Atomically commit L1 pre-check state to state.json and private audit to .private."""
    previous = pending[PRE_CHECK]
    private_updates = {k: v for k, v in updates.items() if k in _PRIVATE_PRE_CHECK_KEYS}
    if private_updates:
        write_private_audit(root, pending["attempt_id"], {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": previous["snapshot_id"],
            **private_updates,
        })
    updated = {k: v for k, v in (previous | updates).items() if k not in _PRIVATE_PRE_CHECK_KEYS}
    if now is not None and updated.get("phase") == "settled" and "elapsed_seconds" not in updated:
        updated["elapsed_seconds"] = max(0, now - previous["started_at"])
    if cancel:
        path = root / pending["path"] / "static-cancellation.json"
        if not path.exists():
            durable_write_json(path, {
                "reason": cancel, "attempt_id": pending["attempt_id"], "at": now,
            }, exclusive=True)
    pending[PRE_CHECK] = updated
    durable_write_json(root / "state.json", state)
    if "l1_settlement" not in updated:
        retain_record(root, pending, candidate_files=candidate_files)
    return updated


def retain_record(root, pending, *, candidate_files=None):
    if "static_check" in pending:
        path = service_io.safe_path(root, pending["path"] + "/" + RECORD)
        check = pending["static_check"]
        if not path.is_file() or service_io.read(path) != check:
            durable_write_json(path, check)
        if check["status"] in L0_TERMINAL:
            report_path = service_io.safe_path(root, pending["path"] + "/" + REPORT)
            report_doc = l1_gate.build_public_report("l0", check)
            if not report_path.is_file() or service_io.read(report_path) != report_doc:
                durable_write_json(report_path, report_doc)
        return
    if PRE_CHECK not in pending:
        return
    pc = pending[PRE_CHECK]
    if pc.get("candidate_pre_check") == _screening.LEVEL:
        return
    settled = pc.get("phase") == "settled" or (
        "phase" not in pc and "assessment" in pending
    )
    if not settled or pc.get("verdict") not in l1_gate.L1_VERDICTS:
        return
    feedback = pc.get("feedback")
    if not isinstance(feedback, str) or not _diagnostics.is_allowed_feedback(
        feedback, fixed_set=l1_gate.L1_FIXED_FEEDBACK, candidate_files=candidate_files
    ):
        raise ValueError("Refusing to publish unvalidated pre-check feedback")
    report_path = service_io.safe_path(root, pending["path"] + "/" + REPORT)
    report_doc = l1_gate.build_public_report("l1", pc)
    if not report_path.is_file() or service_io.read(report_path) != report_doc:
        durable_write_json(report_path, report_doc)


def repair_reports(root, plan, state):
    """Rebuild missing terminal pre_check_report.json files for settled attempts."""
    if not enabled(plan) or effective_level(plan) == _screening.LEVEL:
        return
    candidates_list = []
    for bucket in ("rounds", "attempts", "unrun_attempts"):
        items = state.get(bucket)
        if isinstance(items, list):
            candidates_list.extend(items)
    if isinstance(state.get("pending"), dict):
        candidates_list.append(state["pending"])
    for record in candidates_list:
        if not isinstance(record, dict) or "path" not in record or not has_check(record):
            continue
        cand_files = candidate_files_for(root, plan, record)
        retain_record(root, record, candidate_files=cand_files)


def outcome(check, now, report=None, cancel=None, *, evaluation_deadline=None):
    if check["status"] != "waiting":
        return check["status"]
    if cancel and now < check["deadline"]:
        return "cancelled"
    # Older pending attempts retain the stage cutoff on the enclosing attempt.
    evaluation_deadline = check.get("evaluation_deadline", evaluation_deadline)
    if now >= check["search_deadline"] or (
        evaluation_deadline is not None and now >= evaluation_deadline
    ):
        return "session_ended"
    if now >= check["deadline"]:
        return "timeout"
    return report["status"] if report else "waiting"


def recovery_action(pending):
    return ("recover_static_candidate_attempt" if has_check(pending)
            else "recover_existing_attempt_without_relaunch")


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


def _downstream_stage_label(record: dict, level: str, check: dict) -> str:
    if "assessment" not in record:
        return "下游评测进行中" if _pending_downstream_active(record) else "未开始"
    execution = record.get("execution")
    assessment = record.get("assessment") or {}
    if execution is None or execution.get("status") == "not_started":
        return "未执行"
    verdict = assessment.get("verdict")
    status = assessment.get("status")
    passed = (
        check["status"] in ("clear", "warning", "no_change")
        if level == "l0" else check.get("verdict") == "PASS"
    )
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


def sanitize_record(record: dict) -> dict:
    """Strip private L1 handoff/plan/probe fields before persisting public observation records."""
    if not record or PRE_CHECK not in record:
        return record
    pc = record[PRE_CHECK]
    return {
        **record,
        PRE_CHECK: {
            "candidate_pre_check": pc.get("candidate_pre_check", "l1"),
            "verdict": pc["verdict"],
            "feedback": pc["feedback"],
            "pre_check_status": _pre_check_stage_label("l1", pc["verdict"]),
            "downstream_status": _downstream_stage_label(record, "l1", pc),
        },
    }


def public(record):
    if not record:
        return record
    if "box_recovery" in record:
        record = {key: item for key, item in record.items() if key != "box_recovery"}
    if "static_check" in record:
        check = record["static_check"]
        return {
            **record,
            "static_check": {key: check[key] for key in ("status", "feedback")},
            "pre_check": {
                "candidate_pre_check": "l0",
                "status": check["status"],
                "feedback": check["feedback"],
                "pre_check_status": _pre_check_stage_label("l0", check["status"]),
                "downstream_status": _downstream_stage_label(record, "l0", check),
            },
        }
    return sanitize_record(record)


def _pending_downstream_active(pending) -> bool:
    if not isinstance(pending, dict) or not has_check(pending):
        return False
    if "static_check" in pending:
        return pending["static_check"].get("status") in ALLOW
    pc = pending[PRE_CHECK]
    return (pc.get("phase") == "settled" and pc.get("allow_downstream") is True
            and pc.get("probe_cleanup_verified") is True)


def latest(state, key):
    records = [items[-1] for kind in (key, "unrun_attempts") if (items := state.get(kind))]
    pending = state.get("pending")
    if _pending_downstream_active(pending):
        records.append(pending)
    if not records:
        return None
    return public(max(records, key=lambda item: item["started_at"]))
