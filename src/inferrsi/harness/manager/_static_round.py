"""Record a bounded static decision before handing the same attempt to runtime."""

from ..evaluator import _static_check as checker
from ..executor import _git_worker
from ..records import service_io
from ..records.artifact_primitives import file_lock
from ..records.atomic_json import durable_write_json
from ._round_worker import LOCK as RUNTIME_LOCK
from ._round_worker import child_command, child_directory

CONFIG = "candidate_static_check"
RECORD = "static-check.json"
SCAN_LOCK = ".static-scan.lock"
ALLOW = {"clear", "no_change", "warning", "timeout"}


def configuration(enabled, timeout):
    if type(enabled) is not bool:
        raise ValueError("Candidate static check must be explicitly enabled")
    if timeout is not None and (not enabled or not service_io.positive_number(timeout)):
        raise ValueError("A positive static-check timeout requires --candidate-static-check")
    return {"timeout_seconds": timeout or checker.DEFAULT_TIMEOUT,
            "rules_version": checker.rules_version()} if enabled else None


def begin(root, plan, pending, search_deadline, *, snapshot_id=None):
    if pending["kind"] != "round":
        return
    directory = root / pending["path"]
    if CONFIG not in plan:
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
    pending["static_check"] = {
        **config, "status": "waiting", "feedback": checker.FEEDBACK["waiting"],
        "candidate_id": pending["candidate_id"], "attempt_id": pending["attempt_id"],
        "snapshot_id": pending.get("candidate_sha256") or snapshot_id,
        "started_at": started,
        "deadline": min(candidate_deadline, evaluation_deadline),
        "candidate_deadline": candidate_deadline, "evaluation_deadline": evaluation_deadline,
        "search_deadline": search_deadline,
    }


def inputs(root, plan, pending):
    directory = service_io.safe_path(root, pending["path"])
    base = service_io.safe_path(root, plan["baseline_path"])
    candidate = service_io.safe_path(directory, plan["candidate_name"])
    baseline_id = plan.get("baseline_sha256") or plan[CONFIG]["baseline_id"]
    check = pending["static_check"]
    return base, candidate, baseline_id, check["snapshot_id"], check["rules_version"]


def require_version(plan):
    if plan[CONFIG]["rules_version"] != checker.rules_version():
        raise ValueError("Static check rules changed; use the frozen runtime to recover")


class _Cancellation:
    def __init__(self, path):
        self.path = path

    def is_set(self):
        return self.path.exists()


def scan(inputs, deadline, cancellation):
    """Kill a slow scanner and its Git children without involving the runtime evaluator."""
    with _git_worker.scratch(cancellation.parent, _git_worker.SCAN_PREFIX) as directory:
        run = _git_worker.run(
            child_command("inferrsi.harness.evaluator._static_check", *inputs, deadline,
                          directory / "inputs"),
            child_directory(), directory, deadline,
            cancellation=_Cancellation(cancellation),
        )
        if run["status"] == "completed":
            try:
                report = service_io.read(directory / "result.txt")
                if report.get("status") in checker.REPORT_STATUSES and (
                    report.get("feedback") in checker.FIXED_FEEDBACK
                    or report["status"] in checker.REFUSALS
                ):
                    return report
            except (OSError, ValueError):
                pass
        if run.get("cancellation_source") == "keyboard_interrupt":
            return {"cancel": True}
        return {"status": "waiting", "coverage_gaps": 1}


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


def persist(root, state, pending, status, now, *, report=None, cancel=None):
    previous = pending["static_check"]
    check = {**previous, "status": status,
             "feedback": checker.FEEDBACK.get(status) or report["feedback"],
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
    retain_record(root, pending)


def retain_record(root, pending):
    path = service_io.safe_path(root, pending["path"] + "/" + RECORD)
    check = pending["static_check"]
    if not path.is_file() or service_io.read(path) != check:
        durable_write_json(path, check)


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
    return ("recover_static_candidate_attempt" if "static_check" in pending
            else "recover_existing_attempt_without_relaunch")


def public(record):
    if not record or "static_check" not in record:
        return record
    check = record["static_check"]
    return {**record, "static_check": {key: check[key] for key in ("status", "feedback")}}


def latest(state, key):
    if not state.get("unrun_attempts"):
        return public(state[key][-1]) if state[key] else None
    records = [items[-1] for kind in (key, "unrun_attempts") if (items := state.get(kind))]
    return public(max(records, key=lambda item: item["started_at"], default=None))
