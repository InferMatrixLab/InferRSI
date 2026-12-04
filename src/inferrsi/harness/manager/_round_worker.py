"""Accept an opted-in runtime attempt once, independently of the Manager process."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from ..executor import TaskProtocolError, _git_worker, candidates
from ..executor._ordinary import validate_frozen_files
from ..records import service_io
from ..records.artifact_primitives import file_lock
from ..records.atomic_json import durable_write_json

ACCEPTED = "runtime-accepted.json"
FINISHED = "runtime-finished.json"
LOCK = ".runtime-worker.lock"
SUCCEEDED, EXPIRED = "finished", "expired"
_REVISION = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")


def child_command(module, *args):
    # Bind coordinator imports without adding its site-packages to the target environment.
    bootstrap = ("import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
                 "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
    return [sys.executable, "-B", "-c", bootstrap, str(child_directory()), module, *map(str, args)]


def child_directory():
    return Path(__file__).resolve().parents[3]


def _record(directory, name, attempt_id):
    path = service_io.safe_path(directory, name)
    if not path.exists():
        return None
    record = service_io.read(path)
    if record.get("attempt_id") != attempt_id:
        raise ValueError("Runtime worker receipt belongs to another attempt")
    return record


def accepted(directory, attempt_id):
    return _record(directory, ACCEPTED, attempt_id) is not None


def _dispatch_state(directory, attempt_id, deadline):
    # A missing receipt is authoritative only while no worker can publish it.
    try:
        with file_lock(service_io.safe_path(directory, LOCK)):
            if result := _record(directory, FINISHED, attempt_id):
                return result["status"]
            if accepted(directory, attempt_id):
                return "recover"
            return EXPIRED if time.time() >= deadline else None
    except BlockingIOError:
        return "running"


def dispatch(root, pending, deadline):
    """Return a persisted outcome, a live worker, or an attempt needing normal recovery."""
    directory = service_io.safe_path(root, pending["path"])
    attempt_id = pending["attempt_id"]
    if state := _dispatch_state(directory, attempt_id, deadline):
        return "recover" if state == SUCCEEDED else state
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    with subprocess.Popen(
        child_command("inferrsi.harness.manager._round_worker", root, pending["path"]),
        cwd=child_directory(), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options,
    ) as worker:
        worker.wait()
    if state := _dispatch_state(directory, attempt_id, deadline):
        return state
    raise ValueError("Runtime worker exited before acknowledging the attempt")


def _check_binding(pending):
    from ._static_round import binding

    return binding(pending)


def _seal_service_candidate(directory, plan, pending, deadline):
    source = service_io.safe_path(directory, plan["candidate_name"])
    snapshot_id = _check_binding(pending)["snapshot_id"]
    repo = service_io.safe_path(directory, "source-git")
    with _git_worker.scratch(directory, _git_worker.SEAL_PREFIX) as scratch:
        staging = scratch / "inputs"
        run = _git_worker.run(
            child_command("inferrsi.harness.executor._service_snapshot_git", staging, source,
                          snapshot_id, deadline),
            child_directory(), scratch, deadline,
        )
        if run["status"] == "timeout" or time.time() >= deadline:
            return None
        if run["status"] != "completed":
            raise ValueError("Could not seal the retained service candidate")
        revision = (scratch / "result.txt").read_text(encoding="ascii").strip()
        if not _REVISION.fullmatch(revision):
            raise ValueError("Service candidate seal did not return a Git revision")
        if repo.exists():
            repo.rename(scratch / "previous")  # A prior worker stopped before acknowledging.
        staging.rename(repo)
    return {"revision": revision, "snapshot_id": snapshot_id}


def bound_service_pending(directory, pending, receipt=None):
    if pending["revision"] is not None:
        return pending
    if receipt is None:
        receipt = _record(directory, ACCEPTED, pending["attempt_id"])
    revision = receipt.get("revision") if receipt else None
    if (not receipt or receipt.get("snapshot_id") != _check_binding(pending)["snapshot_id"]
            or not isinstance(revision, str) or not _REVISION.fullmatch(revision)):
        raise ValueError("Runtime receipt does not bind the retained service candidate")
    return {**pending, "revision": revision,
            "source_repo": str(service_io.safe_path(directory, "source-git"))}


def _execute(root, directory, plan, state, pending, deadline):
    from ..executor import execute_ordinary, execute_service_attempt
    from ..executor._ordinary import execute_project_single_side

    service = plan.get("evaluation_mode") == "service_reuse"
    sequential = plan.get("schema_version") == 4
    receipt = directory / "execution/execution.json"
    try:
        if candidates.identity(directory / plan["candidate_name"]) != (
            _check_binding(pending)["snapshot_id"]
        ):
            raise ValueError("Retained candidate changed before runtime evaluation")
        if candidates.identity(root / plan["baseline_path"]) != (
            plan.get("baseline_sha256") or plan["candidate_static_check"]["baseline_id"]
        ):
            raise ValueError("Retained baseline changed before runtime evaluation")
        if service:
            from ._state import _retained_service_plan

            plan = _retained_service_plan(root, plan, state)
        else:
            validate_frozen_files(root / "frozen", plan["frozen_files"])
        if time.time() >= deadline:
            return EXPIRED
        if service:
            if pending["kind"] == "round":
                from ..evaluator import reference_guard, service_assessment

                guard = plan.get("comparison", {}).get("reference_guard")
                reason = reference_guard.evaluate_reference_guard_precheck(
                    guard, pending.get("reference_guard_before"), now=pending["started_at"],
                )
                if reason:
                    result = {
                        "status": "completed", "steps": [], "reference_guard_precheck": reason,
                        "assessment": service_assessment("INCONCLUSIVE", reason),
                        "cleanup_verified": True, "elapsed_seconds": 0,
                    }
                    receipt.parent.mkdir(exist_ok=True)
                    durable_write_json(receipt, result)
                    return SUCCEEDED
            result = execute_service_attempt(root, directory, plan, pending, deadline)
        elif sequential:
            result = execute_project_single_side(root, directory, plan, deadline, pending)
        else:
            result = execute_ordinary(root, directory, plan, deadline)
    except (Exception, SystemExit) as error:
        if receipt.is_file():
            result = json.loads(receipt.read_text(encoding="utf-8"))
            if service and result.get("assessment") is None:
                raise
        elif service:
            from ..evaluator import service_assessment

            result = {"assessment": service_assessment("INCONCLUSIVE", "runtime_worker_error"),
                      "cleanup_verified": None}
        elif sequential:
            durable_write_json(directory / "coordinator-error.json", {
                "type": type(error).__name__, "error": str(error),
            })
            return SUCCEEDED
        else:
            result = {"status": "error", "returncode": None, "cleanup_verified": None,
                      "coordinator_error": str(error)}
            if isinstance(error, (TaskProtocolError, SystemExit)):
                result["coordinator_error_type"] = (
                    error.type_name if isinstance(error, TaskProtocolError) else "SystemExit"
                )
    receipt.parent.mkdir(exist_ok=True)
    durable_write_json(receipt, result)
    return SUCCEEDED


def accept(root, directory, relative):
    from ._state import _control, _require_writable_service

    plan, state = _control(root)
    pending = state["pending"]
    if state.get("integrity_error") or pending is None or pending["path"] != relative:
        return
    attempt_id = pending["attempt_id"]
    if accepted(directory, attempt_id) or _record(directory, FINISHED, attempt_id):
        return
    deadline = pending.get("evaluation_deadline", _check_binding(pending)["search_deadline"])
    status = EXPIRED
    receipt = {"attempt_id": attempt_id}
    service = plan.get("evaluation_mode") == "service_reuse"
    if service:
        _require_writable_service(plan)
    if service and pending["revision"] is None and time.time() < deadline:
        if binding := _seal_service_candidate(directory, plan, pending, deadline):
            receipt.update(binding)
            pending = bound_service_pending(directory, pending, receipt)
    if time.time() < deadline and (not service or pending["revision"] is not None):
        if service and "pre_check" in pending:
            receipt["accepted_at"] = time.time()
        durable_write_json(directory / ACCEPTED, receipt, exclusive=True)
        status = _execute(root, directory, plan, state, pending, deadline)
    durable_write_json(directory / FINISHED, {"attempt_id": attempt_id, "status": status},
                       exclusive=True)


def main():
    root, relative = Path(sys.argv[1]), sys.argv[2]
    directory = service_io.safe_path(root, relative)
    try:
        with file_lock(service_io.safe_path(directory, LOCK)):
            accept(root, directory, relative)
    except BlockingIOError:
        return  # Another launcher reached the same attempt before this process.


if __name__ == "__main__":
    main()
