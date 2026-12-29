"""Run one admitted L1 attempt inside a single scheduler allocation."""

import json
import sys
import time
from pathlib import Path

from ..executor.artifact_sandbox import read_regular
from ..executor.local_process import run_device_allocation
from ..executor.protocol_child import loads_strict
from ..records import service_io
from ..records.artifact_primitives import digest, file_lock
from ..records.atomic_json import durable_write_json
from . import _l1_manifest, _static_round
from ._round_worker import child_command, child_directory

TICKET = ".l1-device-admission"
DEVICE_LOCK = ".l1-device.lock"


def _workspace(root, attempt_id):
    return service_io.safe_path(root, f".private/l1-device-{attempt_id}")


def revoke(directory):
    """Called with the L1 worker lock held. A queued child cannot start after recovery."""
    ticket = service_io.safe_path(directory, TICKET)
    if ticket.exists():
        with file_lock(service_io.safe_path(directory, DEVICE_LOCK)):
            ticket.unlink()


def measurement(root, attempt_id, snapshot_id):
    path = _workspace(root, attempt_id) / "result.json"
    if not path.exists():
        return None
    result = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
    if (not isinstance(result, dict) or result.get("attempt_id") != attempt_id
            or result.get("snapshot_id") != snapshot_id
            or not service_io.finite_number(result.get("finished_at"))
            or not isinstance(result.get("evidence"), dict)):
        raise ValueError("Invalid attempt-bound L1 device measurement")
    if "details_id" in result:
        details = service_io.safe_path(path.parent, "full-evidence.json")
        if not details.is_file() or _l1_manifest.asset_id(details) != result["details_id"]:
            raise ValueError("L1 device measurement details changed after completion")
    return result


def _publish(work, record):
    # Keep unusually large per-shape traces out of the bounded recovery receipt.
    size = len(json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")) + 1
    if size > service_io.JSON_SIZE_LIMIT:
        evidence = record["evidence"]
        details = work / "full-evidence.json"
        durable_write_json(details, evidence, exclusive=True)
        record["details_id"] = _l1_manifest.asset_id(details)
        record["evidence"] = {
            key: value for key, value in evidence.items() if key not in (
                "workloads", "loaded_runtime", "loaded_entry_sha256",
            )
        }
        if evidence.get("stage") == "S2":
            record["evidence"]["workloads"] = {
                workload: {"cases": [
                    {key: row[key] for key in ("shape", "stride", "dtype", "trace_path")
                     if key in row} for row in details["cases"]
                ]} for workload, details in evidence.get("workloads", {}).items()
            }
    durable_write_json(work / "result.json", record, exclusive=True)


class _Cancellation:
    def __init__(self, directory, attempt_id, deadline):
        self.directory = directory
        self.attempt_id = attempt_id
        self.deadline = deadline

    def requested(self):
        at = _static_round.cancellation_at(self.directory, self.attempt_id)
        return at is not None and at < self.deadline

    def is_set(self):
        try:
            return self.requested()
        except (OSError, ValueError):
            return True


def receipt(result, *, cleanup_verified):
    return {"status": result["evidence"]["status"], "measurement_id": digest(result),
            "measured_at": result["finished_at"], "cleanup_verified": cleanup_verified}


def schedule(root, pending, deadline, *, python, scheduler_prefix=None, preparation_seconds=None):
    directory = service_io.safe_path(root, pending["path"])
    work = _workspace(root, pending["attempt_id"])
    work.mkdir(mode=0o700, parents=True)
    submitted = time.time()
    ticket = {"submitted_at": submitted}
    if preparation_seconds is not None:
        ticket["preparation_seconds"] = preparation_seconds
    durable_write_json(directory / TICKET, ticket, exclusive=True)
    child = child_command(__name__, root, pending["path"], pending["attempt_id"])
    child[0] = python
    run = run_device_allocation(
        child, child_directory(), work, time.monotonic() + max(0, deadline - time.time()),
        scheduler_prefix=scheduler_prefix,
        cancellation=_Cancellation(directory, pending["attempt_id"], deadline),
    )
    try:
        revoke(directory)
    except BlockingIOError:
        # Keep ACCEPTED recoverable while the device child can still publish its result.
        return None
    result = measurement(root, pending["attempt_id"], pending["pre_check"]["snapshot_id"])
    if result:
        return receipt(result, cleanup_verified=run["domain_empty"] is True)
    return {
        "status": run["status"] if run["status"] in ("timeout", "cancelled") else "inconclusive",
        "reason": "device_scheduler_" + run["status"],
        "cleanup_verified": (
            not (work / "started.json").exists()
            and (run["pid"] is None or run["domain_empty"] is True)
        ),
    }


def allocated(root, relative, attempt_id):
    from ._state import _control

    directory = service_io.safe_path(root, relative)
    ticket = service_io.safe_path(directory, TICKET)
    with file_lock(service_io.safe_path(directory, DEVICE_LOCK)):
        if not ticket.exists():
            return
        entered = time.time()
        ticket_data = service_io.read(ticket)
        submitted = ticket_data["submitted_at"]
        plan, state = _control(root)
        pending = state["pending"]
        if not pending or pending["path"] != relative or pending["attempt_id"] != attempt_id:
            return
        work = _workspace(root, attempt_id)
        pc = pending["pre_check"]
        deadline = min(pc["l1_deadline"], pc["evaluation_deadline"], pc["search_deadline"])
        cancellation = _Cancellation(directory, attempt_id, deadline)
        committed = _static_round.committed_probe_plan(root, pending)
        if time.time() >= deadline:
            evidence = {"status": "timeout", "device_executed": False}
        elif cancellation.requested():
            evidence = {"status": "cancelled", "device_executed": False}
        elif committed is None or state.get("integrity_error"):
            evidence = {"status": "input_changed", "device_executed": False}
        else:
            baseline = service_io.safe_path(root, plan["baseline_path"])
            candidate = service_io.safe_path(directory, plan["candidate_name"])
            try:
                _static_round.require_version(plan)
                manifest = _l1_manifest.load(root, plan)
            except (ValueError, OSError):
                manifest = None
            if manifest is None:
                evidence = {"status": "input_changed", "device_executed": False}
            elif time.time() >= deadline:
                evidence = {"status": "timeout", "device_executed": False}
            elif cancellation.requested():
                evidence = {"status": "cancelled", "device_executed": False}
            else:
                if committed.get("stage") == "S2":
                    from ..evaluator._s2_device import run as run_device_probes
                else:
                    from ..evaluator._device_probes import run_device_probes

                durable_write_json(work / "started.json", {"at": time.time()}, exclusive=True)
                evidence = run_device_probes(
                    manifest, committed, baseline, candidate, deadline,
                    snapshot_ids=(pc["baseline_id"], pc["snapshot_id"]),
                    single_file_entry=_static_round.target_entry_name(plan)
                    if candidate.is_file() else None,
                )
        evidence["queue_seconds"] = max(0, entered - submitted)
        if "preparation_seconds" in ticket_data:
            evidence["preparation_seconds"] = ticket_data["preparation_seconds"]
            if committed and "host_files" in committed:
                evidence["host"] = "passed"
        _publish(work, {
            "attempt_id": attempt_id, "snapshot_id": pc["snapshot_id"],
            "finished_at": time.time(), "evidence": evidence,
        })


if __name__ == "__main__":
    allocated(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
