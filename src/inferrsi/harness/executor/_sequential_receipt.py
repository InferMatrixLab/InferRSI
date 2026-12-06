"""Bind the default sequential project's executed steps to retained evidence."""

import stat

from ..records.artifact_primitives import digest, sha256
from ..records.service_io import safe_path
from .launch_records import inspect_launch_record

RECEIPT_VERSION = 1
_LIVE_OBSERVATIONS = ("observed_empty", "live", "unobservable")
_PROCESS_FIELDS = (
    ("pid", "pid"), ("process_group_id", "process_group_id"), ("status", "status"),
    ("started_at", "process_started_at"), ("ended_at", "process_ended_at"),
)


def project_execution_steps(settings, pending):
    from ..evaluator.project import project_side_steps

    kind = pending["kind"]
    side = "baseline" if kind in ("baseline", "refresh") else "candidate"
    steps = project_side_steps(settings, side)
    if kind == "refresh" and pending.get("parent_sha256") is not None:
        steps.extend(project_side_steps(settings, "candidate", prefix="parent-"))
    return side, steps


def _binding(plan, pending):
    context = plan.get("target_review", {}).get("context", {})
    return {
        "schema_version": RECEIPT_VERSION,
        "attempt_id": pending["attempt_id"],
        "scope": {
            "plan_sha256": digest(plan),
            "device_scope": context.get("device_scope"),
            "measurement_scope": plan["evaluation_settings"].get("scope"),
            "kind": pending["kind"],
            "reference_epoch": pending.get("reference_epoch"),
        },
    }


def execution_receipt(plan, pending, steps):
    return {**_binding(plan, pending), "steps": steps}


def _result_reference(directory, step_id):
    relative = f"execution/{step_id}/result.json"
    try:
        path = safe_path(directory, relative)
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        checksum = sha256(path)
    except FileNotFoundError:
        # Timeouts and rejected launches may leave no result to bind.
        checksum = None
    except (OSError, ValueError, RuntimeError):
        return None
    return {"path": relative, "sha256": checksum}


def _matches_process(launch, process):
    record = launch.get("record", {})
    return record.get("state") == "ended" and all(
        record.get(key) == process.get(field) for key, field in _PROCESS_FIELDS
    )


def _step_receipt(directory, step_id, phase, process, launch):
    record = launch.get("record", {})
    observation = launch["observation"]
    if record and not _matches_process(launch, process):
        observation = "invalid_record"
    return {
        "id": step_id,
        "phase": phase,
        "launch": {"path": f"execution/launch-{step_id}.json", "sha256": launch["sha256"]},
        "result": _result_reference(directory, step_id),
        "process": {key: record.get(key) for key in ("pid", "process_group_id")},
        "cleanup_observation": observation,
    }


def capture_step(directory, step_id, phase, process):
    launch = inspect_launch_record(directory, f"execution/launch-{step_id}.json")
    return _step_receipt(directory, step_id, phase, process, launch)


def _matches_step(directory, row, step_id, phase, process, launch):
    if (not isinstance(row, dict) or not isinstance(process, dict)
            or launch is None or not _matches_process(launch, process)):
        return False
    current = _step_receipt(directory, step_id, phase, process, launch)
    if current["result"] is None:
        return False
    # The current scanner decides cleanup. The original group observation can
    # differ when a group empties or recovery runs from another namespace.
    recorded = row.get("cleanup_observation")
    if current["cleanup_observation"] in _LIVE_OBSERVATIONS and recorded in _LIVE_OBSERVATIONS:
        current["cleanup_observation"] = recorded
    return row == current


def receipt_mismatches(directory, plan, pending, execution, launches):
    """Return unbound launch paths, or None when the receipt envelope is invalid."""
    receipt = execution.get("execution_receipt")
    binding = _binding(plan, pending)
    if (pending.get("execution_receipt_version", RECEIPT_VERSION) != RECEIPT_VERSION
            or not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
            or any(receipt.get(key) != value for key, value in binding.items())):
        return None

    _, definitions = project_execution_steps(plan["evaluation_settings"], pending)
    steps = execution["steps"]
    definitions = definitions[:len(steps)]
    if [step["id"] for step in steps] != [step["id"] for step in definitions]:
        return None
    executed = [(step["id"], definition["phase"], step)
                for definition, step in zip(definitions, steps)]
    if "short_check" in execution:
        executed.insert(0, ("short-check", "short-check", execution["short_check"].get("process")))
    rows = receipt.get("steps")
    if not isinstance(rows, list) or len(rows) != len(executed):
        return None

    prefix = f"{pending['path']}/execution/launch-"
    by_path = {entry["path"]: entry for entry in launches
               if entry["path"] and entry["path"].startswith(prefix)}
    mismatches = set(by_path)
    for row, (step_id, phase, process) in zip(rows, executed):
        path = f"{prefix}{step_id}.json"
        if _matches_step(directory, row, step_id, phase, process, by_path.get(path)):
            mismatches.remove(path)
        else:
            mismatches.add(path)
    return mismatches
