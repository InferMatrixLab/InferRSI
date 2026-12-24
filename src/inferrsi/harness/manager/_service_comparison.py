"""Manage an explicitly frozen serving comparison and settle its original attempt."""

import os
import socket
import tempfile
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from ..executor import process_group_empty
from ..executor.device_lease import DeviceLease, LeaseError
from ..executor.serving.comparison import (
    ComparisonError,
    execute_service_comparison,
    observation_time,
    read_document,
    validate_comparison_plan,
)
from ..records import service_io
from ..records.artifact_primitives import digest, file_lock
from ..records.atomic_json import durable_write_json, sync_directory

_SCHEMA = "inferrsi.service_comparison.v1"
_STATE = "state.json"
_PROGRESS = "execution/progress.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def comparison_status(root: Path) -> dict:
    """Read the committed Manager state without taking a lock or publishing data."""
    state = read_document(Path(root) / _STATE)
    if state.get("schema") != _SCHEMA:
        raise ComparisonError("Expected controlled service comparison state")
    return state


def _settle(root, state, *, verdict, reason, proof=None):
    attempt = {
        **state["pending"],
        "verdict": verdict,
        "reason": reason,
    }
    if attempt.get("dispatch_permitted") is not False or (root / _PROGRESS).is_file():
        attempt["progress"] = _PROGRESS
    if proof is not None:
        attempt.update(cleanup_proof=proof, cleanup_proof_sha256=digest(proof))
    state["ledger"].append({
        "event": "settled",
        "attempt_id": attempt["attempt_id"],
        "attempt_debit": 0,
        "verdict": verdict,
    })
    state.update(pending=None, attempts=[attempt])
    durable_write_json(root / _STATE, state)
    return state


def _leases() -> DeviceLease:
    return DeviceLease(Path(tempfile.gettempdir()) / "inferrsi-service-comparison-leases")


def _lease_owner(leases, root, state, attempt_id):
    return {
        "schema": _SCHEMA,
        "attempt_id": attempt_id,
        "binding_sha256": digest([
            str(leases.directory.resolve()), str(root), socket.gethostname(),
            state["plan"]["device_id"], state["plan_sha256"],
        ]),
    }


def run_service_comparison(root: Path, plan: dict, *, cancellation=None) -> dict:
    """Run one admitted comparison. The caller supplies the frozen plan and adapter."""
    plan = deepcopy(plan)
    validate_comparison_plan(plan)
    root = Path(root).resolve()
    leases = _leases()
    with leases.acquire(plan["device_id"]) as lease:
        root.mkdir()
        sync_directory(root.parent)
        with file_lock(root / "state.lock"):
            attempt_id = uuid.uuid4().hex
            deadline = time.monotonic() + plan["run_seconds"]
            state = {
                "schema": _SCHEMA,
                "plan": plan,
                "plan_sha256": digest(plan),
                "host": socket.gethostname(),
                "budget": {"attempts_debited": 1, "run_seconds": plan["run_seconds"]},
                "pending": {
                    "attempt_id": attempt_id, "admitted_at": _now(), "dispatch_permitted": False,
                },
                "attempts": [],
                "ledger": [{"event": "admitted", "attempt_id": attempt_id, "attempt_debit": 1}],
            }
            owner = _lease_owner(leases, root, state, attempt_id)
            state["lease_binding_sha256"] = owner["binding_sha256"]
            durable_write_json(root / _STATE, state)
            lease.protect(owner)
            settled = _execute_and_settle(root, state, deadline, cancellation)
            lease.confirm_cleanup(owner)
            return settled


def _execute_and_settle(root, state, deadline, cancellation):
    plan = state["plan"]
    attempt_id = state["pending"]["attempt_id"]

    def permit_dispatch():
        pending = {**state["pending"], "dispatch_permitted": True}
        durable_write_json(root / _STATE, {**state, "pending": pending})
        state["pending"] = pending

    try:
        progress = execute_service_comparison(
            root, plan, attempt_id, deadline=deadline, cancellation=cancellation,
            before_dispatch=permit_dispatch,
        )
    except (ValueError, OSError) as error:
        if isinstance(error, InterruptedError) or not state["pending"]["dispatch_permitted"]:
            raise
        if (root / _PROGRESS).is_file():
            progress = read_document(root / _PROGRESS)
            if (
                "interrupted_at" not in progress
                and not progress["unconfirmed_adapters"]
                and all(service["cleaned"] for service in progress["services"])
            ):
                return _settle(root, state, verdict="INCONCLUSIVE", reason=str(error))
        raise
    quality_passed = all(sample["quality_passed"] for sample in progress["samples"])
    return _settle(
        root, state, verdict="PASS" if quality_passed else "FAIL",
        reason="lifecycle_verified" if quality_passed else "quality_gate_not_met",
    )


def _validate_process_observation(original, seen, observed_at, *, kind):
    identity = ("pid", "process_group_id", "started_at")
    if (
        not isinstance(seen, dict)
        or type(original.get("pid")) is not int or original["pid"] <= 0
        or digest({key: seen.get(key) for key in identity})
        != digest({key: original.get(key) for key in identity})
        or seen.get("pid_absent") is not True or seen.get("domain_empty") is not True
        or not isinstance(seen.get("evidence"), dict) or not seen["evidence"]
    ):
        raise ComparisonError(f"Cleanup proof does not match the original {kind} process")
    started_at = observation_time(original.get("started_at"))
    ended_at = observation_time(original["ended_at"]) if original.get("ended_at") else started_at
    if not started_at <= ended_at <= observed_at:
        raise ComparisonError(f"Cleanup proof predates the original {kind} process evidence")
    group = original.get("process_group_id")
    if os.name == "posix" and (
        type(group) is not int or group <= 0 or process_group_empty(group) is not True
    ):
        raise ComparisonError("The original process group is not confirmed empty")


def _validate_adapter_cleanup(root, progress, proof, observed_at):
    unconfirmed = {}
    for path in progress["unconfirmed_adapters"]:
        record = read_document(service_io.safe_path(root, path))
        if record.get("cleanup_verified") is not True:
            unconfirmed[path] = record

    observations = proof.get("adapters", {})
    if not isinstance(observations, dict) or observations.keys() != unconfirmed.keys():
        raise ComparisonError("Cleanup proof must cover every unconfirmed adapter process")
    for path, record in unconfirmed.items():
        original = {
            **record, "started_at": record.get("process_started_at"),
            "ended_at": record.get("process_ended_at"),
        }
        _validate_process_observation(original, observations[path], observed_at, kind="adapter")


def _validate_cleanup_proof(root, state, attempt, proof):
    reason = proof.get("reason")
    observed_at = observation_time(proof.get("observed_at"))
    binding = {
        "attempt_id": attempt["attempt_id"],
        "plan_sha256": state["plan_sha256"],
        "device_id": state["plan"]["device_id"],
    }
    if (
        any(proof.get(key) != value for key, value in binding.items())
        or proof.get("host") != state["host"] or state["host"] != socket.gethostname()
        or proof.get("cleanup_complete") is not True or proof.get("device_empty") is not True
        or not isinstance(reason, str) or not reason.strip()
        or not isinstance(proof.get("device_evidence"), dict) or not proof["device_evidence"]
        or not observation_time(attempt["admitted_at"]) <= observed_at <= datetime.now(timezone.utc)
    ):
        raise ComparisonError("Cleanup proof does not match the pending comparison")

    path = service_io.safe_path(root, _PROGRESS)
    before_dispatch = "lease_binding_sha256" in state and attempt.get("dispatch_permitted") is False
    if before_dispatch:
        if proof.get("services") != {} or proof.get("adapters", {}) != {}:
            raise ComparisonError("Unexpected process observations before dispatch")
        # Only a durable negative permission can establish non-dispatch.
        # Older states and permitted attempts always require execution evidence.
        if not path.exists():
            return
    progress = read_document(path)
    if before_dispatch and any(
        progress[key] for key in ("services", "samples", "unconfirmed_adapters")
    ):
        raise ComparisonError("Execution evidence contradicts non-dispatch")
    if any(progress.get(key) != value for key, value in binding.items()):
        raise ComparisonError("Execution evidence does not match the pending comparison")
    if "interrupted_at" in progress and observed_at < observation_time(progress["interrupted_at"]):
        raise ComparisonError("Cleanup proof predates the comparison interruption")
    _validate_adapter_cleanup(root, progress, proof, observed_at)

    observations = proof.get("services")
    if not isinstance(observations, dict) or set(observations) != {
        launch["service_id"] for launch in progress["services"]
    }:
        raise ComparisonError("Cleanup proof must cover every service launch")
    for launch in progress["services"]:
        owner = read_document(service_io.safe_path(root, launch["owner"]))
        if (
            any(owner.get(key) != value for key, value in binding.items())
            or owner.get("service_id") != launch["service_id"]
        ):
            raise ComparisonError("Cleanup proof does not match the original service process")
        _validate_process_observation(
            owner, observations[launch["service_id"]], observed_at, kind="service",
        )


def recover_service_comparison(root: Path, cleanup_proof: Path | None = None) -> dict:
    """Settle the pending attempt using a separate cleanup observation.

    Supply any missing adapter cleanup observations in ``adapters``, keyed by
    the original relative execution record path. They use the service process
    observation fields and leave the original execution records intact.
    Admission may stop before dispatch is permitted. Only that durable state
    allows an empty process observation without an execution progress file.
    If the Manager exited between durable settlement and release, finish only
    the release. Use the same host and shared temporary lease directory.
    """
    root = Path(root).resolve()
    proof = read_document(Path(cleanup_proof)) if cleanup_proof is not None else None
    if proof is None:
        raise ComparisonError("Independent cleanup proof is required")
    comparison_status(root)
    lock_path = root / "state.lock"
    if not lock_path.is_file():
        raise ComparisonError("Missing comparison lock")
    with file_lock(lock_path):
        state = comparison_status(root)
        settled = state["pending"] is None
        if settled and not state["attempts"]:
            raise ComparisonError("No matching pending comparison")
        attempt = state["attempts"][-1] if settled else state["pending"]
        device = state["plan"]["device_id"]
        managed = "lease_binding_sha256" in state
        if settled and (not managed or "cleanup_proof_sha256" in attempt):
            if attempt.get("cleanup_proof_sha256") != digest(proof):
                raise ComparisonError("No matching pending comparison")
            if not managed:
                return state
        else:
            _validate_cleanup_proof(root, state, attempt, proof)

        leases = _leases()
        owner = _lease_owner(leases, root, state, attempt["attempt_id"])
        if managed and state["lease_binding_sha256"] != owner["binding_sha256"]:
            raise LeaseError("Lease directory, host or run does not match the attempt")
        owns_marker = managed and leases.protected_by(device, owner)
        if settled and not owns_marker:
            return state
        # Before publication and on older versions there may be no marker.
        # An ordinary lock refuses any other owner's protection.
        if not managed or (attempt.get("dispatch_permitted") is False and not owns_marker):
            guard = leases.acquire(device)
        else:
            guard = leases.recover(device, owner)
        with guard:
            if settled:
                return state
            return _settle(root, state, verdict="INCONCLUSIVE", reason=proof["reason"], proof=proof)
