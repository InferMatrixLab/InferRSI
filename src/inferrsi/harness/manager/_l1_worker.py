"""Accept and run L1 runtime probes at most once per attempt with durable receipts."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

from ..evaluator import _l1_timing as timing
from ..evaluator._l1_gate import run_default_probes
from ..executor import candidates
from ..records import service_io
from ..records.artifact_primitives import digest, file_lock
from ..records.atomic_json import durable_write_json
from . import _l1_device, _l1_manifest, _l1_round
from . import _static_round as static_round
from ._round_worker import child_command, child_directory

ACCEPTED = "l1-accepted.json"
FINISHED = "l1-finished.json"
LOCK = ".l1-probe.lock"
SUCCEEDED = "finished"
TIMEOUT = "timeout"
EXPIRED = "expired"
INPUT_CHANGED = "input_changed"


def _record(directory: Path, name: str, attempt_id: str, snapshot_id: str):
    path = service_io.safe_path(directory, name)
    if not path.exists():
        return None
    record = service_io.read(path)
    if record.get("attempt_id") != attempt_id:
        raise timing.Refusal("conflicting_l1_receipt_attempt")
    if record.get("snapshot_id") != snapshot_id:
        raise timing.Refusal("conflicting_l1_receipt_snapshot")
    timestamp = "finished_at" if name == FINISHED else "accepted_at"
    timing.clock(record, timestamp)
    if name == FINISHED and (
        record.get("status") not in (SUCCEEDED, TIMEOUT, EXPIRED, INPUT_CHANGED)
        or not isinstance(record.get("evidence"), dict)
    ):
        raise timing.Refusal("invalid_l1_finished_receipt")
    return record


def accepted(directory: Path, attempt_id: str, snapshot_id: str) -> bool:
    return _record(directory, ACCEPTED, attempt_id, snapshot_id) is not None


@contextmanager
def stopped(directory):
    with file_lock(service_io.safe_path(directory, LOCK)):
        _l1_device.revoke(directory)
        yield


def probe_state(
    directory: Path, attempt_id: str, l1_deadline: float, evaluation_deadline: float,
    *, snapshot_id: str, root: Path,
) -> tuple[str | None, dict | None]:
    """Inspect L1 probe worker state under its exclusive lock."""
    try:
        with stopped(directory):
            if receipt := _record(directory, FINISHED, attempt_id, snapshot_id):
                if "measurement_id" in receipt["evidence"]:
                    result = _l1_device.measurement(root, attempt_id, snapshot_id)
                    if result is None or digest(result) != receipt["evidence"]["measurement_id"]:
                        raise ValueError("L1 device measurement changed after completion")
                    receipt = {**receipt, "measurement_id": receipt["evidence"]["measurement_id"],
                               "evidence": result["evidence"]}
                return receipt["status"], receipt
            if accepted(directory, attempt_id, snapshot_id):
                if result := _l1_device.measurement(root, attempt_id, snapshot_id):
                    # The scheduled child committed its measurement before the supervisor died.
                    state = result["evidence"]["status"]
                    state = state if state in (TIMEOUT, EXPIRED, INPUT_CHANGED) else SUCCEEDED
                    return state, {**result, "measurement_id": digest(result), "status": state,
                                   "cleanup_verified": False}
                return "unconfirmed_cleanup", None
            now = time.time()
            if now >= evaluation_deadline:
                return EXPIRED, None
            if now >= l1_deadline:
                return TIMEOUT, None
            return None, None
    except BlockingIOError:
        return "running", None


def dispatch(
    root: Path, pending: dict, l1_deadline: float, evaluation_deadline: float
) -> tuple[str | None, dict | None]:
    """Run or reconcile the single L1 probe execution for one attempt."""
    directory = service_io.safe_path(root, pending["path"])
    attempt_id = pending["attempt_id"]
    snapshot_id = pending["pre_check"]["snapshot_id"]
    state_name, receipt = probe_state(
        directory, attempt_id, l1_deadline, evaluation_deadline, snapshot_id=snapshot_id, root=root
    )
    if state_name is not None:
        return state_name, receipt

    from ._state import _control

    plan, state = _control(root)
    if timing.versioned(plan.get(static_round.CONFIG) or {}):
        current = state.get("pending")
        if (not current or current["attempt_id"] != attempt_id
                or current["pre_check"]["phase"] != "l1_running"
                or current["pre_check"].get("timing_refusal")
                or current["pre_check"]["l1_deadline"] != l1_deadline
                or current["evaluation_deadline"] != evaluation_deadline
                or static_round.cancellation_at(directory, attempt_id) is not None
                or time.time() >= min(l1_deadline, evaluation_deadline)):
            return None, None
        try:
            frozen = _l1_round.load(root, plan, current)
            if not frozen or frozen[0]["action"] != "run_probes":
                return None, None
        except timing.Refusal:
            return None, None  # Manager records the refusal under the session lock.
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt" else {"start_new_session": True}
    )
    worker = subprocess.Popen(
        child_command("inferrsi.harness.manager._l1_worker", root, pending["path"]),
        cwd=child_directory(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **options,
    )
    try:
        worker.wait(timeout=max(0, min(l1_deadline, evaluation_deadline) - time.time()))
    except subprocess.TimeoutExpired:
        # The detached worker owns cleanup and its receipts; reap it when it exits.
        Thread(target=worker.wait, daemon=True).start()
        return "running", None

    state_name, receipt = probe_state(
        directory, attempt_id, l1_deadline, evaluation_deadline, snapshot_id=snapshot_id, root=root
    )
    if state_name is not None:
        return state_name, receipt
    if (timing.versioned(plan.get(static_round.CONFIG) or {})
            or static_round.committed_probe_plan(root, pending) is None):
        return None, None
    raise ValueError("L1 probe worker exited before acknowledging the attempt")


def accept(root: Path, directory: Path, relative: str) -> None:
    from ._state import _control

    plan, state = _control(root)
    pending = state["pending"]
    if state.get("integrity_error") or pending is None or pending["path"] != relative:
        return
    pc = pending.get("pre_check")
    if not pc or pc.get("phase") not in ("l0_committed", "l1_running"):
        return
    attempt_id = pending["attempt_id"]
    snapshot_id = pc["snapshot_id"]
    if accepted(directory, attempt_id, snapshot_id) or _record(
        directory, FINISHED, attempt_id, snapshot_id
    ):
        return

    l1_deadline = pc["l1_deadline"]
    evaluation_deadline = min(pc["evaluation_deadline"], pc["search_deadline"])
    frozen = None
    if timing.versioned(plan.get(static_round.CONFIG) or {}):
        if (pc.get("timing_refusal")
                or static_round.cancellation_at(directory, attempt_id) is not None):
            return
        frozen = _l1_round.load(root, plan, pending)
        if not frozen or frozen[0]["action"] != "run_probes":
            return
    l1_plan = (frozen[0]["l1_plan"] if frozen and frozen[0]["l1_plan"].get("stage") == "S2"
               else static_round.committed_probe_plan(root, pending))
    if l1_plan is None:
        return
    manifest = None
    missing_probes, missing_assets = [], []
    evidence = {}
    host_required = "host_files" in l1_plan
    try:
        manifest = _l1_manifest.header(root, plan)
        if manifest is not None or host_required:
            static_round.require_version(plan)
        if manifest is not None and not host_required:
            from ..evaluator._device_probes import missing_probe_assets

            missing_probes = sorted(set(l1_plan["required_probes"]) - set(manifest["probes"]))
            missing_assets = missing_probe_assets(
                manifest, l1_plan, single_file_entry=static_round.target_entry_name(plan)
                if plan.get("candidate_kind") == "file" else None,
            )
            if l1_plan.get("stage") == "S2" and not set(missing_assets) - {"op_shape_corpus"}:
                missing_probes, missing_assets = [], []
        # Device replay verifies snapshots when it reads the entries after allocation.
        will_schedule = (manifest is not None and (not host_required or l1_plan["base_probes"])
                         and not missing_probes and not missing_assets
                         and time.time() < min(l1_deadline, evaluation_deadline))
        inputs_match = will_schedule or (
            candidates.identity(directory / plan["candidate_name"]) == snapshot_id
            and candidates.identity(root / plan["baseline_path"]) == pc["baseline_id"])
    except (OSError, ValueError) as error:
        inputs_match = False
        if isinstance(error, _l1_manifest.InvalidManifestHeader):
            evidence["reason"] = "invalid_frozen_manifest"
    now = time.time()
    if frozen and (now < frozen[1]["admitted_at"]
                   or static_round.cancellation_at(directory, attempt_id) is not None):
        return
    if not inputs_match:
        status = INPUT_CHANGED
    elif now >= evaluation_deadline:
        status = EXPIRED
    elif now >= l1_deadline:
        status = TIMEOUT
    else:
        status = None
    if status is not None or missing_probes or missing_assets:
        evidence.update(status=status, cleanup_verified=True)
        if status is None:
            status = SUCCEEDED
            evidence.update(status="inconclusive", device_executed=False,
                            coverage_gaps=missing_probes, missing_assets=missing_assets)
        durable_write_json(
            directory / FINISHED,
            {
                "attempt_id": attempt_id,
                "snapshot_id": snapshot_id,
                "status": status,
                "cleanup_verified": True,
                "evidence": evidence,
                "finished_at": now,
            },
            exclusive=True,
        )
        return

    durable_write_json(
        directory / ACCEPTED,
        {"attempt_id": attempt_id, "snapshot_id": snapshot_id, "accepted_at": now},
        exclusive=True,
    )
    try:
        if manifest is not None or host_required:
            deadline = min(l1_deadline, evaluation_deadline)
            evidence = None
            options = {}
            if l1_plan.get("stage") == "S2":
                from . import _s2_host

                evidence, options["preparation_seconds"] = _s2_host.prepare(
                    root, plan, pending, manifest, l1_plan, deadline,
                )
            if evidence is None:
                evidence = _l1_device.schedule(
                    root, pending, deadline, python=plan["python"],
                    scheduler_prefix=manifest.get("scheduler_prefix"), **options,
                )
                if evidence is None:
                    return
        else:
            evidence = run_default_probes(plan, l1_plan)
        cleanup_verified = evidence.get("cleanup_verified") is True
        status = SUCCEEDED
        if evidence.get("status") == TIMEOUT:
            status = TIMEOUT
        elif evidence.get("status") == EXPIRED:
            status = EXPIRED
        elif evidence.get("status") == INPUT_CHANGED:
            status = INPUT_CHANGED
    except Exception as error:
        evidence = {
            "status": "inconclusive",
            "reason": f"l1_probe_worker_error:{type(error).__name__}",
            "cleanup_verified": False,
        }
        cleanup_verified = False
        status = SUCCEEDED

    durable_write_json(
        directory / FINISHED,
        {
            "attempt_id": attempt_id,
            "snapshot_id": snapshot_id,
            "status": status,
            "cleanup_verified": cleanup_verified,
            "evidence": evidence,
            "finished_at": evidence.get("measured_at", time.time()),
        },
        exclusive=True,
    )


def main() -> None:
    root, relative = Path(sys.argv[1]), sys.argv[2]
    directory = service_io.safe_path(root, relative)
    try:
        with file_lock(service_io.safe_path(directory, LOCK)):
            accept(root, directory, relative)
    except BlockingIOError:
        return


if __name__ == "__main__":
    main()
