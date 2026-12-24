"""Durable L1 admission and settlement. Call under the session lock unless read-only."""

import time

from ..evaluator import _l1_timing as timing
from ..records import service_io
from ..records.artifact_primitives import digest
from ..records.atomic_json import durable_write_json
from . import _l1_device, _l1_manifest, _service_stages
from . import _static_round as sr


def _publish(root, attempt_id, kind, record):
    path = timing.evidence_path(root, attempt_id, kind)
    try:
        durable_write_json(path, record, exclusive=True)
    except FileExistsError:
        pass
    timing.match(timing.read_evidence(root, attempt_id, kind), record, kind)


def _derive(root, plan, pending, at):
    attempt_id = pending["attempt_id"]
    pc = pending[sr.PRE_CHECK]
    config = plan[sr.CONFIG]
    outer = pending["evaluation_deadline"]
    started = pending["started_at"]
    baseline = plan.get("baseline_sha256") or config["baseline_id"]
    snapshot = pending.get("candidate_sha256") or pc["snapshot_id"]
    # Both the manager and probe worker reopen the initial plan after admission.
    if "stage_id" in pending:
        plan = _service_stages.settings_for(root, plan, pending)
    workload = service_io.screening_workload_id(plan)
    if (pc["attempt_id"] != attempt_id or pc["snapshot_id"] != snapshot
            or pc["baseline_id"] != baseline or pc["workload_id"] != workload
            or pc["started_at"] != started or pc["evaluation_deadline"] != outer
            or outer > pc["search_deadline"] or outer > started + plan["evaluation_timeout_seconds"]
            or pc["deadline"] != min(started + config["timeout_seconds"], outer)
            or pc["l1_timeout_seconds"] != config["l1_timeout_seconds"]):
        raise timing.Refusal("conflicting_l1_pending")
    handoff = sr.read_l0_handoff(root, pending, exact=True)
    admitted, record = timing.admission(
        handoff, attempt_id=attempt_id, snapshot_id=snapshot, baseline_id=baseline,
        workload_id=workload, config=config, started_at=started, outer=outer, at=at,
    )
    return admitted, record, handoff


def load(root, plan, pending):
    """Also called by the worker under its own lock. Never create an admission here."""
    pc = pending[sr.PRE_CHECK]
    attempt_id = pending["attempt_id"]
    audit = sr.read_private_audit(root, attempt_id)
    record = timing.read_admission(root, attempt_id, audit)
    waiting = pc["phase"] == "l0_waiting"
    if record is None:
        if (pc["phase"] in ("l0_committed", "l1_running") or pc.get("l1_deadline") is not None
                or "l1_settlement" in pc):
            raise timing.Refusal("missing_l1_admission")
        return None
    admitted, expected, handoff = _derive(root, plan, pending, timing.clock(record, "admitted_at"))
    timing.check_admission(record, expected, audit, before_audit=waiting and not
                           sr.private_audit_path(root, attempt_id).exists())
    if (not waiting or pc.get("l1_deadline") is not None) and (
        timing.clock(pc, "l1_deadline") != record["l1_deadline"]
    ):
        raise timing.Refusal("conflicting_l1_pending_deadline")
    return admitted, record, handoff


def predict(root, plan, pending, handoff):
    """Hold only the per-attempt scanner lock while the CPU sandbox is active."""
    if (plan.get("candidate_pre_check") != "multistage"
            or "mindie_screening" not in plan.get("evaluation_settings", {})
            or not handoff or handoff.get("cancel")):
        return
    from ..executor.serving import _mindie

    # Reserve at least half the remaining S0 window for publication and lock reacquisition.
    now = time.time()
    remaining = pending[sr.PRE_CHECK]["deadline"] - now
    if remaining <= 0.1:
        return
    directory = service_io.safe_path(root, pending["path"])
    if (_mindie.defer_to_box(root, plan)
            or sr.cancellation_at(directory, pending["attempt_id"]) is not None):
        return
    admitted = sr.admit_handoff(pending, handoff, now=now)
    if admitted.get("l1_plan") and admitted["action"] in ("run_probes", "settle"):
        _mindie.begin(root, plan, pending, admitted["l1_plan"]["matched_buckets"],
                      box=bool(plan.get("box_round")), before=now + remaining / 2)


def freeze(root, plan, pending, handoff, now):
    admitted, record, original = _derive(root, plan, pending, now)
    timing.match(handoff, original, "handoff")
    _publish(root, pending["attempt_id"], "admission", record)
    return admitted, record, original


def _commit_plan(root, state, pending, record, handoff):
    attempt_id = pending["attempt_id"]
    audit = sr.read_private_audit(root, attempt_id)
    if not audit:
        sr.write_private_audit(root, attempt_id, {
            "attempt_id": attempt_id, "snapshot_id": record["snapshot_id"],
            "l1_plan": record["l1_plan"], "admission_id": digest(record),
            "l1_deadline": record["l1_deadline"], "handoff": handoff,
            "scan_completed_at": handoff["completed_at"],
        })
        audit = sr.read_private_audit(root, attempt_id)
    timing.check_admission(record, record, audit)
    return sr.persist_pre_check(root, state, pending, phase="l0_committed",
                                l1_deadline=record["l1_deadline"])


def _mirror(root, attempt_id, facts, fields):
    stored = timing.read_evidence(root, attempt_id, "settlement", optional=True)
    if stored is None:
        _publish(root, attempt_id, "settlement", facts)
    else:
        timing.match(stored, facts, "settlement")
    audit = sr.read_private_audit(root, attempt_id)
    if not fields.keys().isdisjoint(audit):
        timing.match({k: audit[k] for k in fields if k in audit}, fields, "audit")
    else:
        sr.write_private_audit(root, attempt_id, fields)
        audit = sr.read_private_audit(root, attempt_id)
        timing.match({k: audit[k] for k in fields if k in audit}, fields, "audit")


def advance(root, plan, state, pending, frozen, now, cancelled_at, cand_files, errors):
    from . import _l1_worker as worker

    admitted, record, handoff = frozen
    attempt_id, snapshot_id = pending["attempt_id"], record["snapshot_id"]
    pc = pending[sr.PRE_CHECK]
    if pc["phase"] == "l0_waiting":
        pc = _commit_plan(root, state, pending, record, handoff)
    directory = service_io.safe_path(root, pending["path"])
    settled = pc["phase"] == "settled"
    try:
        with worker.stopped(directory):
            try:
                raw = timing.Receipts(
                    worker._record(directory, worker.ACCEPTED, attempt_id, snapshot_id),
                    worker._record(directory, worker.FINISHED, attempt_id, snapshot_id),
                    _l1_device.measurement(root, attempt_id, snapshot_id),
                )
            except timing.Refusal:
                raise
            except (ValueError, OSError) as exc:
                raise timing.Refusal("invalid_l1_receipts") from exc
            if settled:
                now, observed = timing.saved_times(pc.get("l1_settlement"))
                raw.check_retained(pc["l1_settlement"])
            else:
                if (timing.evidence_path(root, attempt_id, "settlement").exists()
                        or "l1_settlement" in pc
                        or "settlement_id" in sr.read_private_audit(root, attempt_id)):
                    raise timing.Refusal("uncommitted_l1_settlement")
                observed = None
                if (admitted["action"] == "run_probes"
                        and raw.accepted is None and raw.finished is None):
                    observed = time.time()
                    if raw.measurement is not None:
                        raise timing.Refusal("orphan_l1_measurement")
                    if not record["admitted_at"] <= now <= observed:
                        raise timing.Refusal("out_of_bounds_l1_observed_at")
                    if cancelled_at is None and observed < record["l1_deadline"]:
                        if pc["phase"] != "l1_running":
                            sr.persist_pre_check(root, state, pending, phase="l1_running")
                        return "dispatch"
            cleanup = None
            if timing.needs_cleanup(raw) and admitted["action"] == "run_probes" and raw.accepted:
                cleanup = timing.cleanup_proof(root, state, attempt_id, pending["path"])
                if not cleanup:
                    if settled:
                        raise ValueError("Retained cleanup inspection is incomplete")
                    sr.persist_pre_check(root, state, pending, phase="l1_running",
                                         probe_cleanup_verified=False)
                    return "cleanup"
            manifest, manifest_error = None, False
            try:
                manifest = _l1_manifest.header(root, plan)
            except _l1_manifest.InvalidManifestHeader:
                manifest_error = True
            facts, result, receipt = timing.resolve(
                admitted, record, raw, manager_at=now, observed_at=observed,
                cancellation=cancelled_at, cleanup=cleanup, manifest=manifest,
                entry=sr.target_entry_name(plan) if plan.get("candidate_kind") == "file" else None,
                manifest_error=manifest_error, candidate_files=cand_files,
                candidate_root=directory / plan["candidate_name"],
                thresholds=(manifest["thresholds"] if manifest else
                            plan[sr.CONFIG].get("probe_thresholds")),
            )
            outcome = {key: result[key] for key in ("verdict", "feedback", "allow_downstream")}
            if result["basis"] == "task_checks_pending":
                outcome["task_checks"] = record["l1_plan"]["task_checks"]
            elif "task_checks" in pc:
                raise timing.Refusal("conflicting_l1_outcome")
            if settled:
                timing.match(pc["l1_settlement"], facts, "settlement")
                timing.match({k: pc.get(k) for k in outcome}, outcome, "outcome")
            else:
                if result["basis"] in errors:
                    state.update(state="blocked", integrity_error=errors[result["basis"]])
                # The only commit point. Until this succeeds neither copy may exist.
                sr.persist_pre_check(
                    root, state, pending, now=now, phase="settled", l1_settlement=facts,
                    probe_cleanup_verified=True, candidate_files=cand_files, **outcome,
                )
            _mirror(root, attempt_id, facts, timing.audit_fields(facts, result, receipt))
            return "settled"
    except BlockingIOError:
        return "running"
