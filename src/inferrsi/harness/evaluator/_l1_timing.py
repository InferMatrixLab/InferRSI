"""Attempt-bound L1 clocks and evidence shared by live settlement and offline replay."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from ..records.artifact_primitives import digest
from . import _l1_gate as gate
from . import _screening

ORPHAN = "l1_plan_without_admission"


class Refusal(ValueError):
    """A stable refusal code, independent of file or exception text."""


def versioned(config):
    if "timing_version" not in config:
        return False
    if type(config["timing_version"]) is not int or config["timing_version"] != 1:
        raise Refusal("unsupported_l1_timing_version")
    return True


def clock(record, key):
    if key not in record:
        raise Refusal(f"missing_l1_{key}")
    if not service_io.finite_number(record[key]):
        raise Refusal(f"invalid_l1_{key}")
    return record[key]


def match(actual, expected, name):
    if not isinstance(actual, dict) or expected.keys() - actual.keys():
        raise Refusal(f"missing_l1_{name}")
    if digest(actual) != digest(expected):
        raise Refusal(f"conflicting_l1_{name}")


def s2_start(plan, record):
    if "s2_at" in record:
        if "mindie_screening" not in plan.get("evaluation_settings", {}):
            raise Refusal("unexpected_s2_start")
        return clock(record, "s2_at")
    return None


def admission(handoff, *, attempt_id, snapshot_id, baseline_id, workload_id, config,
              started_at, outer, at, s2_at=None):
    """Reconstruct exclusively from the L0 original, frozen inputs and Manager sample."""
    if not handoff:
        raise Refusal("missing_l1_handoff")
    completed = clock(handoff, "completed_at")
    budget = config["l1_timeout_seconds"]
    if not service_io.positive_number(budget):
        raise Refusal("invalid_l1_budget")
    deadline = min(started_at + config["timeout_seconds"], outer)
    if not service_io.finite_number(at) or not started_at <= completed <= at < deadline:
        raise Refusal("out_of_bounds_l1_admitted_at")
    admitted = _screening.admit(
        config, handoff, attempt_id=attempt_id, snapshot_id=snapshot_id, baseline_id=baseline_id,
        workload_id=workload_id, rules_version=config["rules_version"], deadline=deadline,
        started_at=started_at, now=at,
    )
    if admitted.get("l1_plan") is None or admitted["action"] not in ("run_probes", "settle"):
        raise Refusal("invalid_l1_admission")
    if s2_at is not None and (
            config.get("level") != _screening.LEVEL or admitted["action"] != "run_probes"
            or not service_io.finite_number(s2_at)
            or not at <= s2_at < outer):
        raise Refusal("invalid_s2_start")
    end = min((at if s2_at is None else s2_at) + budget, outer)
    if not at < end:
        raise Refusal("out_of_bounds_l1_deadline")
    return admitted, {
        "attempt_id": attempt_id, "snapshot_id": snapshot_id, "handoff_id": digest(handoff),
        "l1_plan": admitted["l1_plan"], "admitted_at": at, "budget": budget,
        "outer_deadline": outer, "l1_deadline": end,
        **({"s2_at": s2_at} if s2_at is not None else {}),
    }


def check_admission(record, expected, audit, *, before_audit=False):
    clock(record, "l1_deadline")
    match(record, expected, "admission")
    if before_audit and not audit:
        return
    for key, value in (("attempt_id", record["attempt_id"]), ("snapshot_id", record["snapshot_id"]),
                       ("l1_plan", record["l1_plan"]), ("l1_deadline", record["l1_deadline"]),
                       ("admission_id", digest(record))):
        if key not in audit:
            raise Refusal(f"missing_l1_audit_{key}")
        if digest(audit[key]) != digest(value):
            raise Refusal(f"conflicting_l1_audit_{key}")
    if digest(audit.get("handoff")) != record["handoff_id"]:
        raise Refusal("conflicting_l1_handoff")
    if clock(audit, "scan_completed_at") != audit["handoff"]["completed_at"]:
        raise Refusal("conflicting_l1_scan_completed_at")


def measurement_time(measurement, finished, *, legacy=False):
    at = clock(measurement, "finished_at")
    if finished is not None:
        evidence = finished["evidence"]
        if evidence.get("measurement_id") != digest(measurement):
            raise Refusal("conflicting_l1_measurement")
        if clock(finished, "finished_at") != at:
            raise Refusal("conflicting_l1_finished_at")
        if (not legacy or "measured_at" in evidence) and clock(evidence, "measured_at") != at:
            raise Refusal("conflicting_l1_measured_at")
    return at


def _unmeasured_exit(receipt, *, scheduled):
    """Only the worker's control outcomes can stand alone without result.json."""
    evidence = receipt["evidence"]
    cleanup = receipt.get("cleanup_verified")
    if not isinstance(cleanup, bool) or evidence.get("cleanup_verified") is not cleanup:
        return False
    status = receipt["status"]
    reason = evidence.get("reason")
    if not isinstance(reason, str):
        return False
    if reason.startswith("l1_probe_worker_error:"):
        return (not cleanup and status == "finished" and reason.partition(":")[2].isidentifier()
                and evidence == {"status": "inconclusive", "reason": reason,
                                 "cleanup_verified": False})
    if scheduled:
        outcome = reason.removeprefix("device_scheduler_")
        if outcome not in ("timeout", "cancelled", "completed", "failed", "error"):
            return False
        expected = outcome if outcome in ("timeout", "cancelled") else "inconclusive"
        return (status == ("timeout" if outcome == "timeout" else "finished")
                and evidence == {"status": expected, "reason": "device_scheduler_" + outcome,
                                 "cleanup_verified": cleanup})
    if status != "finished" or not cleanup or evidence.get("device_executed") is not False:
        return False
    # run_default_probes has no device backend. Never read assets again on replay.
    if reason == "missing_frozen_l1_assets":
        missing = evidence.get("missing_assets")
        return (isinstance(missing, list) and bool(missing)
                and all(isinstance(x, str) for x in missing)
                and evidence == {"status": "missing_assets", "reason": reason,
                                 "missing_assets": missing, "device_executed": False,
                                 "cleanup_verified": True})
    return evidence == {
        "status": "inconclusive", "reason": "no_device_probe_backend",
        "executed_probes": [], "probe_results": {}, "device_executed": False,
        "cleanup_verified": True,
    }


@dataclass(frozen=True)
class Receipts:
    accepted: dict | None
    finished: dict | None
    measurement: dict | None

    def inspect(self, record, *, manifest, entry, manifest_error=False):
        """Check the unmodified worker copies before projecting a device result."""
        start = record.get("s2_at", record["admitted_at"])
        deadline = record["l1_deadline"]
        outer = record["outer_deadline"]
        if self.accepted is not None:
            start = clock(self.accepted, "accepted_at")
            if not record.get("s2_at", record["admitted_at"]) <= start < deadline or start >= outer:
                raise Refusal("out_of_bounds_l1_accepted_at")
        if self.measurement is not None:
            if self.accepted is None:
                raise Refusal("orphan_l1_measurement")
            end = measurement_time(self.measurement, self.finished)
            if end < start:
                raise Refusal("out_of_bounds_l1_finished_at")
            evidence = self.measurement["evidence"]
            status = evidence["status"]
            status = status if status in ("timeout", "expired", "input_changed") else "finished"
            if self.finished is None:
                return {**self.measurement, "measurement_id": digest(self.measurement),
                        "status": status, "cleanup_verified": False}
            nested = self.finished["evidence"]
            if (self.finished["status"] != status
                    or nested.get("status", evidence["status"]) != evidence["status"]
                    or nested.get("cleanup_verified", self.finished["cleanup_verified"])
                    is not self.finished["cleanup_verified"]):
                raise Refusal("conflicting_l1_worker_receipt")
            return {**self.finished, "measurement_id": digest(self.measurement),
                    "evidence": evidence}
        if self.finished is None:
            return None
        end = clock(self.finished, "finished_at")
        if end < start:
            raise Refusal("out_of_bounds_l1_finished_at")
        evidence = self.finished["evidence"]
        if any(key in source for source in (evidence, self.finished)
               for key in ("measurement_id", "measured_at")):
            raise Refusal("missing_l1_measurement")
        if self.accepted is None:
            self._early_exit(record, end, manifest, entry, manifest_error)
        elif not _unmeasured_exit(self.finished, scheduled=manifest is not None or manifest_error):
            raise Refusal("missing_l1_measurement")
        return self.finished

    def _early_exit(self, record, end, manifest, entry, manifest_error):
        from ._device_probes import missing_probe_assets

        status = self.finished["status"]
        evidence = self.finished["evidence"]
        if self.finished.get("cleanup_verified") is not True:
            raise Refusal("invalid_l1_early_exit")
        if status == "input_changed":
            expected = {"status": "input_changed", "cleanup_verified": True}
            if manifest_error:
                expected["reason"] = "invalid_frozen_manifest"
            if evidence == expected:
                return  # The caller must additionally verify the integrity refusal.
        elif end >= record["l1_deadline"]:
            expected = "expired" if end >= record["outer_deadline"] else "timeout"
            if status == expected and evidence == {"status": expected, "cleanup_verified": True}:
                return
        elif manifest is not None and status == "finished":
            plan = record["l1_plan"]
            probes = sorted(set(plan["required_probes"]) - set(manifest["probes"]))
            assets = missing_probe_assets(manifest, plan, single_file_entry=entry)
            if (probes or assets) and evidence == {
                "status": "inconclusive", "device_executed": False, "cleanup_verified": True,
                "coverage_gaps": probes, "missing_assets": assets,
            }:
                return
        raise Refusal("invalid_l1_early_exit")

    def identities(self):
        return {
            "accepted_id": digest(self.accepted) if self.accepted is not None else None,
            "finished_id": digest(self.finished) if self.finished is not None else None,
            "measurement_id": digest(self.measurement) if self.measurement is not None else None,
        }

    def check_retained(self, facts):
        for key, value in self.identities().items():
            if key not in facts:
                raise Refusal(f"missing_l1_{key}")
            if facts[key] != value:
                raise Refusal(f"conflicting_l1_{key}")

    def facts(self, record, *, manager_at, observed_at, cancellation, cleanup):
        if not service_io.finite_number(manager_at) or manager_at < record["admitted_at"]:
            raise Refusal("out_of_bounds_l1_manager_at")
        if cancellation is not None and (
            not service_io.finite_number(cancellation) or cancellation >= record["outer_deadline"]
        ):
            raise Refusal("invalid_l1_cancellation")
        if observed_at is not None and (
            not service_io.finite_number(observed_at) or observed_at < manager_at
        ):
            raise Refusal("out_of_bounds_l1_observed_at")
        return {
            "attempt_id": record["attempt_id"], "snapshot_id": record["snapshot_id"],
            "admission_id": digest(record), "manager_at": manager_at, "observed_at": observed_at,
            **self.identities(),
            "cancellation": cancellation, "cleanup": cleanup,
        }


def audit_receipt(receipt):
    if receipt and "measurement_id" in receipt:
        return {k: v for k, v in receipt.items() if k != "evidence"}
    return receipt


def decide(plan, receipt, *, deadline, outer, manager_at, observed_at, cancellation, **inputs):
    """Normalize cutoff equality before hard gates, then apply Manager overrides."""
    finished = receipt["finished_at"] if receipt else None
    at = finished if receipt else observed_at
    if at is not None and at >= outer:
        evidence = {"status": "expired"}
    elif at is not None and at >= deadline:
        evidence = {"status": "timeout"}
    elif receipt:
        evidence = dict(receipt["evidence"])
        if receipt["status"] in ("timeout", "expired"):
            evidence["status"] = receipt["status"]
    else:
        if observed_at is not None and cancellation is None:
            raise Refusal("l1_dispatch_still_required")
        evidence = {"status": "inconclusive", "reason": "l1_probe_interrupted_cleanup_confirmed"}
    if (plan.get("stage") == "S2" and receipt
            and receipt["evidence"].get("isolation_unverified")):
        evidence["isolation_unverified"] = True
    verdict = _screening.evaluate(plan, evidence, **inputs)
    if (verdict["verdict"] == "FAIL" and finished is not None
            and (cancellation is None or finished < cancellation)):
        return verdict
    if cancellation is None and manager_at < outer:
        return verdict
    reason = "cancelled" if cancellation is not None else "session_ended"
    return {
        "verdict": "INCONCLUSIVE", "feedback": gate.L1_FEEDBACK["INCONCLUSIVE"],
        "basis": reason, "private_reason": reason, "allow_downstream": False,
        "device_executed": evidence.get("device_executed") is True,
    }


def evidence_path(root, attempt_id, kind):
    return service_io.safe_path(root, f".private/precheck-{kind}-{attempt_id}.json")


def read_evidence(root, attempt_id, kind, *, optional=False):
    path = evidence_path(root, attempt_id, kind)
    if not path.exists() and not path.is_symlink():
        if optional:
            return None
        raise Refusal(f"missing_l1_{kind}")
    try:
        result = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
    except FileNotFoundError as exc:
        raise Refusal(f"missing_l1_{kind}") from exc
    except (ValueError, OSError, RecursionError) as exc:
        raise Refusal(f"invalid_l1_{kind}") from exc
    if not isinstance(result, dict):
        raise Refusal(f"invalid_l1_{kind}")
    return result


def read_admission(root, attempt_id, audit):
    record = read_evidence(root, attempt_id, "admission", optional=True)
    if record is None:
        if audit.get("l1_plan") is not None:
            raise Refusal(ORPHAN)
        if any(k in audit for k in ("admission_id", "l1_deadline", "settlement_id")):
            raise Refusal("missing_l1_admission")
    return record


def cleanup_proof(
    root: Path, state: dict, attempt_id: str, attempt_path: str,
) -> str | None:
    proofs = []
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
            proof = service_io.read(service_io.safe_path(root, proof_path))
            if proof.get("attempt_id") != attempt_id or proof.get("cleanup_complete") is not True:
                raise ValueError("Retained L1 cleanup inspection proof is incomplete")
            proofs.append([event, proof])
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
            raw = read_regular(service_io.safe_path(root, rel), 1024 * 1024)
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
            proofs.append(ref)
    return digest(proofs) if proofs else None


def needs_cleanup(raw):
    if raw.finished is None:
        return raw.accepted is not None
    return raw.finished.get("cleanup_verified") is not True


def resolve(admitted, record, raw, *, manager_at, observed_at, cancellation, cleanup,
            manifest, entry, manifest_error, **inputs):
    """Return facts and a decision without consulting any saved verdict or audit."""
    probes = admitted["action"] == "run_probes"
    empty = raw.accepted is None and raw.finished is None
    if not probes and (not empty or raw.measurement is not None):
        raise Refusal("unexpected_l1_receipts")
    receipt = raw.inspect(record, manifest=manifest, entry=entry, manifest_error=manifest_error)
    if (probes and empty) != (observed_at is not None):
        raise Refusal("conflicting_l1_observed_at")
    if needs_cleanup(raw) and not cleanup:
        raise Refusal("missing_l1_cleanup")
    facts = raw.facts(record, manager_at=manager_at, observed_at=observed_at,
                      cancellation=cancellation, cleanup=cleanup)
    if probes and (manifest_error or (receipt and receipt["status"] == "input_changed")):
        return facts, {
            "verdict": "INCONCLUSIVE", "feedback": gate.L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "input_changed", "private_reason": "input_changed",
            "device_executed": False, "allow_downstream": False,
        }, None
    if probes:
        plan = admitted["l1_plan"]
        if plan.get("stage") == "S2" and manifest:
            plan = {**plan, "token_check": manifest.get("token_check"),
                    "token_domain": manifest.get("token_domain"),
                    "trace_workloads": manifest.get("trace_workloads", [])}
        result = decide(
            plan, receipt, deadline=record["l1_deadline"],
            outer=record["outer_deadline"], manager_at=manager_at,
            observed_at=observed_at, cancellation=cancellation, **inputs,
        )
    elif cancellation is not None or manager_at >= record["outer_deadline"]:
        reason = "cancelled" if cancellation is not None else "session_ended"
        result = {
            "verdict": "INCONCLUSIVE", "feedback": gate.L1_FEEDBACK["INCONCLUSIVE"],
            "basis": reason, "private_reason": reason, "allow_downstream": False,
            "device_executed": False,
        }
    else:
        result = admitted
    return facts, result, audit_receipt(receipt)


def audit_fields(facts, result, receipt):
    return {
        "settlement_id": digest(facts), "basis": result["basis"],
        "private_reason": result["private_reason"], "device_executed": result["device_executed"],
        "hard_gate_reasons": result.get("hard_gate_reasons"), "probe_receipt": receipt,
        **({"coverage_gaps": result["coverage_gaps"]} if "coverage_gaps" in result else {}),
    }


def saved_times(facts):
    if not isinstance(facts, dict):
        raise Refusal("missing_l1_settlement")
    observed = facts.get("observed_at")
    if observed is not None:
        clock(facts, "observed_at")
    return clock(facts, "manager_at"), observed
