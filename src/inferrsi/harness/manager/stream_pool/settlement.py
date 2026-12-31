"""Observe committed service records without entering the session command or recovery paths."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ...evaluator import service_settlement_reason
from ...records import service_io
from ...records.stream_pool.observation import (
    ObservationError,
    check_observations,
    check_rounds,
    epoch,
    gap,
    inventory,
    root_id,
    search_attempts,
    validate_binding,
)
from ...records.stream_pool.projection import fields, project, reference
from ...records.stream_pool.receipts import content, identifier
from .. import _service_search, _service_stages, _state, observe_service_records


def _snapshot(root: Path, previous: dict | None = None) -> tuple:
    identity = root_id(root)
    # Refuse arbitrary directories before traversing their contents.
    for name in ("plan.json", "state.json", "campaign.json"):
        path = root / name
        if path.is_symlink():
            raise ObservationError("unsafe", name, "symbolic_or_special_entry")
        if not path.is_file():
            raise ObservationError("missing", name, "missing_record")
    entries = inventory(root, previous)
    state = service_io.read(root / "state.json")
    if "pending" not in state or state["pending"] is not None:
        raise ObservationError("pending", "pending", "session_not_quiescent")
    if _service_search.cleanup_pending(root):
        raise ObservationError("pending", "cleanup", "search_cleanup_pending")
    return identity, entries, state


def _check_request(request: dict, state: dict, row: dict, *, unrun: bool) -> None:
    """Check the pre-bound run, even for identical candidate revisions in independent roots."""
    execution = row.get("execution") or {}
    run_id = (execution.get("binding") or {}).get("run_id")
    without_run = unrun or row["kind"] == "refresh" or execution.get("status") == "not_started"
    for name in ("pool_id", "slot_id", "slot_generation", "session_id",
                 "operation_id", "source_revision"):
        if name in row and content(row[name]) != content(request[name]):
            raise ObservationError("mismatch", name, "attempt_binding_mismatch")
    if (request["protocol_id"] != state["protocol_id"]
            or request["reference_epoch"] != epoch(state)
            or request["reference_epoch"] != epoch(row)
            or request["revision"] != row.get("revision")
            or (not without_run and not run_id)
            or request.get("run_id") != run_id):
        raise ObservationError("mismatch", "request", "attempt_binding_mismatch")


def _evidence(root: Path, plan: dict, state: dict, row: dict, item: dict, slots: dict) -> None:
    """Separate local evidence gaps from the native decision and from future pool gates."""
    gaps = item["gaps"]
    if item["category"] != "round":
        item["current_eligible"] = False
        return

    assessment = row["assessment"]
    execution = row["execution"]
    slot = slots.get(row.get("round_number"))
    if slot and "attempt_ids" not in slot:
        gaps.append(gap("attempt_ids", "missing", "missing_round_members", "rounds"))
    if slot and "reference_epoch" not in slot:
        gaps.append(gap("rounds.reference_epoch", "missing", "missing_round_epoch", "rounds"))
    if item["current_epoch"] and content(state["conditions"]) != content(row["conditions"]):
        gaps.append(gap("conditions", "mismatch", "conditions_changed", row["path"]))
    if row.get("protocol_path") != state["protocol_path"]:
        gaps.append(gap("protocol_path", "mismatch", "protocol_changed", row["path"]))
    if item["current_epoch"] and all(name in assessment for name in ("reason", "verdict")):
        # A refresh retires the reference chain used by earlier epochs.
        if reason := service_settlement_reason(
            root, plan, state, row, operator=_service_stages.operator_verifier(plan),
        ):
            gaps.append(gap("settlement", "unverified", reason, row["path"]))
    if assessment.get("verdict") == "PASS":
        # The native verifier deliberately returns None for functional rejection,
        # which is not positive evidence that the candidate passed all checks.
        if assessment.get("reason") != "fixed_checks_satisfied" or row.get("admission_failure"):
            gaps.append(gap("assessment.reason", "mismatch", "inconsistent_pass", row["path"]))
        if not slot or not slot["terminal"]:
            gaps.append(gap("round_number", "unverified", "round_not_settled", "rounds"))
        binding = execution.get("binding") or {}
        expected = fields(row, "attempt_id", "revision", "conditions")
        if (len(expected) != 3 or not isinstance(binding.get("run_id"), str)
                or not binding["run_id"].strip()
                or content(fields(binding, *expected)) != content(expected)):
            gaps.append(gap("binding", "mismatch", "execution_binding_mismatch", row["path"]))
        if (execution.get("external_cleanup_verified") is not True
                or ("client_cleanup_verified" in execution
                    and execution["client_cleanup_verified"] is not True)
                or not _state._service_cleanup_confirmed(root, state, row)):
            gaps.append(gap("cleanup", "unverified", "cleanup_unconfirmed", row["path"]))
    item["current_eligible"] = (
        not gaps
        and item["current_epoch"]
        and item["in_acceptance_list"]
        and row.get("role") == "candidate"
        and execution.get("status") == "completed"
        and assessment.get("status") == "completed"
        and assessment.get("verdict") == "PASS"
        and assessment.get("eligible") is True
        and assessment.get("quality_passed") is True
        and (assessment.get("performance") or {}).get("passed") is True
    )


def _observe(root: Path, request: dict | None, rule: dict | None) -> dict:
    identity, entries, control = _snapshot(root)
    if request and request["session_id"] != identity:
        raise ObservationError("mismatch", "session_id", "different_session_root")
    header = service_io.read(root / "campaign.json")
    plan = service_io.read(root / "plan.json")
    if not service_io.is_service_record(plan):
        raise ObservationError("unsupported", "plan", "expected_service_session")
    if (any(name in control for name in ("stage_id", "stage_protocol", "stage_index"))
            or "stage_transitions" in plan
            or "staged_evaluation" in plan["evaluation_settings"]):
        raise ObservationError("unsupported", "stage", "expected_single_stage")
    epoch(control)
    check_observations(root, control)
    slots = check_rounds(control)
    plan, state, _, captures = observe_service_records(root)
    if content(control) != content(state):
        raise ObservationError("pending", "state", "changed_during_observation")
    protocol = identifier(state, "protocol_id")
    accepted = state["accepted_attempt_ids"]
    if (not isinstance(accepted, list) or not all(isinstance(a, str) and a for a in accepted)
            or len(set(accepted)) != len(accepted)):
        raise ObservationError("invalid", "accepted_attempt_ids", "invalid_acceptance_list")

    unavailable = [gap("contexts", "unverified", "unavailable_context", path)
                   for path, value in sorted(captures.items()) if value is None]
    records = []
    for section in ("attempts", "unrun_attempts"):
        unrun = section == "unrun_attempts"
        for row in state.get(section, []):
            if request:
                if request["attempt_id"] != row["attempt_id"]:
                    continue
                _check_request(request, state, row, unrun=unrun)
            item = project(root, plan, state, row, unrun=unrun)
            paths = {ref["path"] for ref in row.get("contexts", ())}
            paths.update(ref.partition("#")[0] for ref in row.get("knowledge_refs", ()))
            for path in sorted(paths):
                if captures.get(path) is None:
                    item["gaps"].append(gap("contexts", "unverified", "unavailable_context", path))
            _evidence(root, plan, state, row, item, slots)
            records.append(item)
    for row in search_attempts(root, entries, state):
        if request:
            if request["attempt_id"] == row["attempt_id"]:
                raise ObservationError("unverified", "reference_epoch", "unbound_search_epoch")
            continue
        item = project(root, plan, state, row, unrun=False)
        item.update(current_eligible=False, reference_epoch=None)
        item["gaps"].append(gap("reference_epoch", "missing", "unbound_search_epoch", row["path"]))
        records.append(item)
    if request and not records:
        raise ObservationError("pending", "attempt_id", "attempt_not_committed")
    rounds = []
    for settled in _state._service_settled_rounds(state):
        ids = slots[settled.round_number].get("attempt_ids")
        if ids is None:
            unavailable.append(gap("attempt_ids", "missing", "missing_round_members", "rounds"))
        rounds.append({**asdict(settled), "attempt_ids": ids})
    result = {
        "status": "observed", "session_id": identity,
        "campaign_id": identifier(header, "campaign_id"),
        "protocol_id": protocol, "reference_epoch": epoch(state), "accepted_attempt_ids": accepted,
        "scenarios": plan["evaluation_settings"]["scenarios"],
        "initial_reference": reference(state["initial_reference"]),
        "comparison_parent": reference(state["comparison_parent"]),
        "best": reference(state["best"]), "rounds": rounds, "records": records,
        "gaps": unavailable,
        "pool_gaps": [gap(gate, "unverified", "no_pool_evidence", "native_session")
                      for gate in ("S0", "S2", "same_window_canary")],
    }
    if request:
        result["binding"] = fields(
            request, "pool_id", "slot_id", "slot_generation", "session_id", "operation_id",
            "attempt_id", "source_revision", "revision", "protocol_id", "reference_epoch", "run_id",
        )
        if (isinstance(rule, dict) and isinstance(request.get("rule_version"), str)
                and request["rule_version"] == rule.get("version")
                and (receipt := _classification_receipt(root, result, rule))):
            result["pool_receipts"] = {"S0": receipt}
            result["pool_gaps"] = [g for g in result["pool_gaps"] if g["field"] != "S0"]
    after, _, _ = _snapshot(root, entries)
    if after != identity:
        raise ObservationError("pending", "root", "changed_during_observation")

    service_io.no_fingerprints(result)
    # An escaped lone surrogate survives JSON parsing but would abort the shared
    # stdout write. Validate one record at a time before admitting it to the batch.
    for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(result):
        chunk.encode("utf-8")
    return result


def _failure(root: Path | None, kind: str, field: str, reason: str) -> dict:
    return {
        "status": "pending" if kind == "pending" else "quarantined",
        "root": str(root).encode("utf-8", "backslashreplace").decode() if root else None,
        "records": [],
        "gaps": [gap(field, kind, reason, "session")],
    }


def _collect(root: Path | None, request: dict | None, rule=None) -> tuple[tuple | None, dict]:
    key = None
    try:
        if root is None:
            raise ObservationError("invalid", "root", "missing_session_path")
        if request is not None:
            binding = validate_binding(request)
            if request["session_id"] != root_id(root):
                raise ObservationError("mismatch", "session_id", "different_session_root")
            key = binding
        result = _observe(root, request, rule)
        return key or (result["session_id"],), result
    except ObservationError as exc:
        return key, _failure(root, exc.kind, exc.field, str(exc))
    except FileNotFoundError:
        return key, _failure(root, "missing", "records", "missing_record")
    except json.JSONDecodeError:
        return key, _failure(root, "invalid", "records", "invalid_json")
    except UnicodeError:
        return key, _failure(root, "invalid", "records", "invalid_unicode")
    except OSError:
        return key, _failure(root, "unverified", "records", "unreadable_record")
    except (ValueError, KeyError, TypeError, AttributeError, IndexError,
            RecursionError, StopIteration, ArithmeticError):
        return key, _failure(root, "invalid", "records", "invalid_service_record")


def collect_settlement(root: Path, request: dict | None = None) -> dict:
    """Index a quiescent root or resolve one operation. A broken root cannot abort its peers."""
    return _collect(root, request)[1]


def _multistage_pass(root: Path, row: dict) -> dict | None:
    from ...evaluator.screening_replay import replay_screening_attempt_evidence

    verified = replay_screening_attempt_evidence(root, row["path"])
    if (verified.get("status") != "verified" or verified.get("level") != "multistage"
            or verified.get("attempt_id") != row["attempt_id"]):
        return None
    if verified["verdict"] == "PASS":
        return verified
    # Replay verifies the attempt-bound quality receipt that can settle R2/R4 after S2.
    if ("s2_policy" in (verified.get("l1_plan") or {})
            and verified["basis"] == "task_checks_pending" and verified["allow_downstream"]
            and verified["recorded_verdict"] == "PASS"):
        return verified
    return None


def _classification_receipt(root: Path, indexed: dict, rule: dict) -> dict | None:
    if (indexed.get("status") != "observed" or not indexed.get("binding")
            or len(indexed["records"]) != 1 or indexed["gaps"]):
        return None
    row = indexed["records"][0]
    domain = rule.get("domain")
    if (not row["current_eligible"] or not isinstance(domain, dict)
            or domain.get("protocol_id") != indexed["protocol_id"]
            or domain.get("protocol_path") != row.get("protocol_path")
            or content(domain.get("conditions")) != content(row.get("conditions"))):
        return None
    if not (verified := _multistage_pass(root, row)):
        return None
    buckets = (verified.get("l1_plan") or {}).get("matched_buckets", [])
    if len(buckets) != 1:
        return None
    mechanism, = buckets
    grid = rule.get("grid")
    mechanisms = grid.get("mechanisms") if isinstance(grid, dict) else None
    aspect = mechanisms.get(mechanism) if isinstance(mechanisms, dict) else None
    if not isinstance(aspect, str) or not aspect.strip() or "/" in aspect:
        return None
    binding = indexed["binding"]
    return {
        "binding": fields(binding, "pool_id", "slot_id", "slot_generation", "session_id"),
        **fields(binding, "attempt_id", "revision", "source_revision", "reference_epoch"),
        "rule_version": identifier(rule, "version"), "round_number": row["round_number"],
        "status": "completed", "passed": True, "mechanism": mechanism, "aspect": aspect,
    }


def collect_settlements(inputs: list[tuple[Path | None, dict | None]], *,
                        classification_rule=None) -> dict:
    """Deduplicate within the batch. Contradictory deliveries invalidate the whole key."""
    sessions: dict[tuple, dict] = {}
    previous: dict[tuple, str] = {}
    indices: dict[tuple, list[int]] = defaultdict(list)
    claims: dict[tuple, set[tuple]] = defaultdict(set)
    conflicts: set[tuple] = set()
    for index, (root, request) in enumerate(inputs):
        key, item = _collect(root, request, classification_rule)
        if key is None:
            item["request_indices"] = [index]
            sessions[("error", index)] = item
            continue
        indices[key].append(index)
        if request:
            pool, slot, generation, session, _ = key
            claims[("root", session)].add(key)
            claims[("slot", pool, slot, generation)].add(key)
            claims[("operation", pool, request["operation_id"])].add(key)
        # Even a failed delivery can contradict an earlier claim for the same reservation.
        encoded = content([fields(request or {}, "operation_id", "rule_version",
                                  "source_revision", "revision",
                                  "protocol_id", "reference_epoch", "run_id"), item])
        if previous.setdefault(key, encoded) != encoded:
            conflicts.add(key)
        sessions.setdefault(key, item)

    # One directory belongs to one slot generation and vice versa. That pair may
    # contain many attempts, but a reserved operation identifies exactly one.
    for alias, keys in claims.items():
        assignments = keys if alias[0] == "operation" else {k[:-1] for k in keys}
        if len(assignments) > 1:
            conflicts.update(keys)
    for key, positions in indices.items():
        if key in conflicts:
            root, request = inputs[positions[0]]
            sessions[key] = _failure(root, "conflict", "binding", "conflicting_delivery")
            sessions[key]["conflict_key"] = fields(
                request or {"session_id": key[0]}, "pool_id", "slot_id", "slot_generation",
                "session_id", "attempt_id",
            )
        if sessions[key]["status"] != "observed":
            sessions[key]["request_indices"] = positions
    return {"version": 1, "sessions": list(sessions.values())}


def multistage_candidates(root: Path, index: dict):
    """Replay accepted rounds independently of the session's exact local ranking."""
    for row in index["records"]:
        if not row["current_eligible"]:
            continue
        check = _multistage_pass(root, row)
        if check and check["allow_downstream"] and check["recorded_verdict"] == "PASS":
            yield {
                **fields(row, "candidate_id", "attempt_id", "revision", "round_number",
                         "reference_epoch", "protocol_path"),
                **fields(index, "session_id", "protocol_id"),
                **fields(check, "snapshot_id"),
                "values": row["execution"]["measurements"]["values"],
            }
