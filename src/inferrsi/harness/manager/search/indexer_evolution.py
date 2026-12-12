"""Bounded Harness controller for P1 Indexer evolution.

Owns state persistence, evidence capture verification, delivery-boundary
serialization, Evolver call dispatch and interrupted-call recovery via
``_agent_sessions.py``, budget reservation accounting, mandatory rerun and the
single-use held-out claim.

Imports only stdlib and Harness internals (no Knowledge, Benchmark or Apps
imports). Apps supplies rule validation, proposal/selection rules and CPU
evaluation callbacks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ...records import service_io
from ...records.artifact_primitives import digest, file_lock, sha256
from ...records.atomic_json import atomic_write_json, durable_write_json
from ...records.evidence import sanitized_text
from ...records.knowledge_capture import MAX_CONTEXT_CAPTURE_BYTES, verify_capture
from ...records.optimization_trace import read_optimization_trace
from .._agent_sessions import (
    AGENT_TERMINAL_STATES,
    MAX_EXPORT_BYTES,
    OBSERVED_STATES,
    agent_session_lock,
    agent_session_status,
    bind_agent_session,
    dispatch_agent_session,
    prepare_agent_session,
    record_agent_session,
    validate_session_usage,
)
from .._agent_sessions import _text as _agent_text

SCHEMA_VERSION = 1
HELDOUT_SPLIT = "heldout"
_MAX_NON_CAPTURE_BYTES = 2 * 1024 * 1024
_MAX_JSON_DEPTH = 128
_IN_FLIGHT_STATES = frozenset(OBSERVED_STATES - AGENT_TERMINAL_STATES)
_OMITTED = object()
_SERVICE_CAPTURE_KIND = "service_knowledge_context"
_SAFE_CONTEXT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compact_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _finite_positive(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _finite_nonneg(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _validate_bounded_text(value: object, name: str) -> str:
    return _agent_text(value, name).strip()


def _validate_json_value(value: object, *, label: str) -> bytes:
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_JSON_DEPTH:
            raise ValueError(f"{label} exceeds maximum JSON nesting depth ({_MAX_JSON_DEPTH})")
        if isinstance(current, Mapping):
            for item in current.values():
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1))
        elif isinstance(current, (list, tuple)):
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1))
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        return text.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError) as exc:
        raise ValueError(f"{label} must be valid UTF-8 JSON without NaN or Infinity") from exc


def _validate_json_object_export(value: Mapping, *, label: str) -> None:
    raw = _validate_json_value(dict(value), label=label)
    if len(raw) > MAX_EXPORT_BYTES:
        raise ValueError(f"{label} exceeds {MAX_EXPORT_BYTES} bytes")


def _validate_receipt_dict(value: object, *, default: dict, label: str) -> dict:
    if value is _OMITTED:
        receipt = dict(default)
    else:
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"{label} must be a non-empty JSON object")
        receipt = dict(value)
    _validate_json_object_export(receipt, label=label)
    return receipt


def _validate_session_usage(usage: object) -> dict[str, int] | None:
    return validate_session_usage(usage)


def _settlement_matches(existing: Mapping, candidate: Mapping) -> bool:
    if (
        existing["status"] != candidate["status"]
        or existing.get("terminal_state") != candidate.get("terminal_state")
        or float(existing["charged_units"]) != float(candidate["charged_units"])
        or existing.get("host") != candidate.get("host")
    ):
        return False
    if candidate["status"] == "reconciled":
        return (
            existing.get("session_id") == candidate.get("session_id")
            and existing.get("host_id") == candidate.get("host_id")
        )
    return True


def _validate_native_session_for_settlement(
    job_dir: Path,
    job_id: str,
    job_status: Mapping,
    settlement_doc: Mapping,
) -> None:
    status = settlement_doc["status"]
    host = _validate_bounded_text(settlement_doc.get("host", "evolver_provider"), "host")
    native = job_status["native_session"]
    state = job_status["state"]

    if status == "not_created":
        if native is not None:
            raise ValueError(
                f"Native session binding {native!r} conflicts with "
                f"not_created settlement for {job_id}"
            )
        if state in AGENT_TERMINAL_STATES:
            if state != "failed":
                raise ValueError(
                    f"Native session terminal state {state!r} conflicts with "
                    f"not_created settlement for {job_id}"
                )
            last_obs = job_status.get("last_observation")
            if not isinstance(last_obs, Mapping) or not isinstance(last_obs.get("path"), str):
                raise ValueError(
                    f"Terminal native session for {job_id} lacks matching not_created observation"
                )
            obs_doc = json.loads((job_dir / last_obs["path"]).read_text(encoding="utf-8"))
            if (
                not isinstance(obs_doc, Mapping)
                or obs_doc.get("creation_outcome") != "not_created"
                or obs_doc.get("state") != "failed"
                or obs_doc.get("host") != host
                or obs_doc.get("session_id") is not None
            ):
                raise ValueError(
                    f"Terminal native observation conflicts with "
                    f"not_created settlement for {job_id}"
                )
        elif state != "dispatching":
            raise ValueError("Unbound job requires a definite not_created failure receipt")
        return

    terminal_state = settlement_doc.get("terminal_state")
    if not isinstance(terminal_state, str) or terminal_state not in AGENT_TERMINAL_STATES:
        raise ValueError(f"Settlement requires a terminal provider state, got {terminal_state!r}")
    session_id = _validate_bounded_text(settlement_doc.get("session_id"), "session_id")
    raw_host_id = settlement_doc.get("host_id")
    host_id = (
        _validate_bounded_text(raw_host_id, "host_id") if raw_host_id is not None else None
    )
    expected_native = {"host": host, "session_id": session_id, "host_id": host_id}
    if native is None:
        if state in AGENT_TERMINAL_STATES:
            raise ValueError(
                f"Unbound terminal native session ({state!r}) conflicts with "
                f"reconciled settlement for {job_id}"
            )
        if state != "dispatching":
            raise ValueError("Dispatch must be recorded before native session binding")
    elif native != expected_native:
        raise ValueError(
            f"Native session binding {native!r} conflicts with "
            f"reconciled settlement binding {expected_native!r} for {job_id}"
        )
    if state in AGENT_TERMINAL_STATES and state != terminal_state:
        raise ValueError(
            f"Native session terminal state {state!r} conflicts with "
            f"settlement terminal_state {terminal_state!r} for {job_id}"
        )
    usage_payload = _validate_session_usage(settlement_doc.get("usage"))
    previous_usage = (job_status.get("last_observed_usage") or {}).get("usage")
    if usage_payload is not None and previous_usage is not None and any(
        usage_payload[key] < previous_usage[key] for key in ("input_tokens", "output_tokens")
    ):
        raise ValueError("Cumulative native usage cannot decrease")


def _read_bounded_regular(path: Path, max_bytes: int) -> tuple[bytes | None, str]:
    if path.is_symlink() or not path.exists() or not path.is_file():
        return None, "missing"
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        return None, "too_large"
    return raw, "ok"


def _read_json_dict(path: Path, *, label: str, max_bytes: int = _MAX_NON_CAPTURE_BYTES) -> dict:
    raw, state = _read_bounded_regular(path, max_bytes)
    if raw is None:
        raise ValueError(f"{label} is unavailable ({state})")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"{label} must contain a UTF-8 JSON object") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must contain a UTF-8 JSON object")
    return parsed


def _verify_service_capture(raw: bytes) -> tuple[dict | None, str]:
    """Verify a retained service knowledge capture without weakening integrity checks."""
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None, "invalid_format"
    if not isinstance(parsed, dict) or parsed.get("kind") != _SERVICE_CAPTURE_KIND:
        return None, "invalid_format"
    context_id = parsed.get("context_id")
    if not isinstance(context_id, str) or not _SAFE_CONTEXT_ID.fullmatch(context_id):
        return None, "invalid_format"
    request = parsed.get("request")
    selection = parsed.get("selection")
    retrieval = parsed.get("retrieval")
    items = parsed.get("items")
    contexts = parsed.get("contexts")
    omissions = parsed.get("context_omissions")
    context_bytes_used = parsed.get("context_bytes_used")
    if (
        not isinstance(request, dict)
        or not isinstance(selection, dict)
        or not isinstance(retrieval, dict)
        or retrieval.get("entrypoint") not in ("find", "read")
        or not isinstance(items, list)
        or not isinstance(contexts, list)
        or not isinstance(omissions, list)
        or type(context_bytes_used) is not int
        or context_bytes_used < 0
    ):
        return None, "invalid_format"
    if any(not isinstance(item, dict) for item in items):
        return None, "invalid_format"
    total_bytes = 0
    for ctx in contexts:
        if not isinstance(ctx, dict):
            return None, "invalid_format"
        ref = ctx.get("ref")
        resources = ctx.get("resources")
        content_bytes = ctx.get("content_bytes")
        if (
            not isinstance(ref, str)
            or not ref.strip()
            or not isinstance(resources, list)
            or type(content_bytes) is not int
            or content_bytes < 0
        ):
            return None, "invalid_format"
        resource_bytes = 0
        for resource in resources:
            if not isinstance(resource, dict):
                return None, "invalid_format"
            rpath = resource.get("path")
            content = resource.get("content")
            if not isinstance(rpath, str) or not isinstance(content, str):
                return None, "invalid_format"
            encoded = content.encode("utf-8")
            resource_bytes += len(encoded)
            expected_rsha = resource.get("sha256")
            if (
                expected_rsha is not None
                and "content_range" not in resource
                and "source_byte_ranges" not in resource
                and expected_rsha != _sha256_bytes(encoded)
            ):
                return None, "content_hash_mismatch"
        if resource_bytes != content_bytes:
            return None, "invalid_format"
        total_bytes += content_bytes
    if total_bytes != context_bytes_used:
        return None, "invalid_format"
    return parsed, "verified"


def _verify_any_capture(raw: bytes) -> tuple[dict | None, str, str]:
    """Verify either a standard ``inferrsi.knowledge_context`` or ``service_knowledge_context``."""
    parsed, state = verify_capture(raw)
    if parsed is not None and state == "verified":
        return parsed, "verified", "knowledge_context"
    svc_parsed, svc_state = _verify_service_capture(raw)
    if svc_parsed is not None and svc_state == "verified":
        return svc_parsed, "verified", _SERVICE_CAPTURE_KIND
    return None, (svc_state if svc_state == "content_hash_mismatch" else state), "invalid"


def _service_capture_payload(
    parsed: Mapping, *, evidence_id: str, kind: str, actual_sha: str,
) -> dict:
    entrypoint = parsed["retrieval"]["entrypoint"]
    if entrypoint == "find":
        req = parsed["request"]
        display = parsed["retrieval"].get("display")
        matched = display.get("matched") if isinstance(display, Mapping) else None
        return {
            "evidence_id": evidence_id,
            "kind": kind,
            "capture_kind": _SERVICE_CAPTURE_KIND,
            "entrypoint": "find",
            "sha256": actual_sha,
            "context_id": parsed["context_id"],
            "query": sanitized_text(req.get("relevance") or req.get("query"), "", 400),
            "backend": req.get("backend"),
            "scenario": req.get("scenario"),
            "limit": req.get("limit"),
            "matched": matched,
            "ranking_policy": parsed["selection"].get("ranking_policy"),
            "items": [
                {
                    "id": item.get("id"),
                    "ref": item.get("material_ref") or item.get("ref") or item.get("id"),
                    "kind": item.get("kind"),
                    "score": item.get("score"),
                    "title": sanitized_text(item.get("title"), "", 200),
                }
                for item in parsed["items"]
            ],
        }
    parts: list[str] = []
    delivered_refs: list[str] = []
    for ctx in parsed["contexts"]:
        ref = ctx["ref"]
        delivered_refs.append(ref)
        for resource in ctx["resources"]:
            parts.append(f"=== {ref} :: {resource['path']} ===\n{resource['content']}")
    assembled_text = "\n\n".join(parts)
    return {
        "evidence_id": evidence_id,
        "kind": kind,
        "capture_kind": _SERVICE_CAPTURE_KIND,
        "entrypoint": "read",
        "sha256": actual_sha,
        "context_id": parsed["context_id"],
        "delivered_refs": delivered_refs,
        "context_bytes_used": parsed["context_bytes_used"],
        "assembled_sha256": _sha256_bytes(assembled_text.encode("utf-8")),
        "assembled_text": assembled_text,
    }


def _summarize_capture_query(capture: Mapping, evidence_id: str) -> dict:
    request = capture.get("request", {}) if isinstance(capture.get("request"), Mapping) else {}
    retrieval = (
        capture.get("retrieval", {}) if isinstance(capture.get("retrieval"), Mapping) else {}
    )
    summary = {
        "evidence_id": evidence_id,
        "context_id": capture.get("context_id"),
        "entrypoint": retrieval.get("entrypoint"),
        "query": sanitized_text(request.get("relevance") or request.get("query"), "", 240),
        "backend": request.get("backend"),
        "scenario": request.get("scenario"),
        "limit": request.get("limit"),
        "context_bytes_used": capture.get("context_bytes_used"),
        "returned_refs": [
            item.get("material_ref") or item.get("ref") or item.get("id")
            for item in capture.get("items", [])
            if isinstance(item, Mapping)
        ],
        "delivered_refs": [
            ctx.get("ref")
            for ctx in capture.get("contexts", [])
            if isinstance(ctx, Mapping)
        ],
        "omitted_refs": [
            {"ref": item.get("ref"), "reason": item.get("reason")}
            for item in capture.get("context_omissions", [])
            if isinstance(item, Mapping)
        ],
    }
    return summary


def _load_and_validate_dev_session(
    session_dir: Path,
    *,
    tag: str,
    heldout_split: str,
) -> tuple[Path, dict, dict, dict | None, bool]:
    path = Path(session_dir)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Development session path must be a regular directory: {tag}")
    session_root = path.resolve()
    plan = _read_json_dict(session_root / "plan.json", label=f"{tag}/plan.json")
    state = _read_json_dict(session_root / "state.json", label=f"{tag}/state.json")

    campaign_doc: dict | None = None
    campaign_path = session_root / "campaign.json"
    if campaign_path.is_file() and not campaign_path.is_symlink():
        campaign_doc = _read_json_dict(campaign_path, label=f"{tag}/campaign.json")

    is_service = service_io.is_service_record(plan) or (
        campaign_doc is not None and service_io.is_service_record(campaign_doc)
    )
    if is_service:
        format_name = (
            "service_reuse" if plan.get("schema_version") == service_io.LEGACY_PLAN_SCHEMA
            else "attempt-scoped evaluation"
        )
        if campaign_doc is None:
            raise ValueError(f"{tag}: {format_name} session requires campaign.json")
        eval_settings = plan.get("evaluation_settings")
        plan_protocol_id = (
            eval_settings.get("protocol_id") if isinstance(eval_settings, Mapping) else None
        )
        if (
            not service_io.service_record_versions_match(plan, state, campaign_doc)
            or not isinstance(plan_protocol_id, str)
            or campaign_doc.get("protocol_id") != plan_protocol_id
            or (
                not state.get("stage_index")
                and state.get("protocol_id") != campaign_doc.get("protocol_id")
            )
            or campaign_doc.get("diagnosis_required", False)
            != plan.get("diagnosis_required", False)
        ):
            raise ValueError(f"{tag}: incompatible {format_name} campaign records")
        if plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA:
            service_io.require_frozen_execution_policy(plan, campaign_doc)
            service_io.require_frozen_ranking_configuration(plan, campaign_doc)
        elif campaign_doc.get("ranking_policy") != plan.get("ranking_policy"):
            raise ValueError(f"{tag}: frozen ranking policy differs between campaign and plan")
        if campaign_doc.get("ranking_policy_source") != plan.get("ranking_policy_source"):
            raise ValueError(
                f"{tag}: frozen ranking policy source differs between campaign and plan"
            )
        service_io.no_fingerprints(state)
    else:
        if digest(plan) != state.get("plan_digest"):
            raise ValueError(f"{tag}: frozen session plan_digest mismatch")
        if (
            campaign_doc is not None
            and "plan_digest" in campaign_doc
            and campaign_doc.get("plan_digest") != state.get("plan_digest")
        ):
            raise ValueError(f"{tag}: campaign and optimization plan disagree")

    splits = (plan.get("split"), campaign_doc.get("split") if campaign_doc else None)
    if any(split in (HELDOUT_SPLIT, heldout_split) for split in splits):
        raise ValueError(f"{tag}: held-out session cannot supply Evolver development trace")

    return session_root, plan, state, campaign_doc, is_service


def _extract_service_metrics(
    assessment: Mapping, execution: Mapping,
) -> tuple[dict | None, dict | None]:
    measurements_raw = execution.get("measurements")
    values = (
        dict(measurements_raw["values"])
        if isinstance(measurements_raw, Mapping)
        and isinstance(measurements_raw.get("values"), Mapping)
        else None
    )
    perf = assessment.get("performance")
    perf_metrics_raw = perf.get("metrics") if isinstance(perf, Mapping) else None
    perf_metrics: dict | None = None
    if isinstance(perf_metrics_raw, Mapping) and perf_metrics_raw:
        perf_metrics = {}
        for name, entry in perf_metrics_raw.items():
            if not isinstance(entry, Mapping):
                continue
            perf_metrics[str(name)] = {
                key: entry.get(key)
                for key in (
                    "value", "unit", "parent_change", "initial_change",
                    "gain_passed", "limits_passed",
                )
                if key in entry
            }
    return values, perf_metrics


def _summarize_service_attempt(
    record: Mapping,
    *,
    fallback_round: int | None = None,
    accepted_ids: set[str] | None = None,
    best_attempt_id: str | None = None,
) -> dict:
    execution = (
        record.get("execution") if isinstance(record.get("execution"), Mapping) else {}
    )
    assessment = (
        record.get("assessment") if isinstance(record.get("assessment"), Mapping) else {}
    )
    measurements, perf_metrics = _extract_service_metrics(assessment, execution)
    attempt_id = record.get("attempt_id")
    contexts = record.get("contexts") if isinstance(record.get("contexts"), list) else []
    context_refs = [
        ctx["path"]
        for ctx in contexts
        if isinstance(ctx, Mapping)
        and isinstance(ctx.get("path"), str)
        and not ctx["path"].startswith("/")
        and ".." not in Path(ctx["path"]).parts
    ]
    row: dict = {
        "attempt_id": attempt_id,
        "candidate_id": record.get("candidate_id"),
        "hypothesis": sanitized_text(record.get("hypothesis"), "", 240),
        "context_count": len(contexts),
        "context_refs": context_refs,
        "elapsed_seconds": execution.get("elapsed_seconds"),
        "verdict": assessment.get("verdict"),
        "status": assessment.get("status"),
        "reason": assessment.get("reason"),
        "quality_passed": assessment.get("quality_passed"),
        "quality_score": execution.get("quality_score"),
        "measurements": measurements,
        "performance_metrics": perf_metrics,
    }
    if fallback_round is not None:
        row["round"] = record.get("round_number") or fallback_round
        row["adopted"] = bool(
            isinstance(attempt_id, str)
            and (
                (accepted_ids is not None and attempt_id in accepted_ids)
                or (best_attempt_id is not None and attempt_id == best_attempt_id)
            )
        )
    return row


def _collect_one_session(
    session_dir: Path,
    *,
    tag: str,
    output_dir: Path,
    development_split: str,
    heldout_split: str,
) -> tuple[dict, list[dict], list[dict]]:
    session_root, plan, state, campaign_doc, is_service = _load_and_validate_dev_session(
        session_dir, tag=tag, heldout_split=heldout_split,
    )
    campaign_id = campaign_doc.get("campaign_id") if campaign_doc is not None else None

    # Gather retained knowledge captures explicitly recorded in state["contexts"].
    # Unreferenced knowledge/*.json files are never ingested.
    # Keep compact Find captures ahead of larger Read captures so query rankings
    # are not crowded out when Evolver context_bytes is tight.
    find_capture_entries: list[dict] = []
    other_capture_entries: list[dict] = []
    capture_queries: list[dict] = []
    seen_paths: set[Path] = set()

    def _register_capture(ref: Mapping) -> None:
        raw_path = ref.get("path")
        if not isinstance(raw_path, str):
            return
        path = session_root / raw_path
        resolved = path.resolve()
        if resolved in seen_paths:
            return
        if not resolved.is_relative_to(session_root):
            raise ValueError(f"{tag}: knowledge capture escapes session directory")
        eid = f"{tag}:capture:{path.stem}"
        is_find = False
        if is_service:
            service_io.no_fingerprints(dict(ref))
            seen_paths.add(resolved)
            entry: dict = {
                "evidence_id": eid,
                "split": development_split,
                "kind": "knowledge_capture",
                "path": resolved,
                "expected_capture_kind": _SERVICE_CAPTURE_KIND,
                "expected_context_id": path.stem,
            }
            raw, _ = _read_bounded_regular(resolved, MAX_CONTEXT_CAPTURE_BYTES)
            if raw is not None:
                parsed, vstate, cap_kind = _verify_any_capture(raw)
                if (
                    parsed is not None
                    and vstate == "verified"
                    and cap_kind == _SERVICE_CAPTURE_KIND
                    and parsed.get("context_id") == path.stem
                ):
                    entry["expected_sha256"] = _sha256_bytes(raw)
                    capture_queries.append(_summarize_capture_query(parsed, eid))
                    retrieval = parsed.get("retrieval")
                    is_find = (
                        isinstance(retrieval, Mapping) and retrieval.get("entrypoint") == "find"
                    )
        else:
            expected_sha = ref.get("sha256")
            if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
                return
            seen_paths.add(resolved)
            entry = {
                "evidence_id": eid,
                "split": development_split,
                "kind": "knowledge_capture",
                "path": resolved,
                "expected_sha256": expected_sha,
                "expected_capture_kind": "knowledge_context",
                "expected_context_id": path.stem,
            }
            raw, _ = _read_bounded_regular(resolved, MAX_CONTEXT_CAPTURE_BYTES)
            if raw is not None and _sha256_bytes(raw) == expected_sha:
                parsed, vstate, cap_kind = _verify_any_capture(raw)
                if (
                    parsed is not None
                    and vstate == "verified"
                    and cap_kind == "knowledge_context"
                    and parsed.get("context_id") == path.stem
                ):
                    capture_queries.append(_summarize_capture_query(parsed, eid))
                    retrieval = parsed.get("retrieval")
                    is_find = (
                        isinstance(retrieval, Mapping) and retrieval.get("entrypoint") == "find"
                    )
        if is_find:
            find_capture_entries.append(entry)
        else:
            other_capture_entries.append(entry)

    for ref in state.get("contexts", []):
        if isinstance(ref, Mapping):
            _register_capture(ref)

    best_raw = state.get("best") if isinstance(state.get("best"), Mapping) else {}
    timing = None
    timing_path = session_root / "experiment-timing.json"
    if timing_path.is_file() and not timing_path.is_symlink():
        timing = _read_json_dict(timing_path, label=f"{tag}/experiment-timing.json")

    if is_service:
        attempts = [a for a in state.get("attempts", []) if isinstance(a, Mapping)]
        accepted_ids = {
            aid for aid in state.get("accepted_attempt_ids", []) if isinstance(aid, str)
        }
        best_attempt_id = (
            best_raw.get("attempt_id") if isinstance(best_raw.get("attempt_id"), str) else None
        )
        baseline_attempt = next((a for a in attempts if a.get("kind") == "baseline"), None)
        baseline_summary = (
            _summarize_service_attempt(baseline_attempt) if baseline_attempt is not None else None
        )
        round_attempts = [a for a in attempts if a.get("kind") == "round"]
        rounds_summary = [
            _summarize_service_attempt(
                record,
                fallback_round=index,
                accepted_ids=accepted_ids,
                best_attempt_id=best_attempt_id,
            )
            for index, record in enumerate(round_attempts, 1)
        ]
        final_attempt = (
            state.get("final")
            if isinstance(state.get("final"), Mapping)
            else next((a for a in reversed(attempts) if a.get("kind") == "final"), None)
        )
        final_summary = (
            _summarize_service_attempt(final_attempt) if final_attempt is not None else None
        )
        best_measurements = best_raw.get("measurements")
        best_summary = {
            "kind": best_raw.get("kind"),
            "candidate_id": best_raw.get("candidate_id"),
            "attempt_id": best_attempt_id,
            "measurements": (
                dict(best_measurements["values"])
                if isinstance(best_measurements, Mapping)
                and isinstance(best_measurements.get("values"), Mapping)
                else None
            ),
            "quality_score": best_raw.get("quality_score"),
        }
        diagnoses_raw = state.get("diagnoses") if isinstance(state.get("diagnoses"), list) else []
        diagnoses_summary = [
            {
                "id": item.get("id"),
                "bottleneck": sanitized_text(item.get("bottleneck"), "", 240),
                "measurement_summary": sanitized_text(item.get("measurement_summary"), "", 240),
            }
            for item in diagnoses_raw
            if isinstance(item, Mapping)
        ]
        trace_doc: dict = {
            "schema_version": SCHEMA_VERSION,
            "kind": "development_session_trace",
            "session_tag": tag,
            "campaign_id": campaign_id,
            "protocol_id": (
                campaign_doc.get("protocol_id") if campaign_doc else state.get("protocol_id")
            ),
            "task": sanitized_text(
                plan.get("task") or state.get("protocol_id"), "unknown", 128,
            ),
            "ranking_policy": plan.get("ranking_policy"),
            "ranking_policy_source": plan.get("ranking_policy_source"),
            "state": state.get("state"),
            "stop_reason": state.get("stop_reason"),
            "baseline": baseline_summary,
            "diagnoses": diagnoses_summary,
            "best": best_summary,
            "knowledge_queries": capture_queries,
            "rounds": rounds_summary,
            "final": final_summary,
            "timing": timing,
        }
        if plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA:
            trace_doc.update(
                comparison={"protocol": plan["comparison"]["protocol"]},
                service_lifetime={"scope": plan["service_lifetime"]["scope"]},
            )
        else:
            trace_doc["evaluation_mode"] = plan["evaluation_mode"]
    else:
        # Extract sanitized per-round trajectory, optimization_trace steps, final and timing.
        rounds_summary = []
        raw_rounds = state.get("rounds") or state.get("attempts") or []
        for index, record in enumerate(raw_rounds, 1):
            if not isinstance(record, Mapping):
                continue
            assessment = (
                record.get("assessment") if isinstance(record.get("assessment"), Mapping) else {}
            )
            best_after = (
                record.get("best_after") if isinstance(record.get("best_after"), Mapping) else {}
            )
            trace_steps = None
            if "optimization_trace_ref" in record:
                trace_doc_raw, _ = read_optimization_trace(
                    session_root, record.get("optimization_trace_ref"), campaign_id=campaign_id,
                )
                if isinstance(trace_doc_raw, Mapping):
                    steps = trace_doc_raw.get("steps", {})
                    items = steps.get("items", []) if isinstance(steps, Mapping) else []
                    trace_steps = [
                        {
                            "stage": item.get("stage"),
                            "summary": sanitized_text(item.get("summary"), "", 200),
                            "outcome": sanitized_text(item.get("outcome"), "", 120),
                        }
                        for item in items
                        if isinstance(item, Mapping)
                    ]
            row = {
                "round": index,
                "candidate_id": record.get("candidate_id"),
                "diagnosis_id": record.get("diagnosis_id"),
                "hypothesis": sanitized_text(record.get("hypothesis"), "", 240),
                "knowledge_refs": record.get("knowledge_refs"),
                "context_count": len(record.get("contexts", []))
                if isinstance(record.get("contexts"), list)
                else 0,
                "elapsed_seconds": record.get("elapsed_seconds"),
                "verdict": assessment.get("verdict"),
                "status": assessment.get("status"),
                "speedup": assessment.get("speedup"),
                "score": assessment.get("score"),
                "adopted": (
                    assessment.get("status") != "interrupted"
                    and best_after.get("candidate_id") == record.get("candidate_id")
                    and record.get("candidate_id") is not None
                ),
            }
            if trace_steps is not None:
                row["optimization_trace_steps"] = trace_steps
            rounds_summary.append(row)

        final_raw = state.get("final") if isinstance(state.get("final"), Mapping) else {}
        final_assess = (
            final_raw.get("assessment") if isinstance(final_raw.get("assessment"), Mapping) else {}
        )
        trace_doc = {
            "schema_version": SCHEMA_VERSION,
            "kind": "development_session_trace",
            "session_tag": tag,
            "campaign_id": campaign_id,
            "task": sanitized_text(plan.get("task"), "unknown", 128),
            "evaluation_mode": plan.get("evaluation_mode", "abba"),
            "ranking_policy": plan.get("ranking_policy"),
            "ranking_policy_source": plan.get("ranking_policy_source"),
            "state": state.get("state"),
            "stop_reason": state.get("stop_reason"),
            "best": {
                "kind": best_raw.get("kind"),
                "candidate_id": best_raw.get("candidate_id"),
                "score": best_raw.get("score"),
            },
            "knowledge_queries": capture_queries,
            "rounds": rounds_summary,
            "final": {
                "verdict": final_assess.get("verdict"),
                "status": final_assess.get("status"),
                "speedup": final_assess.get("speedup"),
                "score": final_assess.get("score"),
            } if final_raw else None,
            "timing": timing,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"{tag}_trace.json"
    atomic_write_json(trace_path, trace_doc)
    trace_entry = {
        "evidence_id": f"{tag}:trace",
        "split": development_split,
        "kind": "development_summary",
        "path": trace_path,
        "expected_sha256": sha256(trace_path),
    }
    return trace_entry, find_capture_entries, other_capture_entries


def validate_dev_session_dirs(
    session_dirs: Sequence[Path],
    *,
    heldout_split: str = HELDOUT_SPLIT,
) -> None:
    """Pre-check development session directories before creating any output directory."""
    for index, session_dir in enumerate(session_dirs, 1):
        _load_and_validate_dev_session(
            session_dir, tag=f"session_{index:02d}", heldout_split=heldout_split,
        )


def collect_session_trace_evidence(
    session_dirs: Sequence[Path],
    *,
    output_dir: Path,
    development_split: str = "development",
    heldout_split: str = HELDOUT_SPLIT,
) -> list[dict]:
    """Extract verified development-session traces and knowledge captures for the Evolver.

    Orders all session trace summaries first, followed by compact ``find`` captures
    and then ``read``/other captures so high-signal summaries are not crowded out
    under a tight ``context_bytes`` budget.
    """
    traces: list[dict] = []
    find_captures: list[dict] = []
    other_captures: list[dict] = []
    for index, session_dir in enumerate(session_dirs, 1):
        trace_entry, find_entries, other_entries = _collect_one_session(
            session_dir,
            tag=f"session_{index:02d}",
            output_dir=output_dir,
            development_split=development_split,
            heldout_split=heldout_split,
        )
        traces.append(trace_entry)
        find_captures.extend(find_entries)
        other_captures.extend(other_entries)
    return [*traces, *find_captures, *other_captures]


def pack_evolver_context(
    evidence_inputs: Sequence[Mapping],
    *,
    parent_receipt: Mapping,
    space_document: Mapping,
    context_bytes: int,
    development_split: str = "development",
    heldout_split: str = HELDOUT_SPLIT,
) -> tuple[str, dict]:
    """Verify development evidence captures and serialize a bounded Evolver context.

    Returns ``(serialized_context_text, delivery_receipt)``. Any held-out split
    input raises immediately before serialization. Unverified captures (tampered,
    missing, redacted, malformed) and verified captures exceeding ``context_bytes``
    are listed in ``delivery_receipt['omitted_evidence']`` and cannot be cited.
    """
    if type(context_bytes) is not int or context_bytes < 1:
        raise ValueError("context_bytes must be a positive integer")

    delivered_items: list[dict] = []
    delivered_evidence: list[dict] = []
    omitted_evidence: list[dict] = []
    seen_ids: set[str] = set()

    def _serialize(items: list[dict]) -> bytes:
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "parent_rule": parent_receipt,
            "ranking_space": space_document,
            "evidence": items,
        }
        return _compact_json_bytes(envelope)

    base_bytes = _serialize([])
    if len(base_bytes) > context_bytes:
        raise ValueError(
            f"Evolver context_bytes ({context_bytes}) is smaller than the fixed header "
            f"({len(base_bytes)} bytes)"
        )

    for entry in evidence_inputs:
        if not isinstance(entry, Mapping):
            raise ValueError("Each evidence input must be a mapping")
        evidence_id = entry.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError("Each evidence input requires a nonempty evidence_id")
        evidence_id = evidence_id.strip()
        if evidence_id in seen_ids:
            raise ValueError(f"Duplicate evidence_id in Evolver inputs: {evidence_id}")
        seen_ids.add(evidence_id)

        split = entry.get("split")
        if split in (HELDOUT_SPLIT, heldout_split) or split != development_split:
            raise ValueError(
                f"Held-out or non-development evidence {evidence_id!r} "
                f"(split={split!r}) cannot enter Evolver context"
            )

        if entry.get("redacted") is True:
            omitted_evidence.append({
                "evidence_id": evidence_id,
                "sha256": entry.get("expected_sha256"),
                "state": "redacted",
                "reason": "redacted",
            })
            continue

        kind = entry.get("kind", "knowledge_capture")
        if kind not in ("knowledge_capture", "development_summary"):
            raise ValueError(f"Unsupported evidence kind: {kind!r}")
        raw_path = entry.get("path")
        if not isinstance(raw_path, (str, Path)):
            omitted_evidence.append({
                "evidence_id": evidence_id,
                "sha256": entry.get("expected_sha256"),
                "state": "missing",
                "reason": "missing",
            })
            continue
        path = Path(raw_path)
        limit = MAX_CONTEXT_CAPTURE_BYTES if kind == "knowledge_capture" else _MAX_NON_CAPTURE_BYTES
        raw, read_state = _read_bounded_regular(path, limit)
        if raw is None:
            omitted_evidence.append({
                "evidence_id": evidence_id,
                "sha256": entry.get("expected_sha256"),
                "state": read_state,
                "reason": read_state,
            })
            continue

        actual_sha = _sha256_bytes(raw)
        expected_sha = entry.get("expected_sha256")
        if expected_sha is not None and actual_sha != expected_sha:
            omitted_evidence.append({
                "evidence_id": evidence_id,
                "sha256": actual_sha,
                "expected_sha256": expected_sha,
                "state": "hash_mismatch",
                "reason": "hash_mismatch",
            })
            continue

        if kind == "knowledge_capture":
            parsed, state, capture_kind = _verify_any_capture(raw)
            if parsed is None or state != "verified":
                omitted_evidence.append({
                    "evidence_id": evidence_id,
                    "sha256": actual_sha,
                    "state": state,
                    "reason": state,
                })
                continue
            expected_capture_kind = entry.get("expected_capture_kind")
            if expected_capture_kind is not None and capture_kind != expected_capture_kind:
                omitted_evidence.append({
                    "evidence_id": evidence_id,
                    "sha256": actual_sha,
                    "expected_capture_kind": expected_capture_kind,
                    "actual_capture_kind": capture_kind,
                    "state": "capture_kind_mismatch",
                    "reason": "capture_kind_mismatch",
                })
                continue
            expected_context_id = entry.get("expected_context_id")
            if expected_context_id is not None and parsed.get("context_id") != expected_context_id:
                omitted_evidence.append({
                    "evidence_id": evidence_id,
                    "sha256": actual_sha,
                    "expected_context_id": expected_context_id,
                    "actual_context_id": parsed.get("context_id"),
                    "state": "context_id_mismatch",
                    "reason": "context_id_mismatch",
                })
                continue
            if capture_kind == _SERVICE_CAPTURE_KIND:
                payload = _service_capture_payload(
                    parsed, evidence_id=evidence_id, kind=kind, actual_sha=actual_sha,
                )
            else:
                payload = {
                    "evidence_id": evidence_id,
                    "kind": kind,
                    "sha256": actual_sha,
                    "campaign_id": parsed["campaign_id"],
                    "context_id": parsed["context_id"],
                    "assembled_sha256": parsed["assembled_sha256"],
                    "assembled_text": parsed["assembled_text"],
                }
        else:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                omitted_evidence.append({
                    "evidence_id": evidence_id,
                    "sha256": actual_sha,
                    "state": "invalid_format",
                    "reason": "invalid_format",
                })
                continue
            if not isinstance(parsed, dict):
                omitted_evidence.append({
                    "evidence_id": evidence_id,
                    "sha256": actual_sha,
                    "state": "invalid_format",
                    "reason": "invalid_format",
                })
                continue
            payload = {
                "evidence_id": evidence_id,
                "kind": kind,
                "sha256": actual_sha,
                "content": parsed,
            }

        trial_bytes = _serialize([*delivered_items, payload])
        if len(trial_bytes) > context_bytes:
            omitted_evidence.append({
                "evidence_id": evidence_id,
                "sha256": actual_sha,
                "state": "verified",
                "reason": "context_limit",
                "required_bytes": len(trial_bytes),
            })
            continue

        delivered_items.append(payload)
        delivered_evidence.append({
            "evidence_id": evidence_id,
            "kind": kind,
            "sha256": actual_sha,
            "state": "verified",
        })

    final_bytes = _serialize(delivered_items)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "context_sha256": _sha256_bytes(final_bytes),
        "context_bytes_used": len(final_bytes),
        "context_bytes_limit": context_bytes,
        "delivered_evidence": delivered_evidence,
        "omitted_evidence": omitted_evidence,
    }
    return final_bytes.decode("utf-8"), receipt


class IndexerEvolutionController:
    """Durable, bounded Harness controller for P1 Indexer evolution."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    def _lock(self):
        return file_lock(self.root / ".evolution.lock")

    @property
    def _plan_path(self) -> Path:
        return self.root / "plan.json"

    @property
    def _state_path(self) -> Path:
        return self.root / "state.json"

    @property
    def _frozen_candidate_path(self) -> Path:
        return self.root / "frozen_candidate.json"

    @property
    def _candidate_policy_path(self) -> Path:
        return self.root / "candidate_policy.json"

    @property
    def _holdout_claim_path(self) -> Path:
        return self.root / "holdout_claim.json"

    @property
    def _holdout_result_path(self) -> Path:
        return self.root / "holdout_result.json"

    @property
    def _selected_policy_path(self) -> Path:
        return self.root / "selected_policy.json"

    @classmethod
    def prepare(
        cls,
        root: Path,
        *,
        config: Mapping,
        h0_receipt: Mapping,
        space_document: Mapping,
        space_sha256: str,
        evolver_mode: str = "provider",
        model: str | None = None,
        effort: str | None = None,
        dev_query_suite_sha256: str | None = None,
        heldout_query_suite_sha256: str | None = None,
        dev_corpora_sha256: Mapping[str, str] | None = None,
        heldout_corpora_sha256: Mapping[str, str] | None = None,
        retrieval_context_bytes_override: int | None = None,
    ) -> IndexerEvolutionController:
        """Freeze the evolution plan before any candidate search; refuses existing directories."""
        root = Path(root).resolve()
        if root.is_symlink() or root.exists():
            raise ValueError("Evolution run directory must be new")
        if evolver_mode not in ("provider", "deterministic"):
            raise ValueError("evolver_mode must be 'provider' or 'deterministic'")
        if retrieval_context_bytes_override is not None and (
            type(retrieval_context_bytes_override) is not int
            or retrieval_context_bytes_override < 0
        ):
            raise ValueError(
                "retrieval_context_bytes_override must be a nonnegative integer or None"
            )
        for label, value in (
            ("dev_query_suite_sha256", dev_query_suite_sha256),
            ("heldout_query_suite_sha256", heldout_query_suite_sha256),
        ):
            if value is not None and (
                not isinstance(value, str) or not _SHA256_RE.fullmatch(value)
            ):
                raise ValueError(f"{label} must be a 64-hex lowercase SHA-256 digest")

        def _validate_corpora_map(label: str, mapping: Mapping[str, str] | None) -> dict | None:
            if mapping is None:
                return None
            if not isinstance(mapping, Mapping) or not mapping:
                raise ValueError(f"{label} must be a nonempty scope-to-sha256 mapping")
            normalized: dict[str, str] = {}
            for scope, sha_val in mapping.items():
                if (
                    not isinstance(scope, str)
                    or not scope.strip()
                    or not isinstance(sha_val, str)
                    or not _SHA256_RE.fullmatch(sha_val)
                ):
                    raise ValueError(
                        f"{label} requires nonempty scope keys and 64-hex lowercase SHA-256 values"
                    )
                normalized[scope] = sha_val
            return dict(sorted(normalized.items()))

        norm_dev_corpora = _validate_corpora_map("dev_corpora_sha256", dev_corpora_sha256)
        norm_heldout_corpora = _validate_corpora_map(
            "heldout_corpora_sha256", heldout_corpora_sha256,
        )

        plan = {
            "schema_version": SCHEMA_VERSION,
            "kind": "indexer_evolution_plan",
            "evolver_mode": evolver_mode,
            "model": model,
            "effort": effort,
            "config": dict(config),
            "retrieval_context_bytes_override": retrieval_context_bytes_override,
            "h0_receipt": dict(h0_receipt),
            "space_document": dict(space_document),
            "space_sha256": space_sha256,
            "created_at": time.time(),
        }
        if dev_query_suite_sha256 is not None:
            plan["dev_query_suite_sha256"] = dev_query_suite_sha256
        if heldout_query_suite_sha256 is not None:
            plan["heldout_query_suite_sha256"] = heldout_query_suite_sha256
        if norm_dev_corpora is not None:
            plan["dev_corpora_sha256"] = norm_dev_corpora
        if norm_heldout_corpora is not None:
            plan["heldout_corpora_sha256"] = norm_heldout_corpora
        plan_digest = digest(plan)
        state = {
            "schema_version": SCHEMA_VERSION,
            "plan_digest": plan_digest,
            "status": "prepared",
            "current_round": 0,
            "selected_rule": dict(h0_receipt),
            "frozen_candidate": None,
            "holdout_claimed": False,
            "holdout_decision": None,
            "budget": {
                "total_units": float(config["total_budget_units"]),
                "spent_units": 0.0,
                "active_reservations": {},
                "settled_job_ids": [],
                "uncertain_calls": [],
                "evolver_calls_submitted": 0,
                "evolver_calls_reconciled": 0,
                "evolver_calls_not_created": 0,
                "dev_evaluations": 0,
                "reruns": 0,
                "holdout_evaluations": 0,
                "usage_tokens_known": True,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
            },
            "rounds": [],
            "stop_reason": None,
        }
        root.mkdir(parents=True, exist_ok=False)
        (root / "evolver_jobs").mkdir(exist_ok=True)
        (root / "deliveries").mkdir(exist_ok=True)
        durable_write_json(root / "plan.json", plan, exclusive=True)
        durable_write_json(root / "state.json", state, exclusive=True)
        return cls(root)

    def _load(self) -> tuple[dict, dict]:
        plan = json.loads(self._plan_path.read_text(encoding="utf-8"))
        state = json.loads(self._state_path.read_text(encoding="utf-8"))
        if digest(plan) != state.get("plan_digest"):
            raise ValueError("Frozen evolution plan changed")
        return plan, state

    def frozen_plan(self) -> dict:
        """Return a verified copy of the frozen evolution plan."""
        with self._lock():
            plan, _ = self._load()
            return json.loads(json.dumps(plan))

    def _save_state(self, state: dict) -> None:
        durable_write_json(self._state_path, state, exclusive=False)

    def _reconcile_durable_frozen_candidate(self, plan: dict, state: dict) -> dict | None:
        """Reconcile a durable ``frozen_candidate.json`` written before ``_save_state``."""
        if not self._frozen_candidate_path.is_file():
            return None
        frozen = json.loads(self._frozen_candidate_path.read_text(encoding="utf-8"))
        max_rounds = plan["config"]["max_rounds"]
        if (
            not isinstance(frozen, Mapping)
            or frozen.get("schema_version") != SCHEMA_VERSION
            or frozen.get("parent_receipt") != plan["h0_receipt"]
            or not isinstance(frozen.get("candidate_receipt"), Mapping)
            or not isinstance(frozen["candidate_receipt"].get("config_sha256"), str)
            or type(frozen.get("round")) is not int
            or not 1 <= frozen["round"] <= max_rounds
        ):
            raise ValueError("Durable frozen_candidate.json does not match evolution plan")
        cand_receipt = dict(frozen["candidate_receipt"])
        if not self._candidate_policy_path.exists():
            durable_write_json(self._candidate_policy_path, cand_receipt, exclusive=True)
        else:
            existing_cand = json.loads(self._candidate_policy_path.read_text(encoding="utf-8"))
            if existing_cand != cand_receipt:
                raise ValueError(
                    "Durable candidate_policy.json disagrees with frozen_candidate.json"
                )

        changed = False
        frozen_dict = dict(frozen)
        if state.get("frozen_candidate") is None:
            state["frozen_candidate"] = frozen_dict
            changed = True
        elif state["frozen_candidate"] != frozen_dict:
            raise ValueError("State frozen_candidate disagrees with durable frozen_candidate.json")
        if state["current_round"] < frozen_dict["round"]:
            state["current_round"] = frozen_dict["round"]
            changed = True
        if not any(
            isinstance(rnd, Mapping) and rnd.get("round") == frozen_dict["round"]
            for rnd in state["rounds"]
        ):
            saved_round = frozen_dict.get("round_record")
            if isinstance(saved_round, Mapping):
                restored_round = json.loads(json.dumps(saved_round))
                restored_round["reconciled_from_frozen_candidate"] = True
            else:
                restored_round = {
                    "round": frozen_dict["round"],
                    "candidate_receipt": cand_receipt,
                    "proposal": frozen_dict.get("proposal"),
                    "dev_summary": frozen_dict.get("dev_summary"),
                    "rerun_summary": frozen_dict.get("rerun_summary"),
                    "outcome": "frozen_for_holdout",
                    "reason": "rerun_confirmed",
                    "reconciled_from_frozen_candidate": True,
                }
            state["rounds"].append(restored_round)
            saved_budget = frozen_dict.get("budget_snapshot")
            if isinstance(saved_budget, Mapping):
                state["budget"] = json.loads(json.dumps(saved_budget))
            changed = True
        if (
            not state.get("holdout_claimed")
            and state.get("holdout_decision") is None
            and (state.get("status") != "ready_for_holdout" or state.get("stop_reason") is not None)
        ):
            state["status"] = "ready_for_holdout"
            state["stop_reason"] = None
            changed = True
        if changed:
            self._save_state(state)
        return frozen_dict

    def _reconcile_durable_holdout(self, plan: dict, state: dict) -> dict | None:
        """Reconcile a durable ``holdout_result.json`` into terminal state after a crash."""
        if not self._holdout_result_path.is_file():
            return None
        if not self._holdout_claim_path.is_file():
            raise ValueError("Durable holdout_result.json exists without holdout_claim.json")
        claim = json.loads(self._holdout_claim_path.read_text(encoding="utf-8"))
        result_doc = json.loads(self._holdout_result_path.read_text(encoding="utf-8"))
        frozen = state.get("frozen_candidate")
        if frozen is None:
            raise ValueError("Durable holdout result exists without a frozen candidate")
        if (
            not isinstance(claim, Mapping)
            or claim.get("plan_digest") != state["plan_digest"]
            or claim.get("candidate_receipt") != frozen["candidate_receipt"]
        ):
            raise ValueError("Durable holdout claim does not match frozen plan and candidate")
        gate = result_doc.get("gate") if isinstance(result_doc, Mapping) else None
        is_eval_error = (
            isinstance(gate, Mapping)
            and gate.get("decision") == "retain_h0"
            and gate.get("reason") == "holdout_evaluation_error"
        )
        holdout_report = (
            result_doc.get("holdout_report") if isinstance(result_doc, Mapping) else None
        )
        valid_report = isinstance(holdout_report, Mapping) or (
            is_eval_error and holdout_report is None
        )
        if (
            not isinstance(result_doc, Mapping)
            or result_doc.get("schema_version") != SCHEMA_VERSION
            or result_doc.get("claim") != claim
            or not isinstance(gate, Mapping)
            or gate.get("decision") not in ("accept_h1", "retain_h0")
            or not valid_report
        ):
            raise ValueError("Durable holdout result does not match original claim and plan")
        expected_selected = (
            frozen["candidate_receipt"]
            if gate["decision"] == "accept_h1"
            else plan["h0_receipt"]
        )
        if result_doc.get("selected_rule") != expected_selected:
            raise ValueError("Durable holdout selected_rule disagrees with gate decision")

        expected_status = (
            "accepted_h1" if gate["decision"] == "accept_h1" else "completed_h0_retained"
        )
        expected_stop = None if gate["decision"] == "accept_h1" else gate.get("reason")
        if not self._selected_policy_path.exists():
            durable_write_json(self._selected_policy_path, expected_selected, exclusive=True)
        else:
            existing_selected = json.loads(self._selected_policy_path.read_text(encoding="utf-8"))
            if existing_selected != expected_selected:
                raise ValueError("Durable selected_policy.json disagrees with holdout_result.json")

        changed = (
            not state.get("holdout_claimed")
            or state.get("holdout_decision") != dict(gate)
            or state.get("selected_rule") != dict(expected_selected)
            or state.get("status") != expected_status
            or state.get("stop_reason") != expected_stop
        )
        if changed:
            state["holdout_claimed"] = True
            state["holdout_decision"] = dict(gate)
            state["selected_rule"] = dict(expected_selected)
            state["status"] = expected_status
            state["stop_reason"] = expected_stop
            self._save_state(state)
        return result_doc

    def status(self) -> dict:
        """Read current durable controller state and remaining budget."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)
            return self._view(plan, state)

    @staticmethod
    def _reserved_total(budget: Mapping) -> float:
        return sum(
            float(entry["units"]) for entry in budget["active_reservations"].values()
        )

    def _effective_remaining(self, budget: Mapping) -> float:
        return float(budget["total_units"]) - float(budget["spent_units"]) - self._reserved_total(
            budget
        )

    def _view(self, plan: dict, state: dict) -> dict:
        budget = state["budget"]
        reserved = self._reserved_total(budget)
        return {
            "root": str(self.root),
            "status": state["status"],
            "evolver_mode": plan["evolver_mode"],
            "current_round": state["current_round"],
            "max_rounds": plan["config"]["max_rounds"],
            "h0_receipt": plan["h0_receipt"],
            "selected_rule": state["selected_rule"],
            "frozen_candidate": state["frozen_candidate"],
            "holdout_claimed": state["holdout_claimed"],
            "holdout_decision": state["holdout_decision"],
            "stop_reason": state["stop_reason"],
            "budget": {
                **budget,
                "reserved_units": reserved,
                "effective_remaining_units": self._effective_remaining(budget),
            },
            "rounds": list(state["rounds"]),
        }

    def _record_usage_tokens(self, budget: dict, usage: Mapping | None) -> None:
        if usage is None:
            budget["usage_tokens_known"] = False
            return
        inp = usage.get("input_tokens")
        out = usage.get("output_tokens")
        if type(inp) is int and type(out) is int and inp >= 0 and out >= 0:
            budget["total_input_tokens"] += inp
            budget["total_output_tokens"] += out
        else:
            budget["usage_tokens_known"] = False

    @staticmethod
    def _settlement_path(job_dir: Path) -> Path:
        return job_dir.parent / "settlement.json"

    def _apply_settlement_to_budget(
        self, budget: dict, job_id: str, settlement: Mapping,
    ) -> None:
        """Apply a verified per-job settlement at most once (idempotent across restarts)."""
        settled_ids = budget.setdefault("settled_job_ids", [])
        if job_id not in settled_ids:
            status = settlement.get("status")
            if status == "not_created":
                budget["evolver_calls_not_created"] += 1
            elif status == "reconciled":
                charged = settlement.get("charged_units")
                if not _finite_nonneg(charged):
                    raise ValueError("Settlement charged_units must be finite and nonnegative")
                budget["spent_units"] += float(charged)
                budget["evolver_calls_reconciled"] += 1
                if settlement.get("usage_units_unknown"):
                    budget["usage_tokens_known"] = False
                self._record_usage_tokens(budget, settlement.get("usage"))
            else:
                raise ValueError(f"Unsupported settlement status: {status!r}")
            settled_ids.append(job_id)
        budget["active_reservations"].pop(job_id, None)
        budget["uncertain_calls"] = [
            item for item in budget["uncertain_calls"] if item.get("job_id") != job_id
        ]

    def _load_settlement_receipt(self, job_dir: Path, job_id: str) -> dict | None:
        path = self._settlement_path(job_dir)
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, Mapping)
            or doc.get("schema_version") != SCHEMA_VERSION
            or doc.get("job_id") != job_id
            or doc.get("status") not in ("not_created", "reconciled")
            or not _finite_nonneg(doc.get("charged_units"))
        ):
            raise ValueError(f"Corrupt or mismatched durable settlement receipt for {job_id}")
        if (
            doc["status"] == "reconciled"
            and (
                not isinstance(doc.get("terminal_state"), str)
                or doc["terminal_state"] not in AGENT_TERMINAL_STATES
            )
        ):
            raise ValueError(f"Corrupt or mismatched durable settlement receipt for {job_id}")
        if (
            doc["status"] == "not_created"
            and (
                doc.get("terminal_state") != "failed"
                or doc.get("usage") is not None
                or float(doc["charged_units"]) != 0.0
            )
        ):
            raise ValueError(f"Corrupt or mismatched durable settlement receipt for {job_id}")
        if "native_committed" in doc and type(doc["native_committed"]) is not bool:
            raise ValueError(f"Corrupt or mismatched durable settlement receipt for {job_id}")
        _validate_session_usage(doc.get("usage"))
        return dict(doc)

    def _finalize_if_exhausted(
        self, plan: dict, state: dict, *, min_reservation: float | None = None,
    ) -> None:
        """Persist terminal H0 retention immediately when no further round can start."""
        if state["status"] != "running":
            return
        config = plan["config"]
        budget = state["budget"]
        if state["current_round"] >= config["max_rounds"]:
            state["status"] = "completed_h0_retained"
            state["stop_reason"] = "max_rounds_exhausted"
            return
        reserve_units = config.get("call_reservation_units")
        if _finite_positive(min_reservation):
            reserve_units = (
                max(float(reserve_units), float(min_reservation))
                if _finite_positive(reserve_units)
                else float(min_reservation)
            )
        if (
            not budget["active_reservations"]
            and _finite_positive(reserve_units)
            and self._effective_remaining(budget) + 1e-12 < float(reserve_units)
        ):
            state["status"] = "completed_h0_retained"
            state["stop_reason"] = "budget_exhausted"

    def _complete_native_session_from_settlement(
        self, job_dir: Path, job_id: str, settlement_doc: Mapping,
    ) -> None:
        """Finish pending ``_agent_sessions`` bind/record steps using durable settlement data."""
        job_status = agent_session_status(job_dir)
        _validate_native_session_for_settlement(job_dir, job_id, job_status, settlement_doc)
        workspace = Path(job_status["request"]["workspace"])
        workspace.mkdir(exist_ok=True)
        host = _validate_bounded_text(settlement_doc.get("host", "evolver_provider"), "host")

        if settlement_doc["status"] == "not_created":
            if job_status["state"] not in AGENT_TERMINAL_STATES:
                obs_doc = {
                    "state": "failed",
                    "creation_outcome": "not_created",
                    "host": host,
                    "session_id": None,
                    "native_receipt": settlement_doc.get("native_receipt") or {"job_id": job_id},
                }
                obs_path = workspace / "not_created_observation.json"
                atomic_write_json(obs_path, obs_doc)
                record_agent_session(job_dir, observation=obs_path)
            return

        if job_status["state"] in AGENT_TERMINAL_STATES:
            return

        session_id = _validate_bounded_text(settlement_doc.get("session_id"), "session_id")
        raw_host_id = settlement_doc.get("host_id")
        host_id = (
            _validate_bounded_text(raw_host_id, "host_id") if raw_host_id is not None else None
        )
        if job_status["state"] == "dispatching":
            creation_receipt = settlement_doc.get("creation_receipt") or {
                "job_id": job_id,
                "session_id": session_id,
            }
            receipt_path = workspace / "creation_receipt.json"
            atomic_write_json(receipt_path, creation_receipt)
            bind_agent_session(
                job_dir,
                host=host,
                session_id=session_id,
                host_id=host_id,
                receipt=receipt_path,
            )
            job_status = agent_session_status(job_dir)
            _validate_native_session_for_settlement(job_dir, job_id, job_status, settlement_doc)

        if job_status["state"] not in AGENT_TERMINAL_STATES:
            proposal = settlement_doc.get("proposal")
            artifacts: list[Path] = []
            if proposal is not None:
                proposal_path = workspace / "proposal.json"
                atomic_write_json(proposal_path, proposal)
                artifacts.append(proposal_path)

            terminal_state = settlement_doc.get("terminal_state")
            if not isinstance(terminal_state, str) or terminal_state not in AGENT_TERMINAL_STATES:
                raise ValueError(
                    f"Settlement requires a terminal provider state, got {terminal_state!r}"
                )
            obs_doc = {
                "state": terminal_state,
                "host": host,
                "session_id": session_id,
                "host_id": host_id,
                "native_receipt": settlement_doc.get("native_receipt") or {
                    "job_id": job_id,
                    "session_id": session_id,
                },
            }
            usage_payload = _validate_session_usage(settlement_doc.get("usage"))
            if usage_payload is not None:
                obs_doc["usage_scope"] = "session_total"
                obs_doc["usage"] = usage_payload
            obs_path = workspace / "observation.json"
            atomic_write_json(obs_path, obs_doc)
            record_agent_session(job_dir, observation=obs_path, artifacts=artifacts)

    @staticmethod
    def _settlement_conflicts_with_native(
        job_dir: Path, job_id: str, job_status: Mapping, settlement_doc: Mapping,
    ) -> bool:
        try:
            _validate_native_session_for_settlement(job_dir, job_id, job_status, settlement_doc)
        except ValueError:
            return True
        return False

    def _publish_and_complete_settlement(
        self,
        job_dir: Path,
        job_id: str,
        settlement_doc: dict,
        budget: Mapping,
    ) -> dict:
        """Validate, publish settlement, and commit native terminal state under one lock."""
        settlement_path = self._settlement_path(job_dir)
        settled_ids = budget.get("settled_job_ids", ())
        with agent_session_lock(job_dir):
            job_status = agent_session_status(job_dir)
            _validate_native_session_for_settlement(job_dir, job_id, job_status, settlement_doc)
            if not settlement_path.exists():
                durable_write_json(settlement_path, settlement_doc, exclusive=True)
                active_doc = settlement_doc
            else:
                existing = self._load_settlement_receipt(job_dir, job_id)
                if existing is None:
                    raise ValueError(f"Conflicting durable settlement receipt for {job_id}")
                if _settlement_matches(existing, settlement_doc):
                    _validate_native_session_for_settlement(job_dir, job_id, job_status, existing)
                    active_doc = existing
                elif (
                    existing.get("native_committed") is False
                    and job_status["state"] in AGENT_TERMINAL_STATES
                    and job_id not in settled_ids
                    and self._settlement_conflicts_with_native(
                        job_dir, job_id, job_status, existing,
                    )
                ):
                    superseded = {
                        **settlement_doc,
                        "supersedes_uncommitted_settlement_sha256": sha256(settlement_path),
                    }
                    durable_write_json(settlement_path, superseded, exclusive=False)
                    active_doc = superseded
                else:
                    raise ValueError(f"Conflicting durable settlement receipt for {job_id}")

            self._complete_native_session_from_settlement(job_dir, job_id, active_doc)
            if not active_doc.get("native_committed"):
                committed = {**active_doc, "native_committed": True}
                durable_write_json(settlement_path, committed, exclusive=False)
                active_doc = committed
        return active_doc

    def _reconcile_pending_jobs(
        self,
        plan: dict,
        state: dict,
        *,
        reconcile_fn: Callable[[str], Mapping | None] | None,
    ) -> list[dict]:
        """Attempt non-duplicating reconciliation of any in-flight ``dispatching`` Evolver job."""
        budget = state["budget"]
        settled_ids = budget.setdefault("settled_job_ids", [])
        reconciled: list[dict] = []
        for job_id in list(budget["active_reservations"]):
            reservation = budget["active_reservations"][job_id]
            job_dir = Path(reservation["job_dir"])
            receipt = self._load_settlement_receipt(job_dir, job_id)
            if receipt is not None:
                # Complete native session under .session.lock and settle once directly from the
                # durable receipt; if an uncommitted intent lost a post-crash race to a legal
                # native terminal observation, allow a matching reply to supersede it once.
                conflict_exc: ValueError | None = None
                can_supersede = False
                with agent_session_lock(job_dir):
                    job_status = agent_session_status(job_dir)
                    try:
                        _validate_native_session_for_settlement(
                            job_dir, job_id, job_status, receipt,
                        )
                    except ValueError as exc:
                        conflict_exc = exc
                        can_supersede = (
                            receipt.get("native_committed") is False
                            and job_status["state"] in AGENT_TERMINAL_STATES
                            and job_id not in settled_ids
                        )
                    else:
                        self._complete_native_session_from_settlement(job_dir, job_id, receipt)
                        if not receipt.get("native_committed"):
                            receipt = {**receipt, "native_committed": True}
                            durable_write_json(
                                self._settlement_path(job_dir), receipt, exclusive=False,
                            )
                if conflict_exc is not None:
                    if not can_supersede or reconcile_fn is None:
                        raise conflict_exc
                    reply = reconcile_fn(job_id)
                    if reply is None:
                        raise conflict_exc
                    outcome = self._apply_provider_reply(
                        job_dir, job_id, reservation, reply, budget,
                    )
                    reconciled.append({"job_id": job_id, **outcome})
                    for rnd in state["rounds"]:
                        if rnd.get("job_id") == job_id:
                            rnd["reconciliation"] = outcome
                            if outcome["status"] == "reconciled":
                                rnd["proposal_raw"] = outcome.get("proposal")
                    continue
                self._apply_settlement_to_budget(budget, job_id, receipt)
                outcome = {
                    "status": receipt["status"],
                    "terminal_state": receipt.get("terminal_state"),
                    "charged_units": float(receipt["charged_units"]),
                    "usage": receipt.get("usage"),
                    "proposal": receipt.get("proposal"),
                }
                reconciled.append({"job_id": job_id, "outcome": "settled_from_receipt", **outcome})
                for rnd in state["rounds"]:
                    if rnd.get("job_id") == job_id:
                        rnd["reconciliation"] = outcome
                        if outcome["status"] == "reconciled":
                            rnd["proposal_raw"] = outcome.get("proposal")
                continue

            job_status = agent_session_status(job_dir)
            if job_status["state"] in AGENT_TERMINAL_STATES:
                if job_id in settled_ids:
                    budget["active_reservations"].pop(job_id, None)
                    budget["uncertain_calls"] = [
                        item for item in budget["uncertain_calls"] if item.get("job_id") != job_id
                    ]
                    reconciled.append({"job_id": job_id, "outcome": "already_settled"})
                    continue
                reply = reconcile_fn(job_id) if reconcile_fn is not None else None
                if reply is None:
                    # Fail closed: a terminal provider job without a durable settlement receipt
                    # must NEVER release its reservation for free.
                    budget["usage_tokens_known"] = False
                    reconciled.append({
                        "job_id": job_id,
                        "outcome": "terminal_missing_settlement_reservation_held",
                    })
                    continue
                outcome = self._apply_provider_reply(job_dir, job_id, reservation, reply, budget)
                reconciled.append({"job_id": job_id, **outcome})
                for rnd in state["rounds"]:
                    if rnd.get("job_id") == job_id:
                        rnd["reconciliation"] = outcome
                        if outcome["status"] == "reconciled":
                            rnd["proposal_raw"] = outcome.get("proposal")
                continue
            if (
                job_status["state"] not in ("dispatching", *_IN_FLIGHT_STATES)
                or reconcile_fn is None
            ):
                continue
            reply = reconcile_fn(job_id)
            if reply is None:
                # Still uncertain: keep reservation held, never resend.
                continue
            if not isinstance(reply, Mapping):
                raise ValueError("Provider reply must be a mapping")
            if reply.get("job_id") is not None and reply["job_id"] != job_id:
                raise ValueError(
                    f"Provider reply job_id {reply['job_id']!r} "
                    f"does not match dispatched {job_id!r}"
                )
            reply_state = reply.get("state")
            if (
                reply.get("creation_outcome") != "not_created"
                and isinstance(reply_state, str)
                and reply_state in _IN_FLIGHT_STATES
            ):
                reconciled.append({
                    "job_id": job_id,
                    "outcome": "still_running_reservation_held",
                    "state": reply_state,
                })
                continue
            outcome = self._apply_provider_reply(job_dir, job_id, reservation, reply, budget)
            reconciled.append({"job_id": job_id, **outcome})
            # Update the matching round record if present.
            for rnd in state["rounds"]:
                if rnd.get("job_id") == job_id:
                    rnd["reconciliation"] = outcome
                    if outcome["status"] == "reconciled":
                        rnd["proposal_raw"] = outcome.get("proposal")
        return reconciled

    def _apply_provider_reply(
        self,
        job_dir: Path,
        job_id: str,
        reservation: Mapping,
        reply: Mapping,
        budget: dict,
    ) -> dict:
        """Bind/record a verified provider reply through ``_agent_sessions`` and settle budget."""
        if not isinstance(reply, Mapping):
            raise ValueError("Provider reply must be a mapping")
        if reply.get("job_id") is not None and reply["job_id"] != job_id:
            raise ValueError(
                f"Provider reply job_id {reply['job_id']!r} does not match dispatched {job_id!r}"
            )
        reserved_units = float(reservation["units"])

        if reply.get("creation_outcome") == "not_created":
            if "state" in reply and reply["state"] != "failed":
                raise ValueError(
                    f"not_created provider reply requires state 'failed', got {reply['state']!r}"
                )
            if reply.get("session_id") is not None or reply.get("usage") is not None:
                raise ValueError("Unbound job requires a definite not_created failure receipt")
            if "budget_units_used" in reply and reply["budget_units_used"] is not None:
                if (
                    not _finite_nonneg(reply["budget_units_used"])
                    or float(reply["budget_units_used"]) != 0.0
                ):
                    raise ValueError("not_created provider reply cannot report nonzero usage")
            host = _validate_bounded_text(reply.get("host", "evolver_provider"), "host")
            native_receipt = _validate_receipt_dict(
                reply.get("native_receipt", _OMITTED),
                default={"job_id": job_id},
                label="native_receipt",
            )
            obs_doc = {
                "state": "failed",
                "creation_outcome": "not_created",
                "host": host,
                "session_id": None,
                "native_receipt": native_receipt,
            }
            _validate_json_object_export(obs_doc, label="observation")
            settlement_doc = {
                "schema_version": SCHEMA_VERSION,
                "job_id": job_id,
                "status": "not_created",
                "terminal_state": "failed",
                "charged_units": 0.0,
                "usage": None,
                "usage_units_unknown": False,
                "proposal": None,
                "host": host,
                "native_receipt": native_receipt,
                "native_committed": False,
            }
            settlement_doc = self._publish_and_complete_settlement(
                job_dir, job_id, settlement_doc, budget,
            )
            self._apply_settlement_to_budget(budget, job_id, settlement_doc)
            return {"status": "not_created", "charged_units": 0.0}

        terminal_state = reply.get("state")
        if not isinstance(terminal_state, str) or terminal_state not in AGENT_TERMINAL_STATES:
            raise ValueError(
                f"Settlement requires a terminal provider state, got {terminal_state!r}"
            )
        host = _validate_bounded_text(reply.get("host", "evolver_provider"), "host")
        session_id = _validate_bounded_text(reply.get("session_id"), "session_id")
        raw_host_id = reply.get("host_id")
        host_id = (
            _validate_bounded_text(raw_host_id, "host_id") if raw_host_id is not None else None
        )

        actual_units = reply.get("budget_units_used")
        if actual_units is None:
            # Unknown usage never becomes zero: charge the reserved upper bound.
            charged = reserved_units
            usage_units_unknown = True
        else:
            if not _finite_nonneg(actual_units):
                raise ValueError("budget_units_used must be finite and nonnegative")
            charged = float(actual_units)
            usage_units_unknown = False

        proposal = reply.get("proposal")
        if proposal is not None:
            _validate_json_value(proposal, label="proposal")
        usage_payload = _validate_session_usage(reply.get("usage"))
        creation_receipt = _validate_receipt_dict(
            reply.get("creation_receipt", _OMITTED),
            default={"job_id": job_id, "session_id": session_id},
            label="creation_receipt",
        )
        native_receipt = _validate_receipt_dict(
            reply.get("native_receipt", _OMITTED),
            default={"job_id": job_id, "session_id": session_id},
            label="native_receipt",
        )
        obs_doc = {
            "state": terminal_state,
            "host": host,
            "session_id": session_id,
            "host_id": host_id,
            "native_receipt": native_receipt,
        }
        if usage_payload is not None:
            obs_doc["usage_scope"] = "session_total"
            obs_doc["usage"] = usage_payload
        _validate_json_object_export(obs_doc, label="observation")

        settlement_doc = {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "status": "reconciled",
            "terminal_state": terminal_state,
            "charged_units": charged,
            "usage": usage_payload,
            "usage_units_unknown": usage_units_unknown,
            "proposal": proposal,
            "host": host,
            "session_id": session_id,
            "host_id": host_id,
            "creation_receipt": creation_receipt,
            "native_receipt": native_receipt,
            "native_committed": False,
        }
        settlement_doc = self._publish_and_complete_settlement(
            job_dir, job_id, settlement_doc, budget,
        )
        self._apply_settlement_to_budget(budget, job_id, settlement_doc)
        return {
            "status": "reconciled",
            "terminal_state": settlement_doc["terminal_state"],
            "charged_units": float(settlement_doc["charged_units"]),
            "usage": settlement_doc.get("usage"),
            "proposal": settlement_doc.get("proposal"),
        }

    def reconcile_uncertain_calls(
        self,
        *,
        reconcile_fn: Callable[[str], Mapping | None] | None = None,
    ) -> dict:
        """Reconcile any previously dropped Evolver calls without resending them."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)
            results = self._reconcile_pending_jobs(plan, state, reconcile_fn=reconcile_fn)
            if not state["budget"]["active_reservations"] and state["status"] == "blocked":
                state["status"] = "running"
                state["stop_reason"] = None
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return {"reconciled": results, "state": self._view(plan, state)}

    def run_round(
        self,
        *,
        evidence_inputs: Sequence[Mapping],
        validate_proposal_fn: Callable[[Mapping, Mapping, Mapping], dict],
        build_candidate_fn: Callable[[dict], Mapping],
        evaluate_dev_fn: Callable[[Mapping, str], dict],
        select_dev_fn: Callable[[dict], dict],
        check_rerun_fn: Callable[[dict, dict], dict],
        provider_submit_fn: Callable[[str, Mapping, Mapping], Mapping | None] | None = None,
        provider_reconcile_fn: Callable[[str], Mapping | None] | None = None,
        deterministic_propose_fn: Callable[[int, Mapping, Mapping], Mapping | None] | None = None,
        call_reservation_units: float | None = None,
    ) -> dict:
        """Execute at most one bounded evolution round (propose -> dev -> mandatory rerun)."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)
            if state["holdout_claimed"]:
                raise ValueError(
                    "Held-out gate has already been claimed; no further evolution rounds allowed"
                )
            if state["frozen_candidate"] is not None:
                raise ValueError("Candidate is already frozen for the single-use held-out gate")

            # Always try non-duplicating reconciliation of any prior uncertain or
            # durably-settled call before checking remaining budget.
            if state["budget"]["active_reservations"]:
                self._reconcile_pending_jobs(plan, state, reconcile_fn=provider_reconcile_fn)
                if not state["budget"]["active_reservations"] and state["status"] == "blocked":
                    state["status"] = "running"
                    state["stop_reason"] = None
                self._save_state(state)

            config = plan["config"]
            budget = state["budget"]
            if state["current_round"] >= config["max_rounds"]:
                state["status"] = "completed_h0_retained"
                state["stop_reason"] = "max_rounds_exhausted"
                self._save_state(state)
                return {"round": None, "outcome": "stopped", "reason": "max_rounds_exhausted",
                        "state": self._view(plan, state)}

            reserve_units = (
                config["call_reservation_units"]
                if call_reservation_units is None
                else call_reservation_units
            )
            if not _finite_positive(reserve_units):
                state["status"] = "blocked"
                state["stop_reason"] = "unbounded_call_reservation"
                self._save_state(state)
                return {
                    "round": None,
                    "outcome": "declined",
                    "reason": "unbounded_call_reservation",
                    "state": self._view(plan, state),
                }
            reserve_units = float(reserve_units)
            effective_remaining = self._effective_remaining(budget)
            if effective_remaining + 1e-12 < reserve_units:
                reason = (
                    "budget_reservation_held"
                    if budget["active_reservations"]
                    else "budget_exhausted"
                )
                state["status"] = (
                    "blocked" if budget["active_reservations"] else "completed_h0_retained"
                )
                state["stop_reason"] = reason
                self._save_state(state)
                return {
                    "round": None,
                    "outcome": "declined",
                    "reason": reason,
                    "effective_remaining_units": effective_remaining,
                    "requested_units": reserve_units,
                    "state": self._view(plan, state),
                }

            round_index = state["current_round"] + 1
            serialized_context, delivery_receipt = pack_evolver_context(
                evidence_inputs,
                parent_receipt=plan["h0_receipt"],
                space_document=plan["space_document"],
                context_bytes=config["context_bytes"],
                development_split=config["development_split"],
                heldout_split=config["heldout_split"],
            )
            delivery_path = self.root / "deliveries" / f"round_{round_index:03d}_receipt.json"
            atomic_write_json(delivery_path, delivery_receipt)

            round_record: dict = {
                "round": round_index,
                "delivery_receipt_path": delivery_path.relative_to(self.root).as_posix(),
                "delivery_receipt": delivery_receipt,
                "job_id": None,
                "proposal": None,
                "candidate_receipt": None,
                "dev_decision": None,
                "rerun_decision": None,
                "outcome": "retained_h0",
                "reason": None,
            }

            proposal_raw: Mapping | None = None
            if plan["evolver_mode"] == "deterministic":
                if deterministic_propose_fn is None:
                    raise ValueError("deterministic_propose_fn is required in deterministic mode")
                state["current_round"] = round_index
                state["status"] = "running"
                budget["spent_units"] += reserve_units
                proposal_raw = deterministic_propose_fn(
                    round_index, delivery_receipt, plan["h0_receipt"],
                )
                if proposal_raw is None:
                    round_record["reason"] = "deterministic_space_exhausted"
                    state["rounds"].append(round_record)
                    state["status"] = "completed_h0_retained"
                    state["stop_reason"] = "deterministic_space_exhausted"
                    self._save_state(state)
                    return {"round": round_record, "outcome": "retained_h0",
                            "reason": "deterministic_space_exhausted",
                            "state": self._view(plan, state)}
            else:
                if provider_submit_fn is None:
                    raise ValueError("provider_submit_fn is required in provider mode")
                preflight = getattr(provider_submit_fn, "preflight", None)
                if callable(preflight):
                    preflight()
                job_dir = self.root / "evolver_jobs" / f"round_{round_index:03d}"
                job_workspace = job_dir / "workspace"
                job_workspace.mkdir(parents=True, exist_ok=True)
                context_file = job_workspace / "delivered_context.json"
                context_file.write_text(serialized_context, encoding="utf-8")

                prepared = prepare_agent_session(
                    job_dir / "session",
                    prompt=serialized_context,
                    workspace=job_workspace,
                    title=f"indexer-evolver-round-{round_index}",
                    max_seconds=3600.0,
                    model=plan.get("model"),
                    effort=plan.get("effort"),
                    task_reference=f"indexer-evolution:round-{round_index}",
                    frozen_inputs=(context_file, delivery_path),
                )
                job_id = prepared["job_id"]
                round_record["job_id"] = job_id

                # Reserve budget durably BEFORE dispatching the external call.
                reservation_entry = {
                    "round": round_index,
                    "units": reserve_units,
                    "job_dir": str((job_dir / "session").resolve()),
                    "state": "dispatching",
                }
                state["current_round"] = round_index
                state["status"] = "running"
                budget["active_reservations"][job_id] = reservation_entry
                self._save_state(state)

                dispatched = dispatch_agent_session(job_dir / "session")
                if not dispatched["may_create"]:
                    raise RuntimeError("Agent session dispatch refused duplicate creation")
                budget["evolver_calls_submitted"] += 1
                self._save_state(state)

                try:
                    reply = provider_submit_fn(job_id, dispatched["handoff"], delivery_receipt)
                except Exception as exc:
                    reply = None
                    round_record["provider_error"] = type(exc).__name__

                in_flight_state = (
                    reply.get("state")
                    if isinstance(reply, Mapping) and reply.get("creation_outcome") != "not_created"
                    else None
                )
                if reply is None or (
                    isinstance(in_flight_state, str) and in_flight_state in _IN_FLIGHT_STATES
                ):
                    if (
                        reply is not None
                        and reply.get("job_id") is not None
                        and reply["job_id"] != job_id
                    ):
                        raise ValueError(
                            f"Provider reply job_id {reply['job_id']!r} "
                            f"does not match dispatched {job_id!r}"
                        )
                    # Dropped response or in-flight call (#460 §4.5):
                    # NEVER resend, NEVER free reservation, usage stays unknown (None).
                    reason = (
                        "provider_response_lost"
                        if reply is None
                        else f"provider_{in_flight_state}"
                    )
                    budget["usage_tokens_known"] = False
                    budget["uncertain_calls"].append({
                        "round": round_index,
                        "job_id": job_id,
                        "job_dir": str((job_dir / "session").resolve()),
                        "reserved_units": reserve_units,
                        "usage": None,
                        "status": "unreconciled",
                    })
                    round_record["outcome"] = "interrupted_uncertain"
                    round_record["reason"] = reason
                    state["rounds"].append(round_record)
                    state["status"] = "blocked"
                    state["stop_reason"] = reason
                    self._save_state(state)
                    return {
                        "round": round_record,
                        "outcome": "interrupted_uncertain",
                        "reason": reason,
                        "job_id": job_id,
                        "state": self._view(plan, state),
                    }

                settled = self._apply_provider_reply(
                    job_dir / "session", job_id, reservation_entry, reply, budget,
                )
                round_record["settlement"] = settled
                # Persist settled charge & cleared reservation BEFORE proposal validation or
                # development evaluation so an interruption there cannot revert the charge.
                self._save_state(state)
                if (settled["status"] == "not_created"
                        or settled.get("terminal_state") != "completed"):
                    round_record["reason"] = (
                        "provider_not_created"
                        if settled["status"] == "not_created"
                        else f"provider_{settled.get('terminal_state')}"
                    )
                    state["rounds"].append(round_record)
                    self._finalize_if_exhausted(plan, state, min_reservation=reserve_units)
                    self._save_state(state)
                    return {
                        "round": round_record,
                        "outcome": "retained_h0",
                        "reason": round_record["reason"],
                        "state": self._view(plan, state),
                    }
                proposal_raw = settled.get("proposal")

            # Validate proposal envelope (delivery boundary + citations + parent) and RankingSpace.
            try:
                validated_proposal = validate_proposal_fn(
                    proposal_raw, plan["h0_receipt"], delivery_receipt,
                )
                candidate_receipt = dict(build_candidate_fn(validated_proposal))
            except ValueError as exc:
                round_record["outcome"] = "rejected_proposal"
                round_record["reason"] = str(exc)
                state["rounds"].append(round_record)
                self._finalize_if_exhausted(plan, state, min_reservation=reserve_units)
                self._save_state(state)
                return {
                    "round": round_record,
                    "outcome": "rejected_proposal",
                    "reason": str(exc),
                    "state": self._view(plan, state),
                }

            round_record["proposal"] = validated_proposal
            round_record["candidate_receipt"] = candidate_receipt

            # P1a development evaluation.
            budget["dev_evaluations"] += 1
            dev_report = evaluate_dev_fn(candidate_receipt, "development")
            dev_decision = select_dev_fn(dev_report)
            round_record["dev_decision"] = dev_decision
            round_record["dev_summary"] = dev_report.get("summary")
            round_record["dev_conclusion"] = dev_report.get("conclusion")
            if dev_decision["decision"] != "advance_to_rerun":
                round_record["outcome"] = "retained_h0"
                round_record["reason"] = dev_decision["reason"]
                state["rounds"].append(round_record)
                self._finalize_if_exhausted(plan, state, min_reservation=reserve_units)
                self._save_state(state)
                return {
                    "round": round_record,
                    "outcome": "retained_h0",
                    "reason": dev_decision["reason"],
                    "state": self._view(plan, state),
                }

            # Mandatory independent rerun before freezing candidate (#460 §4.3 step 5).
            budget["reruns"] += 1
            rerun_report = evaluate_dev_fn(candidate_receipt, "rerun")
            rerun_decision = check_rerun_fn(dev_report, rerun_report)
            round_record["rerun_decision"] = rerun_decision
            round_record["rerun_summary"] = rerun_report.get("summary")
            if rerun_decision["decision"] != "freeze_for_holdout":
                round_record["outcome"] = "retained_h0"
                round_record["reason"] = rerun_decision["reason"]
                state["rounds"].append(round_record)
                self._finalize_if_exhausted(plan, state, min_reservation=reserve_units)
                self._save_state(state)
                return {
                    "round": round_record,
                    "outcome": "retained_h0",
                    "reason": rerun_decision["reason"],
                    "state": self._view(plan, state),
                }

            # Freeze H1 before single-use held-out gate.
            round_record["outcome"] = "frozen_for_holdout"
            round_record["reason"] = "rerun_confirmed"
            frozen = {
                "schema_version": SCHEMA_VERSION,
                "round": round_index,
                "parent_receipt": plan["h0_receipt"],
                "candidate_receipt": candidate_receipt,
                "proposal": validated_proposal,
                "delivery_receipt_sha256": sha256(delivery_path),
                "dev_summary": dev_report.get("summary"),
                "rerun_summary": rerun_report.get("summary"),
                "round_record": json.loads(json.dumps(round_record)),
                "budget_snapshot": json.loads(json.dumps(budget)),
            }
            durable_write_json(self._frozen_candidate_path, frozen, exclusive=True)
            durable_write_json(self._candidate_policy_path, candidate_receipt, exclusive=True)
            state["frozen_candidate"] = frozen
            state["status"] = "ready_for_holdout"
            state["rounds"].append(round_record)
            self._save_state(state)
            return {
                "round": round_record,
                "outcome": "frozen_for_holdout",
                "reason": "rerun_confirmed",
                "state": self._view(plan, state),
            }

    def run_holdout_gate(
        self,
        *,
        evaluate_holdout_fn: Callable[[Mapping], dict],
        gate_holdout_fn: Callable[[dict], dict],
    ) -> dict:
        """Consume the single-use held-out claim durably and accept H1 or retain H0."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_frozen_candidate(plan, state)
            if state["holdout_decision"] is None and self._holdout_result_path.is_file():
                # Crash recovery between durable holdout_result.json and _save_state:
                # reconcile the verified durable result without re-running holdout evaluation.
                reconciled_doc = self._reconcile_durable_holdout(plan, state)
                assert reconciled_doc is not None
                gate = reconciled_doc["gate"]
                return {
                    "decision": gate["decision"],
                    "gate": gate,
                    "selected_rule": state["selected_rule"],
                    "holdout_report": reconciled_doc["holdout_report"],
                    "reconciled": True,
                    "state": self._view(plan, state),
                }
            if state["holdout_claimed"] or self._holdout_claim_path.exists():
                raise ValueError(
                    "Held-out gate is single-use and has already been claimed; "
                    "recovery cannot reset it"
                )
            frozen = state["frozen_candidate"]
            if frozen is None or not self._frozen_candidate_path.is_file():
                raise ValueError("No frozen candidate is ready for the held-out gate")

            # Consume the single-use claim atomically BEFORE calling held-out evaluation.
            claim = {
                "schema_version": SCHEMA_VERSION,
                "plan_digest": state["plan_digest"],
                "candidate_receipt": frozen["candidate_receipt"],
                "claimed_at": time.time(),
            }
            try:
                durable_write_json(self._holdout_claim_path, claim, exclusive=True)
            except FileExistsError as exc:
                raise ValueError("Held-out gate has already been claimed") from exc
            state["holdout_claimed"] = True
            state["status"] = "holdout_claimed"
            state["budget"]["holdout_evaluations"] += 1
            self._save_state(state)

            try:
                holdout_report = evaluate_holdout_fn(frozen["candidate_receipt"])
                gate = gate_holdout_fn(holdout_report)
            except Exception as exc:
                failure_gate = {
                    "decision": "retain_h0",
                    "reason": "holdout_evaluation_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "scope": "cpu_retrieval_only",
                    "inference": "descriptive_only",
                    "limitation": (
                        "Single-use held-out claim was consumed before evaluation failed; "
                        "H0 is retained and the gate cannot be re-run."
                    ),
                }
                state["holdout_decision"] = failure_gate
                state["selected_rule"] = plan["h0_receipt"]
                state["status"] = "completed_h0_retained"
                state["stop_reason"] = "holdout_evaluation_error"
                failure_doc = {
                    "schema_version": SCHEMA_VERSION,
                    "claim": claim,
                    "gate": failure_gate,
                    "holdout_report": None,
                    "selected_rule": state["selected_rule"],
                }
                durable_write_json(self._holdout_result_path, failure_doc, exclusive=True)
                durable_write_json(
                    self._selected_policy_path, state["selected_rule"], exclusive=True,
                )
                self._save_state(state)
                raise
            accepted = gate["decision"] == "accept_h1"
            state["holdout_decision"] = gate
            if accepted:
                state["selected_rule"] = frozen["candidate_receipt"]
                state["status"] = "accepted_h1"
            else:
                state["selected_rule"] = plan["h0_receipt"]
                state["status"] = "completed_h0_retained"
                state["stop_reason"] = gate["reason"]

            result_doc = {
                "schema_version": SCHEMA_VERSION,
                "claim": claim,
                "gate": gate,
                "holdout_report": holdout_report,
                "selected_rule": state["selected_rule"],
            }
            durable_write_json(self._holdout_result_path, result_doc, exclusive=True)
            durable_write_json(self._selected_policy_path, state["selected_rule"], exclusive=True)
            self._save_state(state)
            return {
                "decision": gate["decision"],
                "gate": gate,
                "selected_rule": state["selected_rule"],
                "holdout_report": holdout_report,
                "state": self._view(plan, state),
            }
