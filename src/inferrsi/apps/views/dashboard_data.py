"""Read recorded run and campaign evidence into a dashboard view model.

Only known fields and explicitly referenced artifacts are exposed. Commands
are reduced to a conservative display representation; environments, arbitrary
error messages and log contents are deliberately omitted.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from pathlib import Path, PurePosixPath, PureWindowsPath

from inferrsi.harness.records import service_io
from inferrsi.harness.records.evidence import (
    STAGES,
    file_ref,
    inside,
    read_object,
    read_object_snapshot,
    read_snapshot,
    relative_location,
    safe_argv,
    sanitized_text,
)
from inferrsi.harness.records.optimization_trace import read_optimization_trace

from .dashboard_workflow import command_state, run_workflow, validation_progress
from .round_usage import round_token_usage

PHASE_STAGES = {
    "source_snapshot": "execution",
    "measurement": "execution",
    "quality_validation": "validation",
}
PHASE_STAGES.update({phase + "_end": stage for phase, stage in PHASE_STAGES.items()})
EVENT_TYPES = {
    "turn.started", "turn.completed", "turn.failed", "item.completed", "error",
    "agent.context", "agent.request", "agent.response", "agent.tool",
    "agent.completed", "agent.failed", "agent.protocol", "agent.reservation",
    "edit.artifact", "edit.protocol", "edit.slot",
}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _optimization(candidate: dict) -> dict:
    data = candidate.get("details")
    data = data if isinstance(data, dict) else {}
    kind = data.get("change_kind")
    if kind not in ("code", "configuration", "mixed", "other"):
        kind = None
    locations = []
    raw_locations = data.get("code_locations")
    if isinstance(raw_locations, list):
        for entry in raw_locations[:50]:
            if not isinstance(entry, dict):
                continue
            path = relative_location(entry.get("path"))
            start = entry.get("line_start")
            end = entry.get("line_end")
            revision = entry.get("revision")
            revision = (revision.lower() if isinstance(revision, str)
                        and re.fullmatch(r"[a-fA-F0-9]{7,64}", revision) else None)
            start = start if type(start) is int and 0 < start <= 10_000_000 else None
            end = end if (start is not None and type(end) is int
                          and start <= end <= 10_000_000) else None
            locations.append({"path": path, "line_start": start, "line_end": end,
                              "revision": revision,
                              "scope": sanitized_text(entry.get("scope"), "Not recorded"),
                              "note": sanitized_text(entry.get("note"), "Not recorded", 1000)})
    commands = []
    candidate_id = candidate.get("candidate_id")
    candidate_ids = {candidate_id} if isinstance(candidate_id, str) else None
    raw_commands = data.get("commands")
    if isinstance(raw_commands, list):
        for entry in raw_commands[:20]:
            if isinstance(entry, dict):
                command = _display_command(entry.get("argv"), candidate_ids=candidate_ids)
                if command is not None:
                    commands.append({
                        "label": sanitized_text(entry.get("label"), "Caller-recorded command"),
                        "argv": command})
    return {"kind": kind, "summary": sanitized_text(data.get("summary"), "Not recorded", 1500),
            "hypothesis": sanitized_text(data.get("hypothesis"), "Not recorded", 1500),
            "benchmark": sanitized_text(data.get("benchmark"), "Not recorded", 1500),
            "accuracy": sanitized_text(data.get("accuracy"), "Not recorded", 1500),
            "code_locations": locations, "commands": commands}


def _display_command(value: object, *, candidate_ids: set[str] | None = None) -> str | None:
    safe = safe_argv(value, candidate_ids=candidate_ids)
    return shlex.join(safe) if safe is not None else None


def _event_details(record: dict) -> dict:
    """Retain structured trace metadata, never arbitrary payloads or messages."""
    details = {}
    seconds = _number(record.get("elapsed_seconds"))
    if seconds is not None and seconds >= 0:
        details["elapsed_seconds"] = seconds
    model = record.get("provider_model")
    if (record.get("type") in ("agent.request", "agent.response") and isinstance(model, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", model)):
        details["provider_model"] = model
    item = record.get("item")
    if isinstance(item, dict) and item.get("type") in (
        "agent_message", "command_execution", "file_change", "mcp_tool_call", "web_search",
    ):
        details["item_kind"] = item["type"]
    for key in ("request", "requests", "request_bytes", "bytes", "revision"):
        value = record.get(key)
        if type(value) is int and 0 <= value <= 1_000_000_000_000:
            details[key] = value
    for key in ("request_sha256", "result_sha256", "artifact_sha256", "sha256", "manifest_sha256",
                "actor_sha256", "check_receipt", "benchmark_receipt"):
        value = record.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value):
            details[key] = value.lower()
    usage = record.get("usage")
    if isinstance(usage, dict):
        keys = ("input_tokens", "output_tokens", "cached_input_tokens")
        values = {key: usage[key] for key in keys
                  if type(usage.get(key)) is int and 0 <= usage[key] <= 1_000_000_000_000}
        if values:
            details["usage"] = values
    if record.get("client_kind") in ("anthropic-messages-agent-v1",
                                     "anthropic-messages-full-context-v1",
                                     "anthropic-messages-edit-check-v1"):
        details["client_kind"] = record["client_kind"]
    files = record.get("files")
    if isinstance(files, list):
        entries = []
        for file in files[:50]:
            if not isinstance(file, dict):
                continue
            path = relative_location(file.get("path"))
            size, digest = file.get("bytes"), file.get("sha256")
            if (path and type(size) is int and 0 <= size <= 1_000_000_000_000
                    and isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
                entries.append({"path": path, "bytes": size, "sha256": digest.lower()})
        if entries:
            details["files"] = entries
    reason = record.get("reason")
    reasons = {"timeout", "interrupted", "agent_error", "edit_agent_error",
               "readiness_or_worker_error", "request_bytes_limit", "input_token_limit",
               "output_token_limit", "tool_call_limit", "invalid_tool_call",
               "candidate_bytes_limit",
               "credential_echo", "credential_in_payload", "deadline_exceeds_frozen_limit",
               "feedback_bytes_limit", "incompatible_response", "invalid_candidate",
               "invalid_credential_shape", "invalid_or_premature_answer", "invalid_response_json",
               "invalid_tool_utf8", "invalid_visible_feedback", "invalid_workspace_file",
               "missing_agent_tool_call", "missing_task", "protected_workspace_changed",
               "provider_transport_error", "request_allocation_unavailable",
               "request_authorization_denied", "request_limit", "response_bytes_limit",
               "revision_retention_error", "stale_or_missing_receipt", "task_not_read",
               "tool_read_limit", "transport_error", "unexposed_path", "unknown_usage",
               "unsupported_tool", "visible_callback_error", "workspace_symlink"}
    if isinstance(reason, str) and (reason in reasons
                                    or re.fullmatch(r"http_[1-5][0-9]{2}", reason)):
        details["reason"] = reason
    for key, allowed in (("stop_reason", {"tool_use", "end_turn", "max_tokens", "stop_sequence",
                                          "pause_turn", "refusal"}),
                         ("state", {"running", "completed", "failed", "crashed", "timeout",
                                    "cancelled", "error"}),
                         ("verdict", {"PASS", "FAIL", "INCONCLUSIVE"})):
        value = record.get(key)
        if isinstance(value, str) and value in allowed:
            details[key] = value
    path = relative_location(record.get("path"))
    if path is not None:
        details["path"] = path
    artifact = relative_location(record.get("artifact"))
    if artifact is not None:
        details["artifact"] = artifact
    receipt = record.get("receipt")
    expected_kind = {"run_visible_checks": "checks", "run_visible_benchmark": "benchmark"}.get(
        record.get("name") if isinstance(record.get("name"), str) else None
    )
    if isinstance(receipt, dict) and expected_kind and receipt.get("kind") == expected_kind:
        summary = {"kind": expected_kind}
        digest = receipt.get("receipt_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            summary["receipt_sha256"] = digest.lower()
        feedback = receipt.get("feedback")
        if isinstance(feedback, dict):
            for key in ("verdict", "quality_verdict"):
                value = feedback.get(key)
                if isinstance(value, str) and value in {"PASS", "FAIL", "INCONCLUSIVE"}:
                    summary[key] = value
            improvement = _number(feedback.get("improvement_pct"))
            if improvement is not None:
                summary["improvement_pct"] = improvement
            checks = feedback.get("checks")
            if (isinstance(checks, dict) and len(checks) <= 1000
                    and all(type(value) is bool for value in checks.values())):
                summary["checks_total"] = len(checks)
                summary["checks_passed"] = sum(checks.values())
            for key in ("baseline_values", "candidate_values"):
                values = feedback.get(key)
                if isinstance(values, list) and len(values) <= 100:
                    numbers = [_number(value) for value in values]
                    if all(value is not None and value > 0 for value in numbers):
                        summary[key] = numbers
        details["recorded_receipt"] = summary
    return details


def _explicit_ref(root: Path, value: object, kind: str) -> dict:
    if not isinstance(value, dict):
        return {"kind": kind, "state": "missing", "missing_reason": "not_collected"}
    if value.get("state") == "missing":
        reason = value.get("missing_reason")
        allowed = {"not_collected", "file_absent", "redacted", "not_applicable"}
        result = {"kind": kind, "state": "missing", "missing_reason": reason
                  if isinstance(reason, str) and reason in allowed else "not_collected"}
        expected = value.get("sha256")
        if isinstance(expected, str) and re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            result["sha256"] = expected.lower()
        return result
    raw_path = value.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return {"kind": kind, "state": "missing", "missing_reason": "not_collected"}
    posix, windows = PurePosixPath(raw_path), PureWindowsPath(raw_path)
    if (posix.is_absolute() or windows.is_absolute() or windows.drive
            or ".." in posix.parts or ".." in windows.parts):
        return {"kind": kind, "state": "missing", "missing_reason": "unsafe_path"}
    ref = file_ref(root, root.joinpath(*posix.parts), kind)
    if ref["state"] == "present":
        expected = value.get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            return {"kind": kind, "state": "missing", "missing_reason": "hash_not_recorded"}
        if expected.lower() != ref["sha256"]:
            return {"kind": kind, "state": "missing", "missing_reason": "hash_mismatch"}
    return ref


def _events(path: Path, root: Path, expected: dict | None = None, unique_candidate: bool = False
            ) -> tuple[list[dict], list[int], str, dict[str, list[int]], dict]:
    unlinked = {"unlinked": [], "mismatched": []}
    raw, ref = read_snapshot(root, path, "events")
    if raw is None:
        state = "unsafe" if ref["missing_reason"] == "unsafe_path" else "missing"
        return [], [], state, unlinked, ref
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError:
        return [], [], "corrupt", unlinked, {**ref, "state": "missing", "missing_reason": "corrupt"}
    events, corrupt = [], []
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("event is not an object")
        except (json.JSONDecodeError, ValueError):
            corrupt.append(line_number)
            continue
        link_state = "linked"
        if expected is not None:
            identity = {key: record.get(key) for key in (
                "campaign_id", "candidate_id", "run_id", "round"
            )}
            valid = (type(record.get("schema_version")) is int
                     and record["schema_version"] == 1
                     and all(isinstance(identity[key], str) and identity[key]
                             for key in ("campaign_id", "candidate_id"))
                     and all(isinstance(expected[key], str) and expected[key]
                             for key in ("campaign_id", "candidate_id"))
                     and unique_candidate
                     and (identity["run_id"] is None or (
                         isinstance(identity["run_id"], str) and identity["run_id"]
                         and expected["run_id"] is not None))
                     and (identity["round"] is None or (
                         type(identity["round"]) is int and identity["round"] > 0
                         and expected["round"] is not None))
                     and record.get("stage") in STAGES
                     and isinstance(record.get("time"), str) and bool(record["time"]))
            if any(value is not None and expected[key] is not None and value != expected[key]
                   for key, value in identity.items()):
                unlinked["mismatched"].append(line_number)
                continue
            if not valid:
                unlinked["unlinked"].append(line_number)
                link_state = "unlinked"
        phase = record.get("phase")
        if phase not in (*PHASE_STAGES, "complete", "crashed"):
            phase = None
        kind = record.get("type")
        event_type = kind if isinstance(kind, str) and kind in EVENT_TYPES else None
        stage = None
        if phase is not None or event_type is not None:
            stage = (record.get("stage") if record.get("stage") in STAGES
                     else PHASE_STAGES.get(phase))
        time = record.get("time")
        if not isinstance(time, str) or not re.fullmatch(r"[0-9TtZz:+.\-]{10,40}", time):
            time = None
        trial = record.get("trial")
        details = _event_details(record)
        activity = {
            "agent.request": "request", "turn.started": "request",
            "agent.response": "response", "agent.tool": "tool",
            "agent.completed": "completion", "turn.completed": "completion",
            "agent.failed": "error", "turn.failed": "error", "error": "error",
        }.get(event_type)
        if event_type == "item.completed":
            activity = {"agent_message": "response", "command_execution": "tool",
                        "file_change": "edit", "mcp_tool_call": "tool",
                        "web_search": "tool"}.get(details.get("item_kind"))
        events.append({
            "activity": activity, "line": line_number, "time": time,
            "phase": phase, "type": event_type,
            "stage": stage, "side": record.get("side")
            if record.get("side") in ("baseline", "candidate") else None,
            "trial": trial if isinstance(trial, int) and not isinstance(trial, bool)
            and 0 < trial <= 1_000_000 else None,
            "tool": record.get("name") if record.get("name") in (
                "read_file", "submit_answer", "submit_candidate", "write_candidate",
                "run_visible_checks", "run_visible_benchmark",
            ) else None,
            "details": details,
            "_declared_refs": record.get("refs") if isinstance(record.get("refs"), list) else [],
            "_link_state": link_state,
        })
    return events, corrupt, "present", unlinked, ref


def _environment_signature(environment: dict, devices: object, backend: object) -> tuple | None:
    """Compare verified device/runtime identity privately; never expose it in the view."""
    if backend not in ("cuda", "ascend", "musa") or not isinstance(devices, list) or not devices:
        return None
    device = environment.get("device")
    host = environment.get("host")
    target = environment.get("target_python")
    target = target.get("environment") if isinstance(target, dict) else None
    if (not isinstance(device, dict) or device.get("status") != "available"
            or device.get("selection_verified") is not True
            or not isinstance(device.get("devices"), list)
            or not isinstance(host, dict) or not isinstance(host.get("platform"), str)
            or not host["platform"] or not isinstance(target, dict)
            or not isinstance(target.get("python"), str) or not target["python"]
            or not isinstance(target.get("packages"), dict)):
        return None
    packages = target["packages"]
    if not all(isinstance(key, str) and (value is None or isinstance(value, str))
               for key, value in packages.items()):
        return None
    if not all(isinstance(packages.get(key), str) and packages[key] for key in ("torch", "vllm")):
        return None
    runtime_identity = ()
    if backend == "ascend":
        ascend = environment.get("ascend")
        if not isinstance(ascend, dict) or not all(
            isinstance(ascend.get(k), str) and ascend[k]
            for k in ("cann_version", "firmware_version")
        ) or not all(isinstance(packages.get(k), str) and packages[k]
                     for k in ("torch_npu", "vllm_ascend")):
            return None
        runtime_identity = (ascend["cann_version"], ascend["firmware_version"])
    elif backend == "musa":
        # The plugin and the compat layer decide what a MUSA run measured. Their
        # versions already ride in the package tuple, so nothing extra is
        # appended here; a matching torch/vllm pair alone is not a MUSA run, and
        # the per-device driver version is part of the selected device fields.
        if not all(isinstance(packages.get(k), str) and packages[k]
                   for k in ("torch_musa", "vllm-musa")):
            return None
        # MUSA_VISIBLE_DEVICES is positional, so the same declared physical ids
        # can drive different cards. Only an identity mask binds the verified
        # card to the executed one; anything else stays unverified instead of
        # joining a comparable group on a borrowed identity.
        from inferrsi.apps.host.platforms import logical_binding

        visible = environment.get("visible_devices")
        if not isinstance(visible, dict) or "MUSA_VISIBLE_DEVICES" not in visible:
            return None
        mask = visible["MUSA_VISIBLE_DEVICES"]
        if mask is not None and not isinstance(mask, str):
            return None
        # Only a mask that pins logical index L to the declared card L proves
        # which physical device produced the tokens; an unset mask is the
        # runtime's implicit identity view, which binds every card to itself.
        if not logical_binding(devices, mask):
            return None
        # Upstream import-time switches change the kernels a run measures.
        # Two records that differ only there are not comparable.
        switches = environment.get("musa_switches")
        if switches is not None:
            if not isinstance(switches, dict) or not all(
                isinstance(key, str) and (value is None or isinstance(value, str))
                for key, value in switches.items()
            ):
                return None
            runtime_identity = tuple(
                sorted((key, value) for key, value in switches.items() if value is not None)
            )
    selected = []
    for identity in devices:
        matches = [row for row in device["devices"] if isinstance(row, dict)
                   and identity in (row.get("index"), row.get("uuid"))]
        if len(matches) != 1:
            return None
        row = matches[0]
        fields = tuple(row.get(key) for key in ("uuid", "name", "driver_version"))
        if not all(isinstance(value, str) and value for value in fields):
            return None
        selected.append(fields)
    return (backend, host["platform"], target["python"], tuple(sorted(packages.items())),
            tuple(selected), runtime_identity)


def _run(root: Path, path: Path, candidate: dict, run_id: str | None, noise: float | None,
         campaign_id: object = None, unique_candidate: bool = False,
         candidate_ref: dict | None = None, candidate_ids: set[str] | None = None) -> dict:
    if run_id is None:
        def missing(kind: str) -> dict:
            return {"kind": kind, "state": "missing", "missing_reason": "not_collected"}

        lock = repositories = environment = evaluation = status = validation = {}
        lock_ref, evaluation_ref, status_ref, quality_ref, events_ref = (
            missing(kind) for kind in ("run_lock", "evaluation", "status", "quality", "events")
        )
        evaluation_state = status_state = validation_state = event_state = "missing"
        events, corrupt = [], []
    else:
        lock, _, lock_ref = read_object_snapshot(path / "run.lock.json", root, "run_lock")
        repositories, _ = read_object(path / "repositories.lock.json", root)
        environment, _ = read_object(path / "environment.json", root)
        evaluation, evaluation_state, evaluation_ref = read_object_snapshot(
            path / "evaluation.json", root, "evaluation"
        )
        status, status_state, status_ref = read_object_snapshot(
            path / "status.json", root, "status"
        )
        validation, validation_state, quality_ref = read_object_snapshot(
            path / "validation" / "execution.json", root, "quality"
        )
        events, corrupt, event_state, _, events_ref = _events(path / "events.jsonl", root)
    corrupt_sources = {"events": list(corrupt), "agent_trace": []}
    refs = {
        "run_lock": lock_ref,
        "events": events_ref,
        "evaluation": evaluation_ref,
        "status": status_ref,
        "quality": quality_ref,
        "agent_trace": _explicit_ref(root, candidate.get("agent_trace_ref"), "agent_trace"),
        "profile": _explicit_ref(root, candidate.get("profile_ref"), "profile"),
    }
    if candidate_ref is not None:
        refs["candidate_metadata"] = candidate_ref
    optimization_trace, refs["optimization_trace"] = read_optimization_trace(
        root, candidate.get("optimization_trace_ref"), campaign_id=campaign_id,
        candidate_id=candidate.get("candidate_id"), round_number=candidate.get("round"),
        unique_candidate=unique_candidate, run_id=run_id,
        round_ambiguous=candidate.get("_round_state") == "ambiguous",
    )
    def attach_declared(event: dict) -> None:
        for item in event.pop("_declared_refs", []):
            kind = item.get("kind") if isinstance(item, dict) else None
            if not isinstance(kind, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", kind):
                kind = "artifact"
            event["refs"].append(_explicit_ref(root, item, kind))

    trial_refs = {}
    native = {}
    if all(isinstance(repositories.get(side), dict)
           and repositories[side].get("available") is True
           and isinstance(repositories[side].get("snapshot_hash"), str)
           and repositories[side]["snapshot_hash"] for side in ("baseline", "candidate")):
        native["source_snapshot", None, None] = ("completed", None)
    native["quality_validation", None, None] = command_state(validation)
    for event in events:
        event.pop("_link_state", None)
        event["source"] = "events"
        event["refs"] = [refs["events"]]
        if (event["phase"] in ("measurement", "measurement_end")
                and event["side"] and event["trial"]):
            trial = path / event["side"] / f'trial-{event["trial"]:03d}'
            if trial not in trial_refs:
                execution, _, exec_ref = read_object_snapshot(
                    trial / "execution.json", root, "execution"
                )
                native["measurement", event["side"], event["trial"]] = command_state(execution)
                trial_refs[trial] = [exec_ref] + [
                    file_ref(root, trial / name, kind) for name, kind in (
                        ("stdout.log", "stdout"), ("stderr.log", "stderr"),
                    )
                ]
            event["refs"].extend(trial_refs[trial])
        elif event["phase"] in ("quality_validation", "quality_validation_end"):
            event["refs"].append(refs["quality"])
        attach_declared(event)
    runner_events = list(events)
    agent_links = {"unlinked": [], "mismatched": []}
    unlinked_events = []
    if refs["agent_trace"]["state"] == "present":
        expected = {"campaign_id": campaign_id, "candidate_id": candidate.get("candidate_id"),
                    "run_id": run_id, "round": candidate.get("round")}
        agent_events, agent_corrupt, agent_state, agent_links, agent_snapshot = _events(
            root / refs["agent_trace"]["path"], root, expected, unique_candidate
        )
        if (agent_state == "present" and
                agent_snapshot.get("sha256") != refs["agent_trace"].get("sha256")):
            agent_state = "changed"
        if agent_state != "present":
            refs["agent_trace"] = {**refs["agent_trace"], "state": "missing",
                                   "missing_reason": "unsafe_path" if agent_state == "unsafe"
                                   else "hash_mismatch" if agent_state == "changed"
                                   else "file_absent" if agent_state == "missing" else "corrupt"}
            agent_events = []
            agent_corrupt = []
            agent_links = {"unlinked": [], "mismatched": []}
        for event in agent_events:
            event["source"] = "agent_trace"
            event["refs"] = [refs["agent_trace"]]
            attach_declared(event)
            if event.pop("_link_state") == "unlinked":
                unlinked_events.append(event)
            else:
                events.append(event)
        corrupt.extend(agent_corrupt)
        corrupt_sources["agent_trace"] = agent_corrupt
    tool_events = [event for event in events if event["source"] == "agent_trace"
                   and event["activity"] == "tool"]
    refs["tool_calls"] = ({**refs["agent_trace"], "kind": "tool_calls"} if tool_events else {
        "kind": "tool_calls", "state": "missing", "missing_reason": "not_collected"
    })
    validation_status = validation.get("status")
    returncode = validation.get("returncode")
    if validation_status == "completed" and type(returncode) is int and returncode == 0:
        quality = "passed"
    elif validation_status == "failed" and type(returncode) is int and returncode != 0:
        quality = "failed"
    else:
        quality = "not_recorded"
    integrity = evaluation.get("source_integrity")
    verified_value = integrity.get("verified") if isinstance(integrity, dict) else None
    verified = verified_value if isinstance(verified_value, bool) else None
    baseline = evaluation.get("baseline") if isinstance(evaluation.get("baseline"), dict) else {}
    measured = evaluation.get("candidate") if isinstance(evaluation.get("candidate"), dict) else {}
    gain = _number(evaluation.get("improvement_pct"))
    if noise is None:
        ranges = [_number(item.get("range_pct_of_median")) for item in (baseline, measured)]
        ranges = [item for item in ranges if item is not None and item >= 0]
        noise = max(ranges) if ranges else None
    state_value = status.get("state")
    state = state_value if isinstance(state_value, str) and state_value in {
        "running", "completed", "failed", "crashed", "timeout", "cancelled", "termination_failed"
    } else "not_recorded"
    verdict_value = evaluation.get("verdict")
    verdict = verdict_value if verdict_value in ("PASS", "FAIL", "INCONCLUSIVE") else "not_recorded"
    if state == "cancelled":
        outcome = "cancelled"
    elif quality == "failed":
        outcome = "quality_failed"
    elif state in {"failed", "crashed", "timeout", "termination_failed"}:
        outcome = "failed"
    elif gain is None:
        outcome = "not_recorded"
    elif state != "completed" or verdict not in ("PASS", "FAIL"):
        outcome = "unverified"
    elif quality != "passed" or not verified:
        outcome = "unverified"
    elif noise is None:
        outcome = "noise_not_recorded"
    elif abs(gain) <= noise:
        outcome = "noise"
    else:
        outcome = "improved" if gain > 0 else "regressed"
    candidate_id = candidate.get("candidate_id")
    signature_values = [lock.get(key) for key in (
        "model", "model_revision", "workload_id", "scenario", "backend", "comparison_scope"
    )] + [evaluation.get(key) for key in ("metric_key", "metric_unit", "direction")]
    repository = repositories.get("baseline")
    snapshot = repository.get("snapshot_hash") if isinstance(repository, dict) else None
    command, devices = lock.get("baseline_command"), lock.get("device_ids")
    validator = lock.get("validation_command")
    environment_signature = _environment_signature(environment, devices, lock.get("backend"))
    valid_sequences = all(
        isinstance(seq, list) and seq and all(isinstance(item, str) and item for item in seq)
        for seq in (command, devices, validator)
    )
    signature = (tuple(signature_values) + (snapshot, tuple(command), tuple(devices),
                                              tuple(validator), environment_signature)) if (
        all(isinstance(value, str) and value for value in signature_values)
        and isinstance(snapshot, str) and snapshot and valid_sequences
        and environment_signature is not None
    ) else None
    workflow = run_workflow(runner_events, lock, state, status.get("phase"), native)
    if run_id is not None:
        progress, progress_state, progress_ref = read_object_snapshot(
            path / "validation" / "progress.json", root, "validation_progress"
        )
        if progress_ref.get("missing_reason") != "file_absent":
            refs["validation_progress"] = progress_ref
            counts = validation_progress(progress)
            if counts is None:
                if progress_state == "present":
                    refs["validation_progress"] = {
                        **progress_ref, "state": "missing", "missing_reason": "invalid_counts"
                    }
            else:
                workflow["groups"][1].update(counts)
    from .dashboard_experiments import native_measurements

    plot_measurements = native_measurements(lock, evaluation, events)
    return {
        "_plot_measurements": plot_measurements,
        "candidate_id": sanitized_text(candidate_id) if isinstance(candidate_id, str) else None,
        "title": sanitized_text(candidate.get("title"), "Recorded candidate"),
        "run_id": sanitized_text(run_id) if run_id else None,
        "round": candidate.get("round") if isinstance(candidate.get("round"), int)
        and not isinstance(candidate.get("round"), bool) and candidate["round"] > 0 else None,
        "round_state": candidate.get("_round_state", "not_recorded"),
        "state": state, "status_state": status_state, "evaluation_state": evaluation_state,
        "validation_state": validation_state, "event_state": event_state,
        "quality": quality, "source_verified": verified, "improvement_pct": gain,
        "minimum_improvement_pct": _number(evaluation.get("min_improvement_pct")),
        "baseline_median": _number(baseline.get("median")),
        "candidate_median": _number(measured.get("median")), "noise_band_pct": noise,
        "metric_key": sanitized_text(evaluation.get("metric_key") or lock.get("metric_key")),
        "metric_unit": sanitized_text(evaluation.get("metric_unit") or lock.get("metric_unit")),
        "direction": evaluation.get("direction")
        if evaluation.get("direction") in ("minimize", "maximize") else None,
        "verdict": verdict,
        "outcome": outcome, "events": events, "corrupt_event_lines": corrupt,
        "corrupt_event_sources": corrupt_sources,
        "agent_trace_links": agent_links, "unlinked_agent_events": unlinked_events,
        "run_workflow": workflow,
        "optimization": _optimization(candidate),
        "optimization_trace": optimization_trace,
        "benchmark_context": {"scenario": sanitized_text(lock.get("scenario"), "Not recorded"),
                              "workload": sanitized_text(lock.get("workload_id"), "Not recorded"),
                              "repetitions": lock.get("repetitions")
                              if type(lock.get("repetitions")) is int
                              and 0 < lock["repetitions"] <= 1_000_000 else None,
                              "baseline_samples": [_number(v)
                                                   for v in baseline.get("values", [])[:100]]
                              if isinstance(baseline.get("values"), list) else [],
                              "candidate_samples": [_number(v)
                                                    for v in measured.get("values", [])[:100]]
                              if isinstance(measured.get("values"), list) else []},
        "commands": {key: _display_command(lock.get(source), candidate_ids=candidate_ids)
                     for key, source in (
            ("baseline", "baseline_command"), ("candidate", "candidate_command"),
            ("accuracy", "validation_command"),
        )},
        "candidate_metadata_state": (candidate_ref.get("missing_reason", "present")
                                     if candidate_ref else "not_applicable"),
        "artifacts": refs, "_comparison_signature": signature,
        "_plot_comparison_signature": (
            signature + (tuple(lock["candidate_command"]), lock["repetitions"])
            if signature is not None and isinstance(lock.get("candidate_command"), list)
            and lock["candidate_command"] and all(isinstance(v, str) and v
                                                  for v in lock["candidate_command"])
            and type(lock.get("repetitions")) is int and lock["repetitions"] > 0 else None
        ),
    }


def _rounds(path: Path, root: Path) -> tuple[list[dict] | None, str, list[int], dict]:
    raw, ref = read_snapshot(root, path, "rounds")
    if raw is None:
        state = "unsafe" if ref["missing_reason"] == "unsafe_path" else "missing"
        return None, state, [], ref
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError:
        return None, "corrupt", [], {**ref, "state": "missing", "missing_reason": "corrupt"}
    result, corrupt = [], []
    for line_number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            corrupt.append(line_number)
            continue
        if (isinstance(row, dict) and isinstance(row.get("round"), int)
                and not isinstance(row.get("round"), bool) and row["round"] > 0):
            record = {"round": row["round"]}
            if isinstance(row.get("candidates"), list):
                record["candidates"] = [item for item in row["candidates"]
                                        if isinstance(item, str) and re.fullmatch(
                                            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", item
                                        )]
            decision = row.get("decision")
            if (isinstance(decision, dict) and isinstance(decision.get("candidate_id"), str)
                    and decision.get("outcome") in (
                        "adopted", "rejected", "rolled_back", "no_gain", "noise"
                    )):
                record["decision"] = {"candidate_id": sanitized_text(decision["candidate_id"]),
                                      "outcome": decision["outcome"]}
            result.append(record)
        else:
            corrupt.append(line_number)
    return result, "corrupt" if corrupt else "present", corrupt, ref


def _managed_summary(summary: dict) -> dict:
    """Keep chart data and sanitized labels; raw session exports stay private."""
    final = summary["final_assessment"]
    return {
        "state": sanitized_text(summary["state"]), "task": sanitized_text(summary["task"]),
        "condition": sanitized_text(summary["condition"]),
        "completed_rounds": summary["completed_rounds"],
        "planned_rounds": summary["planned_rounds"],
        "wall_elapsed_seconds": _number(summary["wall_elapsed_seconds"]),
        "optimization_speedup": _number(summary["optimization_speedup"]),
        "stop_reason": sanitized_text(summary["stop_reason"]),
        "final_assessment": {"verdict": sanitized_text(final.get("verdict")),
                             "reason": sanitized_text(final.get("reason")),
                             "score": _number(final.get("score"))} if final else None,
        "selection": {"metric": sanitized_text(summary["selection"]["metric"]),
                      "direction": summary["selection"]["direction"]},
        "curve": [{"round": item["round"], "hypothesis": sanitized_text(item["hypothesis"]),
                   "assessment": {"score": _number(item["assessment"].get("score"))},
                   "best_score": _number(item["best_score"]),
                   "cumulative_usage": {"total_tokens": _number(
                       item["cumulative_usage"]["total_tokens"])}}
                  for item in summary["curve"]],
    }


def _managed_submission(record: dict) -> dict:
    """Project the caller's declarations from the same attempt before and after assessment."""
    options = record.get("alternatives") or []
    return {
        "hypothesis": sanitized_text(record.get("hypothesis"), "", 1500),
        "strategy": sanitized_text(record.get("strategy"), "", 1500),
        "selection_reason": sanitized_text(record.get("selection_reason"), "", 1500),
        "alternatives": [sanitized_text(option, "", 1500) for option in options
                         if isinstance(option, str) and option.strip()]
                        if isinstance(options, list) else [],
    }


def _diagnosis_view(record: dict, rounds: set[int]) -> dict:
    view = {
        "rounds": sorted(rounds),
        "bottleneck": sanitized_text(record["bottleneck"], limit=None),
        "measurement_summary": sanitized_text(record["measurement_summary"], limit=None),
    }
    fields = record.get("measurement_fields")
    keys = ("metric_and_scope", "limiting_dependency", "evidence",
            "upper_bound", "control", "outcome")
    if isinstance(fields, dict) and all(isinstance(fields.get(key), str) for key in keys):
        view["measurement_fields"] = {
            key: sanitized_text(fields[key], "", limit=None) for key in keys
        }
    return view


def _managed_diagnoses(state: dict, submissions: list) -> list[dict]:
    """Keep each measurement once and associate only explicitly bound rounds."""
    rounds_by_id = {d["id"]: set() for d in state.get("diagnoses", [])}
    for number, submission in enumerate(submissions, 1):
        identity = submission.get("diagnosis_id")
        if identity in rounds_by_id:
            rounds_by_id[identity].add(submission.get("round_number") or number)
    for ref in state["contexts"]:
        identity, number = ref.get("diagnosis_id"), ref.get("round")
        if (ref["kind"] in ("delivered_context", "knowledge_search") and identity in rounds_by_id
                and type(number) is int and number > 0):
            rounds_by_id[identity].add(number)
    return [_diagnosis_view(d, rounds_by_id[d["id"]]) for d in state.get("diagnoses", [])]


def _managed_dashboard(root: Path, campaign: dict) -> dict:
    """Project the shared control record; do not manufacture legacy AB/BA runs."""
    from inferrsi.harness.manager import read_session_records

    from .optimization_story import build_story
    from .retrieval_projection import cited_knowledge, managed_knowledge

    plan, state, summary = read_session_records(root)
    if plan["schema_version"] == 4:
        from .dashboard_service import sequential_inputs

        return {
            "campaign_id": sanitized_text(campaign["campaign_id"]),
            "round_token_usage": [
                round_token_usage(root, attempt, round_number=attempt["round_number"],
                                  attempt_id=attempt["attempt_id"])
                for attempt in state["attempts"] if attempt["kind"] == "round"
            ],
            **sequential_inputs(root, plan, state, summary),
        }
    pending = state["pending"]
    submissions = list(state["rounds"])
    if pending and pending["kind"] == "round":
        submissions.append(pending)
    retrievals, citations = managed_knowledge(root, state["contexts"], submissions)
    rows, rounds, decisions = [], [], {}
    for index, record in enumerate(state["rounds"], 1):
        candidate_id = record["candidate_id"]
        metadata = {"candidate_id": candidate_id, "round": index, "_round_state": "recorded",
                    "title": record["hypothesis"], "details": {"hypothesis": record["hypothesis"]}}
        row = _run(root, root / record["path"], metadata, None, None)
        assessment = record["assessment"]
        metrics = assessment.get("metrics", {})
        speedup = assessment.get("speedup")
        if speedup is None and plan["selection"]["metric"] == "speedup":
            speedup = assessment.get("score")
        gain = assessment.get("improvement_pct")
        if gain is None and speedup is not None:
            gain = (speedup - 1) * 100
        recovery = record.get("recovery")
        decision = ("interrupted" if recovery else
                    "adopted" if record["best_after"].get("candidate_id") == candidate_id
                    and record["best_after"]["kind"] == "candidate" else "rejected")
        facts = (file_ref(root, root / recovery["path"], "recovery") if recovery else
                 file_ref(root, root / record["path"] / "execution/execution.json", "execution"))
        judged = file_ref(root, root / record["path"] / "observation.json", "assessment")
        row.update(
            run_id=Path(record["path"]).name,
            state="interrupted" if recovery else record["execution"]["status"],
            status_state="present", evaluation_state="present", verdict=assessment["verdict"],
            quality="failed" if assessment.get("quality_passed") is False else
                    "passed" if assessment.get("quality_passed") is True else "not_recorded",
            source_verified=True, improvement_pct=_number(gain),
            baseline_median=_number(metrics.get("baseline")),
            candidate_median=_number(metrics.get("candidate")),
            # The medians are in the measured metric, which can differ from the
            # selection metric (a paired decision selects by paired speedup).
            metric_key=sanitized_text(metrics.get("name") or plan["selection"]["metric"]),
            metric_unit=sanitized_text(metrics.get("unit", "ratio")),
            direction=(metrics["direction"] if metrics.get("direction") in (
                "minimize", "maximize") else plan["selection"]["direction"]),
            decision=decision,
            outcome="interrupted" if recovery else
                    "quality_failed" if assessment.get("quality_passed") is False else
                    "unverified",  # No synthetic environment qualification or noise estimate.
            artifacts={**row["artifacts"], "execution": facts, "assessment": judged,
                       "status": facts, "evaluation": judged},
            usage=record["observations"]["usage"],
            # The score is in the frozen selection metric, not necessarily metric_key.
            measured_score=_number(assessment.get("score")),
            score_key=sanitized_text(plan["selection"]["metric"]),
            managed_submission=_managed_submission(record),
            knowledge_uses=cited_knowledge(record, citations),
        )
        row.pop("_comparison_signature")
        rows.append(row)
        rounds.append({"round": index, "candidates": [candidate_id],
                       "decision": {"candidate_id": candidate_id, "outcome": decision}})
        decisions[(index, candidate_id)] = decision
    pending_candidate = None
    if pending and pending["kind"] == "round":
        pending_candidate = {
            "round": len(rows) + 1, "candidate_id": pending["candidate_id"],
            "managed_submission": _managed_submission(pending),
            "knowledge_uses": cited_knowledge(pending, citations),
        }
    displayed_summary = _managed_summary(summary)
    displayed_summary["final_reference"] = (
        file_ref(root, root / state["final"]["path"] / "observation.json", "final_assessment")
        if state["final"] else None)
    if "final_attempts" in summary:
        displayed_summary["current_final_attempt_id"] = summary["current_final_attempt_id"]
        displayed_summary["final_attempts"] = [
            {"attempt_id": attempt["attempt_id"], "candidate_id": attempt["candidate_id"],
             "verdict": attempt["verdict"],
             "evidence": file_ref(root, root / attempt["observation"], "final_assessment")}
            for attempt in summary["final_attempts"]
        ]
    interrupted = [record["recovery"] for record in state.get("final_attempts", ())
                   if "recovery" in record]
    if interrupted:
        displayed_summary["interrupted_finals"] = [
            file_ref(root, root / record["path"], "recovery") for record in interrupted
        ]
    if gate := state.get("cleanup_unconfirmed"):
        displayed_summary["cleanup_unconfirmed"] = file_ref(root, root / gate["path"], "recovery")
    return {
        "campaign_id": sanitized_text(campaign["campaign_id"]), "synthetic": False,
        "rounds": rounds, "rounds_state": "present", "corrupt_round_lines": [],
        "candidates": rows, "optimization_session": displayed_summary,
        "round_token_usage": [
            round_token_usage(root, record, round_number=number,
                              attempt_id=Path(record["path"]).name)
            for number, record in enumerate(state["rounds"], 1)
        ],
        "managed_retrievals": retrievals, "pending_candidate": pending_candidate,
        "managed_diagnoses": _managed_diagnoses(state, submissions),
        "integration": {"state": "connected" if rows else "not_connected",
                        "stage_declaration": "missing", "external_records": 0,
                        "collection": {"state": "", "observed_at": ""}},
        "overview": {"comparison_state": "unverified" if rows else "no_data",
                     "best_improvement_pct": None,
                     "target_improvement_pct": plan["evaluation_settings"].get(
                         "min_improvement_pct"),
                     "target_gap_pct": None},
        "stages": [{"name": stage, "state": "stage_not_recorded"} for stage in STAGES],
        "diagnostics": [], "story": build_story(root, rows, decisions, campaign["campaign_id"]),
    }


def load_dashboard(source: Path) -> dict:
    """Aggregate a single legacy run or a campaign without inventing records."""
    root = Path(source).resolve()
    if not root.is_dir():
        raise ValueError("dashboard input must be an existing directory")
    manifest = root / "campaign.json"
    if manifest.is_symlink():
        raise ValueError("Campaign manifest must not be symbolic")
    if (
        manifest.is_file()
        and not manifest.is_symlink()
        and manifest.stat().st_size <= 4 * 1024 * 1024
    ):
        try:
            header = json.loads(manifest.read_text(encoding="utf-8"))
        except ValueError:
            raise ValueError("Invalid campaign manifest") from None
        if not isinstance(header, dict):
            raise ValueError("Campaign manifest must be an object")
        service_mode = service_io.is_service_record(header)
        plan_path = root / "plan.json"
        if (not service_mode and plan_path.is_file()
                and (header.get("managed_optimization") or (root / "state.json").is_file())):
            service_mode = service_io.is_service_record(json.loads(plan_path.read_bytes()))
        if service_mode:
            from inferrsi.harness.manager import observe_service_records

            from .dashboard_service import service_inputs
            from .profile_report import profile_panels
            from .retrieval_projection import public_value

            plan, state, summary, captures = observe_service_records(root)
            return {
                "campaign_id": sanitized_text(header["campaign_id"]),
                "evaluation_mode": "service_reuse",
                **public_value({key: plan[key] for key in ("comparison", "service_lifetime")
                                if key in plan}),
                "service_optimization": public_value(summary),
                "round_token_usage": [
                    round_token_usage(root, attempt, round_number=attempt["round_number"],
                                      attempt_id=attempt["attempt_id"], require_sha256=False)
                    for attempt in state["attempts"] if attempt["kind"] == "round"
                ],
                **service_inputs(plan, state, captures),
                "profile_reports": public_value(profile_panels(root, summary["attempts"])),
            }
    single = (root / "run.lock.json").is_file()
    campaign, campaign_state = read_object(root / "campaign.json", root)
    if not single and campaign_state != "present":
        raise ValueError("dashboard input must contain run.lock.json or campaign.json")
    if campaign.get("managed_optimization") is True:
        return _managed_dashboard(root, campaign)
    noise_data = campaign.get("noise") if isinstance(campaign.get("noise"), dict) else {}
    noise = _number(noise_data.get("band_pct"))
    if noise is not None and noise < 0:
        noise = None
    rounds, rounds_state, corrupt_round_lines, rounds_ref = (
        (None, "missing", [], None) if single else _rounds(root / "rounds.jsonl", root)
    )
    rows = []
    if single:
        rows.append(_run(root, root, {}, root.name, noise))
    else:
        candidate_root = root / "candidates"
        entries = []
        candidate_rounds: dict[str, set[int]] = {}
        for round_record in rounds or []:
            names = list(round_record.get("candidates", []))
            decision = round_record.get("decision")
            if isinstance(decision, dict):
                names.append(decision["candidate_id"])
            for name in names:
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
                    candidate_rounds.setdefault(name, set()).add(round_record["round"])
        if inside(root, candidate_root) and candidate_root.is_dir():
            for directory in sorted(candidate_root.iterdir()):
                if not directory.is_dir() or directory.is_symlink():
                    continue
                metadata, state, metadata_ref = read_object_snapshot(
                    directory / "candidate.json", root, "candidate_metadata"
                )
                if state != "present":
                    metadata = {"candidate_id": directory.name, "title": directory.name}
                run_id = metadata.get("run_id")
                if (not isinstance(run_id, str) or Path(run_id).name != run_id
                        or run_id in {".", ".."}):
                    run_id = None
                entries.append((directory, metadata, run_id, metadata_ref))
        known = {entry[1].get("candidate_id") for entry in entries
                 if isinstance(entry[1].get("candidate_id"), str)}
        for candidate_id in candidate_rounds:
            if candidate_id in known:
                continue
            directory = candidate_root / candidate_id
            _, _, metadata_ref = read_object_snapshot(directory / "candidate.json", root,
                                                      "candidate_metadata")
            entries.append((directory, {"candidate_id": candidate_id, "title": candidate_id},
                            None, metadata_ref))
            known.add(candidate_id)
        for directory, metadata, run_id, metadata_ref in entries:
            candidate_id = metadata.get("candidate_id")
            recorded_round = metadata.get("round")
            possibilities = set(candidate_rounds.get(candidate_id, set())) \
                if isinstance(candidate_id, str) else set()
            if type(recorded_round) is int and recorded_round > 0:
                possibilities.add(recorded_round)
            metadata = {**metadata, "round": next(iter(possibilities)) if len(possibilities) == 1
                        else None, "_round_state": "ambiguous" if len(possibilities) > 1 else
                        "recorded" if possibilities else "not_recorded"}
            unique = (isinstance(candidate_id, str) and bool(candidate_id) and
                      sum(entry[1].get("candidate_id") == candidate_id for entry in entries) == 1)
            run_path = root / "runs" / run_id if run_id else directory / "missing-run"
            rows.append(_run(root, run_path, metadata, run_id, noise, campaign.get("campaign_id"),
                             unique, metadata_ref, known))
        if not rows and inside(root, root / "runs") and (root / "runs").is_dir():
            for directory in sorted((root / "runs").iterdir()):
                if directory.is_dir() and not directory.is_symlink():
                    rows.append(_run(root, directory, {}, directory.name, noise))
    from .dashboard_external import external_record

    for row, entry in zip(rows, entries if not single else []):
        reference = entry[1].get("external_record_ref")
        if reference is not None:
            external, ref = external_record(root, reference, row["candidate_id"])
            row["artifacts"]["external_record"] = ref
            row["external"] = external
            if row["run_id"] is not None:
                external = {}
                row["external"] = {}
                row["artifacts"]["external_record"] = {**ref, "state": "missing",
                                                        "missing_reason": "conflicting_run"}
            if external:
                # External-only candidates do not promise a native harness run tree.
                row["artifacts"] = {
                    key: value for key, value in row["artifacts"].items()
                    if key in ("candidate_metadata", "external_record")
                    or (key == "optimization_trace" and value["state"] == "present")
                }
                for index, source in enumerate(external["source_refs"]):
                    row["artifacts"][f"external_source_{index}"] = source
                row["metric_key"] = external["protocol"]
                row["metric_unit"] = "protocol_specific"
                row["state"] = external["state"]
                row["verdict"] = external["performance_verdict"]
                row["events"].extend(external["events"])
                row["quality"] = {"PASS": "passed", "FAIL": "failed"}.get(
                    external["quality_verdict"], "not_recorded")
                row["outcome"] = "unverified"
    decisions = {(item["round"], item["decision"]["candidate_id"]): item["decision"]["outcome"]
                 for item in (rounds or []) if "decision" in item}
    for row in rows:
        row["decision"] = decisions.get((row["round"], row["candidate_id"]), "not_recorded")
    profiled = campaign.get("review_layout") == "profile_first"
    timing_digest = campaign.get("experiment_timing_sha256")
    if not isinstance(timing_digest, str) or not re.fullmatch("[a-f0-9]{64}", timing_digest):
        timing_digest = ""
    anchors = []
    for row in rows:
        diagnosis = (row.get("optimization_trace") or {}).get("diagnosis")
        ref = row["artifacts"].get("profile", {})
        if (diagnosis and ref.get("state") == "present"
                and diagnosis["source_sha256"].lower() == ref.get("sha256")):
            row["verified_profile_diagnosis"] = True
            if profiled and diagnosis["scope"] == "baseline_request":
                anchors.append(row["_comparison_signature"])
    anchor = anchors[0] if len(anchors) == 1 else None
    signatures = []
    for row in rows:
        signature = row.get("_comparison_signature")
        if anchor is not None:
            row["matches_profile_baseline"] = signature == anchor
        if row["improvement_pct"] is not None:
            signatures.append(signature)
    comparison_state = "comparable" if signatures else "no_data"
    if len(signatures) >= 2:
        if any(signature is None for signature in signatures):
            comparison_state = "unverified"
        elif len(set(signatures)) != 1:
            comparison_state = "incompatible"
    qualified = [row for row in rows if row["improvement_pct"] is not None
                   and row["quality"] == "passed" and row["source_verified"] is True
                   and row["state"] == "completed" and row["verdict"] in ("PASS", "FAIL")
                   and row["decision"] != "rolled_back"]
    valid_gains = ([r["improvement_pct"] for r in qualified]
                   if comparison_state == "comparable" else [])
    profile_best = max((r["improvement_pct"] for r in qualified
                        if r.get("matches_profile_baseline")), default=None)
    best = max(valid_gains) if valid_gains else None
    goal = campaign.get("goal") if isinstance(campaign.get("goal"), dict) else {}
    target = _number(goal.get("target_improvement_pct"))
    if target is None and single and rows:
        target = rows[0]["minimum_improvement_pct"]
    diagnostics = []
    for row in rows:
        identity = {"candidate_id": row["candidate_id"], "run_id": row["run_id"],
                    "round": row["round"]}
        if row["outcome"] == "failed" and row["artifacts"]["status"]["state"] == "present":
            diagnostics.append({**identity, "kind": "execution_failed",
                                "refs": [row["artifacts"]["status"]]})
        elif row["outcome"] == "quality_failed" and row["improvement_pct"] is not None \
                and row["improvement_pct"] > 0:
            refs = [row["artifacts"][key] for key in ("evaluation", "quality")]
            if all(ref["state"] == "present" for ref in refs):
                diagnostics.append({**identity, "kind": "quality_failed_with_gain", "refs": refs})
        if row["outcome"] in {"noise", "regressed"}:
            ref = row["artifacts"]["evaluation"]
            if ref["state"] == "present":
                diagnostics.append({**identity, "kind": "within_noise" if row["outcome"] == "noise"
                                    else "measured_regression", "refs": [ref]})
        if row["decision"] == "rolled_back":
            if rounds_ref and rounds_ref["state"] == "present":
                diagnostics.append({**identity, "kind": "rolled_back", "refs": [rounds_ref]})
    recorded = {event["stage"] for row in rows for event in row["events"] if event["stage"]}
    if single:
        story = {"state": "not_applicable", "versions": []}
    else:
        from .optimization_story import build_story

        story = build_story(root, rows, decisions, campaign.get("campaign_id"))
    from .dashboard_experiments import project_experiments

    experiments = project_experiments(
        sanitized_text(campaign.get("campaign_id"), "single"), rows, story)
    for row in rows:
        row.pop("_comparison_signature", None)
        row.pop("_plot_comparison_signature", None)
    collection = campaign.get("collection")
    collection = collection if isinstance(collection, dict) else {}
    declared = campaign.get("stages_declared")
    if not isinstance(declared, list):
        declared = None
    return {
        "campaign_id": sanitized_text(campaign.get("campaign_id"),
                                      "Single run" if single else "Campaign"),
        **({"experiment_timing_sha256": timing_digest}
           if profiled and "experiment_timing_sha256" in campaign else {}),
        **({"review_layout": "profile_first"}
           if campaign.get("review_layout") == "profile_first" else {}),
        "synthetic": campaign.get("synthetic") is True,
        "rounds": rounds, "rounds_state": rounds_state,
        "corrupt_round_lines": corrupt_round_lines,
        "candidates": rows,
        "integration": {"state": "not_connected" if not rows else "connected",
                        "stage_declaration": "explicit_empty" if declared == [] else
                        "missing" if declared is None else "declared",
                        "external_records": sum(bool(row.get("external")) for row in rows),
                        "collection": {
                            "state": sanitized_text(collection.get("state"), ""),
                            "observed_at": sanitized_text(collection.get("observed_at"), "")}},
        "overview": {"comparison_state": comparison_state,
                     **({"profile_best_improvement_pct": profile_best}
                        if anchor is not None else {}),
                     "best_improvement_pct": best, "target_improvement_pct": target,
                     "target_gap_pct": (_number(target - best)
                                        if target is not None and best is not None else None)},
        "stages": [{"name": stage, "state": "recorded" if stage in recorded else
                    "not_applicable" if declared is not None and stage not in declared else
                    "stage_not_recorded"} for stage in STAGES],
        "diagnostics": diagnostics,
        "story": story,
        "experiments": experiments,
    }
