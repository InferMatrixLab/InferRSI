"""Connect optional benchmark measurements to guidance, without changing session records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...benchmark import qwen_image_feedback as qwen
from ...harness.analyzer.performance import LatencySample, latency_feedback
from ...harness.records import agent_trace
from ...harness.records.evidence import bounded_record_bytes
from .evaluation_window import round_id, snapshot


def _document(root, path, digest=None):
    data, _ = bounded_record_bytes(root, path, 1 << 20)
    if not data or (digest is not None and hashlib.sha256(data).hexdigest() != digest):
        raise ValueError("Missing or inconsistent measurement")
    return json.loads(data)


def _provisional(root, plan, pending, spec):
    """Only read the active attempt's performance outputs, never the accuracy workspace."""
    path = pending["path"]
    refs = plan["evaluation_settings"]["reference_files"]

    def baseline(name):
        key = "performance/" + name
        return _document(root, f"{path}/measurement/baseline/{key}", refs[key])

    def measured(name):
        return _document(root, f"{path}/measurement/ci/performance/{name}")

    baseline_s = baseline("summary.json")["latency_median_s"]
    current_s = qwen.provisional_http(measured, spec, baseline("protocol.json"))
    return baseline_s, current_s


def _sample(root, record, duration, measurement):
    log, _ = bounded_record_bytes(
        root, record["path"] + "/measurement/ci/performance/server.log", 2 << 20)
    return LatencySample(int(record["path"].split("/")[1][6:]), duration,
                         qwen.engine_median(log, measurement))


def feedback(root: Path, plan: dict, receipt: dict, expected: str | None) -> dict | None:
    if (plan.get("task_source") != "benchmark" or plan.get("task") != qwen.TASK
            or plan.get("grading_job") or receipt.get("state") != "active"
            or receipt.get("blocked_action") or receipt.get("read_only")
            or receipt.get("cleanup_unconfirmed") or receipt.get("progress")):
        return None
    state = snapshot(root, plan)
    if (not state or state["schema_version"] != 1
            or len(state["rounds"]) != receipt.get("completed_rounds")):
        return None
    pending = state.get("pending")
    latest = receipt.get("pending") or receipt.get("latest_observation") or {}
    current = pending or (state["rounds"][-1] if state["rounds"] else {})
    attempt = round_id(current)
    if (not attempt or round_id(latest) != attempt or current["kind"] != "round"
            or latest.get("candidate_sha256") != current["candidate_sha256"]
            or bool(pending) != bool(receipt.get("pending"))
            or (expected is not None and expected != attempt)):
        return None
    spec = _document(root, "frozen/task.json", plan["frozen_files"]["task.json"])
    measurement = spec["measurement"]
    if spec["id"] != qwen.TASK + "-v1" or measurement["metric"] != "latency_median_s":
        return None
    if pending:
        if expected != attempt or pending.get("admission_failure") or pending.get("async_round"):
            return None
        events, invalid = agent_trace.read_events(root)
        if invalid or sum(e.get("attempt_id") == attempt and e["type"] == "evaluation_start"
                          for e in events) != 1:
            return None
        baseline, duration = _provisional(root, plan, pending, spec)
    else:
        baseline = current["assessment"]["baseline_s"]

    samples = []
    for record in state["rounds"]:
        assessment = record.get("assessment") or {}
        if (not round_id(record) or record["kind"] != "round"
                or assessment.get("status") != "completed"
                or assessment.get("quality_passed") is not True
                or assessment.get("candidate_sha256") != record["candidate_sha256"]
                or assessment.get("revision") != spec["revision"]
                or assessment.get("baseline_s") != baseline):
            if record is current:
                return None
            continue
        samples.append(_sample(root, record, assessment["candidate_s"], measurement))
    if pending:
        samples.append(_sample(root, pending, duration, measurement))
        # A settlement or a different attempt during the read invalidates the preview.
        fresh = snapshot(root, plan)
        if not fresh or fresh.get("pending") != pending:
            return None
    result = latency_feedback(baseline, measurement["min_reduction_pct"], samples,
                              provisional=bool(pending))
    return {**result, "candidate_sha256": current["candidate_sha256"],
            "requests": measurement["requests"], "engine_source": "server_log_estimate"}
