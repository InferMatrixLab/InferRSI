"""Connect optional benchmark measurements to guidance, without changing session records."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from argparse import Namespace
from pathlib import Path

from ...benchmark import qwen_image_feedback as qwen
from ...harness.analyzer.performance import LatencySample, latency_feedback
from ...harness.records import agent_trace
from ...harness.records.evidence import bounded_record_bytes
from .evaluation_window import round_id, snapshot


def _document(root, path, digest=None, *, limit=1 << 20):
    data, _ = bounded_record_bytes(root, path, limit)
    if not data or (digest is not None and hashlib.sha256(data).hexdigest() != digest):
        raise ValueError("Missing or inconsistent measurement")
    return json.loads(data)


def _ready(root, pending):
    path = pending["path"] + "/measurement/ci/performance/"
    try:
        return all(_document(root, path + name) for name in ("summary.json", "manifest.json"))
    except (OSError, ValueError):
        return False


def wait_for_feedback(args, session):
    """Observe one synchronous round. Only the original caller can settle it."""
    from .orchestration import present

    attempt = args.attempt
    if not agent_trace.autonomous() or not re.fullmatch("[0-9a-f]{32}", attempt or ""):
        raise ValueError("Autonomous feedback requires an explicit --attempt ID")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout < 0):
        raise ValueError("Expected a finite, nonnegative --timeout")
    deadline = time.monotonic() + args.timeout if args.timeout is not None else None
    root = Path(args.session).resolve()
    plan = _document(root, "plan.json", limit=8 << 20)
    if (not isinstance(plan, dict) or plan.get("task_source") != "benchmark"
            or plan.get("task") != qwen.TASK or plan.get("grading_job")):
        raise ValueError("Feedback requires a synchronous Qwen Image NPU benchmark")
    status = Namespace(**{**vars(args), "session_action": "status", "round_receipt": None})
    checked = False
    while True:
        state = snapshot(root, plan)
        if not state or state["schema_version"] != 1:
            raise ValueError("No active benchmark. Check the original round handle")
        pending = state.get("pending")
        current = pending or (state.get("rounds") or [{}])[-1]
        if (round_id(current) != attempt or current.get("kind") != "round"
                or current.get("async_round") or current.get("admission_failure")):
            raise ValueError("Feedback does not match the current synchronous attempt")
        # Avoid repeated status calls, profile replay or repeated guidance on bad evidence.
        if not pending or (not checked and _ready(root, pending)):
            checked = True
            receipt = session(status)
            observed = receipt.get("pending") or receipt.get("latest_observation") or {}
            if (round_id(observed) != attempt or receipt.get("state") != "active"
                    or receipt.get("blocked_action") or receipt.get("cleanup_unconfirmed")):
                raise ValueError("Status changed. Check the original round handle")
            view = present(status, receipt)
            if not receipt.get("pending"):
                return view, 0
            hint = view.get("agent_guidance", {})
            if (hint.get("attempt_id") == attempt
                    and hint.get("performance_analysis", {}).get("phase") == "provisional"
                    and (snapshot(root, plan) or {}).get("pending") == pending):
                return view, 0
        delay = 1.0 if deadline is None else min(1.0, deadline - time.monotonic())
        if delay <= 0:
            return {"attempt_id": attempt, "status": "timeout", "authoritative": False}, 124
        time.sleep(delay)


def _provisional(root, plan, pending, spec):
    """Only read the active attempt's performance outputs, never the accuracy workspace."""
    path = pending["path"]
    refs = plan["evaluation_settings"]["reference_files"]

    def baseline(name):
        key = "performance/" + name
        return _document(root, f"{path}/measurement/baseline/{key}", refs[key])

    def measured(name):
        return _document(root, f"{path}/measurement/ci/performance/{name}")

    return qwen.provisional_http(measured, spec, baseline)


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
        fresh = snapshot(root, plan)
        if not fresh or fresh.get("pending") != pending:
            return None
    result = latency_feedback(baseline, measurement["min_reduction_pct"], samples,
                              provisional=bool(pending))
    return {**result, "candidate_sha256": current["candidate_sha256"],
            "requests": measurement["requests"], "engine_source": "server_log_estimate"}
