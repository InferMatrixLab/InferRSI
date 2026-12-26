"""Advisory estimates for one evaluation. No locks, polling or settlement."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from statistics import median

from ...harness.records import agent_trace, service_io
from ...harness.records.artifact_primitives import digest
from ...harness.records.evidence import bounded_record_bytes
from ...harness.records.timing_clock import recorded_time

_ROUND = re.compile(r"rounds/round-[0-9]+/attempt-([0-9a-f]{32})")
ENDING = {"failed_early", "settling", "settled"}


def round_id(record: dict) -> str | None:
    path = record.get("path")
    match = _ROUND.fullmatch(path) if isinstance(path, str) else None
    if match and record.get("attempt_id", match[1]) == match[1]:
        return match[1]
    return None


def snapshot(root: Path, plan: dict) -> dict | None:
    """Read a bounded snapshot beside the validated CLI result, even under a round lock."""
    data, _ = bounded_record_bytes(root, "state.json", 8 << 20)
    state = json.loads(data) if data else None
    if (not isinstance(state, dict) or state.get("state") != "active"
            or state.get("cleanup_unconfirmed") or state.get("integrity_error")):
        return None
    if plan.get("schema_version") == 4:
        if state.get("schema_version") != 3 or state.get("plan_digest") != digest(plan):
            return None
    elif service_io.is_service_record(plan):
        if (state.get("schema_version") != 2 or not state.get("protocol_id")
                or (not state.get("stage_index")
                    and state["protocol_id"] != plan["evaluation_settings"]["protocol_id"])):
            return None
    elif state.get("schema_version") != 1 or state.get("plan_digest") != digest(plan):
        return None
    return state


def _durations(state: dict):
    service = state["schema_version"] == 2
    records = state["rounds" if state["schema_version"] == 1 else "attempts"]
    for record in reversed(records):
        if (record.get("kind") != "round" or not round_id(record)
                or any(record.get(k) != state.get(k)
                       for k in ("stage_id", "reference_epoch", "conditions"))
                or record.get("protocol_id", state.get("protocol_id")) != state.get("protocol_id")):
            continue
        execution = record.get("execution") or {}
        assessment = record.get("assessment") or {}
        seconds = execution.get("elapsed_seconds")
        if (execution.get("status") == assessment.get("status") == "completed"
                and assessment.get("verdict") in ("PASS", "FAIL")
                and assessment.get("quality_passed", not service) is True
                and not execution.get("quality_skipped")
                and service_io.positive_number(seconds)
                and seconds == record.get("elapsed_seconds")):
            yield record, seconds


def _trace_time(timestamp: float) -> datetime:
    return datetime.fromtimestamp(timestamp, timezone.utc)


def _elapsed(events: list[dict], attempt: str, pending: dict) -> float | None:
    matching = [e for e in events if e.get("attempt_id") == attempt]
    if any(e.get("stage") in ENDING for e in matching):
        return None
    if pending.get("async_round"):
        markers = [e for e in matching if e.get("stage") == "install_check"]
    else:
        markers = [e for e in matching if e["type"] == "evaluation_start"]
    if len(markers) != 1 or markers[0]["clock_id"] != agent_trace.clock_id():
        return None
    start = recorded_time(markers[0]["time"])
    now = _trace_time(time.time())
    if (service_io.positive_number(pending.get("started_at"))
            and _trace_time(pending["started_at"]) <= start <= now):
        return (now - start).total_seconds()
    return None


def _feedback_delays(records, events, pending):
    """Pair a single preview with the original round response on this clock."""
    clock = agent_trace.clock_id()
    for record, _ in records:
        attempt = round_id(record)
        matching = [e for e in events if e.get("attempt_id") == attempt]
        starts = [e for e in matching if e["type"] == "evaluation_start"]
        hints = [e for e in matching if e["type"] == "guidance"]
        early = [e for e in hints if e["action"] != "candidate_impact"
                 and "await_quality_before_adoption" in e["suggestions"]]
        ends = [e for e in hints if e["action"] == "round"]
        if (len(starts) != 1 or len(early) != 1 or len(ends) != 1
                or any(e["clock_id"] != clock for e in starts + early + ends)
                or not service_io.positive_number(record.get("started_at"))):
            continue
        start, preview, end = (recorded_time(e["time"]) for e in (starts[0], early[0], ends[0]))
        if (_trace_time(record["started_at"]) <= start <= preview < end
                and end <= _trace_time(pending["started_at"])):
            yield (end - preview).total_seconds()


def estimate(state: dict, events: list[dict], attempt: str | None, *, preview=False) -> dict:
    """Use recent comparable evaluator runtimes, never model latency or session budget."""
    samples = list(islice(_durations(state), 5))
    typical = median(seconds for _, seconds in samples) if samples else None
    elapsed = _elapsed(events, attempt, state["pending"]) if attempt else None
    result = {"sample_count": len(samples), "typical_seconds": typical,
              "elapsed_seconds": elapsed, "remaining_seconds": None}
    if len(samples) == 1:
        result["caution"] = "One sample only."
    if preview and elapsed is not None:
        delays = list(_feedback_delays(samples, events, state["pending"]))
        if delays:
            result.update(remaining_source="feedback_to_round_return",
                          remaining_seconds=median(delays), remaining_sample_count=len(delays),
                          remaining_range_seconds=[min(delays), max(delays)])
            if len(delays) == 1:
                result["caution"] = "One sample only."
            return result
        if typical is not None:
            result["remaining_source"] = "runtime_minus_elapsed"
    if typical is not None and elapsed is not None:
        if elapsed < typical:
            result["remaining_seconds"] = typical - elapsed
        else:
            result["past_estimate"] = True
    return result


def add_estimate(root: Path, plan: dict, receipt: dict, hint: dict) -> None:
    """A newer state or unreadable history must not invalidate other advice."""
    state = snapshot(root, plan)
    if not state:
        return
    events = []
    attempt = None
    pending = state.get("pending")
    preview = (hint.get("performance_analysis") or {}).get("phase") == "provisional"
    if hint.get("progress"):
        attempt = hint["attempt_id"]
        number = (receipt.get("pending") or receipt).get("round_number")
        if (not pending or not (pending.get("async_round") or preview)
                or pending.get("kind") != "round"
                or pending.get("round_number") != number or round_id(pending) != attempt):
            return
        events, invalid = agent_trace.read_events(root)
        if invalid:
            events = []
    else:
        rounds = state["rounds"]
        count = (len(rounds) if state["schema_version"] == 1
                 else sum(r["terminal"] for r in rounds))
        if (pending or receipt.get("completed_rounds") != count
                or any(receipt[k] != state.get(k) for k in
                       ("stage_id", "reference_epoch", "conditions") if k in receipt)):
            return
    window = estimate(state, events, attempt, preview=preview)
    hint["before_wait"]["evaluation_window"] = window
    hint["sources"].append("state.json")
    if window["elapsed_seconds"] is not None:
        hint["sources"].append(agent_trace.FILENAME)


def work_end(root: Path, plan: dict, event: dict) -> tuple[str, dict] | None:
    """Correlate one work item with the current attempt without taking the session lock."""
    state = snapshot(root, plan)
    pending = (state or {}).get("pending") or {}
    attempt = round_id(pending)
    if (not attempt or pending.get("kind") != "round" or pending.get("admission_failure")
            or event.get("attempt_id", attempt) != attempt
            or (pending.get("async_round") and "attempt_id" not in event)):
        return None
    events, invalid = agent_trace.read_events(root)
    pair = [e for e in events if e.get("span_id") == event["span_id"]]
    if (invalid or len(pair) != 2 or pair[1] != event or pair[0].get("kind") != "work"
            or event["clock_id"] != agent_trace.clock_id()
            or any(pair[0].get(k) != event.get(k) for k in ("work_id", "attempt_id", "clock_id"))):
        return None
    window = estimate(state, events, attempt)
    if window["elapsed_seconds"] is None:
        return None
    if ("attempt_id" not in event
            and recorded_time(pair[0]["time"]) < _trace_time(pending["started_at"])):
        return None
    return attempt, window
