"""Read-only wall-clock overlap of recorded agent spans and session measurements."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inferrsi.harness.records.agent_trace import BOX_STAGES, read_events
from inferrsi.harness.records.evidence import bounded_record_bytes
from inferrsi.harness.records.timing_clock import recorded_time

# Bound detailed output even when many work items overlap. Totals remain complete.
_DETAIL_ID_BUDGET = 8192
_ATTEMPT = re.compile(
    r"(?:rounds/round-[0-9]+|references/epoch-[0-9]+|baseline|final)/attempt-([0-9a-f]{32})"
)
_MEASURE = re.compile(
    r"(?:parent-)?(?:measure(?:-[0-9]+)?|measurement-[0-9]+-(?:baseline|candidate))"
)


def _document(root, path, limit=2 << 20):
    raw, _ = bounded_record_bytes(root, path, limit)
    try:
        value = json.loads(raw) if raw else None
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _time(value):
    if type(value) in (int, float):
        return datetime.fromtimestamp(value, timezone.utc)
    return recorded_time(value)


def _window(source, start, end, status):
    try:
        a, b = _time(start), _time(end)
    except (OSError, OverflowError, ValueError):
        return None
    if a >= b:
        return None
    return {
        "source": source, "start": a.isoformat(), "end": b.isoformat(),
        "status": status if status in ("completed", "passed", "failed", "timeout",
                                       "timed_out", "cancelled", "interrupted") else "unknown",
    }


def _launch(root, path, stage, execution):
    source = f"{path}/execution/launch-{stage}.json"
    receipt = _document(root, source, 16 << 10)
    pid = receipt.get("pid")
    if (receipt.get("schema_version") == 1 and receipt.get("state") == "ended"
            and receipt.get("stage") == f"launch-{stage}" and receipt.get("spawned") is True
            and type(pid) is int and pid > 0 and pid == execution.get("pid", pid)):
        return _window(source, receipt.get("started_at"), receipt.get("ended_at"),
                       receipt.get("status"))
    return None


def _attempt_windows(root, attempt, path, locator, ordinary):
    execution = attempt.get("execution")
    execution = execution if isinstance(execution, dict) else {}
    steps = execution.get("steps")
    if isinstance(steps, list):
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or not _MEASURE.fullmatch(str(step.get("id"))):
                continue
            source = f"state.json#{locator}/execution/steps/{index}"
            window = _window(source, step.get("started_at"), step.get("ended_at"),
                             step.get("status"))
            # Ordinary project steps retain the process clock in the launch receipt.
            if not window and step["id"].removeprefix("parent-").startswith("measurement-"):
                window = _launch(root, path, step["id"], step)
            if window:
                yield window
    elif ordinary:
        window = _launch(root, path, "task", execution)
        if window:
            yield window


def _box_windows(events, attempt, issues):
    """Do not extrapolate an install-to-settled interval from a progress snapshot."""
    attempt_id = attempt["attempt_id"]
    markers = [e for e in events if e["type"] == "box_stage" and e["attempt_id"] == attempt_id]
    names = [e["stage"] for e in markers]
    # Legacy workers emitted no links, or started linking after the first
    # progress update. Never fall back to legacy semantics mid-chain.
    links = [e.get("previous_stage") for e in markers]
    if (not names or names[0] != "install_check" or names[-2:] != ["settling", "settled"]
            or len({e["clock_id"] for e in markers}) != 1
            or len(names) != len(set(names))
            or (any(links) and links not in ([None, *names[:-1]], [None, None, *names[1:-1]]))
            or names != sorted(names, key=BOX_STAGES.index)):
        issues["incomplete_box"] += 1
        return []
    rows = []
    for start, end in zip(markers, markers[1:]):
        stage = start["stage"]
        window = _window("agent_trace.jsonl#" + start["event_id"],
                         start["time"], end["time"], "completed")
        if window is not None:
            rows.append({**window, "stage": stage, "scope": "box"})
    return rows


def _experiments(root, events, issues):
    # Read only attempts owned by state.json. Never glob stale runs or infer a
    # window from admission time, a deadline, elapsed_seconds or a file mtime.
    state = _document(root, "state.json", 64 << 20)
    if not state:
        issues["state_unavailable"] += 1
        return []
    records = {}
    for name in ("attempts", "rounds", "final_attempts"):
        rows = state.get(name)
        if isinstance(rows, list):
            records.update({f"/{name}/{i}": row for i, row in enumerate(rows)})
    records.update({f"/{k}": state.get(k) for k in ("final", "pending")})
    seen, windows = set(), []
    for locator, attempt in records.items():
        if not isinstance(attempt, dict):
            continue
        path = attempt.get("path")
        match = _ATTEMPT.fullmatch(path) if isinstance(path, str) else None
        if not match or attempt.get("attempt_id", match[1]) != match[1]:
            if attempt.get("kind") in ("baseline", "round", "refresh", "final"):
                issues["invalid_attempt"] += 1
            continue
        if path in seen:
            continue
        seen.add(path)
        ordinary = state.get("schema_version") == 1
        if attempt.get("async_round") is True:
            if attempt.get("attempt_id") != match[1] or locator == "/pending":
                issues["incomplete_box"] += 1
                continue
            found = _box_windows(events, attempt, issues)
        else:
            found = list(_attempt_windows(root, attempt, path, locator, ordinary))
            for window in found:
                window["scope"] = "process" if ordinary else "measurement"
        if not found:
            issues["attempts_without_window"] += 1
        windows.extend({"attempt_id": match[1], **window} for window in found)
    return windows


def _pairs(events, family, key, issues):
    """Pair unique endpoints only. Retain failed calls and visible incomplete starts."""
    groups = defaultdict(list)
    decisions = {}
    for event in events:
        if event["type"] == "decision":
            decisions[event["work_id"]] = event
        elif event["type"] in (family + "_start", family + "_end"):
            item = dict(event)
            if event["type"] == "span_start":
                decision = decisions.get(event["work_id"], {})
                item.update(task=decision.get("task", "unassigned"), action=decision.get("action"))
            groups[event[key]].append(item)
    for group in groups.values():
        starts = [e for e in group if e["type"] == family + "_start"]
        ends = [e for e in group if e["type"] == family + "_end"]
        if len(starts) != 1:
            issues["unpaired_" + family] += 1
            continue
        first = starts[0]
        row = {k: v for k, v in first.items() if k not in ("type", "time", "schema_version")}
        row.update(start=first["time"], end=None, status="incomplete")
        if row.get("kind") == "work" and row["action"] in ("wait", "skip"):
            row["excluded_reason"] = "decision_conflict"
            issues["decision_conflict"] += 1
        if (len(ends) == 1 and recorded_time(first["time"]) <= recorded_time(ends[0]["time"])
                and all(first.get(k) == ends[0].get(k)
                        for k in ("command", "work_id", "clock_id", "attempt_id"))):
            last = ends[0]
            row.update(end=last["time"], status=last["status"], end_event_id=last["event_id"])
            if family == "cli":
                row["exit_code"] = last["exit_code"]
        else:
            issues["unpaired_" + family] += 1
        yield row


def _segments(intervals, identifiers=None):
    """Partition half-open intervals into disjoint pieces with stable active labels."""
    edges = defaultdict(Counter)
    for start, end, label in intervals:
        edges[start][label] += 1
        edges[end][label] -= 1
    previous, active = None, Counter()
    for point in sorted(edges):
        if active:
            yield previous, point, active
        # Update only changed keys. Keep high-cardinality IDs out of the set
        # of aggregate labels visited on every segment.
        for label, delta in edges[point].items():
            counts = active
            if identifiers is not None and isinstance(label, tuple):
                category, label = label
                counts = identifiers[category]
            counts[label] += delta
            if not counts[label]:
                del counts[label]
        previous = point


def _observations(spans, calls):
    # The main actor is unique. A waiting parent must not mask delegated work.
    # Subagents are distinguished by work item, as are CLI calls without actors.
    by_item = defaultdict(list)
    for row in spans + calls:
        if not row["end"] or row.get("excluded_reason"):
            continue
        start, end = recorded_time(row["start"]), recorded_time(row["end"])
        if "command" in row:
            if row["command"] in ("find", "read", "benchmarks session knowledge-read"):
                continue
            kind = "control"
        else:
            kind = row["kind"]
        if kind == "work":
            by_item[row["work_id"]].append((start, end, (row["actor"], row["task"])))
        else:
            yield start, end, kind
            if row.get("actor") == "main":
                yield start, end, "main_pause"
            elif row.get("work_id"):
                by_item[row["work_id"]].append((start, end, row.get("actor", "blocked")))

    for work_id, intervals in by_item.items():
        for start, end, labels in _segments(intervals):
            if "blocked" in labels:
                continue
            for label in labels:
                if not isinstance(label, tuple) or label[0] in labels:
                    continue
                yield start, end, (*label, work_id)


def _append_detail(rows, start, end, attempts, main, delegated):
    work_ids = sorted(main.keys() | delegated.keys())
    attempt_ids = sorted(attempts)
    last = rows[-1] if rows else None
    if (last and last["end"] == start.isoformat() and last["work_ids"] == work_ids
            and last["attempt_ids"] == attempt_ids):
        last["end"] = end.isoformat()
        last["seconds"] = (end - recorded_time(last["start"])).total_seconds()
    else:
        rows.append({
            "start": start.isoformat(), "end": end.isoformat(),
            "seconds": (end - start).total_seconds(),
            "attempt_ids": attempt_ids, "work_ids": work_ids,
        })


def _overlap(experiments, spans, calls, issues):
    intervals = []
    for start, end, label in _observations(spans, calls):
        if isinstance(label, tuple):
            actor, task, work_id = label
            intervals.append((start, end, (actor, work_id)))
            label = actor + ":" + task
        intervals.append((start, end, label))
    for window in experiments:
        start, end = recorded_time(window["start"]), recorded_time(window["end"])
        intervals.append((start, end, "experiment"))
        intervals.append((start, end, ("attempt", window["attempt_id"])))

    totals, identifiers = Counter(), defaultdict(Counter)
    details, budget = [], _DETAIL_ID_BUDGET
    for start, end, labels in _segments(intervals, identifiers):
        active = set(labels).intersection(("experiment", "wait", "control"))
        for label in labels:
            actor, sep, task = label.partition(":")
            if sep and not (actor == "main" and "main_pause" in labels):
                active.update(("work", "actor:" + actor, "task:" + task))
        seconds = (end - start).total_seconds()
        for label in ("work", "wait", "control"):
            if label in active:
                totals["all_" + label] += seconds
        if "experiment" not in active:
            continue
        for label in active:
            totals[label] += seconds
        if "work" in active:
            main = {} if "main_pause" in labels else identifiers["main"]
            attempts, delegated = identifiers["attempt"], identifiers["subagent"]
            budget -= len(attempts) + len(main) + len(delegated)
            if budget >= 0:
                _append_detail(details, start, end, attempts, main, delegated)
            else:
                issues["overlap_segments_omitted"] += 1
        else:
            label = "wait_only" if "wait" in active else (
                "control_only" if "control" in active else "unobserved"
            )
            totals[label] += seconds

    measured = totals.get("experiment")
    comparable = measured and totals.get("all_work")

    def breakdown(prefix):
        return {k[len(prefix):]: totals[k] for k in sorted(totals) if k.startswith(prefix)}

    return {
        "experiment_seconds": measured, "work_seconds": totals.get("all_work"),
        "work_overlap_seconds": totals["work"] if comparable else None,
        "work_overlap_fraction": totals["work"] / measured if comparable else None,
        "by_actor_seconds": breakdown("actor:"), "by_task_seconds": breakdown("task:"),
        "wait_overlap_seconds": totals["wait"] if measured and totals["all_wait"] else None,
        "wait_only_seconds": totals["wait_only"] if measured and totals["all_wait"] else None,
        "control_only_seconds": (
            totals["control_only"] if measured and totals["all_control"] else None
        ),
        "unobserved_seconds": totals["unobserved"] if measured else None,
    }, details


def _delegations(decisions, spans, artifacts, reviews, windows):
    """Keep a request, observed helper work and owner-reported reuse distinct."""
    counts = Counter(d["work_id"] for d in decisions)
    unique = {d["work_id"]: d for d in decisions
              if d["action"] == "delegate" and counts[d["work_id"]] == 1}
    observed = Counter(s["work_id"] for s in spans
                       if s["actor"] == "subagent" and s["kind"] == "work"
                       and s["action"] == "delegate" and s["end"] and not s.get("excluded_reason"))
    outcomes = defaultdict(Counter)
    for item in artifacts:
        work = item["work_id"]
        decision = unique.get(work)
        if (decision and decision["clock_id"] == item["clock_id"]
                and recorded_time(decision["time"]) <= recorded_time(item["time"])):
            outcomes[work][item["outcome"]] += 1
    latest = {}
    for review in reviews:
        work = review["work_id"]
        decision = unique.get(work)
        if (decision and decision["task"] == "candidate"
                and decision["clock_id"] == review["clock_id"]
                and recorded_time(decision["time"]) <= recorded_time(review["time"])):
            if work not in latest or recorded_time(review["time"]) > recorded_time(latest[work]):
                latest[work] = review["time"]
    rows = []
    for work, decision in unique.items():
        row = {"work_id": work, "task": decision["task"], "observed_spans": observed[work],
               "accepted": outcomes[work]["accepted"], "discarded": outcomes[work]["discarded"]}
        if work in latest:
            when = recorded_time(latest[work])
            row["reviewed_at"] = latest[work]
            row["reviewed_during_evaluation"] = any(
                recorded_time(w["start"]) <= when < recorded_time(w["end"]) for w in windows
            ) if windows else None
        rows.append(row)
    return rows


def agent_trace_report(session_dir: Path) -> dict[str, Any]:
    """Summarize a saved trace without running, mutating or assessing the session."""
    events, invalid = read_events(session_dir)
    issues = Counter()
    if invalid:
        issues["invalid_event_files"] = invalid
    decisions = [e for e in events if e["type"] == "decision"]
    artifacts = [e for e in events if e["type"] == "artifact"]
    calls = list(_pairs(events, "cli", "call_id", issues))
    spans = list(_pairs(events, "span", "span_id", issues))
    experiments = _experiments(session_dir, events, issues)
    domains = {event["clock_id"] for event in events}
    if len(domains) > 1:
        issues["clock_conflict"] += 1
        for row in spans:
            row["excluded_reason"] = "clock_conflict"
    by_attempt = defaultdict(list)
    for window in experiments:
        by_attempt[window["attempt_id"]].append(window)
    for row in spans:
        if not row.get("attempt_id") or not row["end"]:
            continue
        # Explicitly bound work cannot be reassigned to another attempt.
        bound = by_attempt[row["attempt_id"]]
        if not bound or any(other != row["attempt_id"] and any(
            recorded_time(w["start"]) < recorded_time(row["end"])
            and recorded_time(w["end"]) > recorded_time(row["start"]) for w in windows
        ) for other, windows in by_attempt.items()):
            row["excluded_reason"] = "attempt_conflict"
            issues["attempt_conflict"] += 1
    scopes = sorted({w["scope"] for w in experiments})
    by_scope = {}
    intervals = []
    for scope in scopes:
        windows = [w for w in experiments if w["scope"] == scope]
        by_scope[scope], detail = _overlap(windows, spans, calls, issues)
        intervals.extend(dict(row, scope=scope) for row in detail)
    overlap = (by_scope[scopes[0]] if len(scopes) == 1
               else _overlap([], spans, calls, issues)[0])
    for window in experiments:
        if window["scope"] != "box":
            continue
        t0, t1 = recorded_time(window["start"]), recorded_time(window["end"])
        window["seconds"] = (t1 - t0).total_seconds()
        window["work_overlap_seconds"] = None
        if by_scope["box"]["work_seconds"] and not issues["overlap_segments_omitted"]:
            window["work_overlap_seconds"] = sum(max(0.0, (
                min(t1, recorded_time(row["end"])) - max(t0, recorded_time(row["start"]))
            ).total_seconds()) for row in intervals if row["scope"] == "box")

    return {
        "schema_version": 1,
        "guidance": [e for e in events if e["type"] == "guidance"],
        "overlap_by_scope": by_scope,
        "decisions": decisions,
        "decision_counts": dict(Counter(e["action"] for e in decisions)),
        "artifacts": artifacts,
        "delegations": _delegations(
            decisions, spans, artifacts, [e for e in events if e["type"] == "draft_review"],
            experiments if len(domains) == 1 else [],
        ),
        "calls": calls, "call_counts": dict(Counter(c["command"] for c in calls)),
        "spans": spans, "experiments": experiments, "issues": dict(issues),
        "overlap": overlap, "overlap_intervals": intervals,
        "limitations": [
            "Wall clocks must agree. Launch receipts cover processes, steps cover measurement "
            "calls, and async Box stages run from install/check through settlement.",
            "Only paired work spans count. Work conflicting with a preceding wait or skip "
            "decision is excluded. Decisions, CLI calls and artifacts alone do not prove work.",
            "A waiting parent may overlap delegated work. Exclusive coverage counts work "
            "first, then wait, then control. Control can include blocking commands. "
            "Unknown time is not evidence of idleness. Automatic observations can be lost. "
            "Box windows with detected gaps are excluded. Events never written cannot be counted.",
            "Task and actor totals can overlap. The overall union counts each instant once. "
            "Overlap cannot establish device utilization, time saved or a performance gain.",
        ],
    }
