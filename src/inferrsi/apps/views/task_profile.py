"""Project one task-relative clock. Never infer intervals from point events."""

import math
from collections import Counter, defaultdict

GROUPS = ("Agent", "Harness", "Knowledge", "Experiment", "Other")
PHASES = ("startup", "warmup", "quality", "performance", "request", "shutdown", "other")
FIELDS = ("id", "parent", "group", "component", "label", "start_ms", "end_ms", "round", "kind")


def _clock(value):
    return type(value) in (float, int) and 0 <= value < 2**53 and math.isfinite(value)


def _text(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 160 and value.isprintable()


def _requests(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}
    return {"count": len(values), "max": values[-1], **{
        f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)
    }}


def _window(spans, name, start, end):
    # Half-open intervals. Count each component once per time slice, even with
    # simultaneous calls. A parent has no self time while any child is active.
    events = defaultdict(list)
    events[start], events[end] = [], []
    lanes = {}
    durations = defaultdict(list)
    for span in spans:
        key = (span["group"], span["component"])
        lane = lanes.setdefault(key, {"group": key[0], "component": key[1], "count": 0,
                                      "active_ms": 0, "self_ms": 0})
        lane["count"] += 1
        events[span["start_ms"]].append((True, span))
        events[span["end_ms"]].append((False, span))
        if span["kind"] == "request":
            latency = span["end_ms"] - span["start_ms"]
            durations[span["phase"]].append(latency)
            durations["all"].append(latency)
    active = {}
    allocation, groups, phases, phase_self = Counter(), Counter(), Counter(), Counter()
    stages = Counter()
    previous = start
    for now in sorted(events):
        dt = now - previous
        if dt and active:
            parents = {s["parent"] for s in active.values()}
            leaves = [s for key, s in active.items() if key not in parents]
            allocation[leaves[0]["group"] if len(leaves) == 1 else "overlap"] += dt
            # Collapse calls within one experiment for stage attribution. Keep
            # independent branches outside that experiment as concurrent work.
            stage_owners = {s.get("_stage_root", s["id"]) for s in leaves}
            stage = (active[next(iter(stage_owners))]["group"]
                     if len(stage_owners) == 1 else "overlap")
            stages[stage] += dt
            for field, target in (("group", groups), ("kind", phases)):
                for key in {s[field] for s in active.values()}:
                    target[key] += dt
            for key in {s["kind"] for s in leaves}:
                phase_self[key] += dt
            for items, metric in ((active.values(), "active_ms"), (leaves, "self_ms")):
                for key in {(s["group"], s["component"]) for s in items}:
                    lanes[key][metric] += dt
        elif dt:
            allocation["unknown"] += dt
            stages["unknown"] += dt
        for opening, span in events[now]:
            if opening:
                active[span["id"]] = span
            else:
                del active[span["id"]]
        previous = now
    return {"round": name, "start_ms": start, "end_ms": end,
            "allocation_ms": dict(allocation), "stage_ms": dict(stages), "groups_ms": dict(groups),
            "phase_ms": dict(phases), "phase_self_ms": dict(phase_self),
            "lanes": list(lanes.values()),
            "requests": {k: _requests(durations[k]) for k in
                         ("all", *[k for k in PHASES if k != "request"])}}


def project(doc):
    """Validate one time base and keep only the fields needed for local inspection."""
    if (not isinstance(doc, dict) or doc.get("source") not in ("measured", "simulated")
            or not _text(doc.get("task_id")) or not _text(doc.get("label"))
            or not _clock(doc.get("duration_ms")) or doc["duration_ms"] <= 0
            or not isinstance(doc.get("spans"), list) or len(doc["spans"]) > 5000):
        raise ValueError("Invalid task profile header")
    total = doc["duration_ms"]
    index = {}
    for raw in doc["spans"]:
        if not isinstance(raw, dict) or not all(k in raw for k in FIELDS):
            raise ValueError("Incomplete span")
        s = {k: raw[k] for k in FIELDS}
        if (not all(_text(s[k]) for k in ("id", "component", "label", "round"))
                or s["id"] in index or s["group"] not in GROUPS or s["kind"] not in PHASES
                or (s["parent"] is not None and not _text(s["parent"]))
                or not _clock(s["start_ms"]) or not _clock(s["end_ms"])
                or not s["start_ms"] < s["end_ms"] <= total):
            raise ValueError("Invalid or duplicate span")
        for k in ("request_id", "arm", "attribution", "lane", "api"):
            if _text(raw.get(k)):
                s[k] = raw[k]
        if _clock(raw.get("transport_ms")) and raw["transport_ms"] <= s["end_ms"] - s["start_ms"]:
            s["transport_ms"] = raw["transport_ms"]
        index[s["id"]] = s
    rounds = defaultdict(list)
    spans = sorted(index.values(), key=lambda s: (s["start_ms"], -s["end_ms"]))
    for s in spans:
        p, seen, phase = s["parent"], {s["id"]}, "other"
        while p is not None:
            if p in seen or p not in index or len(seen) > 64:
                raise ValueError("Unknown or cyclic span ancestry")
            seen.add(p)
            ancestor = index[p]
            if (ancestor["round"] != s["round"] or ancestor["start_ms"] > s["start_ms"]
                    or ancestor["end_ms"] < s["end_ms"]):
                raise ValueError("Child outside parent or round")
            if ancestor["group"] == "Experiment":
                s["_stage_root"] = p
            if s["kind"] == ancestor["kind"] == "request":
                raise ValueError("A request must not be counted inside another request")
            if phase == "other" and ancestor["kind"] not in ("other", "request"):
                phase = ancestor["kind"]
            p = ancestor["parent"]
        if s["kind"] == "request":
            s["phase"] = phase
        rounds[s["round"]].append(s)
    if len(rounds) > 128:
        raise ValueError("Too many rounds")
    windows = [_window(spans, None, 0, total)]
    for name, group in rounds.items():
        windows.append(_window(group, name, group[0]["start_ms"], max(s["end_ms"] for s in group)))
    for s in spans:
        s.pop("_stage_root", None)
    return {**{k: doc[k] for k in ("task_id", "label", "source", "duration_ms")},
            "allowed_use": "review_only", "eligible_for_evolver": False,
            "spans": spans, "windows": windows}


MAX_OPERATIONS = 256
_ACTIONS = frozenset({
    "start", "baseline", "diagnose", "find", "read", "round", "final", "recover",
    "exclude-mechanism", "resume", "profile", "refresh-references", "screen-candidates",
    "assist", "indexer-ticket",
})
_GAPS = {
    "invalid_history": "历史记录无效，已重置",
    "clock_discontinuity": "计时区间不连续，已重置",
    "history_limit": "早期记录已省略",
}


def _valid_operation(action, start_ns, end_ns):
    return (type(action) is str and action in _ACTIONS
            and type(start_ns) is int and type(end_ns) is int
            and 0 <= start_ns < end_ns < 2**63)


def _history(history):
    if history is None:
        return [], None
    if (not isinstance(history, dict) or history.keys() != {"operations", "gap"}
            or not isinstance(history["operations"], list)
            or not history["operations"]
            or not (history["gap"] is None
                    or type(history["gap"]) is str and history["gap"] in _GAPS)):
        return [], "invalid_history"
    if len(history["operations"]) > MAX_OPERATIONS:
        return [], "history_limit"
    checked = []
    for row in history["operations"]:
        if (not isinstance(row, dict) or row.keys() != {"action", "start_ns", "end_ns"}
                or not _valid_operation(**row)):
            return [], "invalid_history"
        if checked and row["start_ns"] < checked[-1]["end_ns"]:
            return [], "clock_discontinuity"
        checked.append(dict(row))
    return checked, history["gap"]


def validate_history(history):
    """Reject a damaged receipt instead of silently resetting an existing history."""
    rows, _ = _history(history)
    if not rows:
        raise ValueError("Invalid command history")


def append_operation(history: dict | None, *, action: str, start_ns: int, end_ns: int) -> dict:
    """Build a command profile for callers that also need the spans."""
    updated = append_history(history, action=action, start_ns=start_ns, end_ns=end_ns)
    return _command_profile(updated["operations"], updated["gap"])


def append_history(history: dict | None, *, action: str, start_ns: int, end_ns: int) -> dict:
    """Append one completed CLI action on the same host's monotonic clock.

    Retain only the returned history for the next process. The caller serializes
    updates and starts fresh on a known clock change. Gaps between commands are
    unobserved. This measures neither subcomponents nor individual requests.
    """
    if not _valid_operation(action, start_ns, end_ns):
        raise ValueError("Invalid CLI action or timing interval")
    rows, gap = _history(history)
    if rows and start_ns < rows[-1]["end_ns"]:
        rows, gap = [], "clock_discontinuity"
    if len(rows) == MAX_OPERATIONS:
        rows, gap = rows[1:], "history_limit"
    current = {"action": action, "start_ns": start_ns, "end_ns": end_ns}
    rows.append(current)
    return _representable_history(rows, gap)


def retained_commands(history):
    """Re-project an intact command history without adding another observation."""
    rows, gap = _history(history)
    if not rows:
        return None
    checked = _representable_history(rows, gap)
    return project(_command_profile(checked["operations"], checked["gap"]))


def _representable_history(rows, gap):
    origin = rows[0]["start_ns"]
    # Never round a narrow, far-away interval into an invented duration.
    if any((r["start_ns"] - origin) / 1e6 >= (r["end_ns"] - origin) / 1e6 for r in rows):
        rows, gap = [rows[-1]], "clock_discontinuity"
    return {"operations": rows, "gap": gap}


def _command_profile(rows, gap):
    origin = rows[0]["start_ns"]
    spans = [{
        "id": f"command-{i}", "parent": None, "round": "会话", "group": "Other",
        "component": row["action"], "label": f"CLI · {row['action']}", "kind": "other",
        "attribution": "cli_action", "start_ms": (row["start_ns"] - origin) / 1e6,
        "end_ms": (row["end_ns"] - origin) / 1e6,
    } for i, row in enumerate(rows, 1)]
    return {
        "task_id": "session-commands", "source": "measured",
        "label": "会话命令 · " + (_GAPS[gap] if gap else "仅记录命令执行区间"),
        "duration_ms": spans[-1]["end_ms"], "spans": spans,
        "allowed_use": "review_only", "eligible_for_evolver": False,
        "history": {"operations": rows, "gap": gap},
    }
