"""Read one reviewed task-relative clock. Never infer intervals from point events."""
import math
from collections import Counter, defaultdict

from .evidence_archives import parse_json
from .optimization_records import regular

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


def read_profile(path):
    with regular(path).open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Profile exceeds 4 MiB")
    return project(parse_json(raw))
