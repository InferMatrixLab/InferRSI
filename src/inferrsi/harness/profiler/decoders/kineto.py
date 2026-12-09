"""kineto-summary-v1: a bounded report over complete events on one trace clock."""

from __future__ import annotations

import gzip
import hashlib
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

from ...records.profile_evidence import MAX_RAW_BYTES, DecoderVersion
from ...records.profile_timeline import iter_profile_events
from ..summary import ProfileSummary

# Format/output bounds, independent of any campaign acceptance threshold.
_TOP = 32
_MAX_SCOPES = 128
_MAX_DEPTH = 32
_MAX_LANES = 512
_SCOPE_CATS = {"user_annotation", "gpu_user_annotation", "nvtx"}
_RUNTIME_CATS = {"cuda_runtime", "cuda_driver", "hip_runtime", "runtime"}
_DEVICE_CATS = {"kernel", "gpu_memcpy", "gpu_memset", "communication"}
_HOST_CATS = {"cpu_op", "host_preparation"} | _RUNTIME_CATS
_KNOWN_CATS = _SCOPE_CATS | _HOST_CATS | _DEVICE_CATS


@dataclass(slots=True)
class _Span:
    start: float
    end: float
    name: str
    kind: str
    shape: tuple | None


def _label(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError("invalid trace label")
    label = str(value)
    if len(label) <= 200:
        return label
    digest = hashlib.sha256(label.encode("utf-8", errors="surrogatepass")).hexdigest()
    return label[:160] + "…" + digest[:24]


def _shapes(args):
    if "Input Dims" not in args:
        return None
    dims = args["Input Dims"]
    if not isinstance(dims, list) or len(dims) > 16:
        return None
    if not all(
        isinstance(shape, list)
        and len(shape) <= 16
        and all(type(d) is int and 0 <= d < 2**63 for d in shape)
        for shape in dims
    ):
        return None
    return tuple(tuple(shape) for shape in dims)


def _union(intervals):
    """Yield the disjoint union of intervals in trace time."""
    current = None
    for start, end in sorted(intervals):
        if current is None or start > current[1]:
            if current is not None:
                yield current
            current = start, end
        else:
            current = current[0], max(current[1], end)
    if current is not None:
        yield current


def _nested(spans, *, paths):
    """Compute lane-local self time. Crossing or coincident ranges have no unique tree."""
    result, stack = [], []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        while stack and stack[-1][0].end <= span.start:
            stack.pop()
        if stack:
            parent, _, parent_index = stack[-1]
            if span.end > parent.end or (span.start, span.end) == (parent.start, parent.end):
                return None
            result[parent_index][2] -= span.end - span.start
        if len(stack) >= _MAX_DEPTH:
            return None
        parent_path = stack[-1][1] if stack else ()
        path = parent_path + (span.name,) if paths else ()
        stack.append((span, path, len(result)))
        result.append([span, path, span.end - span.start])
    return result


def _device_activity(pid, device, spans, preparation):
    """Partition the observed device envelope; concurrent categories share an overlap bucket."""
    start = min(span.start for span in spans)
    end = max(span.end for span in spans)
    edges = [
        (t, span.kind, delta) for span in spans for t, delta in ((span.start, 1), (span.end, -1))
    ]
    if preparation is not None:
        for a, b in preparation:
            if a < end and b > start:
                edges.extend(((max(start, a), "prep", 1), (min(end, b), "prep", -1)))
    active, durations = Counter(), Counter()
    gaps, overlap = [], 0
    previous = start
    for t, changes in groupby(sorted(edges), key=lambda edge: edge[0]):
        kinds = [k for k in ("compute", "communication", "copy", "memset") if active[k]]
        kind = kinds[0] if len(kinds) == 1 else ("overlap" if kinds else "idle")
        if t > previous:
            durations[kind] += t - previous
            if kind == "idle":
                if gaps and gaps[-1][1] == previous:
                    gaps[-1][1] = t
                else:
                    gaps.append([previous, t])
                if active["prep"]:
                    overlap += t - previous
        for _, category, delta in changes:
            active[category] += delta
        previous = t
    longest = sorted(gaps, key=lambda gap: (gap[0] - gap[1], gap[0]))[:_TOP]
    return {
        "pid": pid,
        "device": device,
        "start_us": start,
        "end_us": end,
        "category_us": dict(sorted(durations.items())),
        "category_shares": {k: v / (end - start) for k, v in sorted(durations.items())},
        "idle_gap_count": len(gaps),
        "longest_idle_gaps_us": longest,
        "idle_with_host_preparation_us": overlap if preparation is not None else None,
    }


def _device_kind(cat, name):
    if cat == "gpu_memcpy":
        return "copy"
    if cat == "gpu_memset":
        return "memset"
    if cat == "communication" or "nccl" in name.lower() or "rccl" in name.lower():
        return "communication"
    return "compute"


def _scope_tree(scopes, invalid_scopes):
    scope_totals = {}
    for lane, spans in sorted(scopes.items()):
        tree = _nested(spans, paths=True)
        if tree is None:
            invalid_scopes = True
            continue
        for span, path, _ in tree:
            key = lane, path
            if key not in scope_totals and len(scope_totals) >= _MAX_SCOPES:
                invalid_scopes = True
                continue
            scope_totals[key] = scope_totals.get(key, 0) + (span.end - span.start)
    rows = [
        {"domain": domain, "pid": pid, "tid": tid, "path": list(path), "total_us": value}
        for ((domain, pid, tid), path), value in sorted(scope_totals.items())
    ]

    return rows, not invalid_scopes


def _rank_operators(operators, invalid_operators):
    totals, calls = Counter(), Counter()
    for (kind, _), spans in sorted(operators.items()):
        tree = _nested(spans, paths=False)
        if tree is None:
            invalid_operators = True
            continue
        for span, _, self_us in tree:
            key = kind, span.name, span.shape
            totals[key] += max(0, self_us)
            calls[key] += 1
    ranked = sorted(totals, key=lambda k: (-totals[k], k[0], k[1], k[2] is None, k[2] or ()))
    top = []
    for key in ranked[:_TOP]:
        kind, name, shape = key
        row = {"kind": kind, "name": name, "self_us": totals[key], "calls": calls[key]}
        if shape is not None:
            row["input_shapes"] = [list(dims) for dims in shape]
        top.append(row)

    return top, not invalid_operators, max(0, len(ranked) - _TOP)


def _host_lanes(host):
    host_rows = []
    for (pid, tid), intervals in sorted(host.items()):
        merged = list(_union(intervals))
        busy = sum(end - start for start, end in merged)
        host_rows.append(
            {
                "pid": pid,
                "tid": tid,
                "busy_us": busy,
                "busy_share": busy / (merged[-1][1] - merged[0][0]),
            }
        )
    return host_rows


def _read_events(events):
    scopes, operators = defaultdict(list), defaultdict(list)
    devices, host = defaultdict(list), defaultdict(list)
    preparation = []
    host_pids = set()
    counters = Counter()
    notes = set()
    lanes = set()
    invalid_scopes = invalid_operators = invalid_device = missing_bytes = False
    invalid_runtime = False
    ignored = incomplete = 0
    for e in events:
        if not isinstance(e, dict):
            raise ValueError("expected Chrome trace event objects")
        cat = e.get("cat")
        if not isinstance(cat, str) or cat not in _KNOWN_CATS:
            ignored += 1
            continue
        t, d = e.get("ts"), e.get("dur")
        if e.get("ph") != "X" or not (
            type(t) in (float, int)
            and type(d) in (float, int)
            and -1e18 < t < 1e18
            and 0 < d < 1e18
            and t + d > t
        ):
            incomplete += 1
            invalid_scopes |= cat in _SCOPE_CATS
            invalid_device |= cat in _DEVICE_CATS
            invalid_runtime |= cat in _RUNTIME_CATS
            invalid_operators |= cat == "cpu_op" or cat in _DEVICE_CATS
            continue
        if "pid" not in e or "tid" not in e:
            raise ValueError("duration event lacks a process or lane")
        lane = (_label(e["pid"]), _label(e["tid"]))
        lanes.add(lane)
        if len(lanes) > _MAX_LANES:
            raise ValueError("profile exceeds the lane limit")
        name = _label(e.get("name", "unnamed"))
        args = e.get("args")
        args = args if isinstance(args, dict) else {}
        span = _Span(t, t + d, name, cat, None)
        if cat in _SCOPE_CATS:
            domain = "device" if cat == "gpu_user_annotation" else "host"
            scopes[(domain, *lane)].append(span)
        if cat in _HOST_CATS or cat in {"user_annotation", "nvtx"}:
            host_pids.add(lane[0])
        if cat in _HOST_CATS:
            host[lane].append((t, t + d))
        if cat == "host_preparation" or (cat == "user_annotation" and name == "host_preparation"):
            preparation.append((lane[0], t, t + d))
        if cat == "cpu_op":
            span.shape = _shapes(args)
            if "Input Dims" in args and span.shape is None:
                notes.add("incomplete_input_shapes")
            operators["host", lane].append(span)
        if cat in _RUNTIME_CATS:
            counters.setdefault("kernel_launches", 0)
            counters.setdefault("synchronizations", 0)
            if "LaunchKernel" in name or "LaunchCooperativeKernel" in name:
                counters["kernel_launches"] += 1
            if "Synchronize" in name:
                counters["synchronizations"] += 1
        if cat in _DEVICE_CATS:
            device = _label(args.get("device", e["pid"]))
            span.kind = _device_kind(cat, name)
            if span.kind == "copy":
                size = args.get("bytes")
                if type(size) is int and 0 <= size < 2**63:
                    counters["copied_bytes"] += size
                else:
                    missing_bytes = True
            devices[lane[0], device].append(span)
            if len(devices) > _MAX_LANES:
                raise ValueError("profile exceeds the device limit")
            if cat == "kernel" or cat == "communication":
                operators["device", (device, *lane)].append(span)
    if not lanes:
        raise ValueError("trace has no supported complete duration events")

    if missing_bytes:
        counters.pop("copied_bytes", None)
        notes.add("incomplete_copy_sizes")
    if not devices:
        notes.add("no_device_activity")
    if invalid_device:
        notes.add("incomplete_device_activity")
        counters.pop("copied_bytes", None)
    if invalid_runtime:
        counters.pop("kernel_launches", None)
        counters.pop("synchronizations", None)
        notes.add("incomplete_runtime_activity")
    scope_rows, scope_ok = _scope_tree(scopes, invalid_scopes)
    top, operator_ok, omitted = _rank_operators(operators, invalid_operators)
    prep = None
    if len(host_pids) == 1 and preparation:
        prep = list(_union((a, b) for _, a, b in preparation))
    else:
        notes.add("host_preparation_alignment_unavailable")
    return {
        "decoder_version": DecoderVersion.KINETO_SUMMARY.value,
        "scopes": scope_rows,
        "operators": top,
        "devices": []
        if invalid_device
        else [
            _device_activity(pid, device, spans, prep)
            for (pid, device), spans in sorted(devices.items())
        ],
        "host_lanes": _host_lanes(host),
        "counters": dict(sorted(counters.items())),
        "coverage": {
            "clock": "single_trace_us",
            "ignored_events": ignored,
            "incomplete_events": incomplete,
            "lanes": [list(lane) for lane in sorted(lanes)],
            "scopes_complete": scope_ok,
            "operator_lanes_complete": operator_ok,
            "omitted_operator_groups": omitted,
            "notes": sorted(notes),
        },
    }


def summarize(raw: bytes) -> ProfileSummary:
    """Decode a single plain or gzip trace; all times are Chrome trace microseconds."""
    if not raw or len(raw) > MAX_RAW_BYTES:
        raise ValueError("empty or oversized raw profile")
    return trace_summary(raw)


COMPRESSED_PROFILE_ERRORS = (EOFError, gzip.BadGzipFile, zlib.error)


def iter_compressed_profile_events(raw, *, metadata):
    try:
        yield from iter_profile_events(raw, raw.startswith(b"\x1f\x8b"), metadata=metadata)
    except COMPRESSED_PROFILE_ERRORS as exc:
        raise ValueError("invalid compressed profile") from exc


def trace_summary(raw):
    metadata = {"distributedInfo": None}
    events = iter_compressed_profile_events(raw, metadata=metadata)
    summary = _read_events(events)
    info = metadata["distributedInfo"]
    rank = info.get("rank") if isinstance(info, dict) else None
    if rank is not None and (type(rank) is not int or rank < 0):
        raise ValueError("invalid distributed trace rank")
    summary["coverage"]["rank"] = rank
    return summary
