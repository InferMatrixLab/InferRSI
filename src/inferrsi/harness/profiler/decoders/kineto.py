"""kineto-summary-v1: a bounded report over complete events on one trace clock."""

from __future__ import annotations

import gzip
import hashlib
import heapq
import itertools
import zlib
from collections import Counter, defaultdict
from operator import itemgetter

from ...records.profile_evidence import MAX_RAW_BYTES, DecoderVersion
from ...records.profile_timeline import _iter_profile_event_batches
from ..summary import ProfileSummary

# Format/output bounds, independent of any campaign acceptance threshold.
_TOP = 32
_MAX_SCOPES = 128
_MAX_DEPTH = 32
_MAX_LANES = 512
_MAX_DIM = 1 << 63
_MISSING = object()
_SHAPE_INVALID = object()
_SCOPE_CATS = frozenset({"user_annotation", "gpu_user_annotation", "nvtx"})
_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime", "runtime"})
_DEVICE_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset", "communication"})
_HOST_CATS = frozenset({"cpu_op", "host_preparation"}) | _RUNTIME_CATS
_KNOWN_CATS = _SCOPE_CATS | _HOST_CATS | _DEVICE_CATS


def _label(value):
    if type(value) is str:
        if len(value) <= 200:
            return value
        digest = hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()
        return value[:160] + "…" + digest[:24]
    if type(value) is int:
        label = str(value)
        if len(label) <= 200:
            return label
        digest = hashlib.sha256(label.encode("utf-8", errors="surrogatepass")).hexdigest()
        return label[:160] + "…" + digest[:24]
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError("invalid trace label")
    label = str(value)
    if len(label) <= 200:
        return label
    digest = hashlib.sha256(label.encode("utf-8", errors="surrogatepass")).hexdigest()
    return label[:160] + "…" + digest[:24]


def _shapes_value(dims):
    if (type(dims) is not list and not isinstance(dims, list)) or len(dims) > 16:
        return None
    out = []
    out_append = out.append
    max_dim = _MAX_DIM
    for shape in dims:
        if (type(shape) is not list and not isinstance(shape, list)) or len(shape) > 16:
            return None
        for d in shape:
            if type(d) is not int or d < 0 or d >= max_dim:
                return None
        out_append(tuple(shape))
    return tuple(out)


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


_EDGE_CODES = ((3, 2), (1, 0), (5, 4), (7, 6))


def _device_activity(pid, device, spans, preparation):
    """Partition the observed device envelope; concurrent categories share an overlap bucket."""
    heappush = heapq.heappush
    heapreplace = heapq.heapreplace
    if preparation is None:
        ordered = spans
        if len(spans) > 1:
            prev_e = spans[0][1]
            for idx in range(1, len(spans)):
                s_s = spans[idx][0]
                if s_s < prev_e or (s_s == prev_e and type(s_s) is not type(prev_e)):
                    ordered = sorted(spans)
                    break
                prev_e = spans[idx][1]
        start, prev_end, first_kind = ordered[0]
        d_comp = d_comm = d_copy = d_mem = d_idle = 0
        dt0 = prev_end - start
        if first_kind == 0:
            d_comp = dt0
        elif first_kind == 1:
            d_comm = dt0
        elif first_kind == 2:
            d_copy = dt0
        else:
            d_mem = dt0
        gap_count = 0
        top_gaps = []
        disjoint = True
        for idx in range(1, len(ordered)):
            s_start, s_end, kind_code = ordered[idx]
            if s_start < prev_end or (s_start == prev_end and type(s_start) is not type(prev_end)):
                disjoint = False
                break
            if s_start > prev_end:
                gap_dur = s_start - prev_end
                d_idle += gap_dur
                gap_count += 1
                item = (gap_dur, -prev_end, prev_end, s_start)
                if len(top_gaps) < _TOP:
                    heappush(top_gaps, item)
                elif item > top_gaps[0]:
                    heapreplace(top_gaps, item)
            dt = s_end - s_start
            if kind_code == 0:
                d_comp += dt
            elif kind_code == 1:
                d_comm += dt
            elif kind_code == 2:
                d_copy += dt
            else:
                d_mem += dt
            prev_end = s_end
        if disjoint:
            durations = {}
            if d_comm:
                durations["communication"] = d_comm
            if d_comp:
                durations["compute"] = d_comp
            if d_copy:
                durations["copy"] = d_copy
            if d_idle:
                durations["idle"] = d_idle
            if d_mem:
                durations["memset"] = d_mem
            span_us = prev_end - start
            longest = sorted(
                ([g_start, g_end] for _, _, g_start, g_end in top_gaps),
                key=lambda gap: (gap[0] - gap[1], gap[0]),
            )
            return {
                "pid": pid,
                "device": device,
                "start_us": start,
                "end_us": prev_end,
                "category_us": durations,
                "category_shares": {k: v / span_us for k, v in durations.items()},
                "idle_gap_count": gap_count,
                "longest_idle_gaps_us": longest,
                "idle_with_host_preparation_us": None,
            }

    start = spans[0][0]
    end = spans[0][1]
    edges = []
    edges_append = edges.append
    edge_codes = _EDGE_CODES
    for s_start, s_end, kind_code in spans:
        if s_start < start:
            start = s_start
        if s_end > end:
            end = s_end
        sc, ec = edge_codes[kind_code]
        edges_append((s_start, sc))
        edges_append((s_end, ec))
    if preparation is not None:
        for a, b in preparation:
            if a < end and b > start:
                edges_append((start if a < start else a, 9))
                edges_append((end if b > end else b, 8))
    edges.sort()

    c0 = c1 = c2 = c3 = c4 = 0
    mask = 0
    d_comp = d_comm = d_copy = d_mem = d_ovlp = d_idle = 0
    overlap = 0
    gap_count = 0
    gap_start = None
    gap_end = None
    top_gaps = []

    previous = start
    n_edges = len(edges)
    idx = 0
    while idx < n_edges:
        t = edges[idx][0]
        if t > previous:
            dt = t - previous
            if mask == 0:
                d_idle += dt
                if gap_start is not None and gap_end == previous:
                    gap_end = t
                else:
                    if gap_start is not None:
                        gap_count += 1
                        item = (gap_end - gap_start, -gap_start, gap_start, gap_end)
                        if len(top_gaps) < _TOP:
                            heappush(top_gaps, item)
                        elif item > top_gaps[0]:
                            heapreplace(top_gaps, item)
                    gap_start = previous
                    gap_end = t
                if c4:
                    overlap += dt
            elif mask == 1:
                d_comp += dt
            elif mask == 2:
                d_comm += dt
            elif mask == 4:
                d_copy += dt
            elif mask == 8:
                d_mem += dt
            else:
                d_ovlp += dt
        while idx < n_edges and edges[idx][0] == t:
            code = edges[idx][1]
            if code == 3:
                c0 += 1
                mask |= 1
            elif code == 2:
                c0 -= 1
                if c0 == 0:
                    mask &= ~1
            elif code == 1:
                c1 += 1
                mask |= 2
            elif code == 0:
                c1 -= 1
                if c1 == 0:
                    mask &= ~2
            elif code == 5:
                c2 += 1
                mask |= 4
            elif code == 4:
                c2 -= 1
                if c2 == 0:
                    mask &= ~4
            elif code == 7:
                c3 += 1
                mask |= 8
            elif code == 6:
                c3 -= 1
                if c3 == 0:
                    mask &= ~8
            elif code == 9:
                c4 += 1
            else:
                c4 -= 1
            idx += 1
        previous = t

    if gap_start is not None:
        gap_count += 1
        item = (gap_end - gap_start, -gap_start, gap_start, gap_end)
        if len(top_gaps) < _TOP:
            heappush(top_gaps, item)
        elif item > top_gaps[0]:
            heapreplace(top_gaps, item)

    durations = {}
    if d_comm:
        durations["communication"] = d_comm
    if d_comp:
        durations["compute"] = d_comp
    if d_copy:
        durations["copy"] = d_copy
    if d_idle:
        durations["idle"] = d_idle
    if d_mem:
        durations["memset"] = d_mem
    if d_ovlp:
        durations["overlap"] = d_ovlp

    span_us = end - start
    longest = sorted(
        ([g_start, g_end] for _, _, g_start, g_end in top_gaps),
        key=lambda gap: (gap[0] - gap[1], gap[0]),
    )
    return {
        "pid": pid,
        "device": device,
        "start_us": start,
        "end_us": end,
        "category_us": durations,
        "category_shares": {k: v / span_us for k, v in durations.items()},
        "idle_gap_count": gap_count,
        "longest_idle_gaps_us": longest,
        "idle_with_host_preparation_us": overlap if preparation is not None else None,
    }


def _scope_tree(scopes, invalid_scopes):
    scope_totals = {}
    sort_key = itemgetter(0, 1)
    for lane, spans in sorted(scopes.items()):
        spans.sort(key=sort_key)
        stack = []
        lane_totals = {}
        lt_get = lane_totals.get
        valid = True
        n = len(spans)
        for i, (start, _, end, name) in enumerate(spans):
            while stack and stack[-1][1] <= start:
                stack.pop()
            if not stack:
                path = (name,)
                lane_totals[path] = lt_get(path, 0) + (end - start)
                if i + 1 < n and spans[i + 1][0] < end:
                    stack.append((start, end, path))
            else:
                p_start, p_end, p_path = stack[-1]
                if end > p_end or (start == p_start and end == p_end) or len(stack) >= _MAX_DEPTH:
                    valid = False
                    break
                path = p_path + (name,)
                stack.append((start, end, path))
                lane_totals[path] = lt_get(path, 0) + (end - start)
        if not valid:
            invalid_scopes = True
            continue
        for path, total in lane_totals.items():
            key = lane, path
            if key not in scope_totals and len(scope_totals) >= _MAX_SCOPES:
                invalid_scopes = True
                continue
            scope_totals[key] = scope_totals.get(key, 0) + total
    rows = [
        {"domain": domain, "pid": pid, "tid": tid, "path": list(path), "total_us": value}
        for ((domain, pid, tid), path), value in sorted(scope_totals.items())
    ]

    return rows, not invalid_scopes


def _operator_totals(operators, invalid_operators, *, visit_device=None):
    """Optionally stream exclusive device contributions to an all-or-nothing consumer.

    A visitor must discard the entire result when any lane is incomplete.
    """
    totals, calls = {}, {}
    totals_get = totals.get
    calls_get = calls.get
    kind_lanes = Counter(kind for kind, _ in operators)
    sort_key = itemgetter(0, 1)
    for (kind, _), spans in sorted(operators.items()):
        spans.sort(key=sort_key)
        stack = []
        pending = []
        valid = True
        n = len(spans)
        if kind_lanes[kind] == 1 and visit_device is None:
            lane_totals = {}
            lane_calls = {}
            lt_get = lane_totals.get
            lc_get = lane_calls.get
            for i, (start, _, end, name, shape) in enumerate(spans):
                if stack:
                    while stack and stack[-1][1] <= start:
                        stack.pop()
                    if not stack and pending:
                        for p_name, p_shape, p_self in pending:
                            op_key = (p_name, p_shape)
                            if p_self > 0:
                                lane_totals[op_key] = lt_get(op_key, 0) + p_self
                            elif op_key not in lane_totals:
                                lane_totals[op_key] = 0
                            lane_calls[op_key] = lc_get(op_key, 0) + 1
                        pending.clear()
                dur = end - start
                if not stack:
                    if i + 1 == n or spans[i + 1][0] >= end:
                        op_key = (name, shape)
                        lane_totals[op_key] = lt_get(op_key, 0) + dur
                        lane_calls[op_key] = lc_get(op_key, 0) + 1
                    else:
                        stack.append((start, end, 0))
                        pending.append([name, shape, dur])
                else:
                    p_start, p_end, p_idx = stack[-1]
                    if (
                        end > p_end
                        or (start == p_start and end == p_end)
                        or len(stack) >= _MAX_DEPTH
                    ):
                        valid = False
                        break
                    pending[p_idx][2] -= dur
                    stack.append((start, end, len(pending)))
                    pending.append([name, shape, dur])
            if not valid:
                invalid_operators = True
                continue
            if pending:
                for p_name, p_shape, p_self in pending:
                    op_key = (p_name, p_shape)
                    if p_self > 0:
                        lane_totals[op_key] = lt_get(op_key, 0) + p_self
                    elif op_key not in lane_totals:
                        lane_totals[op_key] = 0
                    lane_calls[op_key] = lc_get(op_key, 0) + 1
            for (name, shape), val in lane_totals.items():
                key = (kind, name, shape)
                totals[key] = val
                calls[key] = lane_calls[(name, shape)]
        else:
            lane_ops = []
            lane_ops_append = lane_ops.append
            if visit_device is not None:
                # Reuse the same nesting rules without grouping or rounding in each member.
                lane_ops_append = visit_device if kind == "device" else lambda row: None
            for i, (start, _, end, name, shape) in enumerate(spans):
                if stack:
                    while stack and stack[-1][1] <= start:
                        stack.pop()
                    if not stack and pending:
                        for p_name, p_shape, p_self in pending:
                            lane_ops_append((p_name, p_shape, p_self))
                        pending.clear()
                dur = end - start
                if not stack:
                    if i + 1 == n or spans[i + 1][0] >= end:
                        lane_ops_append((name, shape, dur))
                    else:
                        stack.append((start, end, 0))
                        pending.append([name, shape, dur])
                else:
                    p_start, p_end, p_idx = stack[-1]
                    if (
                        end > p_end
                        or (start == p_start and end == p_end)
                        or len(stack) >= _MAX_DEPTH
                    ):
                        valid = False
                        break
                    pending[p_idx][2] -= dur
                    stack.append((start, end, len(pending)))
                    pending.append([name, shape, dur])
            if not valid:
                invalid_operators = True
                continue
            if pending:
                for p_name, p_shape, p_self in pending:
                    lane_ops_append((p_name, p_shape, p_self))
            for name, shape, self_us in lane_ops:
                key = (kind, name, shape)
                if self_us > 0:
                    totals[key] = totals_get(key, 0) + self_us
                elif key not in totals:
                    totals[key] = 0
                calls[key] = calls_get(key, 0) + 1
    return totals, calls, not invalid_operators


def _rank_operators(operators, invalid_operators):
    totals, calls, complete = _operator_totals(operators, invalid_operators)
    ranked = sorted(totals, key=lambda k: (-totals[k], k[0], k[1], k[2] is None, k[2] or ()))
    top = []
    for key in ranked[:_TOP]:
        kind, name, shape = key
        row = {"kind": kind, "name": name, "self_us": totals[key], "calls": calls[key]}
        if shape is not None:
            row["input_shapes"] = [list(dims) for dims in shape]
        top.append(row)

    return top, complete, max(0, len(ranked) - _TOP)


def _host_lanes(host):
    host_rows = []
    for (pid, tid), intervals in sorted(host.items()):
        intervals.sort()
        cur_start, cur_end = intervals[0]
        first_start = cur_start
        busy = 0
        for start, end in intervals:
            if start > cur_end:
                busy += cur_end - cur_start
                cur_start = start
                cur_end = end
            elif end > cur_end:
                cur_end = end
        busy += cur_end - cur_start
        host_rows.append(
            {
                "pid": pid,
                "tid": tid,
                "busy_us": busy,
                "busy_share": busy / (cur_end - first_start),
            }
        )
    return host_rows


class _SummaryAccumulator:
    __slots__ = (
        "scopes",
        "operators",
        "devices",
        "host",
        "preparation",
        "host_pids",
        "counters",
        "notes",
        "lanes",
        "invalid_scopes",
        "invalid_operators",
        "invalid_device",
        "invalid_runtime",
        "missing_bytes",
        "ignored",
        "incomplete",
        "_lane_cache",
        "_int_labels",
        "_long_labels",
        "_kernel_comm",
    )

    def __init__(self):
        self.scopes = defaultdict(list)
        self.operators = defaultdict(list)
        self.devices = defaultdict(list)
        self.host = defaultdict(list)
        self.preparation = []
        self.host_pids = set()
        self.counters = {}
        self.notes = set()
        self.lanes = set()
        self.invalid_scopes = False
        self.invalid_operators = False
        self.invalid_device = False
        self.invalid_runtime = False
        self.missing_bytes = False
        self.ignored = 0
        self.incomplete = 0
        self._lane_cache = {}
        self._int_labels = {}
        self._long_labels = {}
        self._kernel_comm = {}

    def _fast_label_str(self, value):
        if type(value) is str:
            if len(value) <= 200:
                return value
            cached = self._long_labels.get(value)
            if cached is None:
                cached = _label(value)
                if len(self._long_labels) < 4096:
                    self._long_labels[value] = cached
            return cached
        if type(value) is int:
            cached = self._int_labels.get(value)
            if cached is None:
                cached = _label(value)
                if len(self._int_labels) < 4096:
                    self._int_labels[value] = cached
            return cached
        return _label(value)

    def _fast_lane(self, raw_pid, raw_tid):
        cacheable = (type(raw_pid) is str or type(raw_pid) is int) and (
            type(raw_tid) is str or type(raw_tid) is int
        )
        if cacheable:
            key = (raw_pid, raw_tid)
            lane = self._lane_cache.get(key)
            if lane is not None:
                return lane
            lane = (self._fast_label_str(raw_pid), self._fast_label_str(raw_tid))
        else:
            lane = (_label(raw_pid), _label(raw_tid))
        if lane not in self.lanes:
            self.lanes.add(lane)
            if len(self.lanes) > _MAX_LANES:
                raise ValueError("profile exceeds the lane limit")
        if cacheable and len(self._lane_cache) < 4096:
            self._lane_cache[key] = lane
        return lane

    def record_incomplete(self, cat):
        self.incomplete += 1
        if cat in _SCOPE_CATS:
            self.invalid_scopes = True
        elif cat in _DEVICE_CATS:
            self.invalid_device = True
            self.invalid_operators = True
        elif cat in _RUNTIME_CATS:
            self.invalid_runtime = True
        elif cat == "cpu_op":
            self.invalid_operators = True

    def record_complete(
        self,
        cat,
        name_raw,
        pid_raw,
        tid_raw,
        t,
        d,
        args_dims,
        args_dev,
        args_bytes,
        *,
        parsed_shape=False,
    ):
        if pid_raw is _MISSING or tid_raw is _MISSING:
            raise ValueError("duration event lacks a process or lane")
        lane = self._fast_lane(pid_raw, tid_raw)
        name = (
            name_raw
            if type(name_raw) is str and len(name_raw) <= 200
            else self._fast_label_str(name_raw)
        )
        end = t + d
        if cat == "kernel":
            device = lane[0] if args_dev is _MISSING else self._fast_label_str(args_dev)
            is_comm = self._kernel_comm.get(name)
            if is_comm is None:
                low = name.lower()
                is_comm = "nccl" in low or "rccl" in low
                if len(self._kernel_comm) < 4096:
                    self._kernel_comm[name] = is_comm
            dev_key = (lane[0], device)
            self.devices[dev_key].append((t, end, 1 if is_comm else 0))
            if len(self.devices) > _MAX_LANES:
                raise ValueError("profile exceeds the device limit")
            self.operators["device", (device, lane[0], lane[1])].append((t, -end, end, name, None))
        elif cat == "cpu_op":
            self.host_pids.add(lane[0])
            self.host[lane].append((t, end))
            if parsed_shape:
                if args_dims is _SHAPE_INVALID:
                    self.notes.add("incomplete_input_shapes")
                    shape = None
                elif args_dims is _MISSING:
                    shape = None
                else:
                    shape = args_dims
            elif args_dims is not _MISSING:
                shape = _shapes_value(args_dims)
                if shape is None:
                    self.notes.add("incomplete_input_shapes")
            else:
                shape = None
            self.operators["host", lane].append((t, -end, end, name, shape))
        elif cat == "user_annotation":
            self.scopes["host", lane[0], lane[1]].append((t, -end, end, name))
            self.host_pids.add(lane[0])
            if name == "host_preparation":
                self.preparation.append((lane[0], t, end))
        elif cat in _RUNTIME_CATS:
            self.host_pids.add(lane[0])
            self.host[lane].append((t, end))
            counters = self.counters
            if "kernel_launches" not in counters:
                counters["kernel_launches"] = 0
                counters["synchronizations"] = 0
            if "LaunchKernel" in name or "LaunchCooperativeKernel" in name:
                counters["kernel_launches"] += 1
            if "Synchronize" in name:
                counters["synchronizations"] += 1
        elif cat == "gpu_memcpy":
            device = lane[0] if args_dev is _MISSING else self._fast_label_str(args_dev)
            if type(args_bytes) is int and 0 <= args_bytes < _MAX_DIM:
                self.counters["copied_bytes"] = self.counters.get("copied_bytes", 0) + args_bytes
            else:
                self.missing_bytes = True
            dev_key = (lane[0], device)
            self.devices[dev_key].append((t, end, 2))
            if len(self.devices) > _MAX_LANES:
                raise ValueError("profile exceeds the device limit")
        elif cat == "communication":
            device = lane[0] if args_dev is _MISSING else self._fast_label_str(args_dev)
            dev_key = (lane[0], device)
            self.devices[dev_key].append((t, end, 1))
            if len(self.devices) > _MAX_LANES:
                raise ValueError("profile exceeds the device limit")
            self.operators["device", (device, lane[0], lane[1])].append((t, -end, end, name, None))
        elif cat == "gpu_memset":
            device = lane[0] if args_dev is _MISSING else self._fast_label_str(args_dev)
            dev_key = (lane[0], device)
            self.devices[dev_key].append((t, end, 3))
            if len(self.devices) > _MAX_LANES:
                raise ValueError("profile exceeds the device limit")
        elif cat == "gpu_user_annotation":
            self.scopes["device", lane[0], lane[1]].append((t, -end, end, name))
        elif cat == "nvtx":
            self.scopes["host", lane[0], lane[1]].append((t, -end, end, name))
            self.host_pids.add(lane[0])
        elif cat == "host_preparation":
            self.host_pids.add(lane[0])
            self.host[lane].append((t, end))
            self.preparation.append((lane[0], t, end))

    def device_times(self, classify):
        """Group exclusive device durations before the diagnostic ranking discards operators."""
        lanes = {key: spans for key, spans in self.operators.items() if key[0] == "device"}
        totals, _, complete = _operator_totals(lanes, self.invalid_device)
        if not complete:
            raise ValueError("incomplete Kineto device operators")
        times = Counter()
        for (_, name, _), duration in totals.items():
            times[classify(name)] += duration
        return times

    def finalize(self):
        if not self.lanes:
            raise ValueError("trace has no supported complete duration events")
        counters = self.counters
        notes = self.notes
        if self.missing_bytes:
            counters.pop("copied_bytes", None)
            notes.add("incomplete_copy_sizes")
        if not self.devices:
            notes.add("no_device_activity")
        if self.invalid_device:
            notes.add("incomplete_device_activity")
            counters.pop("copied_bytes", None)
        if self.invalid_runtime:
            counters.pop("kernel_launches", None)
            counters.pop("synchronizations", None)
            notes.add("incomplete_runtime_activity")
        scope_rows, scope_ok = _scope_tree(self.scopes, self.invalid_scopes)
        top, operator_ok, omitted = _rank_operators(self.operators, self.invalid_operators)
        prep = None
        if len(self.host_pids) == 1 and self.preparation:
            prep = list(_union((a, b) for _, a, b in self.preparation))
        else:
            notes.add("host_preparation_alignment_unavailable")
        return {
            "decoder_version": DecoderVersion.KINETO_SUMMARY.value,
            "scopes": scope_rows,
            "operators": top,
            "devices": []
            if self.invalid_device
            else [
                _device_activity(pid, device, spans, prep)
                for (pid, device), spans in sorted(self.devices.items())
            ],
            "host_lanes": _host_lanes(self.host),
            "counters": dict(sorted(counters.items())),
            "coverage": {
                "clock": "single_trace_us",
                "ignored_events": self.ignored,
                "incomplete_events": self.incomplete,
                "lanes": [list(lane) for lane in sorted(self.lanes)],
                "scopes_complete": scope_ok,
                "operator_lanes_complete": operator_ok,
                "omitted_operator_groups": omitted,
                "notes": sorted(notes),
            },
        }


def _accumulate_events(events):
    acc = _SummaryAccumulator()
    scopes = acc.scopes
    operators = acc.operators
    devices = acc.devices
    host = acc.host
    preparation = acc.preparation
    host_pids = acc.host_pids
    counters = acc.counters
    notes = acc.notes
    lane_cache = acc._lane_cache
    lane_cache_get = lane_cache.get
    kernel_comm = acc._kernel_comm
    kernel_comm_get = kernel_comm.get
    fast_label = acc._fast_label_str
    fast_lane = acc._fast_lane
    record_incomplete = acc.record_incomplete

    known = _KNOWN_CATS
    runtime_cats = _RUNTIME_CATS
    missing = _MISSING
    max_lanes = _MAX_LANES
    max_dim = _MAX_DIM
    ignored = 0

    for e in events:
        if type(e) is not dict and not isinstance(e, dict):
            raise ValueError("expected Chrome trace event objects")
        cat = e.get("cat")
        if type(cat) is not str:
            if not isinstance(cat, str):
                ignored += 1
                continue
        if cat not in known:
            ignored += 1
            continue
        t = e.get("ts")
        d = e.get("dur")
        tt = type(t)
        td = type(d)
        if (
            e.get("ph") != "X"
            or (tt is not float and tt is not int)
            or (td is not float and td is not int)
            or not (-1e18 < t < 1e18 and 0 < d < 1e18 and t + d > t)
        ):
            record_incomplete(cat)
            continue
        pid_raw = e.get("pid", missing)
        tid_raw = e.get("tid", missing)
        if pid_raw is missing or tid_raw is missing:
            raise ValueError("duration event lacks a process or lane")
        if (type(pid_raw) is int or type(pid_raw) is str) and (
            type(tid_raw) is int or type(tid_raw) is str
        ):
            lane = lane_cache_get((pid_raw, tid_raw))
            if lane is None:
                lane = fast_lane(pid_raw, tid_raw)
        else:
            lane = fast_lane(pid_raw, tid_raw)
        name_raw = e.get("name", "unnamed")
        if type(name_raw) is str and len(name_raw) <= 200:
            name = name_raw
        else:
            name = fast_label(name_raw)
        end = t + d
        if cat == "kernel":
            args = e.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dev = args.get("device", missing)
                device = lane[0] if raw_dev is missing else fast_label(raw_dev)
            else:
                device = lane[0]
            is_comm = kernel_comm_get(name)
            if is_comm is None:
                low = name.lower()
                is_comm = "nccl" in low or "rccl" in low
                if len(kernel_comm) < 4096:
                    kernel_comm[name] = is_comm
            dev_key = (lane[0], device)
            devices[dev_key].append((t, end, 1 if is_comm else 0))
            if len(devices) > max_lanes:
                raise ValueError("profile exceeds the device limit")
            operators["device", (device, lane[0], lane[1])].append((t, -end, end, name, None))
        elif cat == "cpu_op":
            host_pids.add(lane[0])
            host[lane].append((t, end))
            args = e.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dims = args.get("Input Dims", missing)
                if raw_dims is not missing:
                    shape = _shapes_value(raw_dims)
                    if shape is None:
                        notes.add("incomplete_input_shapes")
                else:
                    shape = None
            else:
                shape = None
            operators["host", lane].append((t, -end, end, name, shape))
        elif cat == "user_annotation":
            scopes["host", lane[0], lane[1]].append((t, -end, end, name))
            host_pids.add(lane[0])
            if name == "host_preparation":
                preparation.append((lane[0], t, end))
        elif cat in runtime_cats:
            host_pids.add(lane[0])
            host[lane].append((t, end))
            if "kernel_launches" not in counters:
                counters["kernel_launches"] = 0
                counters["synchronizations"] = 0
            if "LaunchKernel" in name or "LaunchCooperativeKernel" in name:
                counters["kernel_launches"] += 1
            if "Synchronize" in name:
                counters["synchronizations"] += 1
        elif cat == "gpu_memcpy":
            args = e.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dev = args.get("device", missing)
                device = lane[0] if raw_dev is missing else fast_label(raw_dev)
                size = args.get("bytes", missing)
            else:
                device = lane[0]
                size = missing
            if type(size) is int and 0 <= size < max_dim:
                counters["copied_bytes"] = counters.get("copied_bytes", 0) + size
            else:
                acc.missing_bytes = True
            dev_key = (lane[0], device)
            devices[dev_key].append((t, end, 2))
            if len(devices) > max_lanes:
                raise ValueError("profile exceeds the device limit")
        elif cat == "communication":
            args = e.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dev = args.get("device", missing)
                device = lane[0] if raw_dev is missing else fast_label(raw_dev)
            else:
                device = lane[0]
            dev_key = (lane[0], device)
            devices[dev_key].append((t, end, 1))
            if len(devices) > max_lanes:
                raise ValueError("profile exceeds the device limit")
            operators["device", (device, lane[0], lane[1])].append((t, -end, end, name, None))
        elif cat == "gpu_memset":
            args = e.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dev = args.get("device", missing)
                device = lane[0] if raw_dev is missing else fast_label(raw_dev)
            else:
                device = lane[0]
            dev_key = (lane[0], device)
            devices[dev_key].append((t, end, 3))
            if len(devices) > max_lanes:
                raise ValueError("profile exceeds the device limit")
        elif cat == "gpu_user_annotation":
            scopes["device", lane[0], lane[1]].append((t, -end, end, name))
        elif cat == "nvtx":
            scopes["host", lane[0], lane[1]].append((t, -end, end, name))
            host_pids.add(lane[0])
        elif cat == "host_preparation":
            host_pids.add(lane[0])
            host[lane].append((t, end))
            preparation.append((lane[0], t, end))
    acc.ignored = ignored
    return acc


def _read_events(events):
    return _accumulate_events(events).finalize()


def summarize(raw: bytes) -> ProfileSummary:
    """Decode a single plain or gzip trace; all times are Chrome trace microseconds."""
    if not raw or len(raw) > MAX_RAW_BYTES:
        raise ValueError("empty or oversized raw profile")
    return trace_summary(raw)


COMPRESSED_PROFILE_ERRORS = (EOFError, gzip.BadGzipFile, zlib.error)


def _compressed_event_batches(raw, *, metadata):
    try:
        yield from _iter_profile_event_batches(raw, raw.startswith(b"\x1f\x8b"), metadata=metadata)
    except COMPRESSED_PROFILE_ERRORS as exc:
        raise ValueError("invalid compressed profile") from exc


def iter_compressed_profile_events(raw, *, metadata):
    return itertools.chain.from_iterable(
        _compressed_event_batches(raw, metadata=metadata)
    )


def _read_trace(raw):
    metadata = {"distributedInfo": None}
    events = iter_compressed_profile_events(raw, metadata=metadata)
    acc = _accumulate_events(events)
    info = metadata["distributedInfo"]
    rank = info.get("rank") if isinstance(info, dict) else None
    if rank is not None and (type(rank) is not int or rank < 0):
        raise ValueError("invalid distributed trace rank")
    return acc, rank


def trace_summary(raw):
    acc, rank = _read_trace(raw)
    summary = acc.finalize()
    summary["coverage"]["rank"] = rank
    return summary
