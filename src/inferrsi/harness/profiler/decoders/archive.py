"""Versioned directory captures keep each worker's timeline on its own clock."""

import io
import re
import sys
import tarfile
from collections import Counter
from decimal import Decimal
from pathlib import PurePosixPath

from ...records.profile_evidence import MAX_PLANNED_RAW_BYTES, DecoderVersion, raw_limit
from .kineto import (
    _KNOWN_CATS,
    _MISSING,
    _SHAPE_INVALID,
    COMPRESSED_PROFILE_ERRORS,
    _accumulate_events,
    _operator_totals,
    _read_trace,
    _shapes_value,
    _SummaryAccumulator,
    iter_compressed_profile_events,
    trace_summary,
)

MAX_TRACES = 32
# Bounds for single-pass buffering when origin/process_name metadata may arrive late
# (independent of any campaign acceptance threshold; overflow falls back to streaming Pass 2).
_MAX_TORCH_NPU_BUFFER = 32_768
_MAX_TORCH_NPU_BUFFER_BYTES = 8 << 20
_MSPROF_TIMESTAMP = re.compile(r"-?[0-9]{1,18}(?:\.[0-9]{1,9})?")
_NPU_HW_CATS = frozenset({"kernel", "ai_core", "aicore", "aicpu", "ai_cpu"})
_NPU_SKIP_NAMES = frozenset({"profiling_enable", "profiling_disable", "place_holder_sqe"})
_POW10 = (1, 10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000)


def _is_pid(value):
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _subtract_origin(ts: str, origin: int) -> float:
    dot = ts.find(".")
    if dot == -1:
        diff = int(ts) - origin
        if -9_007_199_254_740_992 <= diff <= 9_007_199_254_740_992:
            val = float(diff)
            if val == 0.0 and ts[0] == "-" and origin == 0:
                return -0.0
            return val
        return float(Decimal(ts) - origin)
    whole = int(ts[:dot])
    frac = int(ts[dot + 1:])
    if ts[0] == "-":
        frac = -frac
    scale = _POW10[len(ts) - dot - 1]
    scaled = (whole - origin) * scale + frac
    if -9_007_199_254_740_992 <= scaled <= 9_007_199_254_740_992:
        val = scaled / scale
        if val == 0.0 and ts[0] == "-" and origin == 0:
            return -0.0
        return val
    return float(Decimal(ts) - origin)


def _normalize_ts(ts, origin: int, msprof_fullmatch):
    if type(ts) is str:
        if msprof_fullmatch(ts):
            return _subtract_origin(ts, origin)
        return ts
    if (type(ts) is float or type(ts) is int) and -1e18 < ts < 1e18:
        return ts - origin
    if isinstance(ts, str) and msprof_fullmatch(ts):
        return _subtract_origin(ts, origin)
    return ts


def _classify_hw_name(name_raw, cache):
    if type(name_raw) is str:
        cached = cache.get(name_raw)
        if cached is not None:
            return cached
        low = name_raw.lower()
        if low in _NPU_SKIP_NAMES:
            res = ""
        elif "hccl" in low:
            res = "communication"
        elif "memcpy" in low:
            res = "gpu_memcpy"
        else:
            res = "kernel"
        if len(cache) < 4096:
            cache[name_raw] = res
        return res
    low = "" if name_raw is _MISSING else str(name_raw).lower()
    if low in _NPU_SKIP_NAMES:
        return ""
    if "hccl" in low:
        return "communication"
    if "memcpy" in low:
        return "gpu_memcpy"
    return "kernel"


def _extract_distributed_rank(metadata: dict) -> int | None:
    info = metadata.get("distributedInfo")
    rank = info.get("rank") if isinstance(info, dict) else None
    if rank is not None and (type(rank) is not int or rank < 0):
        raise ValueError("invalid distributed trace rank")
    return rank


def _scalar_retained_bytes(value, limit: int) -> int:
    if value is None or value is _MISSING or value is _SHAPE_INVALID:
        return 0
    vt = type(value)
    if vt is str or vt is int or vt is float or vt is bool:
        return sys.getsizeof(value)
    if isinstance(value, (str, int, float)):
        return sys.getsizeof(value)
    return limit + 1


def _dims_retained_bytes(dims) -> int:
    if dims is _MISSING or dims is _SHAPE_INVALID or dims is None:
        return 0
    total = sys.getsizeof(dims)
    for shape in dims:
        total += sys.getsizeof(shape) + 32 * len(shape)
    return total


def _buffered_entry_bytes(
    category, name_raw, pid, tid, ts, dur, args_dims, args_dev, args_bytes, limit: int
) -> int:
    total = 256 + sys.getsizeof(category) + _dims_retained_bytes(args_dims)
    for field in (name_raw, pid, tid, ts, dur, args_dev, args_bytes):
        total += _scalar_retained_bytes(field, limit)
        if total > limit:
            return total
    return total


def _record_npu_non_x(acc: _SummaryAccumulator, event: dict, hw_name_cache: dict) -> None:
    cat_raw = event.get("cat", "")
    category = cat_raw.lower() if type(cat_raw) is str else str(cat_raw).lower()
    if category in _NPU_HW_CATS:
        mapped = _classify_hw_name(event.get("name", _MISSING), hw_name_cache)
        if not mapped:
            return
        acc.record_incomplete(mapped)
    elif category in ("operator", "cpu_op"):
        acc.record_incomplete("cpu_op")
    elif category in _KNOWN_CATS:
        acc.record_incomplete(category)
    else:
        acc.ignored += 1


def _record_npu_x(
    acc: _SummaryAccumulator,
    category: str,
    name_raw,
    pid,
    tid,
    ts,
    dur,
    args_dims,
    args_dev,
    args_bytes,
    *,
    hardware: set,
    has_hw: bool,
    hw_name_cache: dict,
    parsed_shape: bool,
) -> None:
    if category in _NPU_HW_CATS or (
        has_hw and ((type(pid) is str or type(pid) is int) or _is_pid(pid)) and pid in hardware
    ):
        mapped = _classify_hw_name(name_raw, hw_name_cache)
        if not mapped:
            return
        category = mapped
    elif category == "operator":
        category = "cpu_op"
    if category not in _KNOWN_CATS:
        acc.ignored += 1
        return
    tt = type(ts)
    td = type(dur)
    if (
        (tt is not float and tt is not int)
        or (td is not float and td is not int)
        or not (-1e18 < ts < 1e18 and 0 < dur < 1e18 and ts + dur > ts)
    ):
        acc.record_incomplete(category)
        return
    acc.record_complete(
        category,
        "unnamed" if name_raw is _MISSING else name_raw,
        pid,
        tid,
        ts,
        dur,
        args_dims,
        args_dev,
        args_bytes,
        parsed_shape=parsed_shape,
    )


def _record_hardware_pid(event: dict, hardware: set) -> None:
    if event.get("name") != "process_name":
        return
    args = event.get("args")
    label = args.get("name", "") if isinstance(args, dict) else ""
    pid = event.get("pid")
    if str(label).lower().startswith(("ascend hardware", "device hardware")) and _is_pid(pid):
        hardware.add(pid)


def _stream_torch_npu_pass2(raw, hardware: set, origin: int | None, hw_name_cache: dict):
    acc = _SummaryAccumulator()
    msprof_fullmatch = _MSPROF_TIMESTAMP.fullmatch
    missing = _MISSING
    has_hw = bool(hardware)

    for event in iter_compressed_profile_events(raw, metadata={}):
        if event.get("ph") != "X":
            _record_npu_non_x(acc, event, hw_name_cache)
            continue
        ts = event.get("ts")
        if origin is not None:
            ts = _normalize_ts(ts, origin, msprof_fullmatch)
        cat_raw = event.get("cat", "")
        category = cat_raw.lower() if type(cat_raw) is str else str(cat_raw).lower()
        args = event.get("args")
        if type(args) is dict or isinstance(args, dict):
            args_dims = args.get("Input Dims", missing)
            args_dev = args.get("device", missing)
            args_bytes = args.get("bytes", missing)
        else:
            args_dims = missing
            args_dev = missing
            args_bytes = missing
        _record_npu_x(
            acc,
            category,
            event.get("name", missing),
            event.get("pid", missing),
            event.get("tid", missing),
            ts,
            event.get("dur"),
            args_dims,
            args_dev,
            args_bytes,
            hardware=hardware,
            has_hw=has_hw,
            hw_name_cache=hw_name_cache,
            parsed_shape=False,
        )
    return acc


def _read_torch_npu(raw, *, extract_rank: bool):
    """Read CANN Chrome timelines, including lanes identified by process metadata."""
    first_metadata = {"distributedInfo": None} if extract_rank else {}
    hardware = set()
    buffered_pids = set()
    origin = None
    acc = _SummaryAccumulator()
    x_events = []
    x_append = x_events.append
    hw_name_cache = {}
    msprof_fullmatch = _MSPROF_TIMESTAMP.fullmatch
    hw_cats = _NPU_HW_CATS
    missing = _MISSING
    shape_invalid = _SHAPE_INVALID
    max_buffer = _MAX_TORCH_NPU_BUFFER
    max_buffer_bytes = _MAX_TORCH_NPU_BUFFER_BYTES
    buffered_bytes = 0
    overflowed = False

    for event in iter_compressed_profile_events(raw, metadata=first_metadata):
        if type(event) is not dict and not isinstance(event, dict):
            raise ValueError("invalid Ascend timeline event")
        ph = event.get("ph")
        if overflowed:
            if ph == "X":
                if origin is None:
                    ts = event.get("ts")
                    if isinstance(ts, str) and msprof_fullmatch(ts):
                        dot = ts.find(".")
                        origin = int(ts if dot == -1 else ts[:dot])
            elif ph == "M":
                _record_hardware_pid(event, hardware)
            continue
        if ph == "X":
            ts = event.get("ts")
            ts_norm = False
            if origin is None:
                if isinstance(ts, str) and msprof_fullmatch(ts):
                    dot = ts.find(".")
                    origin = int(ts if dot == -1 else ts[:dot])
                    ts = _subtract_origin(ts, origin)
                    ts_norm = True
            else:
                ts = _normalize_ts(ts, origin, msprof_fullmatch)
                ts_norm = True
            cat_raw = event.get("cat", "")
            category = cat_raw.lower() if type(cat_raw) is str else str(cat_raw).lower()
            pid = event.get("pid", missing)
            name_raw = event.get("name", missing)
            pid_is_scalar = type(pid) is str or type(pid) is int
            pid_key = str(pid) if type(pid) is int else (pid if type(pid) is str else None)
            has_hw = bool(hardware)
            is_hw = category in hw_cats or (
                has_hw and (pid_is_scalar or _is_pid(pid)) and pid in hardware
            )
            if ts_norm and is_hw and pid_key is not None and pid_key not in buffered_pids:
                args = event.get("args")
                if type(args) is dict or isinstance(args, dict):
                    args_dev = args.get("device", missing)
                    args_bytes = args.get("bytes", missing)
                else:
                    args_dev = missing
                    args_bytes = missing
                _record_npu_x(
                    acc,
                    category,
                    name_raw,
                    pid,
                    event.get("tid", missing),
                    ts,
                    event.get("dur"),
                    missing,
                    args_dev,
                    args_bytes,
                    hardware=hardware,
                    has_hw=has_hw,
                    hw_name_cache=hw_name_cache,
                    parsed_shape=False,
                )
                continue
            tid = event.get("tid", missing)
            dur = event.get("dur")
            args = event.get("args")
            if type(args) is dict or isinstance(args, dict):
                raw_dims = args.get("Input Dims", missing)
                if raw_dims is missing:
                    args_dims = missing
                else:
                    parsed = _shapes_value(raw_dims)
                    args_dims = shape_invalid if parsed is None else parsed
                args_dev = args.get("device", missing)
                args_bytes = args.get("bytes", missing)
            else:
                args_dims = missing
                args_dev = missing
                args_bytes = missing
            entry_bytes = _buffered_entry_bytes(
                category,
                name_raw,
                pid,
                tid,
                ts,
                dur,
                args_dims,
                args_dev,
                args_bytes,
                max_buffer_bytes,
            )
            if len(x_events) >= max_buffer or buffered_bytes + entry_bytes > max_buffer_bytes:
                overflowed = True
                x_events.clear()
                buffered_pids.clear()
                buffered_bytes = 0
                acc = None
                continue
            buffered_bytes += entry_bytes
            if pid_key is not None:
                buffered_pids.add(pid_key)
            elif _is_pid(pid):
                buffered_pids.add(str(pid))
            x_append((
                category,
                name_raw,
                pid,
                tid,
                ts,
                dur,
                args_dims,
                args_dev,
                args_bytes,
                ts_norm,
            ))
            continue
        if ph == "M":
            _record_hardware_pid(event, hardware)
        _record_npu_non_x(acc, event, hw_name_cache)

    rank = _extract_distributed_rank(first_metadata) if extract_rank else None

    if overflowed:
        acc = _stream_torch_npu_pass2(raw, hardware, origin, hw_name_cache)
    else:
        has_hw = bool(hardware)
        for (
            category,
            name_raw,
            pid,
            tid,
            ts,
            dur,
            args_dims,
            args_dev,
            args_bytes,
            ts_norm,
        ) in x_events:
            if origin is not None and not ts_norm:
                ts = _normalize_ts(ts, origin, msprof_fullmatch)
            _record_npu_x(
                acc,
                category,
                name_raw,
                pid,
                tid,
                ts,
                dur,
                args_dims,
                args_dev,
                args_bytes,
                hardware=hardware,
                has_hw=has_hw,
                hw_name_cache=hw_name_cache,
                parsed_shape=True,
            )
        x_events.clear()
    return acc, rank, origin


def _decode_torch_npu(raw, *, version: DecoderVersion, extract_rank: bool):
    acc, rank, origin = _read_torch_npu(raw, extract_rank=extract_rank)
    summary = acc.finalize()
    summary["decoder_version"] = version.value
    summary["coverage"].update(rank=rank, clock="ascend_trace_us")
    if origin is not None:
        summary["coverage"]["timestamp_origin_us"] = origin
    return summary


def torch_npu(raw):
    """Frozen torch-npu-trace-v1 decoder (metadata ignored, rank=None)."""
    return _decode_torch_npu(raw, version=DecoderVersion.TORCH_NPU, extract_rank=False)


def torch_npu_v2(raw):
    """torch-npu-trace-v2 decoder attributing explicit in-trace distributedInfo.rank."""
    return _decode_torch_npu(raw, version=DecoderVersion.TORCH_NPU_V2, extract_rank=True)


def _directory(raw, version, decoder):
    if len(raw) > MAX_PLANNED_RAW_BYTES:
        raise ValueError("oversized profile archive")
    traces = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or path.as_posix() != member.name
                    or "\\" in member.name
                    or not member.name.endswith((".json", ".json.gz"))
                    or member.name in traces
                    or len(traces) >= MAX_TRACES
                    or len(member.name) > 256
                    or not 0 < member.size <= len(raw)
                ):
                    raise ValueError("invalid profile archive member")
                with archive.extractfile(member) as stream:
                    traces[member.name] = decoder(stream.read(member.size))
    except (tarfile.TarError, *COMPRESSED_PROFILE_ERRORS) as error:
        raise ValueError("malformed profile archive") from error
    if not traces:
        raise ValueError("empty profile archive")
    return {
        "decoder_version": version.value,
        "traces": [{"member": name, "summary": traces[name]} for name in sorted(traces)],
        "coverage": {"clock": "independent_trace_clocks", "trace_count": len(traces)},
    }


def kineto_directory(raw):
    return _directory(raw, DecoderVersion.KINETO_DIRECTORY, trace_summary)


def kineto_device_times(raw, version, classify):
    """Sum exclusive device times across independent traces before normalizing groups."""
    version = DecoderVersion(version)
    if version == DecoderVersion.KINETO_SUMMARY and isinstance(raw, dict):
        return _accumulate_events(raw["traceEvents"]).device_times(classify)
    if not 0 < len(raw) <= raw_limit(version):
        raise ValueError("empty or oversized raw profile")

    def decode(data):
        acc, _ = _read_trace(data)
        return acc.device_times(classify)

    if version == DecoderVersion.KINETO_SUMMARY:
        return decode(raw)
    if version != DecoderVersion.KINETO_DIRECTORY:
        raise ValueError("expected a Kineto capture")
    times = Counter()
    for trace in _directory(raw, version, decode)["traces"]:
        times.update(trace["summary"])
    return times


def msprof(raw):
    return _directory(raw, DecoderVersion.MSPROF, torch_npu)


def accumulate_msprof_devices(raw, add):
    """Visit each device call on its own clock. Discard all totals on failure."""
    def visit(row):
        name, _, self_us = row
        add(name, max(0, self_us), 1)

    def decode(data):
        try:
            acc, _, _ = _read_torch_npu(data, extract_rank=False)
        except RecursionError as error:
            raise ValueError("msprof event exceeds nesting limit") from error
        _, _, complete = _operator_totals(
            acc.operators, acc.invalid_operators, visit_device=visit
        )
        if not acc.lanes or not complete:
            raise ValueError("Missing or incomplete msprof operator lanes")

    _directory(raw, DecoderVersion.MSPROF, decode)


def torch_npu_directory(raw):
    return _directory(raw, DecoderVersion.TORCH_NPU_DIRECTORY, torch_npu)


def torch_npu_directory_v2(raw):
    return _directory(raw, DecoderVersion.TORCH_NPU_DIRECTORY_V2, torch_npu_v2)
