"""Project the same vendor decoders into bounded, path-free search feedback."""

import csv
import hashlib
import heapq
import io
import json
import math
import re
from collections import Counter
from fractions import Fraction
from itertools import islice

from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion, raw_limit
from ..records.service_io import safe_path
from .capture import collect_traces
from .decoders import decode_bytes
from .decoders.archive import MAX_TRACES, accumulate_msprof_devices

MSPROF_TTFT = "torch-npu-ttft-op-summary-v1"
MSPROF_PD_DECODE = "torch-npu-decode-op-summary-v1"
_MSPROF_SEARCH = "msprof-search-v2"
_MAX_NAMES = 65_536
_TOP = 16


class _Operators:
    def __init__(self, decoder):
        self.global_ranking = decoder in (_MSPROF_SEARCH, MSPROF_TTFT, MSPROF_PD_DECODE)
        self.totals = Counter()
        self.calls = Counter()

    def add(self, name, duration, count):
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.:+-]{0,127}", name):
            name = "other"
        if not math.isfinite(duration) or duration < 0 or len(self.calls) > _MAX_NAMES:
            raise ValueError("Invalid operator timing")
        if self.global_ranking:
            if len(self.calls) == _MAX_NAMES and name not in self.calls:
                raise ValueError("Too many device operator names")
            # Avoid order-dependent rounding when members split the same contributions.
            if isinstance(duration, float):
                duration = Fraction(duration)
        self.totals[name] += duration
        self.calls[name] += count

    def ranked(self):
        totals = self.totals
        if self.global_ranking:
            for name, total in totals.items():
                if isinstance(total, Fraction):
                    totals[name] = float(total)
        if not 0 < sum(totals.values()) < math.inf:
            raise ValueError("Missing device activity")
        if self.global_ranking:
            ranked = heapq.nsmallest(_TOP, totals.items(), key=lambda pair: (-pair[1], pair[0]))
        else:
            ranked = totals.most_common(_TOP)
        return [{"name": name, "calls": self.calls[name], "total_us": duration}
                for name, duration in ranked]


def _csv_rows(directory, checksum):
    """Ascend installations can export task summaries without a timeline."""
    remaining = raw_limit(DecoderVersion.MSPROF)
    directory = directory.resolve()
    for path in sorted(directory.rglob("op_summary*.csv")):
        if not path.resolve().is_relative_to(directory):
            raise ValueError("Unsafe profile output")
        data = read_regular(path, remaining)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Oversized profile output")
        checksum.update(hashlib.sha256(data).digest())
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = (row.get("Op Type") or row.get("Op Name") or "").strip()
                yield name, float(row.get("Task Duration(us)") or "nan"), 1


def _csv_files(directory, patterns, checksum):
    """Read only the chosen reports, within the shared raw byte budget."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid trace directory")
    remaining = raw_limit(DecoderVersion.MSPROF)
    matches = ((path, p) for p in patterns for path in directory.rglob(p))
    limit = MAX_TRACES * len(patterns)
    paths = sorted(islice(matches, limit + 1))
    if len(paths) > limit:
        raise ValueError("Too many operator reports")
    for path, pattern in paths:
        path = safe_path(directory, path.relative_to(directory).as_posix())
        data = read_regular(path, remaining)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Oversized profile output")
        checksum.update(hashlib.sha256(data).digest())
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
            yield path.parent, pattern, csv.DictReader(stream)


def _nanoseconds(value):
    # Never round an epoch timestamp through a binary float.
    match = re.fullmatch(r"([0-9]{1,17})(?:[.]([0-9]{1,3}))?", (value or "").strip())
    if not match:
        raise ValueError("Invalid msprof microseconds")
    return 1000 * int(match[1]) + int((match[2] or "").ljust(3, "0"))


def _statistics(report, expected, communication):
    """Record full-window counts and times before clipping any individual task."""
    for row in report:
        key = _op_key(row, communication)
        count = int(row.get("Count") or "0")
        duration = _nanoseconds(row.get("Total Time(us)"))
        if count <= 0 or not duration:
            raise ValueError("Invalid msprof statistic")
        calls, total, rows = expected.get(key, (0, 0, 0))
        expected[key] = calls + count, total + duration, rows + 1
        if len(expected) > _MAX_NAMES:
            raise ValueError("Too many operator types")


def _consistent_totals(observed, expected):
    if observed.keys() != expected.keys():
        return False
    for key, (calls, total) in observed.items():
        count, duration, rows = expected[key]
        # CANN rounds individual events and summary rows independently to ns.
        # Each value contributes at most half a nanosecond of rounding error.
        if calls != count or 2 * abs(total - duration) > calls + rows:
            return False
    return True


def _op_key(row, communication):
    name = (row.get("OP Type") or row.get("Op Type") or "").strip()
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.:+-]{0,127}", name):
        raise ValueError("Invalid msprof operator type")
    return name, communication


def _events(report, start, end):
    observed, calls, durations = {}, Counter(), Counter()
    before = after = clipped = 0
    for row in report:
        communication = row.get("Task Type") == "COMMUNICATION"
        # CANN also reports a backing kernel for each logical HCCL collective.
        # The collective has no hardware task ID. Check counts against its CSV.
        if communication and row.get("Task ID") != "N/A":
            continue
        key = _op_key(row, communication)
        begin = _nanoseconds(row.get("Task Start Time(us)"))
        duration = _nanoseconds(row.get("Task Duration(us)"))
        if not duration:
            raise ValueError("Missing task duration")
        count, total = observed.get(key, (0, 0))
        observed[key] = count + 1, total + duration
        if len(observed) > _MAX_NAMES:
            raise ValueError("Too many operator types")
        finish = begin + duration
        if finish <= start:
            before += 1
        elif begin >= end:
            after += 1
        else:
            overlap = min(end, finish) - max(start, begin)
            clipped += overlap < duration
            durations[key] += overlap
            calls[key] += 1
    operators = [{"name": key[0], "communication": key[1], "calls": calls[key],
                  "total_ns": duration} for key, duration in durations.most_common()]
    return observed, {"operators": operators, "excluded_before": before,
                      "excluded_after": after, "clipped": clipped}


def _device_rows(report, devices):
    for row in report:
        device = int(row.get("Device_id") or "-1")
        if device < 0:
            raise ValueError("Invalid msprof device")
        devices.add(device)
        yield row


def worker_statistics(
    directory,
    capture_devices,
    window,
    *,
    decoder=MSPROF_TTFT,
    require_communication=True,
):
    """Intersect device activities with the target window before ranking."""
    if decoder == MSPROF_TTFT:
        start_key, end_key, span_field = "dispatch_ns", "first_token_ns", "ttft_ns"
    elif decoder == MSPROF_PD_DECODE:
        start_key, end_key, span_field = "start_ns", "end_ns", "decode_span_ns"
    else:
        raise ValueError(f"Unsupported worker statistics decoder: {decoder!r}")
    start = window[start_key] + window["epoch_offset_ns"]
    end = window[end_key] + window["epoch_offset_ns"]
    if end <= start:
        raise ValueError("Invalid diagnostic window")
    checksum = hashlib.sha256(json.dumps(window, sort_keys=True).encode())
    expected, observed, details, sources = {}, {}, {}, {}
    patterns = (
        ("op_statistic*.csv", "communication_statistic*.csv", "op_summary*.csv")
        if require_communication
        else ("op_statistic*.csv", "op_summary*.csv")
    )
    missing = {"available": False, "reason": "incomplete_device_coverage"}
    for worker, family, report in _csv_files(directory, patterns, checksum):
        devices = set()
        rows = _device_rows(report, devices)
        if family == "op_summary*.csv":
            observed[worker], details[worker] = _events(rows, start, end)
        else:
            _statistics(rows, expected.setdefault(worker, {}), family.startswith("comm"))
        if len(devices) != 1:
            raise ValueError("Expected one active device per report")
        device = devices.pop()
        # Bind the CSV to the raw PROF_* directory that produced it. Comparing
        # only the set of IDs would accept two workers' swapped exports.
        if capture_devices.get(worker.parent) != device:
            return missing, None
        previous, families = sources.setdefault(worker, (device, set()))
        if previous != device or family in families:
            raise ValueError("Duplicate or inconsistent worker report")
        families.add(family)

    devices = sorted(d for d, _ in sources.values())
    families = {frozenset(group) for _, group in sources.values()}
    expected_comm = {True, False} if require_communication else {False}
    if (len(sources) != len(capture_devices) or len(set(devices)) != len(capture_devices)
            or families != {frozenset(patterns)}
            or set(details) != set(sources)
            or any(not _consistent_totals(observed[w], expected[w]) for w in sources)
            or any(
                ({op["communication"] for op in d["operators"]} != expected_comm)
                if require_communication
                else (False not in {op["communication"] for op in d["operators"]})
                for d in details.values()
            )):
        return missing, None
    by_device = [{"device": sources[w][0], **detail} for w, detail in details.items()]
    by_device.sort(key=lambda item: item["device"])
    all_ops = [op for rank in by_device for op in rank["operators"]]
    totals = _Operators(decoder)
    for op in all_ops:
        totals.add(op["name"], op["total_ns"] / 1000, op["calls"])
    operators = totals.ranked()
    has_comm = any(op["communication"] for op in all_ops)
    return ({"available": True, "backend": "torch_npu", "decoder": decoder,
             "raw_sha256": checksum.hexdigest(), "operators": operators, "devices": devices,
             span_field: end - start, "communication": has_comm},
            {"window": window, "devices": by_device})


def read_capture(path):
    """Treat invalid collector output as a gap. Do not forward arbitrary child fields."""
    invalid = {"available": False, "reason": "invalid_diagnostic_output"}
    try:
        raw = read_regular(path, 16384)
        if len(raw) > 16384:
            return invalid
        item = json.loads(raw)
        if item.get("available") is False and item.get("reason") in (
                "msprof_unavailable", "nsys_unavailable", "operator_timing_unavailable",
                "replay_failed", "incomplete_device_coverage", "profile_export_failed"):
            return {"available": False, "reason": item["reason"]}
        if (item["available"] is not True or (item["backend"], item["decoder"]) not in (
                ("msprof", DecoderVersion.MSPROF), ("msprof", "msprof-op-summary-csv-v1"),
                ("msprof", _MSPROF_SEARCH), ("nsys", DecoderVersion.NSYS_V2),
                ("torch_npu", MSPROF_TTFT), ("torch_npu", MSPROF_PD_DECODE))
                or not re.fullmatch(r"[0-9a-f]{64}", item["raw_sha256"])
                or not 0 < len(item["operators"]) <= _TOP):
            return invalid
        totals = _Operators(item["decoder"])
        for row in item["operators"]:
            if (type(row["calls"]) is not int or row["calls"] < 1
                    or type(row["total_us"]) not in (float, int)):
                return invalid
            totals.add(row["name"], row["total_us"], row["calls"])
        expected = {"available": True, "backend": item["backend"], "decoder": item["decoder"],
                    "raw_sha256": item["raw_sha256"], "operators": totals.ranked()}
        if item["decoder"] == _MSPROF_SEARCH:
            omitted = item["omitted_operator_names"]
            if (type(omitted) is not int or not 0 <= omitted <= _MAX_NAMES - len(item["operators"])
                    or (omitted and len(item["operators"]) != _TOP)):
                return invalid
            expected["omitted_operator_names"] = omitted
        if item["decoder"] in (MSPROF_TTFT, MSPROF_PD_DECODE):
            span_field = "ttft_ns" if item["decoder"] == MSPROF_TTFT else "decode_span_ns"
            devices = item["devices"]
            comm = item.get("communication")
            valid_comm = (comm is True) if item["decoder"] == MSPROF_TTFT else (type(comm) is bool)
            if (type(item.get(span_field)) is not int or item[span_field] <= 0
                    or not valid_comm or not isinstance(devices, list)
                    or not 0 < len(devices) <= MAX_TRACES
                    or any(type(d) is not int or d < 0 for d in devices)
                    or devices != sorted(set(devices))):
                return invalid
            if item["decoder"] == MSPROF_PD_DECODE and len(devices) > 1 and comm is not True:
                return invalid
            expected.update(
                devices=devices, **{span_field: item[span_field], "communication": comm},
            )
        if item != expected:
            return invalid
        return item
    except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError,
            RecursionError):
        return invalid


def summarize(directory, backend):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid trace directory")
    checksum = hashlib.sha256()
    if backend == "msprof" and any(directory.rglob("msprof_*.json")):
        decoder = _MSPROF_SEARCH
        raw = collect_traces(directory, raw_limit(DecoderVersion.MSPROF), archive=True,
                             pattern="msprof_*.json")
        checksum.update(raw)
        totals = _Operators(decoder)
        accumulate_msprof_devices(raw, totals.add)
    elif backend == "msprof":
        decoder = "msprof-op-summary-csv-v1"
        totals = _Operators(decoder)
        for row in _csv_rows(directory, checksum):
            totals.add(*row)
    else:
        decoder = DecoderVersion.NSYS_V2
        raw = read_regular(directory / "report.sqlite", raw_limit(decoder))
        checksum.update(raw)
        totals = _Operators(decoder)
        for row in decode_bytes(raw, decoder)["operators"]:
            if row["kind"] == "device":
                totals.add(row["name"], row["self_us"], row["calls"])
    operators = totals.ranked()
    result = {"available": True, "backend": backend, "decoder": decoder,
              "raw_sha256": checksum.hexdigest(), "operators": operators}
    if decoder == _MSPROF_SEARCH:
        result["omitted_operator_names"] = len(totals.calls) - len(operators)
    return result
