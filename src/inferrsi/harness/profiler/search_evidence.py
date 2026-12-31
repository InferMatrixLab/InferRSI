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

from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion, raw_limit
from .capture import collect_traces
from .decoders import decode_bytes
from .decoders.archive import accumulate_msprof_devices

_MSPROF_SEARCH = "msprof-search-v2"
_MAX_NAMES = 65_536
_TOP = 16


class _Operators:
    def __init__(self, decoder):
        self.global_ranking = decoder == _MSPROF_SEARCH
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
                "replay_failed"):
            return {"available": False, "reason": item["reason"]}
        if (item["available"] is not True or (item["backend"], item["decoder"]) not in (
                ("msprof", DecoderVersion.MSPROF), ("msprof", "msprof-op-summary-csv-v1"),
                ("msprof", _MSPROF_SEARCH), ("nsys", DecoderVersion.NSYS_V2))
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
