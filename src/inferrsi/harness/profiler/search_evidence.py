"""Project the same vendor decoders into bounded, path-free search feedback."""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter

from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion, raw_limit
from .capture import collect_traces
from .decoders import decode_bytes


def _summary(rows):
    totals, calls = Counter(), Counter()
    for name, duration, count in rows:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.:+-]{0,127}", name):
            name = "other"
        if not math.isfinite(duration) or duration < 0 or len(calls) > 65536:
            raise ValueError("Invalid operator timing")
        totals[name] += duration
        calls[name] += count
    if not 0 < sum(totals.values()) < math.inf:
        raise ValueError("Missing device activity")
    return [{"name": name, "calls": calls[name], "total_us": duration}
            for name, duration in totals.most_common(16)]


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
                ("nsys", DecoderVersion.NSYS_V2))
                or not re.fullmatch(r"[0-9a-f]{64}", item["raw_sha256"])
                or not 0 < len(item["operators"]) <= 16):
            return invalid
        rows = []
        for row in item["operators"]:
            if (type(row["calls"]) is not int or row["calls"] < 1
                    or type(row["total_us"]) not in (float, int)):
                return invalid
            rows.append((row["name"], row["total_us"], row["calls"]))
        if item != {"available": True, "backend": item["backend"], "decoder": item["decoder"],
                    "raw_sha256": item["raw_sha256"], "operators": _summary(rows)}:
            return invalid
        return item
    except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError,
            RecursionError):
        return invalid


def summarize(directory, backend):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid trace directory")
    checksum = hashlib.sha256()
    if backend == "msprof" and not any(directory.rglob("msprof_*.json")):
        decoder = "msprof-op-summary-csv-v1"
        operators = _summary(_csv_rows(directory, checksum))
    else:
        if backend == "msprof":
            decoder = DecoderVersion.MSPROF
            raw = collect_traces(directory, raw_limit(decoder), archive=True,
                                 pattern="msprof_*.json")
        else:
            decoder = DecoderVersion.NSYS_V2
            raw = read_regular(directory / "report.sqlite", raw_limit(decoder))
        checksum.update(raw)
        overview = decode_bytes(raw, decoder)
        summaries = ([item["summary"] for item in overview["traces"]]
                     if "traces" in overview else [overview])
        operators = _summary((row["name"], row["self_us"], row["calls"])
                             for summary in summaries for row in summary["operators"]
                             if row["kind"] == "device")
    return {"available": True, "backend": backend, "decoder": decoder,
            "raw_sha256": checksum.hexdigest(), "operators": operators}
