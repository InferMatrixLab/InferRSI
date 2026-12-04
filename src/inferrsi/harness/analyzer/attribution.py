"""Order diagnostic suggestions by observed time within each evidence domain."""

import hashlib
import json
from collections import defaultdict

from ..profiler.timeline import OmniLedger, union
from ..records.optimization_log import read_regular


def bounded_json(path, limit):
    raw = read_regular(path, limit)
    if len(raw) > limit:
        raise ValueError("diagnostic input exceeds byte limit")
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("expected a diagnostic JSON object")
    return document, hashlib.sha256(raw).hexdigest()


def suggestions(summary, capture_id, digest, ledger=None, session_id=None):
    reference = {
        "capture_id": capture_id,
        "decoder_version": summary["decoder_version"],
        "raw_sha256": digest,
    }
    ordered = []
    if ledger is not None:
        document, ledger_digest = ledger
        document = OmniLedger.session(document, session_id)
        stages = defaultdict(list)
        for span in OmniLedger().spans(document):
            if span.kind == "stage":
                stages[span.name].append((span.start_ns, span.end_ns))
        incomplete = bool(
            document["dropped_turns"]
            or document["dropped_spans"]
            or any(not t["final"] or t["late_spans"] for t in document["turns"])
        )
        totals = {
            name: sum(b - a for a, b in union(intervals)) / 1000
            for name, intervals in stages.items()
        }
        for name in sorted(totals, key=lambda s: (-totals[s], s))[:8]:
            ordered.append(
                {
                    "kind": "stage",
                    "name": name,
                    "observed_us": totals[name],
                    "coverage": "partial_ledger" if incomplete else "recorded_stage_work",
                    "evidence": {
                        **reference,
                        "ledger_sha256": ledger_digest,
                        "session_id": session_id,
                        "query": ["stage_busy_union", name],
                        "clock": "CLOCK_MONOTONIC/session_opened",
                    },
                }
            )
    for trace in summary.get("traces", [{"member": None, "summary": summary}]):
        item = trace["summary"]
        if "operators" not in item:
            continue
        coverage = item["coverage"]
        evidence = {
            **reference,
            "member": trace["member"],
            "clock": coverage["clock"],
            "rank": coverage["rank"],
        }
        rows = []
        for index, device in enumerate(item["devices"]):
            for name, duration in device["category_us"].items():
                rows.append(
                    ("device_category", name, duration, ["devices", index, "category_us", name])
                )
        for index, row in enumerate(item["operators"]):
            rows.append(("operator", row["name"], row["self_us"], ["operators", index, "self_us"]))
        for kind, name, duration, query in sorted(rows, key=lambda r: (-r[2], r[0], r[1], r[3]))[
            :8
        ]:
            ordered.append(
                {
                    "kind": kind,
                    "name": name,
                    "observed_us": duration,
                    "coverage": "single_trace",
                    "evidence": {**evidence, "query": query},
                }
            )
    return ordered
