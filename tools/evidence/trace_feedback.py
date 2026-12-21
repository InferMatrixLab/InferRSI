"""Aggregate voluntary session counts offline. Supply one feedback.json per session."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from .evidence_archives import parse_json
from .optimization_records import regular

HEADER = {"schema_version": 1, "kind": "search_counts", "generator": "inferrsi.session-trace.v1",
          "allowed_use": "review_only", "eligible_for_evolver": False}
COUNTS = ("finds", "reads", "unavailable_captures", "attempts", "attempts_with_citations",
          "unresolved_citations", "hits", "delivered_hits", "cited_hits", "adopted_hits")
OUTCOMES = ("adopted", "accepted", "rejected", "pending", "interrupted", "inconclusive",
            "not_recorded")


def _read(path, seen):
    with regular(Path(path)).open("rb") as stream:
        info = os.fstat(stream.fileno())
        identity = (info.st_dev, info.st_ino)
        if identity in seen or info.st_size > 16384:
            raise ValueError("Duplicate or oversized feedback")
        seen.add(identity)
        doc = parse_json(stream.read(16385).decode("utf-8"))
    if (not isinstance(doc, dict) or doc.keys() != {*HEADER, *COUNTS, "outcomes", "final_recorded"}
            or any(type(doc[k]) is not type(v) or doc[k] != v for k, v in HEADER.items())
            or type(doc["final_recorded"]) is not bool
            or any(type(doc[k]) is not int or not 0 <= doc[k] <= sys.maxsize for k in COUNTS)):
        raise ValueError("Expected session counts")
    outcomes = doc["outcomes"]
    if (not isinstance(outcomes, dict) or outcomes.keys() - set(OUTCOMES)
            or any(type(n) is not int or n <= 0 for n in outcomes.values())
            or sum(outcomes.values()) != doc["attempts"]
            or not doc["adopted_hits"] <= doc["cited_hits"] <= doc["delivered_hits"] <= doc["hits"]
            or (doc["hits"] and not doc["finds"])
            or (doc["delivered_hits"] and not doc["reads"])
            or (doc["cited_hits"] and not doc["attempts_with_citations"])
            or (doc["adopted_hits"] and not outcomes.get("adopted"))
            or doc["attempts_with_citations"] > doc["attempts"]
            or (doc["attempts_with_citations"] and not doc["reads"])
            or (not doc["attempts"] and (doc["unresolved_citations"] or doc["final_recorded"]))):
        raise ValueError("Inconsistent session counts")
    return doc


def summarize(paths):
    """Compute pooled attempt ratios and count each file once for session coverage."""
    seen, totals, outcomes = set(), Counter(), Counter()
    for path in paths:
        doc = _read(path, seen)
        totals.update({k: doc[k] for k in COUNTS})
        totals["final_recorded"] += int(doc["final_recorded"])
        outcomes.update(doc["outcomes"])
    if not seen:
        raise ValueError("Supply at least one feedback file")
    attempts = totals["attempts"]
    return {
        "scope": "diagnostic_only", "allowed_use": "review_only", "eligible_for_evolver": False,
        "limitations": "Voluntary submissions cannot establish overall usage or effectiveness.",
        "sessions": len(seen), **totals, "outcomes": {k: outcomes[k] for k in OUTCOMES},
        "hit_delivery_rate": totals["delivered_hits"] / totals["hits"] if totals["hits"] else None,
        "delivered_hit_citation_rate": (totals["cited_hits"] / totals["delivered_hits"]
                                        if totals["delivered_hits"] else None),
        "citation_rate": totals["attempts_with_citations"] / attempts if attempts else None,
        "final_recorded_rate": totals["final_recorded"] / len(seen),
    }


def main(argv):
    if argv == ["--help"]:
        print(__doc__)
        return 0
    try:
        result = summarize(argv)
    except (OSError, ValueError, RecursionError):
        print("Expected distinct, valid session count files.", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
