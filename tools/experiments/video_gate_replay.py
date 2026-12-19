"""Compare recorded video screens with independent fixed-target scores, offline.

Consume validated exports. Never run a scorer, change a gate or issue a retention
verdict. See docs/guides/video-quality.md for the input and trust boundary.
"""

import argparse
import json
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

PROXY = re.compile(r"(blurred_frame|appearance_shift_frame):(0|[1-9][0-9]*)")
REASONS = {"PASS": "pixel_similarity", "CONTINUE": "requires_vbench", "FAIL": "output_defect"}


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier")
    return value


def _unique(values):
    if not isinstance(values, list) or not values or len({_name(v) for v in values}) != len(values):
        raise ValueError("Expected a nonempty list of distinct identifiers")
    return values


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite score or bound")
    return Decimal(str(value))


def _screen(screen, frames):
    verdict, defects = screen["verdict"], screen["defects"]
    if (verdict not in REASONS or screen["reason"] != REASONS[verdict]
            or not isinstance(defects, list) or bool(defects) != (verdict == "FAIL")):
        raise ValueError("Inconsistent screen assessment")
    if screen.get("contract_errors"):
        if screen["contract_errors"] != defects:
            raise ValueError("Inconsistent contract failure")
        return {"hard": _unique(defects), "flagged_frames": {}}
    if not defects:
        return {}
    flags = {}
    hard = []
    for defect in _unique(defects):
        match = PROXY.fullmatch(defect)
        if not match:
            # Contract violations, black video and unknown defect types stay hard.
            hard.append(defect)
            continue
        index = int(match[2])
        if index >= frames:
            raise ValueError("Frame outside the target")
        flags.setdefault(match[1], []).append(index)
    # A single black frame can present as a proxy failure without black_video.
    # Only classify existing rejections here. Do not add a new online threshold.
    if flags and not hard:
        black = screen["black_frames"]
        if (not isinstance(black, list)
                or any(type(i) is not int or not 0 <= i < frames for i in black)
                or black != sorted(set(black))):
            raise ValueError("Invalid black frame evidence")
        if black:
            hard.extend(f"black_frame:{i}" for i in black)
    return {"hard": hard, "flagged_frames": {k: sorted(v) for k, v in flags.items()}}


def _reference(reference, target, candidate_id, requests, dimensions):
    if reference is None:
        return {"verdict": "INCONCLUSIVE"}
    if (reference["target_id"] != target["target_id"]
            or reference["candidate_id"] != candidate_id
            or reference["request_ids"] != list(requests)
            or set(_unique(reference["comparison_dimensions"])) != dimensions
            or _number(reference["max_loss_pct"]) != _number(target["max_loss_pct"])
            or _number(reference["baseline_total"]) != _number(target["baseline_total"])):
        raise ValueError("Reference does not match the frozen comparison")
    baseline = _number(reference["baseline_total"])
    candidate = _number(reference["candidate_total"])
    loss = (baseline - candidate) / baseline * 100
    if not math.isfinite(float(loss)):
        raise ValueError("Nonfinite relative loss")
    verdict = "PASS" if loss <= _number(target["max_loss_pct"]) else "FAIL"
    if reference.get("verdict", verdict) != verdict:
        raise ValueError("Reference verdict disagrees with the supplied totals")
    return {"verdict": verdict, "relative_loss_pct": float(loss)}


def _candidate(row, target, requests, dimensions):
    screens = row["screens"]
    if not isinstance(screens, dict) or set(screens) != set(requests):
        raise ValueError("Replay requires every screen, including those after an early rejection")
    affected = {}
    for key, scored in requests.items():
        detail = _screen(screens[key], target["frames"])
        if detail:
            affected[key] = {"scored_dimensions": scored, **detail}

    # Simulate the original short circuit but keep the entire shadow pass visible.
    first = next(iter(affected), None)
    if first is not None:
        route = "reject"
    elif all(s["verdict"] == "PASS" for s in screens.values()):
        route = "pixels"
    else:
        route = "vbench"

    reference = _reference(row["reference"], target, row["id"], requests, dimensions)
    label = reference["verdict"]
    if label == "INCONCLUSIVE":
        comparison = "unscored"
    elif route == "vbench":
        comparison = "fallback"
    elif route == "reject" and label == "PASS":
        comparison = "reject_vs_pass"
    elif route == "pixels" and label == "FAIL":
        comparison = "accept_vs_fail"
    else:
        comparison = "agree"

    # A passing aggregate cannot resolve a local anomaly. Check for later hard
    # defects before proposing review of an early proxy-only rejection.
    if any(item["hard"] for item in affected.values()):
        action = "hard_reject"
    elif label == "INCONCLUSIVE":
        action = "need_reference"
    elif comparison in ("reject_vs_pass", "accept_vs_fail"):
        action = "review_disagreement"
    elif comparison == "fallback":
        action = "no_shortcut"
    else:
        action = "no_disagreement"
    return {"id": row["id"], "route": route, "first_reject": first, "affected": affected,
            "reference": reference, "comparison": comparison, "action": action}


def replay(study):
    """One cohort, one baseline and one tolerance. The unit is a candidate."""
    target = study["target"]
    _name(target["target_id"])
    if (type(target["frames"]) is not int or target["frames"] <= 0
            or _number(target["baseline_total"]) <= 0
            or not 0 <= _number(target["max_loss_pct"]) < 100):
        raise ValueError("Invalid target")
    _unique([item["id"] for item in target["requests"]])
    requests = {item["id"]: item["dimensions"] for item in target["requests"]}
    dimensions = set()
    for scored in requests.values():
        if scored != []:
            dimensions.update(_unique(scored))
    if not dimensions:
        raise ValueError("No comparable dimensions")
    candidates = study["candidates"]
    _unique([row["id"] for row in candidates])
    results = [_candidate(row, target, requests, dimensions) for row in candidates]
    by_route = {route: Counter(row["reference"]["verdict"] for row in results
                               if row["route"] == route)
                for route in ("reject", "pixels", "vbench")}
    return {"by_route": by_route, "diagnostic_only": True, "target": target, "candidates": results,
            "counts": dict(Counter(row["comparison"] for row in results))}


def _object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Validated JSON export for one frozen target")
    args = parser.parse_args()
    try:
        data = json.loads(args.study.read_text(encoding="utf-8"), object_pairs_hook=_object)
        print(json.dumps(replay(data), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
