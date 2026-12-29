"""Recompute benefit and target attainment without dispatching any work."""

import math
import sys
from fractions import Fraction

from ..comparison import _direction
from ..summary import median_ratio, paired_ratio
from .inputs import index_results, validate_plan


def _attainment(row, target, eligible):
    if row["disqualified"] or row["budget"] == "over":
        return "invalid"
    if row["selection"] == "unknown":
        return "unknown"
    if row["selection"] == "no_final" or row["quality"] == "failed":
        return "missed"
    if not eligible:
        return "unknown"
    if row["benefit"] < target:
        return "missed"
    return "met" if row["budget"] == "within" else "unknown"


def _position(task, arm, repeat, row):
    target = task.get("target")
    position = {"arm": arm, "repeat": repeat}
    if row is None:
        return {
            **position, "execution_id": None, "pair_key": None,
            "benefit": None, "eligible": False, "budget": "unknown", "gaps": ["missing_round"],
            "attainment": "unknown" if target is not None else None,
        }

    gaps = []
    if row["disqualified"]:
        gaps.append("disqualified")
    if row["selection"] != "sealed":
        gaps.append("selection_" + row["selection"])
    if row["quality"] != "passed":
        gaps.append("quality_" + row["quality"])
    if not row.get("execution_id"):
        gaps.append("missing_execution")
    if not row.get("conditions_verified"):
        gaps.append("conditions_unverified")
    if "pair_keys" in task and row.get("pair_key") != task["pair_keys"][arm][repeat - 1]:
        gaps.append("pair_key_mismatch")
    benefit = row.get("benefit")
    if row["selection"] == "no_final" or row["quality"] != "passed":
        benefit = None
    elif benefit is None:
        gaps.append("missing_benefit")
    if row["budget"] == "over":
        gaps.append("budget_over")
    usage_gaps = ["budget_unknown"] if row["budget"] == "unknown" else []
    return {
        **position, "execution_id": row.get("execution_id"), "pair_key": row.get("pair_key"),
        "benefit": benefit, "eligible": not gaps, "budget": row["budget"],
        "gaps": gaps + usage_gaps,
        "attainment": _attainment(row, target, not gaps) if target is not None else None,
    }


def _target_rates(arms, positions, target):
    counts = {}
    for arm in arms:
        outcomes = [row["attainment"] for row in positions[arm]]
        counts[arm] = {status: outcomes.count(status)
                       for status in ("met", "missed", "invalid", "unknown")}
    n = len(positions[arms[0]])
    bounds = {}
    for arm, count in counts.items():
        low = count["met"]
        bounds[arm] = (low, low + count["unknown"])
    low, high = bounds[arms[0]]
    ref_low, ref_high = bounds[arms[1]]
    return {
        "target": target, "planned_per_arm": n, "counts": counts,
        "rates": {arm: [lo / n, hi / n] for arm, (lo, hi) in bounds.items()},
        "difference": [(low - ref_high) / n, (high - ref_low) / n],
    }


def _median_square(values):
    """Keep the geometric middle exact, including when its square root is irrational."""
    ordered = sorted(values)
    n = len(ordered)
    return ordered[(n - 1) // 2] * ordered[n // 2]


def _task_value(square):
    if square is None:
        return None
    try:
        value = median_ratio((Fraction(1), square))
    except OverflowError:
        return None
    return value if value > 0 else None


def _aggregate(squares):
    """Round the 2N-th root of N squared task ratios once, as in median_ratio.

    Scaling by a power of two puts the root in [2**(bits-1), 2**(bits+1)).
    Keep two guard bits and mark any discarded fraction in the lowest bit.
    """
    if None in squares:
        return None
    if len(squares) == 1:
        return _task_value(squares[0])
    product = math.prod(squares)
    degree = 2 * len(squares)
    bits = sys.float_info.mant_dig + 2
    exponent = product.numerator.bit_length() - product.denominator.bit_length()
    scale = Fraction(2) ** (bits - exponent // degree)
    scaled = product * scale ** degree
    limit = scaled.numerator // scaled.denominator
    root = 0
    for bit in range(bits, -1, -1):
        trial = root | (1 << bit)
        if trial ** degree <= limit:
            root = trial
    if root ** degree != scaled:
        root |= 1
    return float(root / scale)


def _matched(task, arms, positions):
    treatment, reference = arms
    by_key = {key: repeat for repeat, key in enumerate(task["pair_keys"][reference], 1)}
    pairs, ratios = [], []
    for repeat, key in enumerate(task["pair_keys"][treatment], 1):
        other = by_key[key]
        left, right = positions[treatment][repeat - 1], positions[reference][other - 1]
        ratio = None
        if not left["eligible"] or not right["eligible"]:
            gap = "ineligible_position"
        else:
            ratio = paired_ratio(left["benefit"], right["benefit"])
            if ratio is None:
                gap = "unrepresentable_ratio"
            else:
                ratios.append(ratio)
                gap = None
        pairs.append({
            "pair_key": key, "repeats": {treatment: repeat, reference: other},
            "ratio": float(ratio) if ratio is not None else None, "gap": gap,
        })
    return pairs, _median_square(ratios) if ratios else None, len(ratios)


def _independent(arms, positions):
    squares = []
    for arm in arms:
        values = [Fraction(row["benefit"]) for row in positions[arm] if row["eligible"]]
        if not values:
            return None
        squares.append(_median_square(values))
    return squares[0] / squares[1]


def _benefit(plan, task, positions, method):
    arms = plan["arms"]
    counts = {arm: sum(row["eligible"] for row in positions[arm]) for arm in arms}
    if method == "paired":
        pairs, square, eligible = _matched(task, arms, positions)
        unit, planned = "pair", task["repeats"]
        samples = eligible
    else:
        pairs = []
        square = _independent(arms, positions)
        unit, planned = "position", 2 * task["repeats"]
        eligible = sum(counts.values())
        samples = min(counts.values())

    observed = _task_value(square)
    gaps = []
    if eligible != planned:
        gaps.append("incomplete_coverage")
    elif observed is None:
        gaps.append("unrepresentable_ratio")
    if samples < plan["minimum_samples"]:
        gaps.append("below_minimum_samples")
    ratio = {
        "unit": unit, "planned": planned, "eligible": eligible,
        "eligible_positions": counts, "observed": observed,
        "value": observed if eligible == planned else None,
    }
    return pairs, ratio, gaps, square if ratio["value"] is not None else None


def _compare_task(plan, task, indexed, method):
    arms = plan["arms"]
    ref, repeats = task["task_ref"], task["repeats"]
    positions = {
        arm: [_position(task, arm, i, indexed.get((ref, arm, i))) for i in range(1, repeats + 1)]
        for arm in arms
    }
    pairs, ratio, gaps, square = _benefit(plan, task, positions, method)
    protection = None
    if "protected_tolerance" in task:
        tolerance = task["protected_tolerance"]
        protection = {
            "tolerance": tolerance,
            "regression": _direction(ratio["value"], tolerance) < 0 if not gaps else None,
        }
    within = all(row["budget"] == "within" for rows in positions.values() for row in rows)
    direction = _direction(ratio["value"], plan["tolerance"]) if within and not gaps else None
    return {
        "task_ref": ref, "positions": positions, "pairs": pairs,
        "benefit_ratio": ratio, "protection": protection,
        "attainment": _target_rates(arms, positions, task["target"]) if "target" in task else None,
        "same_budget_direction": direction,
        "gaps": gaps if within else [*gaps, "budget_not_verified_within_limits"],
    }, square


def compare(plan: dict, results: list[dict]) -> dict:
    """Compare normalized system rounds in plan order, with the first arm as treatment."""
    method, repeats = validate_plan(plan)
    indexed = index_results(plan, results, method, repeats)
    tasks, squares = [], []
    for task in plan["tasks"]:
        report, square = _compare_task(plan, task, indexed, method)
        tasks.append(report)
        squares.append(square)
    aggregate = _aggregate(squares)
    regressions = [task["task_ref"] for task in tasks
                   if task["protection"] and task["protection"]["regression"]]
    direction = None
    if not regressions and all(task["same_budget_direction"] is not None for task in tasks):
        direction = _direction(aggregate, plan["tolerance"])
    return {
        "schema": "evaluation-comparison-v1", "plan_id": plan["plan_id"],
        "treatment": plan["arms"][0], "reference": plan["arms"][1], "method": method,
        "minimum_samples": plan["minimum_samples"], "tolerance": plan["tolerance"],
        "tasks": tasks, "benefit_ratio": aggregate, "protected_regressions": regressions,
        "same_budget_direction": direction,
    }
