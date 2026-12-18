"""Pair joint-close samples before deciding whether to promote.

A value enters the gate only beside its partner from the same replica, workload,
and repetition. Incomplete pairs are dropped. Fewer complete pairs than the
frozen minimum retains the incumbent.
"""

from __future__ import annotations

import math
from fractions import Fraction


def _median(values: list):
    """Even-count medians keep exact order. Float averages do not sum in binary float."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    left, right = ordered[mid - 1], ordered[mid]
    return (Fraction(left) + Fraction(right)) / 2


def _reported_pct(change):
    """One JSON rounding of an exact percent. Comparison still uses the Fraction."""
    if change is None:
        return None
    try:
        reported = float(change)
    except OverflowError:
        return None
    return reported if math.isfinite(reported) else None


def _reported_median(value):
    """JSON-safe finite median for records. Comparison still uses the exact value."""
    if isinstance(value, Fraction):
        try:
            reported = float(value)
        except OverflowError:
            return None
        return reported if math.isfinite(reported) else None
    if type(value) is int:
        return value
    if type(value) is float:
        try:
            return value if math.isfinite(value) else None
        except OverflowError:
            return None
    return None


def _invalid_measurement(sample: dict) -> bool:
    """A measurement is a finite positive number marked ok. Booleans and infinities are not."""
    value = sample.get("value")
    if (
        sample.get("ok") is not True
        or type(value) not in (int, float)
        or isinstance(value, bool)
    ):
        return True
    try:
        return not math.isfinite(value) or value <= 0
    except OverflowError:
        return True


def _binding(sample: dict) -> tuple:
    return (sample["replica"], sample["workload"], sample["repetition"], sample["side"])


def _frozen_binding(binding):
    """A key uses str replica and workload, int repetition, and one of the two sides."""
    if not isinstance(binding, dict):
        return None
    needed = ("replica", "workload", "repetition", "side")
    if any(key not in binding for key in needed):
        return None
    replica = binding["replica"]
    workload = binding["workload"]
    repetition = binding["repetition"]
    side = binding["side"]
    if type(replica) is not str or type(workload) is not str or type(repetition) is not int:
        return None
    if side not in ("incumbent", "candidate"):
        return None
    return (replica, workload, repetition, side)


def _declared_binding(sample: dict):
    """The frozen plan names one key. A replay does not get to choose another."""
    return _frozen_binding(sample.get("receipt_binding"))


def _hashable(value) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _copies_disagree(group: list[dict]) -> bool:
    """Every copy of one receipt must share one finite positive value and validity true."""
    if any(_invalid_measurement(sample) for sample in group):
        return True
    unhashable = any(
        not _hashable(sample.get("value")) or not _hashable(sample.get("ok"))
        for sample in group
    )
    if unhashable:
        return True
    measurements = {(sample.get("value"), sample.get("ok")) for sample in group}
    return len(measurements) != 1


def _plan_key(receipt_plan, receipt):
    """Return absent, invalid, or the verified key. A partial entry is not absent."""
    if not receipt_plan or receipt not in receipt_plan:
        return "absent", None
    key = _frozen_binding(receipt_plan[receipt])
    if key is None or not _hashable(key):
        return "invalid", None
    return "ok", key


def _pair_key(sample):
    """The pair a bad sample belongs to, when the three fields have the frozen types."""
    if not isinstance(sample, dict):
        return None
    replica = sample.get("replica")
    workload = sample.get("workload")
    repetition = sample.get("repetition")
    if type(replica) is not str or type(workload) is not str or type(repetition) is not int:
        return None
    return (replica, workload, repetition)


def _usable_sample(sample) -> bool:
    """A sample that cannot be keyed is dropped. It must not abort the close."""
    if _pair_key(sample) is None:
        return False
    if sample.get("side") not in ("incumbent", "candidate"):
        return False
    receipt = sample.get("receipt")
    return not receipt or _hashable(receipt)


def _receipt_bindings(samples: list[dict], receipt_plan=None) -> tuple[dict, set]:
    """Keep a receipt only on its verified plan key. A self-report does not choose."""
    grouped: dict[str, list] = {}
    for sample in samples:
        if not _usable_sample(sample):
            continue
        receipt = sample.get("receipt")
        if receipt:
            grouped.setdefault(receipt, []).append(sample)
    frozen, conflicts = {}, set()
    for receipt, group in grouped.items():
        raw_bindings = [_binding(sample) for sample in group]
        declared_items = [item for item in (_declared_binding(sample) for sample in group) if item]
        if any(not _hashable(item) for item in raw_bindings + declared_items):
            conflicts.add(receipt)
            continue
        bindings = set(raw_bindings)
        declared = set(declared_items)
        if declared and not declared <= bindings:
            conflicts.add(receipt)
            continue
        status, plan_key = _plan_key(receipt_plan, receipt)
        if status == "invalid" or (status == "ok" and _copies_disagree(group)):
            conflicts.add(receipt)
            continue
        if status == "ok":
            frozen[receipt] = plan_key
            continue
        if len(bindings) == 1:
            continue
        conflicts.add(receipt)
    return frozen, conflicts


def _same_receipt(kept: dict, sample: dict) -> bool:
    """One receipt is one arm only when the value and validity also match."""
    receipt = kept.get("receipt")
    return (
        bool(receipt)
        and receipt == sample.get("receipt")
        and kept.get("value") == sample.get("value")
        and kept.get("ok") is sample.get("ok")
    )


def _arm(samples: list[dict], frozen: dict, conflicts: set) -> tuple[dict | None, str | None]:
    """Keep one valid arm, or say why this side cannot be used."""
    if not samples:
        return None, "missing"
    if any(_invalid_measurement(sample) for sample in samples):
        return None, "invalid measurement"
    if any(sample.get("receipt") in conflicts for sample in samples):
        return None, "conflicting receipt binding"
    usable = [
        sample for sample in samples
        if not sample.get("receipt") or sample.get("receipt") not in frozen
        or _binding(sample) == frozen[sample["receipt"]]
    ]
    if not usable:
        return None, "receipt already bound"
    kept = usable[0]
    samples = usable
    for sample in samples[1:]:
        if _same_receipt(kept, sample):
            continue
        return None, "conflicting receipts"
    return kept, None


def pair_samples(samples: list[dict], receipt_plan=None) -> tuple[list[dict], list[dict]]:
    """Return complete pairs and the pairs dropped for a missing or conflicting arm."""
    frozen, conflicts = _receipt_bindings(samples, receipt_plan)
    grouped: dict[tuple, dict[str, list]] = {}
    poisoned = set()
    names_no_pair = False
    for sample in samples:
        if not _usable_sample(sample):
            key = _pair_key(sample)
            if key is None:
                names_no_pair = True
            else:
                poisoned.add(key)
            continue
        key = (sample["replica"], sample["workload"], sample["repetition"])
        grouped.setdefault(key, {}).setdefault(sample["side"], []).append(sample)
    if names_no_pair:
        poisoned.update(grouped)
    for key in poisoned:
        grouped.setdefault(key, {})
    pairs, dropped = [], []
    for replica, workload, repetition in sorted(grouped):
        if (replica, workload, repetition) in poisoned:
            dropped.append(
                {
                    "replica": replica,
                    "workload": workload,
                    "repetition": repetition,
                    "reason": "unkeyable sample",
                }
            )
            continue
        arms = grouped[(replica, workload, repetition)]
        ready, reasons = {}, []
        for side in ("incumbent", "candidate"):
            arm, reason = _arm(arms.get(side, []), frozen, conflicts)
            if arm is None:
                reasons.append(f"{side} {reason}")
            else:
                ready[side] = arm
        if not reasons:
            pairs.append(
                {
                    "replica": replica,
                    "workload": workload,
                    "repetition": repetition,
                    "incumbent": ready["incumbent"]["value"],
                    "candidate": ready["candidate"]["value"],
                }
            )
            continue
        dropped.append(
            {
                "replica": replica,
                "workload": workload,
                "repetition": repetition,
                "reason": "; ".join(reasons),
            }
        )
    return pairs, dropped


def _exact_improvement_pct(incumbent, candidate, better: str) -> Fraction | None:
    """Percent gain from exact medians. Non-positive incumbent is not a ratio."""
    inc = incumbent if isinstance(incumbent, Fraction) else Fraction(incumbent)
    cand = candidate if isinstance(candidate, Fraction) else Fraction(candidate)
    if inc <= 0:
        return None
    change = (cand - inc) / inc * 100
    if better == "lower":
        change = -change
    return change


def validate_joint_gate(minimum_pairs: int, better: str, min_improvement_pct) -> None:
    """Check the frozen gate before evaluating a live or retained decision."""
    if better not in ("lower", "higher"):
        raise ValueError("better must be lower or higher")
    if type(minimum_pairs) is not int or minimum_pairs < 1:
        raise ValueError("minimum_pairs must be a positive integer")
    if type(min_improvement_pct) not in (int, float) or isinstance(min_improvement_pct, bool):
        raise ValueError("min_improvement_pct must be a finite non-negative number")
    try:
        finite = math.isfinite(min_improvement_pct)
    except OverflowError:
        finite = False
    if not finite or min_improvement_pct < 0:
        raise ValueError("min_improvement_pct must be a finite non-negative number")


def joint_verdict(
    samples: list[dict],
    *,
    minimum_pairs: int,
    better: str = "lower",
    min_improvement_pct=0,
    receipt_plan=None,
) -> dict:
    """Promote only from complete pairs that clear the frozen minimum and threshold."""
    validate_joint_gate(minimum_pairs, better, min_improvement_pct)
    pairs, dropped = pair_samples(samples, receipt_plan)
    if len(pairs) < minimum_pairs:
        return {
            "verdict": "retain",
            "reason": "below minimum complete pairs",
            "pairs": len(pairs),
            "dropped": dropped,
        }
    incumbent = _median([item["incumbent"] for item in pairs])
    candidate = _median([item["candidate"] for item in pairs])
    improved = candidate < incumbent if better == "lower" else candidate > incumbent
    change = _exact_improvement_pct(incumbent, candidate, better)
    reported = {
        "incumbent": _reported_median(incumbent),
        "candidate": _reported_median(candidate),
        "improvement_pct": _reported_pct(change),
        "pairs": len(pairs),
        "dropped": dropped,
    }
    if not improved:
        return {
            "verdict": "retain",
            "reason": "not strictly better",
            **reported,
        }
    threshold = Fraction(str(min_improvement_pct))
    if change is None or change < threshold:
        return {
            "verdict": "retain",
            "reason": "below min_improvement_pct",
            **reported,
        }
    return {
        "verdict": "promote",
        "reason": "complete pairs",
        **reported,
    }
