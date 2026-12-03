"""Pair joint-close samples before deciding whether to promote.

A value enters the gate only beside its partner from the same replica, workload,
and repetition. Incomplete pairs are dropped. Fewer complete pairs than the
frozen minimum retains the incumbent.
"""

from __future__ import annotations

import math


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _invalid_measurement(sample: dict) -> bool:
    """A measurement is a finite number marked ok. Booleans and infinities are not."""
    value = sample.get("value")
    return (
        sample.get("ok") is not True
        or type(value) not in (int, float)
        or isinstance(value, bool)
        or not math.isfinite(value)
    )


def _same_receipt(kept: dict, sample: dict) -> bool:
    """One receipt is one arm only when the value and validity also match."""
    receipt = kept.get("receipt")
    return (
        bool(receipt)
        and receipt == sample.get("receipt")
        and kept.get("value") == sample.get("value")
        and kept.get("ok") is sample.get("ok")
    )


def _arm(samples: list[dict]) -> tuple[dict | None, str | None]:
    """Keep one valid arm, or say why this side cannot be used."""
    if not samples:
        return None, "missing"
    if any(_invalid_measurement(sample) for sample in samples):
        return None, "invalid measurement"
    kept = samples[0]
    for sample in samples[1:]:
        if _same_receipt(kept, sample):
            continue
        return None, "conflicting receipts"
    return kept, None


def pair_samples(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return complete pairs and the pairs dropped for a missing or conflicting arm."""
    grouped: dict[tuple, dict[str, list]] = {}
    for sample in samples:
        key = (sample["replica"], sample["workload"], sample["repetition"])
        grouped.setdefault(key, {}).setdefault(sample["side"], []).append(sample)
    pairs, dropped = [], []
    for replica, workload, repetition in sorted(grouped):
        arms = grouped[(replica, workload, repetition)]
        ready, reasons = {}, []
        for side in ("incumbent", "candidate"):
            arm, reason = _arm(arms.get(side, []))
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


def joint_verdict(samples: list[dict], *, minimum_pairs: int, better: str = "lower") -> dict:
    """Promote only from complete pairs, and only when they meet the frozen minimum."""
    if better not in ("lower", "higher"):
        raise ValueError("better must be lower or higher")
    if type(minimum_pairs) is not int or minimum_pairs < 1:
        raise ValueError("minimum_pairs must be a positive integer")
    pairs, dropped = pair_samples(samples)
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
    return {
        "verdict": "promote" if improved else "retain",
        "reason": "complete pairs" if improved else "not strictly better",
        "incumbent": incumbent,
        "candidate": candidate,
        "pairs": len(pairs),
        "dropped": dropped,
    }
