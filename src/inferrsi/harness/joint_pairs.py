"""Pair joint-close samples before deciding whether to promote.

A value enters the gate only beside its partner from the same replica, workload,
and repetition. Incomplete pairs are dropped. Fewer complete pairs than the
frozen minimum retains the incumbent.
"""

from __future__ import annotations


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def pair_samples(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return complete pairs and the pairs dropped because an arm is missing."""
    grouped: dict[tuple, dict] = {}
    for sample in samples:
        key = (sample["replica"], sample["workload"], sample["repetition"])
        grouped.setdefault(key, {})[sample["side"]] = sample
    pairs, dropped = [], []
    for replica, workload, repetition in sorted(grouped):
        arms = grouped[(replica, workload, repetition)]
        ready = {
            side: arms[side]
            for side in ("incumbent", "candidate")
            if side in arms and arms[side].get("ok", True)
        }
        if set(ready) == {"incumbent", "candidate"}:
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
        missing = [side for side in ("incumbent", "candidate") if side not in ready]
        dropped.append(
            {
                "replica": replica,
                "workload": workload,
                "repetition": repetition,
                "reason": "missing " + " and ".join(missing),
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
