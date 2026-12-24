"""Describe comparable latency measurements without ranking or selecting candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LatencySample:
    round_number: int
    end_to_end_s: float
    engine_s: float | None = None

    def measurements(self) -> dict:
        total = self.end_to_end_s
        if type(total) not in (float, int) or not math.isfinite(total * 1000) or total <= 0:
            raise ValueError("Expected a positive finite latency")
        point = {"round": self.round_number, "end_to_end_ms": round(total * 1000, 3)}
        engine = self.engine_s
        if type(engine) in (float, int) and 0 < engine <= total:
            point.update(engine_ms=round(engine * 1000, 3),
                         residual_ms=round((total - engine) * 1000, 3))
        return point


def latency_feedback(baseline_s: float, reduction_pct: float, samples: list[LatencySample],
                     *, provisional: bool) -> dict:
    """Report observed changes, never claim a difference of medians is a stage time."""
    if type(reduction_pct) not in (float, int) or not 0 < reduction_pct < 100:
        raise ValueError("Invalid latency reduction goal")
    if not samples:
        raise ValueError("No comparable observation")
    points = [LatencySample(0, baseline_s).measurements(), *(s.measurements() for s in samples)]
    current = points[-1]
    target = baseline_s * 1000 * (1 - reduction_pct / 100)
    result = {
        "phase": "provisional" if provisional else "settled",
        "quality": "pending" if provisional else "passed",
        "target_ms": round(target, 3),
        "remaining_gap_ms": round(max(0, samples[-1].end_to_end_s * 1000 - target), 3),
        "history": points,
    }
    previous = points[-2]
    result["change_since_previous_ms"] = {
        k.removesuffix("_ms"): round(current[k] - previous[k], 3)
        for k in ("end_to_end_ms", "engine_ms", "residual_ms") if k in current and k in previous
    }
    if "engine_ms" in current:
        result["residual_attribution"] = "unknown"
        last = samples[-1]
        result["residual_share_pct"] = round(100 * (1 - last.engine_s / last.end_to_end_s), 2)
        result["engine_above_target_ms"] = round(max(0, last.engine_s * 1000 - target), 3)
    return result
