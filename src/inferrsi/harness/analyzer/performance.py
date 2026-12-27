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


def _budget(current: dict, gap: float, change: dict) -> dict:
    """Counterfactuals on the displayed medians, never a stage attribution or a forecast."""
    total = current["end_to_end_ms"]
    result = {"required_reduction_pct": round(100 * gap / total, 2) if total else None,
              "change_pattern": "unknown"}
    engine = current.get("engine_ms")
    if engine:
        result.update(
            residual_only_sufficient=current["residual_ms"] >= gap,
            engine_reduction_pct_if_residual_fixed=round(100 * gap / engine, 2),
        )
    if "engine" in change:
        engine_delta, residual_delta = change["engine"], change["residual"]
        result["change_pattern"] = (
            "engine_down_residual_up" if engine_delta < 0 < residual_delta else
            "residual_down_engine_up" if residual_delta < 0 < engine_delta else
            "no_opposing_changes"
        )
    return result


def candidate_impact(analysis: dict, saving_ms: float, cost_ms: float) -> dict:
    """Apply the owner's exposed saving and extra serial cost to one observation."""
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0
               for v in (saving_ms, cost_ms)):
        raise ValueError("Expected nonnegative finite millisecond estimates")
    current = analysis["history"][-1]
    base = current["end_to_end_ms"]
    if saving_ms > base or not math.isfinite(base - saving_ms + cost_ms):
        raise ValueError("Candidate saving exceeds the observed latency or result is nonfinite")
    projected = round(base - saving_ms + cost_ms, 3)
    return {"basis": "owner_estimate", "base_round": current["round"],
            "saving_ms": saving_ms, "extra_cost_ms": cost_ms,
            "net_saving_ms": round(saving_ms - cost_ms, 3),
            "projected_latency_ms": projected,
            "remaining_gap_ms": round(max(0, projected - analysis["target_ms"]), 3)}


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
    result["target_budget"] = _budget(
        current, result["remaining_gap_ms"], result["change_since_previous_ms"])
    if "engine_ms" in current:
        result["residual_attribution"] = "unknown"
        last = samples[-1]
        result["residual_share_pct"] = round(100 * (1 - last.engine_s / last.end_to_end_s), 2)
        result["engine_above_target_ms"] = round(max(0, last.engine_s * 1000 - target), 3)
    return result
