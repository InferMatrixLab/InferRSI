"""Frozen pre-proposal diagnostics shared by projects and packaged searches."""

from __future__ import annotations

from typing import Literal, get_args

from ..records.artifact_primitives import digest

Mode = Literal["auto", "each", "first", "off"]
MODES = get_args(Mode)
DEFAULT_MODE = "auto"
DEFAULT_STALL = 3


def enabled(mode):
    return mode not in (None, "off")


def allows_request(mode):
    return mode == "auto"


def freeze(mode):
    if mode is None:
        return {}
    if mode not in MODES:
        raise ValueError("Unknown search profiling mode")
    return {"search_profiling": {"version": 1, "mode": mode, "stall_rounds": DEFAULT_STALL}}


def streak(previous_failures, interval):
    """Include the current failure and reset after each diagnostic interval."""
    count = 0
    for failed in previous_failures:
        count = (count + 1) % interval if failed else 0
    return count + 1


def decide(policy, history, *, requested=False):
    """Profile the retained input to the next proposal. Never look across arms or epochs."""
    mode = policy["mode"]
    if not enabled(mode):
        return None
    if not history:
        return "baseline"
    if mode == "first":
        return None
    if requested and allows_request(mode):
        return "requested"
    if mode == "each":
        return "each"
    # A first advance, then a doubling of cumulative gain since the last capture.
    # No hardware-specific latency threshold or change to the scoring gates.
    previous = history[-1]
    if previous["outcome"] == "adopted":
        first = history[0]["best_score_before"]
        if first is None:
            return "advance"
        anchor = next((row["best_score_before"] for row in reversed(history)
                       if row["captured"]), first)
        if anchor is None or abs(previous["score"] - first) >= 2 * abs(anchor - first):
            return "advance"
        return None
    interval = policy["stall_rounds"]
    start = next((i for i in range(len(history) - 1, -1, -1) if history[i]["captured"]), 0)
    failures = (row["outcome"] != "adopted" for row in history[start:-1])
    return "stalled" if streak(failures, interval) == interval else None


def history(state):
    records = state.get("attempts", state["rounds"])
    captured = {p["binding"]["before_round"] for p in state.get("search_profiles", ())
                if p["binding"]["reference_epoch"] == state.get("reference_epoch")}
    return [
        {**r["selection"], "captured": r.get("round_number", i) in captured}
        for i, r in enumerate(records, 1)
        if r.get("kind") == "round" and "selection" in r
        and r.get("reference_epoch") == state.get("reference_epoch")
        and r["assessment"].get("verdict") != "INCONCLUSIVE"
    ]


def verified_schedule(plan, state):
    """Check every proposed round of a packaged run against the frozen strategy."""
    policy = plan.get("search_profiling")
    profiles = {p["binding"]["before_round"]: p for p in state.get("search_profiles", ())}
    if not policy:
        return not profiles
    for i in range(len(state["rounds"])):
        item = profiles.get(i + 1)
        reason = decide(policy, history({**state, "rounds": state["rounds"][:i]}),
                        requested=bool(item and item["trigger"] == "requested"))
        if (item["trigger"] if item else None) != reason:
            return False
    return True


def feedback(state):
    """Only the session's bounded, path-free evidence is delivered to either agent."""
    profiles = state.get("search_profiles")
    if profiles and state["state"] == "active" and profiles[-1]["binding"] == binding(state):
        return {"profiling": profiles[-1]}
    return {}


def binding(state):
    return {
        "schema_version": 1,
        "plan_digest": state["plan_digest"],
        "before_round": len(state["rounds"]) + 1,
        "reference_epoch": state.get("reference_epoch"),
        "source_sha256": state["best"]["sha256"],
    }


def directory(root, key):
    return root / "search-profiles" / digest(key)
