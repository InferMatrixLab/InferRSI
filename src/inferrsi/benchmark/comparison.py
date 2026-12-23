"""Paired comparison rules over normalized retained facts; no execution or I/O."""

import math
import statistics

DEFAULT_TASKS = ("qwen21-denoise-npu", "moe-forward-npu")
DEFAULT_POLICY = {
    "metrics": ["speedup", "wall_seconds"],
    "tolerances": {"speedup": 0.0, "wall_seconds": 0.0, "tokens": 0.0},
    "minimum_pairs": 1,
}
METRICS = ("speedup", "wall_seconds", "tokens")
STATUSES = ("pending", "running", "completed", "failed", "blocked")


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_policy(policy: dict) -> dict:
    """Return an independent policy, rejecting unknown or ambiguous requirements."""
    if not isinstance(policy, dict) or set(policy) != set(DEFAULT_POLICY):
        raise ValueError("Comparison policy requires metrics, tolerances and minimum_pairs")
    metrics = policy["metrics"]
    if (not isinstance(metrics, list) or not metrics
            or any(not isinstance(metric, str) or metric not in METRICS for metric in metrics)
            or len(set(metrics)) != len(metrics) or "speedup" not in metrics):
        raise ValueError("Select unique comparison metrics including speedup")
    tolerances = policy["tolerances"]
    if (not isinstance(tolerances, dict) or set(tolerances) != set(METRICS)
            or any(not _number(value) or value < 0 for value in tolerances.values())):
        raise ValueError("Metric tolerances must be finite nonnegative relative fractions")
    minimum = policy["minimum_pairs"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum_pairs must be a positive integer")
    return {"metrics": list(metrics), "tolerances": dict(tolerances), "minimum_pairs": minimum}


def _factor(on, off, metric):
    if not _number(on) or not _number(off):
        return None
    if metric == "tokens" and (type(on) is not int or type(off) is not int):
        return None
    if metric == "tokens" and on == off == 0:
        return 1.0
    if on <= 0 or off <= 0:
        return None
    try:
        value = math.exp(math.log(on) - math.log(off) if metric == "speedup"
                         else math.log(off) - math.log(on))
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _direction(factor, tolerance):
    # Reciprocal bounds make swapping on/off symmetric. Tolerance is a relative
    # neutral band, not a significance test or an acceptance threshold.
    log_factor, band = math.log(factor), math.log1p(tolerance)
    return 1 if log_factor > band else -1 if log_factor < -band else 0


def _median(values):
    # These are nonnegative observations. statistics.median adds the middle
    # two values first, which can overflow for valid large finite measurements.
    ordered = sorted(values)
    middle = len(ordered) // 2
    return (ordered[middle] if len(ordered) % 2
            else ordered[middle - 1] + (ordered[middle] - ordered[middle - 1]) / 2)


def _kind(signs, complete=True):
    if not complete:
        return "insufficient_evidence"
    if 1 in signs and -1 in signs:
        return "tradeoff"
    if 1 in signs:
        return "efficiency_improved"
    return "regression" if -1 in signs else "no_gain"


def _conclusion(kind, tasks, repeats, metrics, *, arms=("on", "off"), focus=None):
    if focus == "inferrsi":
        subject, area = "The agent with InferRSI", "optimization"
    elif focus == "analyzer":
        subject, area = "Candidate analysis policy", "analysis"
    elif arms == ("candidate", "baseline"):
        subject, area = "Candidate ranking policy", "ranking"
    else:
        subject, area = "Knowledge on", "knowledge"
    descriptions = {
        "efficiency_improved": (
            f"{subject} improved the observed selected efficiency metrics without a "
            "measured tradeoff in this comparison."
        ),
        "no_gain": (
            f"{subject} showed no improvement beyond the frozen neutral tolerances "
            "in this comparison."
        ),
        "regression": (
            f"{subject} worsened selected efficiency metrics without an offsetting "
            "improvement in this comparison."
        ),
        "tradeoff": "Observed benefits and costs differ between selected metrics or tasks.",
        "insufficient_evidence": (
            "The declared comparison is incomplete or lacks comparable evidence; "
            f"{area} efficiency "
            "cannot be determined."
        ),
    }
    return {
        "kind": kind,
        "text": descriptions[kind],
        "inference": "descriptive_only",
        "scope": {"tasks": list(tasks), "repeats": repeats, "metrics": list(metrics),
                  "aggregation": "median_of_paired_log_ratios"},
        "limitation": (
            "Results describe these tasks, frozen conditions and observed repeats only; "
            "they establish no statistical significance or general RSI efficacy."
        ),
    }


def _index(trials, tasks, repeats, *, arms=("on", "off")):
    if (not isinstance(tasks, (tuple, list)) or not tasks
            or any(not isinstance(task, str) or not task.strip() for task in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError("Comparison tasks must be unique nonempty names")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Comparison repeats must be a positive integer")
    if not isinstance(trials, list):
        raise ValueError("Comparison trials must be a list")
    indexed, identities = {}, set()
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError("Comparison trial must be an object")
        task, repeat, condition = (trial.get(key) for key in ("task", "repeat", "condition"))
        if (task not in tasks or type(repeat) is not int or not 1 <= repeat <= repeats
                or condition not in arms):
            raise ValueError("Trial is outside the declared comparison matrix")
        key = task, repeat, condition
        identity = trial.get("id")
        if (not isinstance(identity, str) or not identity.strip() or identity in identities
                or key in indexed):
            raise ValueError("Comparison trial IDs and matrix cells must be unique")
        if (trial.get("status") not in STATUSES or type(trial.get("eligible")) is not bool
                or not isinstance(trial.get("metrics"), dict)):
            raise ValueError("Trial requires a known status, eligibility and metric object")
        identities.add(identity)
        indexed[key] = trial
    return indexed


def _campaign_overlap(trials):
    """Describe the intersection of the selected attempts' half-open campaign windows."""
    unknown = {"status": "unknown", "seconds": None}
    windows = []
    for trial in trials:
        window = trial.get("campaign_window") if trial is not None else None
        if not isinstance(window, dict):
            return unknown
        start, end = window.get("started_at"), window.get("ended_at")
        if not _number(start) or not _number(end) or end < start:
            return unknown
        windows.append((start, end))

    (first_start, first_end), (second_start, second_end) = windows
    start, end = max(first_start, second_start), min(first_end, second_end)
    if end <= start:
        return {"status": "disjoint", "seconds": 0}
    seconds = end - start
    return {"status": "overlap", "seconds": seconds} if _number(seconds) else unknown


def _pair(indexed, task, repeat, policy, *, arms=("on", "off")):
    treatment, reference = arms
    sides = {condition: indexed.get((task, repeat, condition)) for condition in arms}
    gaps = []
    for condition, trial in sides.items():
        if trial is None:
            gaps.append(f"{condition}: trial missing")
        elif trial["status"] != "completed" or not trial["eligible"]:
            gaps.append(f"{condition}: comparable completed final unavailable")
            gaps.extend(f"{condition}: {gap}" for gap in trial.get("gaps", []))
    metrics = {}
    for metric in METRICS:
        values = {side: (trial["metrics"].get(metric) if trial else None)
                  for side, trial in sides.items()}
        factor = _factor(values[treatment], values[reference], metric)
        if metric in policy["metrics"] and factor is None:
            gaps.append(f"{metric}: positive finite comparable paired values unavailable")
        metrics[metric] = {**values, "factor": factor}
    return {"task": task, "repeat": repeat,
            treatment: sides[treatment]["id"] if sides[treatment] else None,
            reference: sides[reference]["id"] if sides[reference] else None,
            "eligible": not gaps, "metrics": metrics, "gaps": gaps,
            "campaign_overlap": _campaign_overlap(sides.values())}


def summarize(trials: list[dict], tasks, repeats: int, policy: dict,
              *, arms: tuple[str, str] = ("on", "off"), focus: str | None = None) -> dict:
    """Assess every planned pair, retaining failures and missing matrix cells.

    Benefit factors above one favor the first (treatment) arm.
    Speedup is treatment/reference; wall time and tokens are reference/treatment.
    Only complete, comparable pairs contribute to paired aggregates. A missing
    declared pair cannot disappear from the conclusion.
    """
    if len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError("Comparison arms must be two distinct condition labels")
    treatment, reference = arms
    policy = validate_policy(policy)
    indexed = _index(trials, tasks, repeats, arms=arms)
    pairs = [_pair(indexed, task, repeat, policy, arms=arms)
             for task in tasks for repeat in range(1, repeats + 1)]
    task_rows, all_signs = [], []
    for task in tasks:
        declared = [pair for pair in pairs if pair["task"] == task]
        eligible = [pair for pair in declared if pair["eligible"]]
        complete = len(eligible) == repeats and len(eligible) >= policy["minimum_pairs"]
        gaps = [f"repeat {pair['repeat']}: {gap}"
                for pair in declared for gap in pair["gaps"]]
        if len(eligible) < policy["minimum_pairs"]:
            gaps.append("The frozen minimum number of eligible pairs was not reached")
        metrics, signs = {}, []
        for metric in METRICS:
            observed = [pair["metrics"][metric] for pair in eligible
                        if pair["metrics"][metric]["factor"] is not None]
            factor = (math.exp(statistics.median(math.log(row["factor"]) for row in observed))
                      if observed else None)
            direction = (_direction(factor, policy["tolerances"][metric])
                         if factor is not None else None)
            metrics[metric] = {
                f"{treatment}_median": (
                    _median(row[treatment] for row in observed) if observed else None
                ),
                f"{reference}_median": (
                    _median(row[reference] for row in observed) if observed else None
                ),
                "paired_factor": factor, "direction": direction, "pair_count": len(observed),
                "selected": metric in policy["metrics"],
            }
            if metric in policy["metrics"]:
                if direction is None:
                    complete = False
                else:
                    signs.append(direction)
        kind = _kind(signs, complete)
        task_rows.append({"task": task, "planned_pairs": repeats,
                          "eligible_pairs": len(eligible), "metrics": metrics,
                          "conclusion": _conclusion(
                              kind, [task], repeats, policy["metrics"], arms=arms, focus=focus,
                          ),
                          "gaps": gaps})
        all_signs.extend(signs)
    complete = all(row["conclusion"]["kind"] != "insufficient_evidence" for row in task_rows)
    kind = _kind(all_signs, complete)
    return {
        "conclusion": _conclusion(kind, tasks, repeats, policy["metrics"], arms=arms, focus=focus),
        "tasks": task_rows,
        "counts": {
            "planned_trials": len(tasks) * repeats * 2, "planned_pairs": len(tasks) * repeats,
            "observed_trials": len(trials),
            "eligible_trials": sum(t["eligible"] and t["status"] == "completed" for t in trials),
            "eligible_pairs": sum(pair["eligible"] for pair in pairs),
            "statuses": {status: sum(t["status"] == status for t in trials) for status in STATUSES},
            "missing_trials": len(tasks) * repeats * 2 - len(trials),
        },
        "pairs": pairs,
    }


def final_performance(benchmark_metrics: dict, policy: dict) -> dict:
    """Describe each task's complete final ratio independently of efficiency.

    The versioned summary owns pairing, verification gaps and aggregation.
    Only the frozen comparison policy defines the neutral band and sample size.
    """
    policy = validate_policy(policy)
    tolerance = policy["tolerances"]["speedup"]
    minimum = policy["minimum_pairs"]
    rows = []
    for task in benchmark_metrics["tasks"]:
        ratio = task["metrics"]["performance_benefit_ratio"]
        value = ratio["value"]
        count = ratio["eligible_pairs"]
        reasons = list(ratio["missing_reasons"])
        if count < minimum:
            reasons.append("minimum_pairs_not_met")
        direction = None
        if value is not None and count == ratio["planned_pairs"] and not reasons:
            # The endpoints belong to the neutral band. log(1 + t) and
            # log1p(t) can differ by a rounding error even for t = 0.1.
            upper = 1.0 + tolerance
            direction = 0 if value in (upper, 1 / upper) else _direction(value, tolerance)
        rows.append({
            "task": task["task"], "value": value, "direction": direction,
            "eligible_pairs": count, "planned_pairs": ratio["planned_pairs"],
            "missing_reasons": reasons,
        })
    return {
        "inference": "descriptive_only", "metric": "performance_benefit_ratio",
        "treatment": benchmark_metrics["treatment"], "reference": benchmark_metrics["reference"],
        "speedup_tolerance": tolerance, "minimum_pairs": minimum, "tasks": rows,
    }


ATTEMPT_FAILURES = ("failed", "blocked")


def allocation_seconds(export: dict, window: dict) -> tuple[float | None, str | None]:
    """Union half-open intervals per device in one bound native session."""
    if not isinstance(export, dict) or not isinstance(export.get("intervals"), list):
        return None, "device_allocations_invalid"
    if export.get("unit") != "seconds":
        return None, "device_allocation_unit_invalid"
    if len(export["intervals"]) > 4096:
        return None, "device_allocations_too_large"
    if export.get("complete") is not True:
        return None, "device_allocations_incomplete"
    by_device = {}
    for row in export["intervals"]:
        if not isinstance(row, dict):
            return None, "device_interval_invalid"
        device = row.get("device")
        start, end = row.get("started_at"), row.get("ended_at")
        if (not isinstance(device, str) or not device or device != device.strip()
                or not _number(start) or not _number(end) or start >= end):
            return None, "device_interval_invalid"
        if not window["started_at"] <= start < end <= window["ended_at"]:
            return None, "device_interval_outside_session"
        by_device.setdefault(device, []).append((start, end))

    spans = []
    for intervals in by_device.values():
        covered_until = window["started_at"]
        for start, end in sorted(intervals):
            if end > covered_until:
                spans.append(end - max(start, covered_until))
                covered_until = end
    try:
        total = math.fsum(spans)
    except OverflowError:
        return None, "device_seconds_overflow"
    if not _number(total):
        return None, "device_seconds_overflow"
    return total, None


def _device_accounting(attempts, reasons):
    """Keep older projections without allocation fields unchanged."""
    if not any("device_seconds" in row for row in attempts):
        return {}
    known, missing = [], []
    for row in attempts:
        seconds = row.get("device_seconds")
        if _number(seconds) and seconds >= 0:
            known.append(seconds)
        else:
            reason = (row.get("device_seconds_missing") or row.get("attempt_window_missing")
                      or "device_allocations_not_exported")
            missing.append(f"attempt {row['attempt']}: {reason}")
    try:
        subtotal = math.fsum(known) if known else None
    except OverflowError:
        subtotal = None
        missing.append("arm total: device_seconds_overflow")
    if missing:
        reasons["device_seconds"] = missing
    return {
        "device_seconds": None if missing else subtotal,
        "observed_device_seconds": subtotal,
        "device_coverage": "complete" if not missing else "partial" if subtotal is not None
                           else "unknown",
    }


def attempt_accounting(attempts: list[dict]) -> dict:
    """Count one arm's retained attempts without changing its selected result.

    Attempts are ordered; the last one is the arm's selected result. Total wall
    spans the first attempt's start to the last attempt's end, so it includes
    failed attempts, retries and the gaps between them. Each attempt's start and
    end are its own evidenced ``attempt_window``; a campaign window never
    substitutes, so a missing boundary leaves the total unknown with a reason.
    Failed attempts count each attempt's own ``status`` and ``eligible``, which for
    a collected attempt are its recorded classification: current evidence that no
    longer re-reads never adds or removes a historical failure. It does withhold
    the successful campaign wall: the selected attempt has one only when its
    campaign completed and, if collected, its ``reverification`` still verifies.
    A token subtotal never becomes a complete arm total: tokens are known only
    when every attempt has a complete session export. Allocation totals follow
    the same coverage rule, independently of tokens and campaign eligibility.
    """
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("Attempt accounting requires at least one retained attempt")
    numbers, reasons = [], {}
    for index, attempt in enumerate(attempts, 1):
        if (not isinstance(attempt, dict)
                or type(attempt.get("attempt")) is not int
                or attempt.get("attempt") != index):
            raise ValueError("Attempts must be consecutive objects starting at 1")
        if attempt.get("status") not in STATUSES or type(attempt.get("eligible")) is not bool:
            raise ValueError("Attempt requires a known status and eligibility")
        numbers.append(index)
    first, last = attempts[0], attempts[-1]
    current = last.get("reverification")
    reread = current is None or (isinstance(current, dict)
                                 and current.get("status") == "completed")
    supported = current is None or (isinstance(current, dict)
                                    and current.get("verified") is True)
    success = (last["wall_seconds"] if last["status"] == "completed" and reread and supported
               and _number(last.get("wall_seconds")) and last["wall_seconds"] >= 0 else None)
    if success is None:
        reasons["success_wall_seconds"] = ["selected_attempt_campaign_not_completed"
                                           if last["status"] != "completed"
                                           else "selected_attempt_not_reverified_as_completed"
                                           if not reread
                                           else "selected_attempt_current_evidence_not_verified"
                                           if not supported
                                           else "selected_attempt_wall_unavailable"]
    first_window = first.get("attempt_window")
    last_window = last.get("attempt_window")
    start = first_window.get("started_at") if isinstance(first_window, dict) else None
    end = last_window.get("ended_at") if isinstance(last_window, dict) else None
    total, missing = None, []
    for attempt, value in ((first, start), (last, end)):
        if not _number(value):
            reason = attempt.get("attempt_window_missing") or "attempt_window_unknown"
            missing.append(f"attempt {attempt['attempt']}: {reason}")
    if missing:
        reasons["total_wall_seconds"] = list(dict.fromkeys(missing))
    elif end < start:
        reasons["total_wall_seconds"] = ["last_attempt_end_precedes_first_start"]
    else:
        span = end - start
        if _number(span):
            total = span
        else:
            reasons["total_wall_seconds"] = ["attempt_window_span_nonfinite"]
    tokens = [attempt.get("tokens") if type(attempt.get("tokens")) is int
              and attempt["tokens"] >= 0 else None for attempt in attempts]
    known = [value for value in tokens if value is not None]
    complete = len(known) == len(tokens)
    if not complete:
        reasons["tokens"] = [
            f"attempt {number}: "
            f"{attempt.get('tokens_missing') or 'complete_session_usage_unavailable'}"
            for number, value, attempt in zip(numbers, tokens, attempts) if value is None]
    devices = _device_accounting(attempts, reasons)
    return {
        **devices,
        "attempts": len(attempts),
        "failed_attempts": sum(attempt["status"] in ATTEMPT_FAILURES
                               or attempt["status"] == "completed" and not attempt["eligible"]
                               for attempt in attempts),
        "statuses": [{"attempt": number, "status": attempt["status"],
                      "eligible": attempt["eligible"],
                      "reverified": (attempt["reverification"].get("verified") is True
                                     if isinstance(attempt.get("reverification"), dict)
                                     else None)}
                     for number, attempt in zip(numbers, attempts)],
        "success_wall_seconds": success,
        "total_wall_seconds": total,
        "tokens": sum(known) if complete else None,
        "observed_tokens": sum(known) if known else None,
        "token_coverage": "complete" if complete else "partial" if known else "unknown",
        "missing_reasons": reasons,
    }
