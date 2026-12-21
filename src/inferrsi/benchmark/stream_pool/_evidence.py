"""Admission checks for synthetic S4b receipts, isolated from native session evaluation."""

from statistics import mean, median

from ._rules import canonical, coordinate, integer, names, number, require, text


def settlement_key(event: dict) -> tuple:
    """Scope the attempt to its immutable reservation across all rule versions and epochs."""
    binding = event.get("binding")
    if not isinstance(binding, dict):
        raise ValueError("binding")
    for key in ("pool_id", "slot_id", "session_id"):
        require(text(binding.get(key)), f"binding.{key}")
    require(integer(binding.get("slot_generation"), 1), "binding.slot_generation")
    require(text(event.get("attempt_id")), "attempt_id")
    return (binding["pool_id"], binding["slot_id"], binding["slot_generation"],
            binding["session_id"], event["attempt_id"])


def _receipts(event: dict, rule: dict) -> dict:
    """Bind every result, including a waiver, to the very same committed attempt."""
    receipts = event.get("receipts")
    if not isinstance(receipts, dict):
        raise ValueError("receipts")
    for name in [*rule["required"], *sorted(rule["waivers"])]:
        row = receipts.get(name)
        if not isinstance(row, dict):
            raise ValueError(name)
        for key in ("rule_version", "attempt_id", "revision", "reference_epoch", "round_number",
                    "source_revision", "binding"):
            require(canonical(row.get(key)) == canonical(event[key]), f"{name}.{key}")
        if name in rule["waivers"]:
            require(row.get("status") == "not_performed"
                    and "passed" not in row
                    and row.get("reason") == rule["waivers"][name], f"{name}.waiver")
        else:
            require(row.get("status") == "completed", f"{name}.status")
    return receipts


def _execution(receipts: dict, rule: dict) -> None:
    execution = receipts["execution"]
    require(execution.get("search_only") is False, "execution.search_only")
    require("qualification" not in execution, "execution.qualification")
    require(execution.get("cleanup_verified") is True, "execution.cleanup_verified")
    require(execution.get("external_cleanup_verified") is True,
            "execution.external_cleanup_verified")
    if "client_cleanup_verified" in execution:
        require(execution["client_cleanup_verified"] is True, "execution.client_cleanup_verified")
    # One authoritative per-run representation prevents parallel success counters from
    # contradicting the results checked against the frozen workloads.
    require("successes" not in execution, "execution.successes")
    domain = rule["domain"]
    require(canonical(execution.get("domain")) == canonical(domain), "execution.domain")
    runs = execution.get("runs")
    require(isinstance(runs, dict) and runs.keys() == domain["scenarios"].keys(), "execution.runs")
    count = domain["sampling"]["repetitions"]
    for scenario, spec in domain["scenarios"].items():
        actual = runs[scenario]
        gap = f"execution.runs.{scenario}"
        require(isinstance(actual, list) and len(actual) == count, gap)
        for run in actual:
            require(isinstance(run, dict) and run.get("workload") == spec["workload"]
                    and integer(run.get("requests")) and run["requests"] == spec["requests"]
                    and integer(run.get("successes"))
                    and spec["required_successes"] <= run["successes"] <= run["requests"], gap)
    window = execution.get("window_id")
    require(text(window), "execution.window_id")
    for key in ("measurements", "canary"):
        require(receipts[key].get("window_id") == window, f"{key}.window_id")
    _canary(receipts["canary"], domain["canary"], count)
    require(receipts["cleanup"].get("verified") is True, "cleanup.verified")


def _canary(row: dict, plan: dict, count: int) -> None:
    """Check each repetition against the frozen positions before trusting coverage totals."""
    for key in ("manifest_id", "mask_id", "epoch"):
        require(canonical(row.get(key)) == canonical(plan[key]), f"canary.{key}")
    positions, coverage = row.get("valid_positions"), row.get("coverage")
    expected = plan["positions"]
    if not isinstance(positions, dict) or positions.keys() != expected.keys():
        raise ValueError("canary.valid_positions")
    if not isinstance(coverage, dict) or coverage.keys() != expected.keys():
        raise ValueError("canary.coverage")
    for scenario, indices in expected.items():
        observed = positions[scenario]
        require(isinstance(observed, list) and len(observed) == count
                and all(canonical(p) == canonical(indices) for p in observed),
                f"canary.valid_positions.{scenario}")
        require(integer(coverage[scenario]) and coverage[scenario] == len(indices) * count,
                f"canary.coverage.{scenario}")
    require(row.get("passed") is True, "canary.passed")


def _change(metric: dict, value: float, reference: float, gap: str) -> float:
    """Mirror the service protocol's signed change for receipt consistency checks only."""
    delta = value - reference if metric["direction"] == "maximize" else reference - value
    if metric["thresholds"]["threshold_type"] == "relative_percent":
        if reference == 0:
            require(value == 0, gap)
            return 0
        delta = 100 * delta / abs(reference)
    require(number(delta), gap)
    return delta


def _check_gate(name: str, metric: dict, score: dict) -> None:
    """Reject a contradictory positive receipt without modifying its original verdict."""
    limits, bounds = metric["thresholds"], metric["domain"]
    require(canonical(score.get("thresholds")) == canonical(limits), f"thresholds.{name}")
    parent = score.get("parent_value")
    if not number(parent) or not bounds["min"] <= parent <= bounds["max"]:
        raise ValueError(f"parent_value.{name}")
    try:
        p = _change(metric, score["value"], parent, f"parent_change.{name}")
        initial = _change(metric, score["value"], metric["initial_value"], f"initial_change.{name}")
    except OverflowError as exc:
        raise ValueError(f"change.{name}") from exc
    require(number(score.get("parent_change")) and score["parent_change"] == p,
            f"parent_change.{name}")
    require(number(score.get("initial_change")) and score["initial_change"] == initial,
            f"initial_change.{name}")
    require(score.get("limits_passed") is True and p >= -limits["parent_regression_limit"]
            and initial >= -limits["cumulative_regression_limit"], f"limits_passed.{name}")
    gain = metric["gain"] and p > 0 and p >= limits["gain_threshold"]
    require(score.get("gain_passed") is gain, f"gain_passed.{name}")


def _measurements(receipts: dict, rule: dict) -> dict:
    """Verify full sampling and retain the supplied performance gate as a separate fact."""
    measurements = receipts["measurements"]
    performance = receipts["assessment"].get("performance")
    require(isinstance(performance, dict) and performance.get("passed") is True, "performance")
    require(performance.get("reason") == "performance_gate_satisfied", "performance.reason")
    scores = performance.get("metrics")
    scenarios = measurements.get("scenarios")
    samples, values = measurements.get("samples"), measurements.get("values")
    for key, rows in (("metrics", scores), ("samples", samples), ("values", values),
                      ("scenarios", scenarios)):
        require(isinstance(rows, dict) and rows.keys() == rule["metrics"].keys(), key)
    repetitions = rule["domain"]["sampling"]["repetitions"]
    for name, metric in rule["metrics"].items():
        score, sample = scores[name], samples[name]
        require(scenarios[name] == metric["scenario"], f"scenarios.{name}")
        bounds = metric["domain"]
        require(isinstance(sample, list) and len(sample) == repetitions
                and all(number(v) and bounds["min"] <= v <= bounds["max"] for v in sample),
                f"samples.{name}")
        aggregate = mean if metric["aggregate"] == "mean" else median
        try:
            result = aggregate(sample)
        except OverflowError as exc:
            raise ValueError(f"values.{name}") from exc
        require(number(values[name]) and result == values[name]
                and bounds["min"] <= result <= bounds["max"], f"values.{name}")
        require(isinstance(score, dict) and score.get("unit") == metric["unit"]
                and number(score.get("value")) and score["value"] == values[name],
                f"metrics.{name}")
        _check_gate(name, metric, score)
    require(any(m["gain_passed"] for m in scores.values()), "performance.gain")
    return {name: values[name] for name in rule["metrics"]}


def candidate(event: dict, rule: dict) -> dict:
    """Return a comparable challenge or the first failed evidence obligation."""
    require(event.get("committed") is True, "committed")
    require(integer(event.get("round_number"), 1), "round_number")
    require(text(event.get("revision")), "revision")
    require(event.keys() <= {
        "label", "kind", "event_id", "commit_seq", "source_revision", "rule_version",
        "reference_epoch", "committed", "round_number", "revision", "attempt_id", "receipts",
        "binding",
    }, "unexpected_round_fields")
    receipts = _receipts(event, rule)
    assessment = receipts["assessment"]
    require(assessment.get("verdict") == "PASS", "assessment.verdict")
    require(assessment.get("reason") == "fixed_checks_satisfied", "assessment.reason")
    require(assessment.get("eligible") is True, "assessment.eligible")
    accepted = receipts["acceptance"].get("accepted_attempt_ids")
    require(names(accepted) and event["attempt_id"] in accepted, "accepted_attempt_ids")
    _execution(receipts, rule)
    for name in ("S0", "S2", "precheck", "quality"):
        if name in rule["required"]:
            require(receipts[name].get("passed") is True, f"{name}.passed")
    if "quality" in rule["required"]:
        require(assessment.get("quality_passed") is True, "assessment.quality_passed")
    else:
        require(assessment.get("quality_passed") is None, "assessment.quality_passed")
    values = _measurements(receipts, rule)
    cell = coordinate(receipts["execution"].get("features"), rule["grid"], receipts["S0"])
    return {
        "event_id": event["event_id"], "commit_seq": event["commit_seq"],
        "rule_version": rule["version"], "reference_epoch": event["reference_epoch"],
        "attempt_id": event["attempt_id"], "revision": event["revision"],
        "binding": event["binding"],
        "source_revision": event["source_revision"], "cell_key": cell, "values": values,
    }
