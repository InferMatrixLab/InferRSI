"""Schema and deterministic threshold checks shared by both sequential lifetimes."""

import pytest

from inferrsi.harness.evaluator import reference_guard as guard

CHECK = {
    "command": ["{python}", "{protocol}/probe.py", "{result}"],
    "metric_key": "metrics.latency",
    "unit": "ms",
    "max_drift_pct": 5,
    "check_point": "before_comparison",
}


@pytest.mark.parametrize("raw", [
    None, {}, {"max_age_seconds": True}, {"max_age_seconds": float("inf")},
    {"max_rounds_without_refresh": 1.0}, {"max_rounds_without_refresh": 0},
    {"disabled": False}, {"disabled": True, "reason": " "},
    {"disabled": True, "reason": "invalid", "max_age_seconds": 60},
    {"max_age_seconds": 60, "extra": 1}, {"short_check": CHECK},
    *({"max_age_seconds": 60, "short_check": {**CHECK, **value}} for value in (
        {"command": ["{protocol}"]}, {"unit": "unknown"}, {"max_drift_pct": -1},
        {"timeout_seconds": None}, {"check_point": "after_comparison"}, {"typo": True},
    )),
])
def test_invalid_reference_guard(raw):
    with pytest.raises(ValueError):
        guard.validate_reference_guard(raw, allow_disabled_without_intake=True)


def test_thresholds_are_explicit_and_disable_requires_a_reason_and_authority():
    raw = {"max_rounds_without_refresh": 1, "short_check": CHECK}
    assert guard.validate_reference_guard(raw) == raw
    disabled = {"disabled": True, "reason": "External calibration"}
    assert guard.validate_reference_guard(disabled, allow_disabled_without_intake=True) == disabled
    with pytest.raises(ValueError, match="approval"):
        guard.validate_reference_guard(disabled)


def test_age_boundary_and_priority_over_round_limit():
    rule = {"max_age_seconds": 60, "max_rounds_without_refresh": 2}
    ledger = {"established_at": 100, "settled_rounds_in_epoch": 1}
    assert guard.evaluate_reference_guard_precheck(rule, ledger, now=160) is None
    ledger["settled_rounds_in_epoch"] = 2
    assert guard.evaluate_reference_guard_precheck(rule, ledger, now=160) == (
        guard.REFERENCE_ROUNDS_EXCEEDED
    )
    assert guard.evaluate_reference_guard_precheck(rule, ledger, now=161) == (
        guard.REFERENCE_AGE_EXCEEDED
    )


@pytest.mark.parametrize(("anchor", "value", "unit", "process", "expected"), [
    (None, 100, "ms", "completed", (None, 100, None)),
    (100, 105, "ms", "completed", (None, 105, 5)),
    (-100, -106, "ms", "completed", (guard.REFERENCE_DRIFT_EXCEEDED, -106, 6)),
    (0, 0, "ms", "completed", (None, 0, 0)),
    (0, 1, "ms", "completed", (guard.REFERENCE_CHECK_UNAVAILABLE, 1, None)),
    (100, float("nan"), "ms", "completed", (guard.REFERENCE_CHECK_UNAVAILABLE, None, None)),
    (100, 100, "s", "completed", (guard.REFERENCE_CHECK_UNAVAILABLE, None, None)),
    (100, 100, "ms", "timeout", (guard.REFERENCE_CHECK_UNAVAILABLE, None, None)),
])
def test_short_check_uses_finite_values_in_the_frozen_unit(anchor, value, unit, process, expected):
    document = {"status": "completed", "metrics": {"latency": value}, "unit": unit}
    assert guard.evaluate_short_check_result(CHECK, process, document, anchor=anchor) == expected
