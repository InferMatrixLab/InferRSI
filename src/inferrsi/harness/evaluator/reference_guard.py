"""Validate the frozen reference policy and judge observations without executing commands."""

from ..records.service_io import finite_number
from ..records.service_io import validate_reference_guard as validate_reference_guard
from .project import _value

REFERENCE_AGE_EXCEEDED = "reference_age_exceeded"
REFERENCE_ROUNDS_EXCEEDED = "reference_rounds_exceeded"
REFERENCE_DRIFT_EXCEEDED = "reference_drift_exceeded"
REFERENCE_CHECK_UNAVAILABLE = "reference_check_unavailable"
STALE_REFERENCES = frozenset({
    REFERENCE_AGE_EXCEEDED, REFERENCE_ROUNDS_EXCEEDED, REFERENCE_DRIFT_EXCEEDED,
})
REFERENCE_BLOCK_REASONS = STALE_REFERENCES | {REFERENCE_CHECK_UNAVAILABLE}


def evaluate_reference_guard_precheck(guard, state, *, now, check_rounds=True):
    if not guard or guard.get("disabled"):
        return None
    if state is None:
        return REFERENCE_CHECK_UNAVAILABLE
    if "max_age_seconds" in guard:
        established = state.get("established_at")
        if not finite_number(established):
            return REFERENCE_CHECK_UNAVAILABLE
        if now - established > guard["max_age_seconds"]:
            return REFERENCE_AGE_EXCEEDED
    if check_rounds and "max_rounds_without_refresh" in guard:
        rounds = state.get("settled_rounds_in_epoch")
        if type(rounds) is not int or rounds < 0:
            return REFERENCE_CHECK_UNAVAILABLE
        if rounds >= guard["max_rounds_without_refresh"]:
            return REFERENCE_ROUNDS_EXCEEDED
    return None


def evaluate_short_check_result(check, process_status, result, *, anchor=None):
    """Return the guard reason, observed value and drift. An absent anchor establishes one."""
    if (
        process_status != "completed" or not isinstance(result, dict)
        or result.get("status") != "completed" or result.get("unit") != check["unit"]
    ):
        return REFERENCE_CHECK_UNAVAILABLE, None, None
    current = _value(result, check["metric_key"])
    if not finite_number(current):
        return REFERENCE_CHECK_UNAVAILABLE, None, None
    if anchor is None:
        return None, current, None
    if not finite_number(anchor) or (anchor == 0 and current != 0):
        return REFERENCE_CHECK_UNAVAILABLE, current, None
    drift = abs(current - anchor) / abs(anchor) * 100 if anchor else 0.0
    if not finite_number(drift):
        return REFERENCE_CHECK_UNAVAILABLE, current, None
    reason = REFERENCE_DRIFT_EXCEEDED if drift > check["max_drift_pct"] else None
    return reason, current, drift
