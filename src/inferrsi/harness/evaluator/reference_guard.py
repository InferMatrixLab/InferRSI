"""Validate the frozen reference policy and judge observations without executing commands."""

from ..records.service_io import finite_number, positive_number
from .project import _value, validate_quality_unit

REFERENCE_AGE_EXCEEDED = "reference_age_exceeded"
REFERENCE_ROUNDS_EXCEEDED = "reference_rounds_exceeded"
REFERENCE_DRIFT_EXCEEDED = "reference_drift_exceeded"
REFERENCE_CHECK_UNAVAILABLE = "reference_check_unavailable"
STALE_REFERENCES = frozenset({
    REFERENCE_AGE_EXCEEDED, REFERENCE_ROUNDS_EXCEEDED, REFERENCE_DRIFT_EXCEEDED,
})
REFERENCE_BLOCK_REASONS = STALE_REFERENCES | {REFERENCE_CHECK_UNAVAILABLE}


def validate_reference_guard(raw, *, allow_disabled_without_intake=False):
    if not isinstance(raw, dict):
        raise ValueError("reference_guard must be an explicit object")
    if "disabled" in raw:
        if (
            raw.keys() != {"disabled", "reason"} or raw["disabled"] is not True
            or not isinstance(raw["reason"], str) or not raw["reason"].strip()
        ):
            raise ValueError("Disabled reference_guard requires only disabled: true and a reason")
        if not allow_disabled_without_intake:
            raise ValueError("Disabling reference_guard requires explicit approval")
        return raw
    limits = {"max_age_seconds", "max_rounds_without_refresh"}
    if raw.keys() - (limits | {"short_check"}) or not (raw.keys() & limits):
        raise ValueError("reference_guard requires a maximum age or round count and known keys")
    if "max_age_seconds" in raw and not positive_number(raw["max_age_seconds"]):
        raise ValueError("reference_guard.max_age_seconds must be positive and finite")
    if "max_rounds_without_refresh" in raw and (
        type(raw["max_rounds_without_refresh"]) is not int or raw["max_rounds_without_refresh"] < 1
    ):
        raise ValueError("reference_guard.max_rounds_without_refresh must be a positive integer")
    if "short_check" in raw:
        check = raw["short_check"]
        required = {"command", "metric_key", "unit", "max_drift_pct", "check_point"}
        if not isinstance(check, dict) or check.keys() - {"timeout_seconds"} != required:
            raise ValueError("reference_guard.short_check must declare all required fields")
        command = check["command"]
        if (
            not isinstance(command, list) or not command
            or any(not isinstance(arg, str) or not arg.strip() for arg in command)
            or not all(any(token in arg for arg in command) for token in ("{protocol}", "{result}"))
        ):
            raise ValueError("short_check.command must use retained {protocol} and write {result}")
        if not isinstance(check["metric_key"], str) or not check["metric_key"].strip():
            raise ValueError("short_check.metric_key is required")
        validate_quality_unit(check["unit"])
        if not finite_number(check["max_drift_pct"]) or check["max_drift_pct"] < 0:
            raise ValueError("short_check.max_drift_pct must be nonnegative and finite")
        if check["check_point"] != "before_comparison":
            raise ValueError("short_check.check_point must be before_comparison")
        if "timeout_seconds" in check and not positive_number(check["timeout_seconds"]):
            raise ValueError("short_check.timeout_seconds must be positive and finite")
    return raw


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
