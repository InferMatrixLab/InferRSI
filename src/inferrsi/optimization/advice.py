"""Compare falsifiable trials using only the evidence available before editing."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from sys import float_info
from typing import Literal, Mapping

Method = Literal["loop_reuse", "adjacent_batch", "projection"]


@dataclass(frozen=True)
class _Rule:
    required: tuple[str, ...]
    trial: str
    falsifier: str


_RULES: dict[Method, _Rule] = {
    "loop_reuse": _Rule(
        ("repeated_calls", "unchanged_inputs", "unchanged_parameters", "unchanged_mask",
         "same_branch", "no_alias_writes", "reset_per_invocation"),
        "Move one unchanged preparation outside the inner loop. Reset on each invocation.",
        "Reject on changed inputs, output drift or no improvement in the scored window.",
    ),
    "adjacent_batch": _Rule(
        ("simultaneously_ready", "serial_backlog", "shared_limits", "per_item_options",
         "output_order_preserved", "sampling_contract_permits"),
        "Test the first two compatible requests together in their original order.",
        "Reject on quality or ordering changes, or if first response or tail misses its limit.",
    ),
    "projection": _Rule(
        ("already_packed", "covered", "shared_input", "compatible_weights"),
        "Compare one shared-input projection pair with and without packing.",
        "Reject on output drift or if packing and layout costs cancel the gain.",
    ),
}
_COMMON = ("executed", "editable", "quality_compatible")


def _seconds(value: float) -> None:
    if (type(value) not in (int, float) or value < 0 or value > float_info.max
            or not isfinite(value)):
        raise ValueError("Expected finite non-negative seconds")


def _cost(validation: float, check: float | None) -> Decimal:
    # Preserve exact ties for decimal durations such as 0.7 + 0.1 versus 0.8 seconds.
    return Decimal(str(validation)) + Decimal(str(check or 0))


@dataclass(frozen=True)
class Candidate:
    method: Method
    facts: Mapping[str, bool | None]
    validation_seconds: float
    check_seconds: float | None = None
    on_critical_path: bool | None = None
    window_seconds: float | None = None
    complete_window: bool | None = None
    other_work_fixed: bool | None = None
    site: str | None = None

    def __post_init__(self) -> None:
        _seconds(self.validation_seconds)
        if self.validation_seconds == 0:
            raise ValueError("A complete trial needs positive validation time")
        for cost in (self.check_seconds, self.window_seconds):
            if cost is not None:
                _seconds(cost)
        if not isinstance(self.facts, Mapping) or not isinstance(self.method, str):
            raise ValueError("Expected a method and its observed preconditions")
        if self.site is not None and (not isinstance(self.site, str)
                                      or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.site)):
            raise ValueError("Expected a local call-site identifier")
        object.__setattr__(self, "facts", dict(self.facts))
        if self.method not in _RULES or set(self.facts).difference(
                _COMMON, _RULES[self.method].required):
            raise ValueError("Unknown optimization method or precondition")
        for flag in (*self.facts.values(), self.on_critical_path, self.complete_window,
                     self.other_work_fixed):
            if flag is not None and type(flag) is not bool:
                raise ValueError("A precondition must be true, false or unknown")


@dataclass(frozen=True)
class MethodEvidence:
    """Scope of one action actually delivered by an authorized Read."""

    item_revision: str
    declared_fields: tuple[str, ...]


@dataclass(frozen=True)
class Settlement:
    """One completed attempt, independent of whether its candidate was retained."""

    selected: bool
    quality_passed: bool | None
    measured: bool
    fresh_profile: bool
    precheck_failed: bool = False


@dataclass(frozen=True)
class Observation:
    candidates: tuple[Candidate, ...]
    remaining_seconds: float
    required_saving_seconds: float | None = None
    knowledge: MethodEvidence | None = None
    settlement: Settlement | None = None


@dataclass(frozen=True)
class Advice:
    kind: Literal["check", "trial"]
    method: Method | None
    condition: str | None
    action: str
    falsifier: str
    cost_seconds: float | None
    site: str | None = None


@dataclass(frozen=True)
class Direction:
    """Preconditions refer to the caller's observation, never independent verification."""

    method: Method
    reason: str
    blocker: str | None
    confirmed: dict[str, bool]
    missing: tuple[str, ...]
    on_critical_path: bool | None
    validation_seconds: float
    check_seconds: float | None
    upper_bound_seconds: float | None
    site: str | None
    preferred: bool = False

    @property
    def rank(self) -> tuple[bool, Decimal, bool]:
        cost = _cost(self.validation_seconds, self.check_seconds)
        return self.on_critical_path is not True, cost, bool(self.missing)


@dataclass(frozen=True)
class Assessment:
    reason: str
    priority: tuple[Method, ...] = ()
    advice: Advice | None = None
    upper_bound_seconds: float | None = None
    estimated_saving_seconds: float | None = None
    considered: tuple[Direction, ...] = ()
    priority_basis: str | None = None


def verify_method(method: MethodEvidence) -> Advice:
    """Only change the next check. A Read cannot certify the local execution path."""
    return Advice(
        "check", None, "method_prerequisites",
        f"Check which scope branch applies ({', '.join(method.declared_fields)}) "
        "and verify missing local prerequisites at the measured call site.",
        "Retain the baseline direction if a prerequisite is unknown or conflicts.", None,
    )


def _assess(candidate: Candidate, observation: Observation) -> Direction:
    method = candidate.method
    keys = (*_COMMON, *_RULES[method].required)
    missing = tuple(k for k in keys if candidate.facts.get(k) is None)
    confirmed = {k: k != "already_packed" for k in keys
                 if candidate.facts.get(k) is (k != "already_packed")}
    blocker = next((k for k in keys if k not in missing and k not in confirmed), None)
    bound = candidate.window_seconds if (
        candidate.complete_window and candidate.other_work_fixed
    ) else None
    check = candidate.check_seconds if missing else None
    needed = observation.required_saving_seconds
    if blocker:
        reason = "contradicted"
    elif bound == 0 or (bound is not None and needed is not None and bound < needed):
        reason = "insufficient_window"
    elif candidate.on_critical_path is False:
        reason = "off_critical_path"
    elif _cost(candidate.validation_seconds, check) > Decimal(str(observation.remaining_seconds)):
        reason = "budget_exhausted"
    else:
        reason = "evidence_gap" if missing else "eligible"
    return Direction(method, reason, blocker, confirmed, missing, candidate.on_critical_path,
                     candidate.validation_seconds, check, bound, candidate.site)


def _reserve_alternative(direction: Direction, best_trial: Direction | None,
                         seconds: float) -> Direction:
    """Only check first if either answer still permits the relevant validation."""
    if direction.reason != "evidence_gap" or direction.check_seconds is None or not best_trial:
        return direction
    fallback = _cost(best_trial.validation_seconds, direction.check_seconds)
    if direction.check_seconds >= best_trial.validation_seconds or fallback > Decimal(str(seconds)):
        return replace(direction, reason="protect_alternative")
    return direction


def _next(direction: Direction) -> Advice:
    if direction.missing:
        return Advice("check", direction.method, direction.missing[0],
                      "Check the missing conditions at the same call site before editing.",
                      "If any condition fails, drop this trial in the current scope.",
                      direction.check_seconds, direction.site)
    rule = _RULES[direction.method]
    return Advice("trial", direction.method, None, rule.trial, rule.falsifier,
                  direction.validation_seconds, direction.site)


def _review(result: Settlement, remaining: float) -> Assessment:
    if result.quality_passed is False:
        reason, condition = "quality_failed", "correctness"
        action = "Isolate the first output divergence against the retained implementation."
        falsifier = "Discard the change if the same quality check still fails."
    elif result.precheck_failed:
        reason, condition = "evidence_gap", "pre_check"
        action = "Resolve the reported pre-check failure before requesting a measurement."
        falsifier = "Do not infer performance or quality from a candidate that never ran."
    elif not result.measured:
        reason, condition = "evidence_gap", "measurement"
        action = "Check why the attempt has no comparable objective measurement."
        falsifier = "Do not attribute a gain without a completed comparison in the same window."
    elif not result.selected:
        reason, condition = "incumbent_retained", "offsets"
        action = ("Compare this attempt with the retained result. Check overlap and added work "
                  "before retrying the same change.")
        falsifier = "Switch direction if the local saving cannot move the objective."
    elif result.fresh_profile:
        reason, condition = "advanced", "residual"
        action = "Check whether the leading aggregate still limits the retained implementation."
        falsifier = "Change direction if the work is outside the critical path or already shared."
    else:
        reason, condition = "advanced", "current_path"
        action = "Check the critical path of the new incumbent before extending the change."
        falsifier = "Drop the old hypothesis if the limiting dependency moved."
    check = Advice("check", None, condition, action, falsifier, None) if remaining else None
    return Assessment(reason, advice=check)


def advise(observation: Observation) -> Assessment:
    """Prefer demonstrated critical-path work, then the cheapest complete experiment."""
    remaining = observation.remaining_seconds
    _seconds(remaining)
    if observation.required_saving_seconds is not None:
        _seconds(observation.required_saving_seconds)
    if observation.settlement:
        return _review(observation.settlement, remaining)
    if not remaining:
        return Assessment("budget_exhausted")
    if not observation.candidates:
        if observation.knowledge:
            return Assessment("evidence_gap", advice=verify_method(observation.knowledge))
        check = Advice("check", None, None,
                       "Map the limiting operation to an editable call site in the scored window.",
                       "Discard this direction if the path is absent or outside the objective.",
                       None)
        return Assessment("evidence_gap", advice=check)

    distinct = {}
    for candidate in observation.candidates:
        key = (candidate.method, candidate.site or "")
        if distinct.setdefault(key, candidate) != candidate:
            raise ValueError("Conflicting observations for one method and call site")
    rows = [_assess(distinct[key], observation) for key in sorted(distinct)]
    trial = min((row for row in rows if row.reason == "eligible"),
                key=lambda row: row.rank, default=None)
    considered = tuple(_reserve_alternative(row, trial, remaining) for row in rows)
    eligible = [row for row in considered if row.reason == "eligible" or (
        row.reason == "evidence_gap" and row.check_seconds is not None
    )]
    if not eligible:
        if len(considered) == 1:
            only, = considered
            return Assessment(only.reason, upper_bound_seconds=only.upper_bound_seconds,
                              considered=considered)
        if any(row.reason == "evidence_gap" for row in considered):
            return Assessment("evidence_gap", considered=considered)
        return Assessment("no_feasible_trial", considered=considered)
    rank = min(row.rank for row in eligible)
    best = [row for row in eligible if row.rank == rank]
    priority = tuple(dict.fromkeys(row.method for row in best))
    considered = tuple(replace(row, preferred=True) if row in best else row for row in considered)
    basis = ("Prefer demonstrated critical-path work, then lower check plus validation time. "
             "Prefer a ready trial at equal cost. Preserve time to validate the fallback.")
    if len(best) > 1:
        return Assessment("tie", priority, considered=considered, priority_basis=basis)
    selected, = best
    return Assessment(selected.reason, priority, _next(selected), selected.upper_bound_seconds,
                      considered=considered, priority_basis=basis)
