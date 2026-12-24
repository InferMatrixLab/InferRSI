"""Recover only the decisions supported by all feasible unversioned L1 clocks."""

import math

from ..records.artifact_primitives import digest
from . import _l1_timing as timing


def project(raw):
    """Read old worker copies without requiring fields absent from that format."""
    accepted, receipt, device = raw.accepted, raw.finished, raw.measurement
    if device is not None:
        if accepted is None:
            raise timing.Refusal("orphan_l1_measurement")
        timing.measurement_time(device, receipt, legacy=True)
        if receipt is None:
            status = device["evidence"]["status"]
            receipt = {
                **device, "cleanup_verified": False,
                "status": (status if status in ("timeout", "expired", "input_changed")
                           else "finished"),
            }
        receipt = {**receipt, "measurement_id": digest(device), "evidence": device["evidence"]}
    elif receipt and "measurement_id" in receipt["evidence"]:
        raise timing.Refusal("missing_l1_measurement")
    if accepted and receipt and accepted["accepted_at"] > receipt["finished_at"]:
        raise timing.Refusal("out_of_bounds_l1_finished_at")
    if receipt:
        return receipt["status"], receipt
    return ("unconfirmed_cleanup" if accepted is not None else None), None


def _admission_bounds(completed, deadline, budget, outer, accepted, finished):
    # D(A) is monotone, including when clipped by the outer deadline. Only its
    # extreme values can put F on different sides of the cutoff.
    lo = completed
    hi = math.nextafter(min(deadline, outer), -math.inf)
    if accepted is not None:
        hi = min(hi, accepted)
    if finished is not None:
        hi = min(hi, finished)
    if lo > hi or (accepted is not None and accepted >= min(hi + budget, outer)):
        raise timing.Refusal("ambiguous_l1_timing")
    if accepted is not None and lo + budget <= accepted:
        # Find the first representable A with A+B > T. Subtracting the budget
        # from T and rounding can include an impossible equality at a cutoff.
        below, above = lo, hi
        while math.nextafter(below, math.inf) < above:
            middle = below + (above - below) / 2
            if middle + budget <= accepted:
                below = middle
            else:
                above = middle
        lo = above
    return lo, hi


def replay(plan, raw, receipt, *, completed, deadline, budget, outer, cancellation, **inputs):
    accepted = raw.accepted["accepted_at"] if raw.accepted else None
    finished = receipt["finished_at"] if receipt else None
    if accepted is not None and finished is not None and accepted > finished:
        raise timing.Refusal("out_of_bounds_l1_finished_at")
    bounds = _admission_bounds(completed, deadline, budget, outer, accepted, finished)
    unique = None
    for at in bounds:
        cutoff = min(at + budget, outer)
        if at >= cutoff:
            continue
        # M only selects the outer override. With neither receipt, P (>= M)
        # selects timeout vs expiry, or a cancellation before both deadlines.
        for manager_at in (at, outer):
            observations = [None]
            if not raw.accepted and not receipt:
                observations = [max(manager_at, cutoff), outer]
                if cancellation is not None:
                    observations.append(manager_at)
            for observed in observations:
                result = timing.decide(
                    plan, receipt, deadline=cutoff, outer=outer, manager_at=manager_at,
                    observed_at=observed, cancellation=cancellation, **inputs,
                )
                if unique is not None and unique != result:
                    raise timing.Refusal("ambiguous_l1_timing")
                unique = result
    if unique is None:
        raise timing.Refusal("ambiguous_l1_timing")
    return unique
