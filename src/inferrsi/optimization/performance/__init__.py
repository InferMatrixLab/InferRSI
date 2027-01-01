"""Interpret a retained baseline without inferring dependencies from aggregate time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OperatorFocus:
    """One row from the current search profile, with its measurement scope."""

    capture_id: str
    coverage: str
    name: str
    calls: int
    total_us: float


@dataclass(frozen=True)
class Baseline:
    source_sha256: str
    reference_epoch: int | None
    metric: str
    direction: str
    focus: OperatorFocus | None = None
    stale: bool = False


@dataclass(frozen=True)
class Diagnosis:
    source_sha256: str
    reference_epoch: int | None
    metric: str
    direction: str
    focus: OperatorFocus | None
    reason: Literal["evidence_gap", "stale_reference"]
    next_check: str
    savings_upper_bound: float | None = None


def diagnose(report: Baseline) -> Diagnosis:
    """An operator sum may overlap other work or include setup outside the objective."""
    focus = None if report.stale else report.focus
    if focus is None:
        check = "Separate stage times on the critical path inside the objective window."
    elif focus.calls > 1:
        check = ("Locate the call sites behind this aggregate. Check input identity, "
                 "dependencies and overlap on the objective's critical path.")
    else:
        check = ("Locate this operation in the objective window and check how much of "
                 "its duration overlaps other work on the critical path.")
    return Diagnosis(
        report.source_sha256, report.reference_epoch, report.metric, report.direction,
        focus, "stale_reference" if report.stale else "evidence_gap", check,
    )
