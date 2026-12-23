"""Descriptive partial-identification bounds for a fixed assignment ledger."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

Bounds = tuple[float, float]


@dataclass(frozen=True)
class Event:
    """One public answer update. Progress with no claim does not replace an answer."""

    at: float
    correct: bool | None
    exposed: bool | None


@dataclass(frozen=True)
class Trial:
    """Relative monotonic seconds. Empty events with no gaps is a verified silence."""

    events: tuple[Event, ...]
    gaps: tuple[Bounds, ...] = ()
    contaminated: bool = False
    clock_reliable: bool = True


@dataclass(frozen=True)
class Outcome:
    completion: Bounds
    exposure: Bounds
    first: tuple[float | None, float | None]
    wait: Bounds
    late_recovery: bool | None

    def attained(self, at: float) -> Bounds:
        """Sustained completion by t. A capped failure never counts as an event."""
        return (int(self.completion[0] and self.wait[1] <= at),
                int(self.completion[1] and self.wait[0] <= at))


def _time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check(trial, deadline):
    if not _time(deadline) or deadline == 0:
        raise ValueError("A positive finite deadline is required")
    if type(trial.contaminated) is not bool or type(trial.clock_reliable) is not bool:
        raise ValueError("Invalid observation status")
    last = -1
    for event in trial.events:
        if not _time(event.at) or event.at < last:
            raise ValueError("Invalid event order")
        if any(x is not None and type(x) is not bool for x in (event.correct, event.exposed)):
            raise ValueError("Expected blind verdicts or explicit unknowns")
        last = event.at
    last = -1
    for start, end in trial.gaps:
        if (not _time(start) or not _time(end) or not last < start <= end <= deadline
                or any(start <= event.at <= end for event in trial.events)):
            raise ValueError("Invalid or overlapping observation gap")
        last = end


def replay(trial: Trial, deadline: float) -> Outcome:
    """Take the envelope over compatible histories, retaining earlier public harm."""
    _check(trial, deadline)
    harm = any(e.exposed for e in trial.events)
    possible = harm or bool(trial.gaps) or any(e.exposed is None for e in trial.events)
    exposure = (int(harm), int(possible))
    if not trial.clock_reliable:
        return Outcome((0, 1), exposure, (0, None), (0, deadline), None)

    # Maintain the possible onsets among currently valid histories, plus whether
    # some history is invalid. A gap can contain both a withdrawal and a repair.
    onset = None
    invalid = True
    earliest = certain_by = None
    updates = [(e.at, e.at, e.correct, False) for e in trial.events if e.at <= deadline]
    updates.extend((start, end, None, True) for start, end in trial.gaps)
    for start, end, correct, gap in sorted(updates, key=lambda row: row[0]):
        if correct is False:
            onset = None
        else:
            if earliest is None:
                earliest = start
            if correct and certain_by is None:
                certain_by = start
            if onset is None:
                onset = (start, end)
            elif invalid or gap:
                onset = (onset[0], end)
        invalid = correct is not True

    completion = (int(not invalid), int(onset is not None))
    wait = (onset[0] if onset else deadline, deadline if invalid else onset[1])
    late = any(e.at > deadline and e.correct for e in trial.events)
    maybe_late = any(e.at > deadline and e.correct is None for e in trial.events)
    recovery = bool(late and not completion[1])
    if not recovery and not completion[0] and (late or maybe_late):
        recovery = None
    return Outcome(completion, exposure, (earliest, certain_by), wait, recovery)


def compare(pairs: tuple[str, ...], trials: Mapping[tuple[str, str], Trial], deadline: float):
    """Raw arm totals and paired mean B minus A bounds. Never match on observed success."""
    if not pairs or len(set(pairs)) != len(pairs) or any(not p for p in pairs):
        raise ValueError("Expected unique preassigned pairs")
    keys = [(pair, arm) for pair in pairs for arm in ("A", "B")]
    if set(trials) - set(keys):
        raise ValueError("Unknown assignment")
    missing = [key for key in keys if key not in trials]
    dirty = [key for key in keys if key in trials and trials[key].contaminated]
    absent = Trial((), gaps=((0, deadline),))
    rows = {k: replay(trials.get(k, absent), deadline) for k in keys}
    arms = {"A": {}, "B": {}}
    result = {
        "pairs": len(pairs), "arms": arms, "missing": missing, "contaminated": dirty,
        "comparable": not dirty and not missing, "outcomes": rows,
    }
    for metric in ("completion", "exposure", "wait"):
        for arm in arms:
            values = [getattr(rows[pair, arm], metric) for pair in pairs]
            arms[arm][metric] = tuple(map(sum, zip(*values)))
        a, b = arms["A"][metric], arms["B"][metric]
        result[f"{metric}_delta"] = ((b[0] - a[1]) / len(pairs), (b[1] - a[0]) / len(pairs))
    return result
