"""Join trial audits to the frozen ledger without changing the denominator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .preflight import Assignment, Probe
from .replay import Trial, compare


@dataclass(frozen=True)
class Observation:
    trial: Trial
    start: Probe | None
    end: Probe | None


def audit(ledger: tuple[Assignment, ...], observations: Mapping[tuple[str, str], Observation]):
    """A failed audit is not permission to drop, replace or silently repair a pair."""
    expected = {(row.pair.key, name): arm.probe for row in ledger
                for name, arm in (("A", row.pair.a), ("B", row.pair.b))}
    if not ledger or set(observations) - set(expected):
        raise ValueError("Missing ledger or unassigned trial")
    trials = {}
    drift = []
    for key, obs in observations.items():
        if obs.start != expected[key] or obs.end != expected[key]:
            drift.append(key)
            trials[key] = replace(obs.trial, contaminated=True)
        else:
            trials[key] = obs.trial
    keys = tuple(row.pair.key for row in ledger)
    summary = compare(keys, trials, ledger[0].pair.a.probe.conditions.seconds)
    summary["failed_audits"] = drift
    return summary
