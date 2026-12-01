"""Lock-protected AST first-line hit counters and window witness observation."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterable, Mapping
from threading import Lock
from time import monotonic

HIT_HOOK = "__inferrsi_box_hit__"

_LOCK = Lock()
_COUNTERS: dict[str, int] = {}


def record_hit(key: str) -> None:
    """Increment the execution counter for a managed witness key."""
    with _LOCK:
        _COUNTERS[key] = _COUNTERS.get(key, 0) + 1


def ensure_hook() -> None:
    """Expose the witness counter hook in builtins without mutating module globals."""
    if getattr(builtins, HIT_HOOK, None) is not record_hit:
        setattr(builtins, HIT_HOOK, record_hit)


def snapshot(keys: Iterable[str]) -> dict[str, int]:
    """Read a consistent counter snapshot for the requested witness keys."""
    requested = tuple(keys)
    with _LOCK:
        return {key: _COUNTERS.get(key, 0) for key in requested}


def diff(
    before: Mapping[str, int],
    after: Mapping[str, int],
) -> dict[str, dict[str, object]]:
    """Compute per-target hit/call deltas across an observation window."""
    result: dict[str, dict[str, object]] = {}
    for key, initial in before.items():
        delta = after.get(key, initial) - initial
        result[key] = {"hit": delta > 0, "calls": delta}
    return result


class WitnessWindow:
    """Thread-safe counter window for observing managed targets without sys.setprofile."""

    def __init__(self, keys: Iterable[str]):
        ensure_hook()
        self.keys = tuple(keys)
        self.started = monotonic()
        self.before = snapshot(self.keys)

    def finish(self) -> tuple[float, dict[str, dict[str, object]]]:
        after = snapshot(self.keys)
        return monotonic() - self.started, diff(self.before, after)


def observe(workload: Callable, payload: object, targets: Mapping[str, object]) -> dict:
    """Run an admitted workload and report AST-counted hits for each managed target."""
    window = WitnessWindow(targets.keys())
    output = workload(payload)
    elapsed, witnesses = window.finish()
    return {
        "output": output,
        "elapsed_seconds": elapsed,
        "witnesses": witnesses,
    }
