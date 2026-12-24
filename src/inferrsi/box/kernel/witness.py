"""Lock-protected AST first-line hit counters and window witness observation."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import monotonic

HIT_HOOK = "__inferrsi_box_hit__"

_LOCK = Lock()
_COUNTERS: dict[str, int] = {}
_CAPTURE: dict[str, int] = {}
_RECORDED: dict[str, int] = {}
_REPLAYS: dict[str, int] = {}
_CAPTURING = ContextVar("inferrsi_box_capturing", default=False)
_RECORDING = ContextVar("inferrsi_box_recording", default=None)


@dataclass
class _RequestWitness:
    hits: dict[str, int] | None


_REQUEST_WITNESS: ContextVar[_RequestWitness | None] = ContextVar(
    "inferrsi_box_request_witness", default=None
)


@contextmanager
def request_witness_scope() -> Iterator[dict[str, int]]:
    """Collect this request's eager hits. Child threads need copy_context().run to contribute."""
    hits: dict[str, int] = {}
    request = _RequestWitness(hits)
    token = _REQUEST_WITNESS.set(request)
    try:
        yield hits
    finally:
        # Copied contexts share this collector and can outlive the request.
        with _LOCK:
            request.hits = None
        _REQUEST_WITNESS.reset(token)


@contextmanager
def capture_scope(recording=None):
    token = _CAPTURING.set(True)
    detector = _RECORDING.set(recording)
    try:
        yield
    finally:
        _RECORDING.reset(detector)
        _CAPTURING.reset(token)


def is_capturing() -> bool:
    return _CAPTURING.get()


def capture_snapshot(keys: Iterable[str], *, recorded=False) -> dict[str, int]:
    with _LOCK:
        counters = _RECORDED if recorded else _CAPTURE
        return {key: counters.get(key, 0) for key in keys}


def record_replay(keys: Iterable[str]) -> None:
    if not is_capturing():
        with _LOCK:
            for key in keys:
                _REPLAYS[key] = _REPLAYS.get(key, 0) + 1


def record_hit(key: str) -> None:
    """Increment the execution counter for a managed witness key."""
    capturing = is_capturing()
    recorded = False
    if capturing:
        detector = _RECORDING.get()
        recorded = detector is None or detector()
    with _LOCK:
        counters = _CAPTURE if capturing else _COUNTERS
        counters[key] = counters.get(key, 0) + 1
        request = _REQUEST_WITNESS.get()
        if not capturing and request is not None and request.hits is not None:
            request.hits[key] = request.hits.get(key, 0) + 1
        if recorded:
            _RECORDED[key] = _RECORDED.get(key, 0) + 1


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

    def __init__(self, keys: Iterable[str], *, track_graphs: bool = False):
        ensure_hook()
        self.keys = tuple(keys)
        self.started = monotonic()
        self.track_graphs = track_graphs
        if track_graphs:
            self.before, self.capture_before, self.replay_before = self._snapshot_graphs()
        else:
            self.before = snapshot(self.keys)

    def _snapshot_graphs(self):
        with _LOCK:
            return tuple(
                {key: counters.get(key, 0) for key in self.keys}
                for counters in (_COUNTERS, _CAPTURE, _REPLAYS)
            )

    def finish(self) -> tuple[float, dict[str, dict[str, object]]]:
        if not self.track_graphs:
            return monotonic() - self.started, diff(self.before, snapshot(self.keys))
        after, captures, replays = self._snapshot_graphs()
        result = {}
        for key in self.keys:
            eager = after[key] - self.before[key]
            replayed = replays[key] - self.replay_before[key]
            result[key] = {
                "calls": eager + replayed,
                "hit": eager + replayed > 0,
                "eager_calls": eager,
                "replay_calls": replayed,
                "capture_calls": captures[key] - self.capture_before[key],
            }
        return monotonic() - self.started, result


def observe(workload: Callable, payload: object, targets: Mapping[str, object]) -> dict:
    """Run an admitted workload and report AST-counted hits for each managed target."""
    from . import jit

    native = {
        key: binding
        for key, binding in targets.items()
        if getattr(binding, "kernel", None) is not None
    }
    keys = (*targets, *(site for binding in native.values() for site in binding.jit_witness_keys()))
    window = WitnessWindow(keys)
    output = workload(payload)
    elapsed, hits = window.finish()
    witnesses = {
        key: {
            **hits[key],
            **(jit.compilation_proof(native[key].jit_scope, key, hits) if key in native else {}),
        }
        for key in targets
    }
    return {
        "output": output,
        "elapsed_seconds": elapsed,
        "witnesses": witnesses,
    }
