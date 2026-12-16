"""Early rejection and isolated block diagnostics for an already loaded worker.

The task owns the inputs, trusted output, numerical policy, and final assessment.
All ranks must enter the same stages, in the same order, on the measured stream.
"""

import math
from statistics import median


def _validate_group(gather, world_size):
    if type(world_size) is not int or world_size < 1:
        raise ValueError("expected a positive rank count")
    if gather is None and world_size == 1:
        return
    if not callable(gather):
        raise ValueError("multi-rank checks require an all-gather callback")


def _ranks(value, gather, world_size):
    values = [value] if gather is None else gather(value)
    if not isinstance(values, (list, tuple)) or len(values) != world_size:
        raise ValueError("incomplete rank observations")
    return list(values)


def _agree(local, gather, world_size):
    # An accidental tensor or non-boolean result must not be serialized or
    # leave peers waiting for an all-gather that this rank skipped.
    flags = _ranks(local if type(local) is bool else None, gather, world_size)
    if type(local) is not bool or any(type(v) is not bool for v in flags):
        raise ValueError("expected a boolean check on each rank")
    return local and all(flags)


def fast_gate(stages, *, gather=None, world_size=1) -> str | None:
    """Return the first failing stage name, or None to continue evaluation.

    Supply ordered (name, zero-argument check) pairs, cheapest first. A failed
    check on any rank prevents every rank from entering the next stage. Errors
    propagate to the worker rather than becoming candidate rejections.
    """
    _validate_group(gather, world_size)
    checks = tuple(stages)
    if not checks:
        raise ValueError("at least one screening stage is required")
    seen = set()
    for name, check in checks:
        if not isinstance(name, str) or not name.strip() or name in seen or not callable(check):
            raise ValueError("expected distinct named screening callbacks")
        seen.add(name)
    for name, check in checks:
        if not _agree(check(), gather, world_size):
            return name
    return None


def block_bench(
    reference,
    candidate,
    *,
    prepare,
    check,
    device,
    gather=None,
    world_size=1,
    warmups=1,
    pairs=2,
    barrier=None,
    guard=None,
) -> dict:
    """Replay a block on fresh inputs and validate every output against a frozen oracle.

    `prepare()` restores the same snapshot and returns a fresh argument tuple
    for each invocation. Optional `guard(args)` snapshots comparable state
    that must stay unchanged. `check(output)` returns a boolean for either
    implementation. The device exposes synchronize() and timed Event objects.
    Supply a rank-ordered all-gather and optionally a cheaper barrier for TP.

    Inputs, synchronization, checks and reductions stay outside device events.
    Alternate AB and BA, then take the median of per-call rank maxima. A failed
    candidate has no aggregate timing. A failed reference invalidates the run.
    These diagnostic timings never assign a benchmark score.
    """
    _validate_group(gather, world_size)
    if type(warmups) is not int or warmups < 1:
        raise ValueError("expected positive warmup count")
    if type(pairs) is not int or pairs < 2 or pairs % 2:
        raise ValueError("expected a positive even number of pairs")

    def invoke(fn, timed):
        args = prepare()
        before = guard(args) if guard is not None else None
        if timed:
            start = device.Event(enable_timing=True)
            end = device.Event(enable_timing=True)
            if barrier is not None or world_size > 1:
                device.synchronize()
                if barrier is not None:
                    barrier()
                else:
                    _ranks(None, gather, world_size)
            device.synchronize()
            start.record()
        output = fn(*args)
        if timed:
            end.record()
            end.synchronize()
        else:
            device.synchronize()
        valid = check(output)
        if guard is not None and before != guard(args):
            valid = False
        if not _agree(valid, gather, world_size):
            return None
        if not timed:
            return []
        durations = _ranks(start.elapsed_time(end), gather, world_size)
        if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in durations):
            raise ValueError("invalid device timing")
        return durations

    rows = []
    for step in range(-warmups, pairs):
        timed = step >= 0
        order = "BA" if timed and step % 2 else "AB"
        row = {"trial": step, "order": order}
        for side in order:
            times = invoke(reference if side == "A" else candidate, timed)
            if times is None:
                if side == "A":
                    raise RuntimeError("block reference failed validation")
                return dict(
                    ok=False,
                    phase="timing" if timed else "warmup",
                    trial=step if timed else step + warmups,
                    rows=rows,
                    baseline_ms=None,
                    candidate_ms=None,
                )
            if timed:
                label = "baseline" if side == "A" else "candidate"
                row[label + "_rank_ms"] = times
                row[label + "_ms"] = max(times)
        if timed:
            rows.append(row)
    return dict(
        ok=True,
        rows=rows,
        baseline_ms=median(row["baseline_ms"] for row in rows),
        candidate_ms=median(row["candidate_ms"] for row in rows),
    )
