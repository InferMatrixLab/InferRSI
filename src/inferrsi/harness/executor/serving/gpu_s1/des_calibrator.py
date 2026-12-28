"""Identify mode costs from settled S4 repetitions and isolated step anchors."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from math import inf, sqrt
from operator import add
from statistics import mean, median, variance
from time import monotonic
from typing import Callable

from ....evaluator._s4_matrix import matrix
from .anchor_calibrator import _solve_linear_system
from .contracts import CalibrationProfile, StepCost
from .des_simulator import DesResult, aggregate_buckets

_EAGER = "alpha_eager_launch_ms"
_GRAPH = "alpha_graph_ms"
_FLOOR = "alpha_eager_floor_ms"
_START = "alpha_req_start_ms"
_TAIL = "alpha_req_tail_ms"
_NAMES = ("beta_compute", "beta_memory", "beta_comm", _EAGER, _GRAPH, _FLOOR, _START, _TAIL)


@dataclass
class Observation:
    """All repetitions share a frozen deployment and a deterministic simulation function."""

    simulate: Callable[[CalibrationProfile], DesResult] | None
    samples: list[dict]
    anchors: list[tuple[StepCost, float, float]]
    tail_ms: float | None = None
    min_ttft_ms: float | None = None


def _features(c, cal):
    device = (
        c.compute_ms * cal.beta_compute + c.memory_ms * cal.beta_memory + c.comm_ms * cal.beta_comm
    )
    launch = cal.alpha_graph_ms if c.cuda_graph_hit else cal.alpha_eager_launch_ms
    if launch is None:
        launch = c.launch_ms(cal) + cal.alpha_host_ms
    if not c.cuda_graph_hit and device + launch < max(
        cal.alpha_eager_floor_ms, cal.eager_baseline_floor_ms
    ):
        return (0, 0, 0, 0, 0, 1, 0, 0)
    return (
        c.compute_ms,
        c.memory_ms,
        c.comm_ms,
        int(not c.cuda_graph_hit),
        int(c.cuda_graph_hit),
        0,
        0,
        0,
    )


def trace_features(trace, profile, cal):
    """Differentiate the causal clock, including arrival- and prefix-induced idle gaps."""
    cumulative = [(0.0,) * len(_NAMES)]
    for i, cost in enumerate(trace.costs):
        base = cumulative[-1]
        if i in trace.clock_resets:
            source, head, tail = trace.clock_resets[i]
            base = cumulative[source]
            base = (*base[:-2], base[-2] + head, base[-1] + tail)
        cumulative.append(tuple(map(add, base, _features(cost, cal))))
    grouped = {}
    for req in matrix(profile):
        a, b, c = trace.spans[req.ordinal]
        # Scheduled arrivals have absolute timestamps. In a closed loop the trigger
        # is the preceding request's final step plus its response tail.
        dispatch = list(cumulative[0 if trace.open_loop else a])
        if a and not trace.open_loop:
            dispatch[-1] += 1
        ttft = [y - x for x, y in zip(dispatch, cumulative[b])]
        tpot = [(y - x) / (req.output_tokens - 1) for x, y in zip(cumulative[b], cumulative[c])]
        grouped.setdefault((req.kind, "ttft"), []).append(ttft)
        grouped.setdefault((req.kind, "tpot"), []).append(tpot)
    return {
        k: tuple(sum(col) / len(vectors) for col in zip(*vectors)) for k, vectors in grouped.items()
    }


def _bucket_targets(observations, aggregate, noise):
    """Estimate aggregate uncertainty without treating deployment differences as noise."""
    groups, pooled = [], {}
    for obs in observations:
        n = len(obs.samples)
        targets = {}
        groups.append(targets)
        if not n:
            continue
        for kind, measures in aggregate_buckets(obs.samples, aggregate).items():
            for metric in ("ttft", "tpot"):
                key = kind, metric
                target = measures[metric]
                var = None
                if n > 1:
                    var = variance(s[kind][metric] for s in obs.samples)
                    # Pool relative variances by within-group degrees of freedom.
                    total, df = pooled.get(key, (0.0, 0))
                    pooled[key] = total + (n - 1) * var / target**2, df + n - 1
                targets[key] = target, var

    for obs, targets in zip(observations, groups, strict=True):
        for key, (target, var) in targets.items():
            if var is None:
                total, df = pooled.get(key, (noise**2, 1))
                var = target**2 * total / df
            # Apply the single-run noise floor before the 1/n reduction, an
            # approximation for the median and exact for an independent mean.
            scale = sqrt(max(var, (noise * target) ** 2, 1e-12) / len(obs.samples))
            targets[key] = target, scale
    return groups


def _rows(obs, trace, cal, config, targets, noise):
    features = trace_features(trace, config["profile"], cal) if targets else {}
    for (kind, key), (target, scale) in targets.items():
        yield kind, features[kind, key], target, trace.buckets[kind][key], scale
    for cost, target, weight in obs.anchors:
        yield (
            "step",
            _features(cost, cal),
            target,
            cost.duration(cal),
            target * noise / sqrt(weight),
        )


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def _bounded_solution(gram, rhs, bounds):
    """Minimize a convex quadratic over at most seven box-constrained coordinates."""
    best, score = None, inf
    visited = set()

    def solve(fixed):
        nonlocal best, score
        key = tuple(sorted(fixed.items()))
        if key in visited:
            return
        visited.add(key)
        free = [i for i in range(len(rhs)) if i not in fixed]
        solution = _solve_linear_system(
            [[gram[i][j] for j in free] for i in free],
            [rhs[i] - sum(gram[i][j] * v for j, v in fixed.items()) for i in free],
        )
        if solution is None:
            return
        point = fixed | dict(zip(free, solution))
        x = [point[i] for i in range(len(rhs))]
        loss = sum(v * (_dot(row, x) - 2 * b) for v, row, b in zip(x, gram, rhs))
        if loss >= score:
            return
        # At least one violated face blocks the segment from the feasible optimum
        # to this unconstrained minimizer. Explore each such face without order bias.
        feasible = True
        for i in free:
            lo, hi = bounds[i]
            if not lo <= x[i] <= hi:
                feasible = False
                solve(fixed | {i: max(lo, min(hi, x[i]))})
        if feasible:
            best, score = x, loss

    solve({})
    return best


def _solve(rows, cal, *, split, fit_start=True, floor_limit=inf, launch_scale=0.0):
    """Reject unobservable columns before solving the normalized weighted least squares."""
    active, basis, columns = [], [], []
    shared = not split
    # For equal column norms, identify the observed mode before device variation.
    pending = []
    for i in (3, 4, 5, 0, 1, 2, 6):
        name = _NAMES[i]
        if (shared and i == 1) or (name == _START and not fit_start):
            continue
        col = [(x[0] + x[1] if shared and i == 0 else x[i]) / s for _, x, _, _, s in rows]
        norm = sqrt(_dot(col, col))
        if norm <= 1e-9:
            continue
        pending.append((name, norm, [v / norm for v in col]))

    def orthogonal(column):
        residual = column
        for u in basis:
            proj = _dot(residual, u)
            residual = [v - proj * w for v, w in zip(residual, u)]
        return sqrt(_dot(residual, residual)), residual

    while pending:
        projections = [orthogonal(q) for _, _, q in pending]
        pivot = max(range(len(pending)), key=lambda i: round(projections[i][0], 12))
        size, residual = projections[pivot]
        if size < 0.1:
            break
        name, norm, q = pending.pop(pivot)
        basis.append([v / size for v in residual])
        columns.append(q)
        active.append((name, norm))
    if not active:
        return {}
    # A discarded device column leaves both prior multipliers unchanged.
    tie_device = shared and any(name == "beta_compute" for name, _ in active)
    shift = cal.beta_memory - cal.beta_compute if tie_device else 0.0
    rhs = [(target - base + x[1] * shift) / scale for _, x, target, base, scale in rows]
    gram = [[_dot(a, b) for a in columns] for b in columns]
    projected = [_dot(x, rhs) for x in columns]
    unconstrained = _solve_linear_system(gram, projected)
    if unconstrained is None:
        return {}
    # Estimate residual variance in standardized units. A unit-scale prior on
    # device multipliers then shrinks noisy fits while leaving exact data unchanged.
    variance_est = sum((y - _dot(x, unconstrained)) ** 2 for x, y in zip(zip(*columns), rhs)) / max(
        1, len(rows) - len(active)
    )
    # With fixed device scales, an isolated eager step identifies its launch
    # residual directly. Shrinking it toward a kernel-only prior biases the mode gap.
    direct_launch = not any(name.startswith("beta") for name, _ in active) and any(
        kind == "step" and x[3] for kind, x, *_ in rows
    )
    bounds = []
    for j, (name, norm) in enumerate(active):
        center = getattr(cal, name)
        lo, hi = 0, inf
        if name.startswith("beta"):
            gram[j][j] += variance_est / norm**2
            # Limit extrapolation to one order of magnitude around the hardware prior.
            lo, hi = 0.1 * center, 10 * center
        elif name == _EAGER and center > 0 and not direct_launch:
            # Interpolate on the log scale between hardware launch uncertainty
            # and the floor-derived scale. Using the latter alone lets launch
            # absorb device work when their columns are nearly collinear.
            scale = sqrt(center * launch_scale) if launch_scale > center else center
            gram[j][j] += variance_est / (norm * scale) ** 2
        elif name == _FLOOR:
            hi = floor_limit
        bounds.append(((lo - center) * norm, (hi - center) * norm))
    delta = _bounded_solution(gram, projected, bounds)
    if delta is None:
        return {}
    if split and any(
        name in ("beta_compute", "beta_memory") and not lo < d < hi
        for (name, _), d, (lo, hi) in zip(active, delta, bounds)
    ):
        # A solution on a device bound is insufficient evidence for two independent scales.
        return {}
    updates = {
        name: max(0, getattr(cal, name) + change / norm)
        for (name, norm), change in zip(active, delta)
    }
    if tie_device:
        updates["beta_memory"] = updates["beta_compute"]
    return updates


def _loss(rows, cal, changes):
    delta = [changes[k] - getattr(cal, k) if k in changes else 0.0 for k in _NAMES]
    return sum(((base + _dot(x, delta) - y) / s) ** 2 for _, x, y, base, s in rows)


def fit_des(observations, config, prior, *, aggregate="median", noise=0.03, deadline=None):
    """Fit device anchors and TTFT/TPOT. E2E and the geometric rate remain evaluation targets."""
    if not observations:
        return prior
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError
    tails = [o.tail_ms for o in observations if o.tail_ms is not None]
    # A common frontend delay cannot exceed the fastest verified request's entire TTFT.
    max_start = min((o.min_ttft_ms for o in observations if o.min_ttft_ms is not None), default=inf)
    prior = replace(prior, alpha_req_tail_ms=median(tails)) if tails else prior
    noise = max(1e-6, noise)
    targets = _bucket_targets(observations, aggregate, noise)

    def replay(cal):
        traces = []
        for obs in observations:
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError
            traces.append(obs.simulate(cal) if obs.samples else None)
        return traces

    def measurements(traces, cal):
        return [
            row
            for o, t, group in zip(observations, traces, targets)
            for row in _rows(o, t, cal, config, group, noise)
        ]

    traces = replay(prior)
    costs = [c for t in traces if t for c in t.costs] + [
        c for o in observations for c, _, _ in o.anchors
    ]
    if not any(c.comm_ms for c in costs):
        prior = replace(prior, beta_comm=1.0)
    defaults = {}
    variable_overhead = False
    for graph, key in ((True, _GRAPH), (False, _EAGER)):
        times = [
            c.launch_ms(prior) + prior.alpha_host_ms for c in costs if c.cuda_graph_hit == graph
        ]
        if times and getattr(prior, key) is None:
            defaults[key] = median(times)
            variable_overhead |= min(times) != max(times)
    cal = replace(prior, **defaults)
    rows = measurements(traces, cal)
    if not rows:
        return prior
    split_allowed = len(observations) > 1 or any(o.anchors for o in observations)
    plans = [t.plan for t in traces if t]
    # Repetitions of one schedule cannot separate a launch cost from device scaling.
    fit_changes = partial(
        _fit_changes,
        split_allowed=split_allowed,
        distinct_plans=any(plan != plans[0] for plan in plans[1:]),
    )

    def candidate(changes):
        frozen = tuple(k for k in _NAMES if k not in changes and not (k == _TAIL and tails))
        return replace(prior, **changes, frozen_parameters=frozen)

    def rescore(fit):
        return _score(measurements(replay(fit), fit), fit, fit, {})

    def fit_branch(seed, data, runs, *, limit=inf):
        changes = fit_changes(data, seed, floor_limit=limit)
        if changes.get(_START, 0) > max_start:
            changes = fit_changes(data, seed, fit_start=False, floor_limit=limit)
        fit = candidate(changes)
        delay = seed.alpha_req_start_ms + seed.alpha_req_tail_ms
        new_delay = fit.alpha_req_start_ms + fit.alpha_req_tail_ms
        sensitive = (
            variable_overhead
            or config.get("interval_ms", 0)
            or any(t.stats["idle_ms"] for t in runs if t)
            or bool(delay) != bool(new_delay)
            or bool(seed.alpha_req_start_ms) != bool(fit.alpha_req_start_ms)
            or any(max(delay, new_delay) >= min(c.duration(seed), c.duration(fit)) for c in costs)
            or any(_features(c, seed)[5] != _features(c, fit)[5] for c in costs)
            or (_FLOOR not in changes and seed.alpha_eager_floor_ms != fit.alpha_eager_floor_ms)
        )
        if not sensitive:
            return _score(data, seed, fit, changes)
        best = rescore(fit)
        if _START in changes and fit.alpha_req_start_ms != prior.alpha_req_start_ms:
            fixed = fit_changes(data, seed, fit_start=False, floor_limit=limit)
            best = min(best, rescore(candidate(fixed)), key=lambda s: s[0])
        return best

    best = fit_branch(cal, rows, traces)
    if best[0] > 1e-16:
        eager, intervals = _decode_intervals(observations, traces, targets, cal.step_host_ms)
        seeds = [(cal, inf)]
        # Only a measured lower envelope can activate the floor from a zero prior.
        # The fastest eager TPOT includes any interference, so it is an upper bound
        # for the unobserved floor, not an additive delay on every prefill.
        if eager and not max(prior.alpha_eager_floor_ms, prior.eager_baseline_floor_ms):
            limit = median(eager)
            eager_costs = [c.duration(cal) for c in costs if not c.cuda_graph_hit]
            if min(eager_costs) < limit < max(eager_costs):
                seed = replace(cal, alpha_eager_floor_ms=limit)
                trial = replay(seed)
                floor = fit_branch(seed, measurements(trial, seed), trial, limit=limit)
                best = min(best, floor, key=lambda s: s[0])
                seeds.append((seed, limit))
        # A local TTFT derivative cannot see a closed-loop dispatch crossing a
        # scheduling boundary. Probe one observed iteration of each execution mode.
        if intervals and not config.get("interval_ms", 0) and best[0] > 1e-16:
            short = min(intervals)
            long = median(eager) if eager else short
            for seed, limit in seeds:
                for head in dict.fromkeys((short, long)):
                    if head > max_start:
                        continue
                    trial = replace(seed, alpha_req_start_ms=head)
                    data = measurements(replay(trial), trial)
                    updates = fit_changes(data, trial, fit_start=False, floor_limit=limit)
                    delays = [head]
                    if head < long <= max_start:
                        delays.append((short + long) / 2)
                    for delay in delays:
                        fit = candidate({**updates, _START: delay})
                        best = min(best, rescore(fit), key=lambda s: s[0])
    return best[1] if best[0] <= _loss(rows, cal, {}) else prior


def _decode_intervals(observations, traces, targets, step_host_ms):
    eager, intervals = [], []
    for obs, trace, group in zip(observations, traces, targets):
        if trace:
            intervals.append(min(t for (_, key), (t, _) in group.items() if key == "tpot"))
            if any(
                not c.cuda_graph_hit and all(n == 1 for _, n in step)
                for c, step in zip(trace.costs, trace.plan)
            ):
                eager.append(max(0.0, intervals[-1] - step_host_ms))
        anchors = [target for cost, target, _ in obs.anchors if not cost.cuda_graph_hit]
        if anchors:
            eager.append(min(anchors))
    return eager, intervals


def _fit_changes(rows, cal, *, split_allowed, distinct_plans, fit_start=True, floor_limit=inf):
    # A launch in a floor-limited step lies in [0, floor], so its standard
    # deviation is at most half the floor. Keep the hardware scale for one plan.
    launch_scale = (
        max(cal.alpha_eager_floor_ms, cal.eager_baseline_floor_ms) / 2 if distinct_plans else 0.0
    )

    def solve(data, split):
        return _solve(
            data,
            cal,
            split=split,
            fit_start=fit_start,
            floor_limit=floor_limit,
            launch_scale=launch_scale,
        )

    split = False
    if split_allowed:
        train = [r for r in rows if r[0] not in ("D", "X")]
        held = [r for r in rows if r[0] in ("D", "X")]
        separate = solve(train, True)
        shared = solve(train, False)
        split = (
            {"beta_compute", "beta_memory"} <= separate.keys()
            and bool(held)
            and _loss(held, cal, separate) < _loss(held, cal, shared)
        )
    changes = solve(rows, split)
    if split and not {"beta_compute", "beta_memory"} <= changes.keys():
        changes = solve(rows, False)
    return changes


def _score(rows, cal, fit, changes):
    delta = [changes[k] - getattr(cal, k) if k in changes else 0 for k in _NAMES]
    error = mean(abs((base + _dot(x, delta)) / target - 1) for _, x, target, base, _ in rows)
    return _loss(rows, cal, changes), replace(
        fit, status="baseline_anchored", anchor_count=len(rows), fit_mape=error
    )
