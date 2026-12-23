"""Bounded, candidate-only length controls on the frozen RMSNorm corpus."""

import math
from statistics import median

from ..records import service_io
from . import _device_probes as probes
from ._qwen2_replay import neighbors, select_shapes
from ._tensor_entry import CoverageGap


def _centers(profile, plan):
    if not isinstance(profile, dict):
        raise CoverageGap("missing_token_check")
    centers = profile.get("centers")
    budget = profile.get("max_windows")
    if (not isinstance(centers, list) or not centers
            or any(type(n) is not int or n < 2 for n in centers)
            or type(budget) is not int or budget < 9):
        raise CoverageGap("invalid_token_check")
    calibrated = {"relative_limit", "noise_us"}
    if calibrated.intersection(profile) and not all(
        type(profile.get(key)) in (int, float) and math.isfinite(profile[key]) and profile[key] >= 0
        for key in calibrated
    ):
        raise CoverageGap("invalid_token_thresholds")
    clues = plan.get("lookup_integers", [])
    if "lookup_neighbor_pair" in plan["required_probes"] and not clues:
        raise CoverageGap("missing_lookup_integers")
    centers = list(dict.fromkeys([*centers, *clues]))
    if len(centers) > 50:
        raise CoverageGap("insufficient_token_budget")

    return centers


_POOLS = ("real", "non_aligned", "holdout")


def _layout(row):
    return [row["shape"], row["stride"], row["dtype"]]


def domain(adapter, corpus):
    """Store only the validated layouts needed to check a receipt without device assets."""
    select_shapes(corpus, [], adapter["config"]["hidden_size"], {}, False, sweep=False)
    return [_layout(row) for pool in _POOLS for row in corpus[pool]]


def controls(adapter, corpus, plan):
    """Reserve actual n-1/n/n+1 rows in the existing correctness sample."""
    profile = adapter.get("token_check")
    centers = _centers(profile, plan)
    budget = profile["max_windows"]
    rows = {}
    for pool in _POOLS:
        for row in corpus[pool]:
            rows.setdefault(row["shape"][1], []).append(row)
    groups = []
    selected = set()
    for n in centers:
        for center in rows.get(n, []):
            triplet = [
                next((r for r in rows.get(m, []) if neighbors(center, r)), None)
                for m in (n - 1, n + 1)
            ]
            if all(triplet):
                group = (triplet[0], center, triplet[1])
                groups.append(group)
                selected.update(map(id, group))
                break
        else:
            raise CoverageGap("missing_compatible_token_neighbors")

    if 3 * len(selected) > budget:
        raise CoverageGap("insufficient_token_budget")
    ordered = {**corpus, **{
        pool: sorted(corpus[pool], key=lambda row: id(row) not in selected) for pool in _POOLS
    }}
    # op_cases validates and samples once. Its caller checks that every
    # reserved row actually ran before launching any timing windows.
    return ordered, groups


def _statistics(times, profile):
    edges = []
    for left, right in zip(times, times[1:]):
        edges.append({"relative": max(left, right) / min(left, right) - 1,
                      "absolute_us": abs(left - right)})
    return {
        "median_us": times, "edges": edges,
        "center_gain": max(0.0, min(times[0], times[2]) / times[1] - 1),
        "review": "relative_limit" in profile and any(
            edge["relative"] > profile["relative_limit"]
            and edge["absolute_us"] > profile["noise_us"] for edge in edges
        ),
    }


def covered(plan, evidence):
    """Check the frozen centers, compatible measured rows and exact shared window cost."""
    profile = plan.get("token_check")
    try:
        centers = _centers(profile, plan)
        checks = evidence["token_checks"]
        cases = evidence["workloads"]["L1_A"]["cases"]
        if not isinstance(checks, list) or len(checks) != len(centers):
            return False
        layouts = plan["token_domain"]
        if not isinstance(cases, list) or not isinstance(layouts, list):
            return False
        samples, seen = {}, {}
        for n, check in zip(centers, checks, strict=True):
            tokens = [n - 1, n, n + 1]
            indices = check["rows"]
            if (check["tokens"] != tokens or any(type(t) is not int for t in check["tokens"])
                    or not isinstance(indices, list) or len(indices) != 3
                    or any(type(i) is not int or i < 0 for i in indices)):
                return False
            rows = [cases[i] for i in indices]
            if ([r["shape"][1] for r in rows] != tokens
                    or not all(neighbors(rows[1], rows[i]) for i in (0, 2))):
                return False
            for i, row in zip(indices, rows, strict=True):
                shape, stride, dtype = layout = _layout(row)
                if (layout not in layouts or any(type(x) is not int for x in shape + stride)
                        or seen.setdefault((*shape, *stride, dtype), i) != i):
                    return False
            for phase in ("first", "changed"):
                result = check[phase]
                times = result["median_us"]
                if (not isinstance(times, list) or len(times) != 3
                        or not all(map(service_io.positive_number, times))
                        or type(result["review"]) is not bool
                        or result != _statistics(times, profile)):
                    return False
                for i, value in zip(indices, times, strict=True):
                    if samples.setdefault((phase, i), value) != value:
                        return False
                if phase == "first" and not result["review"]:
                    if "changed" in check:
                        return False
                    break
        windows = evidence["token_windows"]
        return type(windows) is int and windows == 3 * len(samples) <= profile["max_windows"]
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        return False


def compare(groups, profile, prepare, deadline, evidence):
    """Share each distinct row across overlapping neighborhoods and bound rechecks."""
    remaining = profile["max_windows"]
    probes._check_time(deadline)
    checks = evidence["token_checks"] = []
    cases = evidence["workloads"]["L1_A"]["cases"]
    positions = {id(row): i for i, row in enumerate(cases)}
    for changed in (False, True):
        active = [i for i in range(len(groups)) if not changed or checks[i]["first"]["review"]]
        if not active:
            return
        rows = {id(row): row for i in active for row in groups[i]}
        if remaining < 3 * len(rows):
            raise CoverageGap("insufficient_token_review_budget")
        # Any three consecutive token lengths occupy distinct lanes. Rotating
        # lanes gives even overlapping groups all three starting positions.
        lanes = [[], [], []]
        origin = groups[active[0]][0]["shape"][1]
        samples = {key: [] for key in rows}
        for key, row in rows.items():
            probes._check_time(deadline)
            lane = (row["shape"][1] - origin) % 3
            lanes[lane].append((key, prepare(row, changed)))
        for shift in range(3):
            for lane in lanes[shift:] + lanes[:shift]:
                for key, window in lane:
                    probes._check_time(deadline)
                    elapsed = window()
                    remaining -= 1
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise CoverageGap("unresolved_token_timer")
                    samples[key].append(elapsed)
        for i in active:
            group = groups[i]
            stats = _statistics([median(samples[id(r)]) for r in group], profile)
            if changed:
                checks[i]["changed"] = stats
            else:
                checks.append({"tokens": [r["shape"][1] for r in group], "first": stats,
                               "rows": [positions[id(r)] for r in group]})
        evidence["token_windows"] = profile["max_windows"] - remaining


def window(torch, api, case, changed):
    """Time the candidate through the consumer event. Verify every timed output."""
    run, original, reference, tolerance = case
    x = original
    if changed:
        x = torch.empty_strided(original.size(), original.stride(), device=original.device,
                                dtype=original.dtype).normal_()
        if torch.equal(x, original):
            raise CoverageGap("unchanged_token_review_input")
    before = x.clone()
    expected = reference(before)
    start, stop = api.Event(enable_timing=True), api.Event(enable_timing=True)

    def verify(output):
        if not torch.equal(x, before):
            raise probes.GateFailure("readonly_mutated")
        if output.dtype != x.dtype or not probes._close(torch, output, expected, tolerance):
            raise probes.GateFailure("precision_ok")

    # The original inputs already ran in numeric and stream checks.
    if changed:
        verify(probes._consume(api, run(x)))

    def measure():
        start.record()
        result = probes._consume(api, run(x))
        stop.record()
        stop.synchronize()
        duration = start.elapsed_time(stop) * 1000
        verify(result)
        return duration

    return measure
