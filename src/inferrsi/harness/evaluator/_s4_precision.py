"""Compare greedy output on common histories, retaining no unobserved tail estimates."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from ..records.service_io import finite_number


def tv_interval(p, q):
    """Bound total variation given two normalized, untruncated top-k projections."""

    def gap(left, right):
        upper = min(min(right.values()), max(0, 1 - math.fsum(right.values())))
        return math.fsum(max(value - right.get(i, upper), 0) for i, value in left.items())

    shared = math.fsum(min(p[i], q[i]) for i in p.keys() & q.keys())
    return max(gap(p, q), gap(q, p)), max(0, 1 - shared)


def probabilities(top, k):
    """Validate each projection before sampling and again on retained evidence."""
    if not isinstance(top, list) or len(top) != k:
        raise ValueError("Missing S4 probability evidence")
    values = {}
    for pair in top:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed S4 probability pair")
        token, logprob = pair
        if type(token) is not int or token < 0 or token in values:
            raise ValueError("Invalid S4 probability IDs")
        if type(logprob) is float and not math.isfinite(logprob):
            values[token] = None
            continue
        if not finite_number(logprob) or logprob > 0:
            raise ValueError("Invalid S4 log probability")
        values[token] = math.exp(logprob)
    if None in values.values():
        return None
    if math.fsum(values.values()) > 1 + 1e-6:
        raise ValueError("Invalid S4 probability mass")
    return values


def projection(top, k, binding):
    """Snapshot the adapter's buffer and preserve anomalies without serializing NaNs."""
    if not k:
        if top is not None:
            raise ValueError("Unexpected S4 probabilities")
        return None
    try:
        values = probabilities(top, k)
    except ValueError:
        if binding:
            raise
        return "invalid"
    return "nonfinite" if values is None else [[i, v] for i, v in top]


def check_error(row, sampled, config, binding):
    if "probability_error" in row and (
        sampled or not config["top_k"]
        or row["probability_error"] not in ("invalid", "nonfinite")
        or (row["probability_error"] == "invalid" and binding)
    ):
        raise ValueError("Invalid S4 probability diagnostic")


def _exceeds(value, limit):
    # Exponentiation and subtraction of two unit-scale masses can round a
    # boundary value upward even when the configured tolerance is small.
    return value - limit > 4 * math.ulp(1.0)


@dataclass(frozen=True)
class Point:
    violations: int = 0
    lower: float | None = None
    upper: float | None = None
    mass_delta: float = 0
    uncertain: bool = False


def point(config, prediction, reference, *, binding=True):
    """A missing reference denotes a prediction beyond the first differing token."""
    chosen, top = prediction
    if type(chosen) is not int or chosen < 0:
        raise ValueError("Invalid S4 token")
    k = config["top_k"]
    if not k:
        if top is not None:
            raise ValueError("Unexpected probabilities in S4 token-only mode")
        return Point()
    if not binding and top == "invalid":
        return Point(uncertain=True)
    q = None if top == "nonfinite" else probabilities(top, k)
    if q is None:
        return Point(1)
    violations = int(q.get(chosen) != max(q.values()))
    if reference is None:
        return Point(violations)
    if not binding and reference[1] in ("invalid", "nonfinite"):
        return Point(violations, uncertain=True)
    p = probabilities(reference[1], k)
    if p is None:
        raise ValueError("Invalid S4 probability reference")
    lower, upper = tv_interval(p, q)
    delta = abs(math.fsum(p.values()) - math.fsum(q.values()))
    violations += int(
        _exceeds(lower, config["max_tv"]) or _exceeds(delta, config["max_mass_delta"])
    )
    return Point(violations, lower, upper, delta)


def compare(config, sample, reference, *, binding=True):
    """Include the first disagreement in paired predictions, then check self-consistency."""
    if (not isinstance(sample, list) or not sample
            or (reference is not None and len(sample) != len(reference))):
        raise ValueError("Incomplete S4 output")
    first = None
    first_gap = None
    later = []
    mass = 0.0
    violations = 0
    equal = []
    uncertain = False
    lower = upper = 0
    for position, prediction in enumerate(sample, 1):
        base = reference[position - 1] if reference is not None else None
        check = point(config, prediction, base if first is None else None, binding=binding)
        violations += check.violations
        uncertain |= check.uncertain
        equal.append(base is None or prediction[0] == base[0])
        if check.lower is not None:
            lower = max(lower, check.lower)
            upper = max(upper, check.upper)
            mass = max(mass, check.mass_delta)
            if position == 1:
                first_gap = check.lower
            else:
                later.append(check.lower)
            uncertain |= bool(
                config.get("require_full_tv") and _exceeds(check.upper, config["max_tv"])
            )
        if first is None and not equal[-1]:
            first = position
    return {
        "first": first,
        "equal": equal,
        "violations": violations,
        "max_mass_delta": mass,
        "max_tv_lower": lower,
        "max_tv_upper": upper,
        "uncertain": uncertain,
        "first_tv_lower": first_gap,
        "later_tv_lower": mean(later) if later else None,
    }


def score(config, requests, selected, results, *, complete, binding, unsampled_errors=()):
    """Only irrecoverable count and point violations may decide a partial cohort."""
    violations = sum(r["violations"] for r in results.values())
    violations += unsampled_errors.count("nonfinite")
    events = Counter()
    positions = defaultdict(Counter)
    aligned = Counter()
    errors = defaultdict(list)
    totals, matches = Counter(), Counter()
    facts = set()
    for index, result in results.items():
        request = requests[index - 1]
        bucket = request.kind
        for position, same in enumerate(result["equal"], 1):
            totals[position] += 1
            matches[position] += int(same)
        if result["first"] is not None:
            events[bucket] += 1
            positions[bucket][str(result["first"])] += 1
        # A disagreement at the final token leaves every predicted history aligned.
        if result["first"] in (None, request.output_tokens):
            aligned[bucket] += 1
            facts.add((request.group, bucket[0]))
        for name in ("first_tv_lower", "later_tv_lower"):
            if result[name] is not None:
                errors[bucket, name].append(result[name])
    violations += sum(max(0, n - config["max_divergences"]) for n in events.values())
    # Each completed request contributes at most one fixed mean per segment.
    # Pending requests can dilute that sum only up to the frozen stratum size.
    sizes = Counter(requests[i - 1].kind for i in selected)
    violations += sum(
        _exceeds(math.fsum(values) / (len(values) if complete else sizes[kind]), config["mean_tv"])
        for (kind, _), values in errors.items()
    )
    uncertain = "invalid" in unsampled_errors or any(v["uncertain"] for v in results.values())
    if complete:
        if config["profile"] == "media":
            covered = all(aligned[k] >= 2 and aligned[k + "+"] for k in "IUV")
        else:
            covered = (
                aligned["S"] >= 4
                and all(aligned[k] >= 2 for k in "MPDX")
                and all(aligned[k] for k in ("H1", "H2"))
                and all((group, k) in facts for group in (5, 6) for k in "DXH")
                and sum((g, "M") in facts and (g, "P") in facts for g in range(1, 5)) >= 2
            )
        uncertain |= not covered
        if binding and uncertain and not violations:
            raise ValueError("Insufficient S4 coverage or probability mass")
    return {
        "samples": len(results),
        "violations": violations,
        "uncertain": uncertain,
        "aligned": dict(aligned),
        "divergences": dict(events),
        "first_divergences": {k: dict(v) for k, v in positions.items()},
        "positions": [[matches[p], totals[p]] for p in sorted(totals)],
        "max_tv_lower": max((v["max_tv_lower"] for v in results.values()), default=0),
        "max_tv_upper": max((v["max_tv_upper"] for v in results.values()), default=0),
        "max_mass_delta": max((v["max_mass_delta"] for v in results.values()), default=0),
        "mean_tv_lower": {f"{k}/{name}": mean(v) for (k, name), v in errors.items()},
    }
