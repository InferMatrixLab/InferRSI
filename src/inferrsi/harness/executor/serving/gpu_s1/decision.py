"""Prequential calibration and advisory decisions for log latency ratios."""

import math
from statistics import NormalDist, variance

from .contracts import (
    PairwisePosterior,
    is_finite_number,
    is_nonnegative_finite,
    is_positive_finite,
    objective_direction,
)

_COVERAGE = 0.90
_Z = NormalDist().inv_cdf((1 + _COVERAGE) / 2)
_DIRECTION_Z = NormalDist().inv_cdf(_COVERAGE)
WINDOW = 24


def measurement_variance(measurements, objective_id, single):
    """Estimate log latency variance from repetitions, retaining the prior for a singleton."""
    samples = (measurements or {}).get("samples", {}).get(objective_id, ())
    if len(samples) < 2 or not all(map(is_positive_finite, samples)):
        return single
    return max(single, variance(map(math.log, samples))) / len(samples)


def noise_floor(noise):
    """Keep the log-latency distribution nondegenerate even with a zero decision threshold."""
    return max(math.log1p(noise) ** 2, 1e-12)


def bucket_limit_risk(objective, candidate, parent, initial):
    """Report independent predicted cap violations. Missing comparisons remain unknown."""
    caps = objective.get("bucket_regression_pct") or {}
    candidate = candidate or {}
    refs = {"parent": parent or {}, "initial": initial or {}}
    kinds = caps | candidate | refs["parent"] | refs["initial"]
    risk = {}
    for name, reference in refs.items():
        risk[name] = {}
        for kind in kinds:
            limit = caps.get(kind)
            value = (candidate.get(kind) or {}).get("e2e")
            base = (reference.get(kind) or {}).get("e2e")
            known = (
                is_nonnegative_finite(limit)
                and is_positive_finite(value)
                and is_positive_finite(base)
            )
            risk[name][kind] = 100 * (value - base) > limit * base if known else None
    return risk


def _limits(objective, noise=0.0):
    """Convert objective percentages to inclusive log latency boundaries."""
    if objective.get("threshold_type") != "relative_percent":
        return None
    gain = max(noise, objective["gain_threshold"] / 100)
    loss = max(noise, objective["parent_regression_limit"] / 100)
    if objective.get("direction", "maximize") == "maximize":
        return -math.log1p(gain), -math.log1p(-loss) if loss < 1 else math.inf
    return math.log1p(-gain) if gain < 1 else -math.inf, math.log1p(loss)


def _advice(mean, limits, margin):
    label = objective_direction(-mean, margin - limits[0], margin + limits[1])
    return "unknown" if label == "flat" else label


def point_advice(delta, objective, noise):
    """Classify a latency ratio minus one under the frozen objective and noise floor."""
    limits = _limits(objective, noise)
    if not limits or not is_finite_number(delta) or delta <= -1:
        return "unknown"
    return _advice(math.log1p(delta), limits, 0.0)


def forecast_score(mean, variance, actual_log):
    """Score the interval issued at forecast time, before incorporating this outcome."""
    error = actual_log - mean
    nll = (math.log(2 * math.pi * variance) + error * error / variance) / 2
    return nll, abs(error) <= _Z * math.sqrt(variance)


def _lower_tail(n, hits, probability):
    """Exact binomial lower tail for the bounded rolling window."""
    return math.fsum(
        math.comb(n, k) * probability**k * (1 - probability) ** (n - k) for k in range(hits + 1)
    )


def _window(history, limits):
    scores = []
    nll = 0.0
    hits = calls = wrong = 0
    for prediction in history:
        actual = prediction["actual_log"]
        loss, covered = forecast_score(
            prediction["mean_log"], prediction["calibrated_variance"], actual
        )
        nll += loss
        hits += covered
        # Standardize by the original variance to avoid recursively scaling past intervals.
        scores.append(abs(actual - prediction["mean_log"]) / math.sqrt(prediction["variance"]))
        advice = prediction.get("advice")
        if limits and advice in ("improvement", "regression"):
            calls += 1
            wrong += advice != objective_direction(-actual, -limits[0], limits[1])

    n = len(scores)
    rank = math.ceil((n + 1) * _COVERAGE)
    ready = rank <= n
    scale = sorted(scores)[rank - 1] / _Z if ready else 1.0
    # Test undercoverage and worse-than-chance direction even in small windows.
    # Reused references make these diagnostics empirical rather than guarantees.
    reliable = (
        _lower_tail(n, hits, _COVERAGE) >= 0.05 and _lower_tail(calls, calls - wrong, 0.5) >= 0.05
    )
    return dict(
        n=n,
        nll=nll / n if n else None,
        coverage=hits / n if n else None,
        calls=calls,
        direction_error=wrong / calls if calls else None,
        ready=ready,
        reliable=reliable,
    ), scale


def assess(delta, measurement_noise, history, objective, noise, *, version=None, eligible=True):
    """Use the physical latency ratio directly. Past errors can only widen its interval."""
    mean = math.log1p(delta)
    past = [row for row in history if row.get("version") == version][-WINDOW:]
    limits = _limits(objective)
    window, scale = _window(past, limits)
    scale = max(1.0, scale)
    calibrated = measurement_noise * scale**2
    improvement = regression = priority = None
    advice = "unknown"
    if limits:
        width = math.sqrt(2 * calibrated)
        improvement = math.erfc((mean - limits[0]) / width) / 2
        regression = math.erfc((limits[1] - mean) / width) / 2
        priority = improvement - regression
        if eligible and window["reliable"]:
            margin = _DIRECTION_Z * math.sqrt(calibrated)
            advice = _advice(mean, _limits(objective, noise), margin)

    # Preserve the public forecast schema. The settlement and retest share the DES mean.
    model = PairwisePosterior(
        mean_log=mean,
        variance=measurement_noise,
        epistemic_variance=0.0,
        training_pairs=0,
        observed_mean_log=mean,
        observed_variance=measurement_noise,
        observed_noise_floor=measurement_noise,
    )
    result = dict(
        relative_change=delta,
        p_improvement=improvement,
        p_regression=regression,
        priority_score=priority,
        advice=advice,
    )
    forecast = dict(
        model,
        **result,
        calibrated_variance=calibrated,
        retest_variance=calibrated,
        conformal_scale=scale,
        window=window,
        reliable=window["reliable"],
    )
    return dict(result, models={"M0": forecast}, active_expert="M0")
