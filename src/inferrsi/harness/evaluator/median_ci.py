"""Time-uniform, distribution-free confidence sequence for a common median."""

from functools import lru_cache
from math import comb, isclose
from statistics import median

from ..records.service_io import finite_number

DEFAULT_HALF_WIDTH_PCT = 4.0
MIN_WAVES = 7


@lru_cache(maxsize=256)
def _rank(n):
    """Zero-based order statistic obtained by inverting a two-sided sign test.

    For k positive signs, the Beta(1/2, 1/2) mixture likelihood ratio against
    fair signs is B(k+1/2, n-k+1/2) * 2**n / pi. Ville's inequality bounds
    the probability of *ever* reaching 20 by 1/20 under the null. Symmetry
    handles both tails. Closed endpoints cover ties conservatively.
    """
    rank = None
    for k in range(n // 2):
        numerator = comb(2 * k, k) * comb(2 * (n - k), n - k)
        if numerator < 20 * (1 << n) * comb(n, k):
            break
        rank = k
    return rank


def interval(rates, half_width_pct=DEFAULT_HALF_WIDTH_PCT):
    """Use all post-warmup waves. Coverage assumes independent, identically distributed rates."""
    if not finite_number(half_width_pct) or half_width_pct <= 0:
        raise ValueError("ci_half_width_pct must be a positive percentage")
    if not rates or not all(finite_number(x) and x > 0 for x in rates):
        raise ValueError("Expected positive, finite wave rates")
    n = len(rates)
    center = median(rates)
    if not finite_number(center):
        raise ValueError("Nonfinite median")
    k = _rank(n)
    lo = hi = radius = None
    if k is not None:
        ordered = sorted(rates)
        lo, hi = ordered[k], ordered[-k - 1]
        radius = max(center - lo, hi - center) / center * 100
    return {
        "method": "median-sign-beta-half/v1",
        "confidence": 0.95,
        "n": n,
        "median": center,
        "lower": lo,
        "upper": hi,
        "relative_radius_pct": radius,
        "target_pct": half_width_pct,
        "converged": radius is not None
        and (radius <= half_width_pct or isclose(radius, half_width_pct, rel_tol=1e-13)),
    }


class Unconverged(ValueError):
    """Retain the final descriptive estimate without allowing it into a gate."""

    def __init__(self, result):
        self.result = result
        super().__init__(
            f"INCONCLUSIVE: median interval did not converge after {result['n']} waves"
        )


def verify(rates, policy):
    """Require the first qualifying prefix, including on offline replay."""
    target = policy["ci_half_width_pct"]
    if len(rates) > policy["max_pilots"]:
        raise ValueError("Measurement budget exceeded")
    minimum = policy.get("minimum_waves", MIN_WAVES)
    if len(rates) < minimum and "minimum_waves" in policy:
        raise ValueError("Missing required measurement waves")
    if any(interval(rates[:n], target)["converged"] for n in range(minimum, len(rates))):
        raise ValueError("Extra measurements after convergence")
    result = interval(rates, target)
    if not result["converged"]:
        raise Unconverged(result)
    return result
