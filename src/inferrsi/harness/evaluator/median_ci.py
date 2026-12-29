"""Time-uniform, distribution-free confidence sequence for a common median."""

from functools import lru_cache
from math import comb, isclose
from statistics import median

from ..records.service_io import finite_number

DEFAULT_HALF_WIDTH_PCT = 4.0
MIN_WAVES = 7
CANDIDATE_MIN = 5


@lru_cache(maxsize=256)
def _candidate_rank(n):
    """Simultaneous sign boundaries for candidate waves.

    Through wave 16, 59280/65536 fair sign paths stay inside all four
    boundaries. Holding rank 3 afterwards cannot lose a surviving path.
    For longer budgets spend at most 0.004 more over all future looks
    (sum of 1/(j*(j+1)) is one), using exact two-sided binomial tails.
    """
    if n < CANDIDATE_MIN:
        return None
    if n <= 16:
        return sum(n >= look for look in (9, 13, 16))
    j = n - 16
    tail, rank = 0, 3
    for k in range(n // 2):
        tail += comb(n, k)
        if 500 * j * (j + 1) * tail > 1 << n:
            break
        rank = max(rank, k)
    return rank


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


def interval(rates, half_width_pct=DEFAULT_HALF_WIDTH_PCT, *, candidate=False):
    """Use all post-warmup waves. Coverage assumes independent, identically distributed rates."""
    if not finite_number(half_width_pct) or half_width_pct <= 0:
        raise ValueError("ci_half_width_pct must be a positive percentage")
    if not rates or not all(finite_number(x) and x > 0 for x in rates):
        raise ValueError("Expected positive, finite wave rates")
    n = len(rates)
    center = median(rates)
    if not finite_number(center):
        raise ValueError("Nonfinite median")
    k = _candidate_rank(n) if candidate else _rank(n)
    lo = hi = radius = None
    if k is not None:
        ordered = sorted(rates)
        lo, hi = ordered[k], ordered[-k - 1]
        radius = max(center - lo, hi - center) / center * 100
    return {
        "method": "median-sign-staged/v1" if candidate else "median-sign-beta-half/v1",
        "confidence": 0.90 if candidate else 0.95,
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


def stopped(rates, policy):
    if len(rates) < policy.get("minimum_waves", MIN_WAVES):
        return None
    result = _interval(rates, policy)
    return result if result["converged"] else None


def _interval(rates, policy):
    return interval(rates, policy["ci_half_width_pct"], candidate=policy.get("confidence") == 0.9)


def verify(rates, policy):
    """Require the first qualifying prefix, including on offline replay."""
    if len(rates) > policy["max_pilots"]:
        raise ValueError("Measurement budget exceeded")
    minimum = policy.get("minimum_waves", MIN_WAVES)
    if len(rates) < minimum and "minimum_waves" in policy:
        raise ValueError("Missing required measurement waves")
    if any(stopped(rates[:n], policy) for n in range(minimum, len(rates))):
        raise ValueError("Extra measurements after convergence")
    result = _interval(rates, policy)
    if not result["converged"]:
        raise Unconverged(result)
    return result
