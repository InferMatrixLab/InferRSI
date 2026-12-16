"""Finite-population, time-uniform betting intervals, without optional-stopping debt.

For a uniform random permutation of N fixed values in [0,1], the null mean m
implies E[X_i | past] = (N*m - sum(past))/(N-i+1). Each nonnegative factor
1 +/- lambda_i*(X_i - E_i) has conditional expectation one. Ville's inequality
at 2/alpha on each side and a union bound give simultaneous coverage >=1-alpha.
The constant bet capped at half the admissible null-dependent bet makes each
factor >=1/2. It is a tuning choice, not a quality threshold.

See Waudby-Smith & Ramdas, https://arxiv.org/abs/2006.04347 and the WoR/null
truncation construction in https://github.com/gostevehoward/confseq . This is
an independent implementation; it neither imports nor copies that package.
"""

import math
from decimal import ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction


def rational(value):
    """JSON decimals denote exact rationals; reject nonfinite inputs."""
    return Fraction(str(value)) if not isinstance(value, Fraction) else value


def outward(value, direction):
    return math.nextafter(float(value), direction)


class FiniteBettingCS:
    """Consume a fixed random-order prefix; no reordering or skipped observations.

    Exact rational factors and downward-rounded Decimal products prevent numeric
    error from rejecting a null whose true capital has not crossed the boundary.
    Bisection returns *outer* endpoints. A finite precision may widen the set;
    it cannot increase its rejection probability.
    """

    def __init__(self, population_size, alpha):
        self.alpha = rational(alpha)
        if type(population_size) is not int or population_size < 1 or not 0 < self.alpha < 1:
            raise ValueError("Positive population size and alpha in (0,1) required")
        self.size = population_size
        self.values = []
        self.total = Fraction(0)
        self.lower, self.upper = Fraction(0), Fraction(1)

    def append(self, value):
        value = rational(value)
        if not 0 <= value <= 1 or len(self.values) >= self.size:
            raise ValueError("Observation outside [0,1] or beyond the frozen population")
        self.values.append(value)
        self.total += value

    def _crossed(self, mean, positive):
        past = Fraction(0)
        with localcontext() as ctx:
            ctx.prec = 50
            ctx.rounding = ROUND_FLOOR
            capital = Decimal(1)
            for i, value in enumerate(self.values):
                conditional = (self.size * mean - past) / (self.size - i)
                denominator = conditional if positive else 1 - conditional
                bet = min(Fraction(4), Fraction(1, 2) / denominator) if denominator else 4
                increment = value - conditional if positive else conditional - value
                factor = 1 + bet * increment
                # Only called inside the deterministic feasible mean interval.
                if factor < 0 or not 0 <= conditional <= 1:
                    raise ValueError("Infeasible finite-population null")
                capital *= Decimal(factor.numerator) / Decimal(factor.denominator)
                past += value
            return Fraction(capital) > 2 / self.alpha

    def interval(self):
        n = len(self.values)
        lo = max(self.lower, self.total / self.size)
        hi = min(self.upper, (self.total + self.size - n) / self.size)
        if lo > hi:
            raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
        if n < self.size and n:
            if self._crossed(hi, True):
                raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
            left, right = lo, hi
            for _ in range(36):
                mid = (left + right) / 2
                if self._crossed(mid, True):
                    left = mid
                else:
                    right = mid
            lo = left
            if self._crossed(lo, False):
                raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
            left, right = lo, hi
            for _ in range(36):
                mid = (left + right) / 2
                if self._crossed(mid, False):
                    right = mid
                else:
                    left = mid
            hi = right
        self.lower, self.upper = lo, hi
        return lo, hi
