"""Exact finite populations exercise optional stopping, not model quality."""

from fractions import Fraction
from itertools import permutations

import pytest

from inferrsi.benchmark.confidence_sequence import FiniteBettingCS


@pytest.mark.parametrize("population", [(0, 0, 1, 1), (0, 0, 0, 1),
                                      (0, Fraction(1, 4), Fraction(3, 4), 1)])
def test_exhaustive_permutation_simultaneous_coverage(population):
    alpha, failures = Fraction(1, 5), 0
    orders = list(permutations(population))
    truth = sum(population) / len(population)
    for order in orders:
        cs = FiniteBettingCS(len(order), alpha)
        missed = False
        for value in order:
            cs.append(value)
            try:
                lo, hi = cs.interval()
                missed |= not lo <= truth <= hi
            except ValueError:
                missed = True
                break
        failures += missed
    # Exact probability over every ordering, counting duplicate orderings with
    # their correct permutation multiplicity. Each failure is counted once.
    assert Fraction(failures, len(orders)) <= alpha


def test_low_variance_interval_shrinks_before_exhaustion_and_is_time_uniform():
    cs = FiniteBettingCS(944, Fraction(1, 100))
    previous = (Fraction(0), Fraction(1))
    for i in range(1, 301):
        cs.append(Fraction(1, 2))
        if i % 50 == 0:
            lo, hi = cs.interval()
            assert previous[0] <= lo <= Fraction(1, 2) <= hi <= previous[1]
            previous = lo, hi
    assert hi - lo < Fraction(7, 100)


def test_exhaustion_is_exact_and_inputs_are_not_clamped():
    cs = FiniteBettingCS(2, ".01")
    cs.append(0)
    cs.append(1)
    assert cs.interval() == (Fraction(1, 2), Fraction(1, 2))
    for value in (-1, 2, float("nan"), float("inf")):
        with pytest.raises((ValueError, OverflowError)):
            FiniteBettingCS(4, ".01").append(value)
    with pytest.raises(ValueError):
        cs.append(.5)


def test_numeric_rejection_is_conservative_against_exact_rational_product():
    cs = FiniteBettingCS(10, ".1")
    for value in (0, 1, 1, 1):
        cs.append(value)
    for m in (Fraction(3, 10), Fraction(5, 10), Fraction(7, 10)):
        for positive in (True, False):
            capital, past = Fraction(1), Fraction(0)
            for i, value in enumerate(cs.values):
                conditional = (10 * m - past) / (10 - i)
                denominator = conditional if positive else 1 - conditional
                bet = min(Fraction(4), Fraction(1, 2) / denominator) if denominator else 4
                delta = value - conditional if positive else conditional - value
                capital *= 1 + bet * delta
                past += value
            if cs._crossed(m, positive):
                assert capital > 2 / cs.alpha


def test_true_null_capital_is_a_martingale_and_records_nonzero_rare_crossings():
    population = (0, 0, 0, 0, 0, 0, 1, 1)
    orders = set(permutations(population))
    totals = [[Fraction(0) for _ in population] for _ in (True, False)]
    crossed = 0
    for order in orders:
        capitals, past, ever = [Fraction(1), Fraction(1)], Fraction(0), False
        for i, value in enumerate(order):
            conditional = (2 - past) / (8 - i)
            for side, positive in enumerate((True, False)):
                denominator = conditional if positive else 1 - conditional
                bet = min(Fraction(4), Fraction(1, 2) / denominator) if denominator else 4
                delta = value - conditional if positive else conditional - value
                capitals[side] *= 1 + bet * delta
                assert capitals[side] >= 0
                totals[side][i] += capitals[side]
            ever |= max(capitals) > 4  # Two-sided alpha=1/2.
            past += value
        crossed += ever
    assert all(total / len(orders) == 1 for side in totals for total in side)
    assert 0 < Fraction(crossed, len(orders)) <= Fraction(1, 2)
