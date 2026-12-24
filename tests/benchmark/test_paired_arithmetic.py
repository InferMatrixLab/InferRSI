"""Replay the same observations through both native comparison projections."""

import json
import math
import sys
from copy import deepcopy
from itertools import permutations

import pytest

from inferrsi.benchmark.comparison import DEFAULT_POLICY, final_performance, summarize
from inferrsi.benchmark.summary import POLICY, comparison


def observations(pairs):
    return [
        {
            "task": "task",
            "repeat": repeat,
            "id": f"{repeat}-{arm}",
            "condition": arm,
            "status": "completed",
            "eligible": True,
            "metrics": {"speedup": value},
            "metrics_comparable": True,
            "benchmark_metrics": {"metrics_schema_version": 1, "final_speedup": value},
        }
        for repeat, pair in enumerate(pairs, 1)
        for arm, value in zip(("on", "off"), pair)
    ]


def projections(trials, *, tolerance=0, arms=("on", "off"), costs=(), minimum=1):
    policy = {
        "metrics": ["speedup", *costs],
        "tolerances": dict.fromkeys(DEFAULT_POLICY["tolerances"], tolerance),
        "minimum_pairs": minimum,
    }
    repeats = len(trials) // 2
    joint = summarize(trials, ["task"], repeats, policy, arms=arms)
    summary = comparison(trials, ["task"], repeats, POLICY, arms=arms)
    final = final_performance(summary, policy)
    json.dumps([joint, summary, final], allow_nan=False)
    return joint, summary["tasks"][0]["metrics"], final["tasks"][0]


def check_speedup(trials, tolerance, value, direction, *, arms=("on", "off")):
    joint, metrics, final = projections(trials, tolerance=tolerance, arms=arms)
    speedup = joint["tasks"][0]["metrics"]["speedup"]
    ratio = metrics["performance_benefit_ratio"]
    assert speedup["paired_factor"] == ratio["value"] == final["value"] == value
    assert speedup["direction"] == final["direction"] == direction
    assert speedup["pair_count"] == final["eligible_pairs"] == len(trials) // 2
    assert final["missing_reasons"] == []
    assert joint["conclusion"]["kind"] == {
        -1: "regression", 0: "no_gain", 1: "efficiency_improved",
    }[direction]


@pytest.mark.parametrize(("pairs", "tolerance", "expected"), [
    ([(2.1, 2)], 0.05, 1.05),
    ([(1.1, 1.3), (1.3, 1.1)], 0, 1),
    ([(1, 10), (10, 1)], 0, 1),
    ([(1, 2), (10, 5)], 0, 1),
])
def test_neutral_in_both_arm_orders(pairs, tolerance, expected):
    trials = observations(pairs)
    before = deepcopy(trials)
    for order in permutations(trials):
        check_speedup(list(order), tolerance, expected, 0)
        check_speedup(list(order), tolerance, 1 / expected, 0, arms=("off", "on"))
    assert trials == before


def test_same_v1_aggregate_replays_the_same_direction_after_serialization():
    # The original inputs differ at the multiplication boundary, but the
    # two v1 summaries are identical. A replay only has that document.
    policy = deepcopy(DEFAULT_POLICY)
    policy["tolerances"]["speedup"] = 0.05
    reports = []
    for pair in [(2.1, 2), (1.7850000000000001, 1.7)]:
        trials = observations([pair])
        check_speedup(trials, 0.05, 1.05, 0)
        metrics = comparison(trials, ["task"], 1, POLICY)
        saved = json.loads(json.dumps(metrics))
        assert final_performance(saved, policy)["tasks"][0]["direction"] == 0
        reports.append(saved)
    assert reports[0] == reports[1]


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("scale", [2.0**-900, 1, 2.0**900])
def test_endpoints_and_immediate_neighbors_at_different_scales(count, scale):
    upper = 1.05
    lower = 1 / upper
    for value, direction in [
        (math.nextafter(lower, 0), -1),
        (lower, 0),
        (math.nextafter(lower, 1), 0),
        (math.nextafter(upper, 1), 0),
        (upper, 0),
        (math.nextafter(upper, math.inf), 1),
    ]:
        trials = observations([(value * scale, scale)] * count)
        check_speedup(trials, 0.05, value, direction)
        check_speedup(trials, 0.05, 1 / value, -direction, arms=("off", "on"))


@pytest.mark.parametrize(("middle", "value"), [
    ([(7, 3)], 7 / 3),
    ([(1, 8), (9, 2)], 0.75),
    ([(1.1, 1.3), (1.3, 1.1)], 1),
])
def test_only_central_observations_determine_the_paired_median(middle, value):
    pairs = [(1e200, 1), *middle, (1, 1e200)]
    for order in permutations(pairs):
        check_speedup(observations(order), 0, value, (value > 1) - (value < 1))


@pytest.mark.parametrize(("a", "b", "expected"), [
    (1e300, 1e300, 1e300),
    (1e-300, 1e-300, 1e-300),
    (sys.float_info.max, sys.float_info.max, sys.float_info.max),
    (math.ulp(0.0), math.ulp(0.0), math.ulp(0.0)),
    (2.0**990, 2.0**1000, 2.0**995),
    (2.0**-990, 2.0**-1000, 2.0**-995),
    (2.0**-1000, 2.0**1000, 1),
])
def test_representable_middle_survives_extreme_products(a, b, expected):
    trials = observations([(a, 1), (b, 1)])
    check_speedup(trials, 0, expected, (expected > 1) - (expected < 1))


@pytest.mark.parametrize("offset", [1, 3, 5, 7])
def test_even_median_rounds_halfway_values_once(offset):
    # Each middle product is the square of a number exactly halfway
    # between two adjacent floats. The two pairs have different ratios.
    denominator = 2**53
    numerator = denominator + offset
    trials = observations([(numerator, 2 * denominator), (2 * numerator, denominator)])
    expected = numerator / denominator
    check_speedup(trials, 0, expected, int(expected > 1))


def test_odd_and_even_medians_preserve_an_identical_token_ratio():
    count = 2**53
    for repeats in (1, 2):
        trials = observations([(1, 1)] * repeats)
        for trial in trials:
            trial["metrics"]["tokens"] = count if trial["condition"] == "on" else count + 5
        joint, _, _ = projections(trials, costs=("tokens",))
        displayed = joint["pairs"][0]["metrics"]["tokens"]["factor"]
        assert displayed == (count + 5) / count
        assert joint["tasks"][0]["metrics"]["tokens"]["paired_factor"] == displayed


@pytest.mark.parametrize("bad", [(1e308, 1e-308), (1e-308, 1e308)])
def test_out_of_range_pair_is_missing_even_if_another_pair_is_usable(bad):
    trials = observations([(2, 1), bad])
    joint, metrics, final = projections(trials)
    assert joint["pairs"][1]["metrics"]["speedup"]["factor"] is None
    assert joint["pairs"][1]["gaps"] == [
        "speedup: positive finite comparable paired values unavailable"
    ]
    assert joint["conclusion"]["kind"] == "insufficient_evidence"
    ratio = metrics["performance_benefit_ratio"]
    assert ratio["observed_only"] == 2
    assert ratio["value"] is final["value"] is final["direction"] is None
    assert ratio["missing_reasons"] == final["missing_reasons"] == [
        "repeat 2: nonfinite_ratio"
    ]


@pytest.mark.parametrize(("used", "other", "direction"), [
    (100, 105, 0),
    (105, 100, 0),
    (100, 106, 1),
    (106, 100, -1),
])
def test_cost_benefits_use_reference_over_treatment(used, other, direction):
    trials = observations([(2, 2)])
    for trial, cost in zip(trials, (used, other)):
        trial["metrics"].update(tokens=cost, wall_seconds=cost / 4)
        trial["benchmark_metrics"]["token_usage"] = {"total_tokens": cost}
    joint, metrics, final = projections(trials, tolerance=0.05, costs=("tokens", "wall_seconds"))
    for name in ("wall_seconds", "tokens"):
        cost = joint["tasks"][0]["metrics"][name]
        assert cost["paired_factor"] == other / used
        assert cost["direction"] == direction
        assert joint["pairs"][0]["metrics"][name]["factor"] == other / used
    assert metrics["token_consumption_ratio"]["value"] == used / other
    assert final["direction"] == 0


def test_integer_token_counts_are_not_rounded_before_pairing():
    count = 2**53
    trials = observations([(1, 1), (1, 1)])
    for trial, tokens in zip(trials, (count + 1, count + 2, count + 2, count + 1)):
        trial["metrics"]["tokens"] = tokens
        trial["benchmark_metrics"]["token_usage"] = {"total_tokens": tokens}
    joint, metrics, _ = projections(trials, costs=("tokens",))
    assert joint["pairs"][0]["metrics"]["tokens"]["factor"] == (count + 2) / (count + 1)
    assert joint["tasks"][0]["metrics"]["tokens"]["paired_factor"] == 1
    assert metrics["token_consumption_ratio"]["value"] == 1
    assert joint["conclusion"]["kind"] == "no_gain"


@pytest.mark.parametrize(("on", "off", "benefit", "consumption"), [
    (0, 0, 1, None), (0, 5, None, 0), (5, 0, None, None),
])
def test_zero_token_rules_remain_specific_to_each_projection(on, off, benefit, consumption):
    trials = observations([(1, 1)])
    for trial, tokens in zip(trials, (on, off)):
        trial["metrics"]["tokens"] = tokens
        trial["benchmark_metrics"]["token_usage"] = {"total_tokens": tokens}
    joint, metrics, final = projections(trials, costs=("tokens",))
    assert joint["tasks"][0]["metrics"]["tokens"]["paired_factor"] == benefit
    ratio = metrics["token_consumption_ratio"]
    assert ratio["value"] == consumption
    assert ratio["missing_reasons"] == (
        ["repeat 1: zero_reference_denominator"] if off == 0 else []
    )
    assert final["direction"] == 0


def test_removing_a_cost_only_changes_the_joint_population():
    trials = observations([(1.1, 1.3), (1.3, 1.1)])
    for trial in trials:
        trial["metrics"]["tokens"] = 100
        trial["benchmark_metrics"]["token_usage"] = {"total_tokens": 100}
    complete, _, final = projections(trials, costs=("tokens",))
    assert complete["conclusion"]["kind"] == "no_gain"
    assert final["value"] == 1 and final["direction"] == 0

    for index, direction in [(1, 1), (3, -1)]:
        changed = deepcopy(trials)
        del changed[index]["metrics"]["tokens"]
        del changed[index]["benchmark_metrics"]["token_usage"]
        partial, metrics, retained = projections(changed, costs=("tokens",))
        assert retained == final
        assert metrics["token_consumption_ratio"]["value"] is None
        assert partial["conclusion"]["kind"] == "insufficient_evidence"
        speed = partial["tasks"][0]["metrics"]["speedup"]
        assert speed["pair_count"] == 1 and speed["direction"] == direction

    joint, _, below_minimum = projections(trials, minimum=3)
    assert joint["conclusion"]["kind"] == "insufficient_evidence"
    assert below_minimum["value"] == 1 and below_minimum["direction"] is None
    assert below_minimum["missing_reasons"] == ["minimum_pairs_not_met"]
