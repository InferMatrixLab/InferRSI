"""CPU fixture for the joint-close pairing rule. The numbers are not measurements."""

import itertools
import json
from fractions import Fraction

import pytest

from inferrsi.harness.evaluator.joint_pairs import validate_joint_gate
from inferrsi.harness.manager.joint_pairs import joint_verdict


def _near_one_gain():
    """One float rounding of the gain from the four binary samples."""
    incumbent = sum(Fraction(value) for value in (1.0000000000000004, 1.0000000000000007)) / 2
    candidate = sum(Fraction(value) for value in (1.0000000000000002, 1.0000000000000004)) / 2
    return float((incumbent - candidate) / incumbent * 100)


def _sample(replica, side, value, repetition=1, workload="clip", ok=True, receipt=None):
    sample = {
        "replica": replica,
        "workload": workload,
        "repetition": repetition,
        "side": side,
        "value": value,
        "ok": ok,
    }
    if receipt is not None:
        sample["receipt"] = receipt
    return sample


def test_unpaired_fast_candidate_and_slow_incumbent_do_not_promote():
    # Fast replica kept only its 10 ms candidate. Slow replica kept only its
    # 100 ms incumbent. Pooling those leftovers would say 10 < 100.
    samples = [
        _sample("fast", "candidate", 10),
        _sample("slow", "incumbent", 100),
    ]
    verdict = joint_verdict(samples, minimum_pairs=1)
    assert verdict["verdict"] == "retain"
    assert verdict["pairs"] == 0
    assert {item["replica"] for item in verdict["dropped"]} == {"fast", "slow"}


def test_complete_pairs_promote_only_when_the_paired_median_is_faster():
    samples = [
        _sample("fast", "incumbent", 10),
        _sample("fast", "candidate", 8),
        _sample("slow", "incumbent", 100),
        _sample("slow", "candidate", 80),
    ]
    verdict = joint_verdict(samples, minimum_pairs=2)
    assert verdict["verdict"] == "promote"
    assert verdict["incumbent"] == 55
    assert verdict["candidate"] == 44


def test_conflicting_receipts_keep_the_same_verdict_when_arrival_order_flips():
    incumbent = _sample("lane", "incumbent", 100, receipt="incumbent-1")
    slower_last = [
        incumbent,
        _sample("lane", "candidate", 80, receipt="candidate-a"),
        _sample("lane", "candidate", 120, receipt="candidate-b"),
    ]
    faster_last = [
        incumbent,
        _sample("lane", "candidate", 120, receipt="candidate-b"),
        _sample("lane", "candidate", 80, receipt="candidate-a"),
    ]
    first = joint_verdict(slower_last, minimum_pairs=1)
    second = joint_verdict(faster_last, minimum_pairs=1)
    assert first == second
    assert first["verdict"] == "retain"
    assert first["pairs"] == 0
    assert first["dropped"][0]["reason"] == "candidate conflicting receipts"


def test_same_receipt_with_different_values_is_order_independent():
    def samples(first, second):
        return [
            _sample("lane", "incumbent", 100, receipt="incumbent-1"),
            _sample("lane", "candidate", first, receipt="candidate-1"),
            _sample("lane", "candidate", second, receipt="candidate-1"),
        ]

    earlier = joint_verdict(samples(80, 120), minimum_pairs=1)
    later = joint_verdict(samples(120, 80), minimum_pairs=1)
    assert earlier == later
    assert earlier["verdict"] == "retain"
    assert earlier["pairs"] == 0
    assert earlier["dropped"][0]["reason"] == "candidate conflicting receipts"


def test_replaying_a_receipt_under_another_repetition_does_not_add_a_pair():
    def samples(first, second):
        rows = []
        for repetition in (first, second):
            rows.append(_sample(
                "lane", "incumbent", 100, repetition=repetition, receipt="incumbent-1",
            ))
            rows.append(_sample(
                "lane", "candidate", 80, repetition=repetition, receipt="candidate-1",
            ))
        return rows

    earlier = joint_verdict(samples(1, 2), minimum_pairs=2)
    later = joint_verdict(samples(2, 1), minimum_pairs=2)
    assert earlier == later
    assert earlier["verdict"] == "retain"
    assert earlier["pairs"] == 0
    assert "conflicting receipt binding" in earlier["dropped"][0]["reason"]


def _plan_binding(repetition, side):
    return {
        "replica": "lane",
        "workload": "clip",
        "repetition": repetition,
        "side": side,
    }


def test_a_replay_cannot_pair_a_receipt_with_another_incumbent():
    # Repetition 2 measured 70 ms against 80 ms. Repetition 1 measured only
    # the 100 ms incumbent. Relabeling the 80 ms receipt onto repetition 1
    # must not compare 80 with 100.
    plain = [
        _sample("lane", "incumbent", 100, repetition=1, receipt="incumbent-1"),
        _sample("lane", "incumbent", 70, repetition=2, receipt="incumbent-2"),
        _sample("lane", "candidate", 80, repetition=2, receipt="candidate-1"),
        _sample("lane", "candidate", 80, repetition=1, receipt="candidate-1"),
    ]
    for order in itertools.permutations(plain):
        verdict = joint_verdict(list(order), minimum_pairs=1)
        assert verdict["verdict"] == "retain"
        assert verdict["pairs"] == 0

    plan = {"candidate-1": _plan_binding(2, "candidate")}
    verdicts = [
        joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
        for order in itertools.permutations(plain)
    ]
    assert all(item == verdicts[0] for item in verdicts)
    assert verdicts[0]["verdict"] == "retain"
    assert verdicts[0]["pairs"] == 1
    assert verdicts[0]["incumbent"] == 70
    assert verdicts[0]["candidate"] == 80


def test_a_self_reported_binding_cannot_override_the_verified_plan():
    # The verified plan keeps this receipt on repetition 1. The only candidate
    # row is filed under repetition 2 and says so itself. That must not pair
    # 80 ms with the 100 ms incumbent.
    candidate = _sample("lane", "candidate", 80, repetition=2, receipt="candidate-1")
    candidate["receipt_binding"] = _plan_binding(2, "candidate")
    rows = [
        _sample("lane", "incumbent", 70, repetition=1, receipt="incumbent-1"),
        _sample("lane", "incumbent", 100, repetition=2, receipt="incumbent-2"),
        candidate,
    ]
    plan = {"candidate-1": _plan_binding(1, "candidate")}
    for order in itertools.permutations(rows):
        verdict = joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
        assert verdict["verdict"] == "retain"
        assert verdict["pairs"] == 0


def test_a_plan_key_with_the_wrong_type_drops_the_receipt():
    rows = [
        _sample("lane", "incumbent", 100, repetition=1, receipt="inc-1"),
        _sample("lane", "candidate", 80, repetition=1, receipt="cand-1"),
    ]
    bool_repetition = {
        "cand-1": {
            "replica": "lane",
            "workload": "clip",
            "repetition": True,
            "side": "candidate",
        }
    }
    float_repetition = {
        "cand-1": {
            "replica": "lane",
            "workload": "clip",
            "repetition": 1.0,
            "side": "candidate",
        }
    }
    good = {
        "cand-1": {
            "replica": "lane",
            "workload": "clip",
            "repetition": 1,
            "side": "candidate",
        }
    }
    for plan in (bool_repetition, float_repetition):
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
            for order in itertools.permutations(rows)
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)
    control = joint_verdict(rows, minimum_pairs=1, receipt_plan=good)
    assert control["verdict"] == "promote"
    assert control["pairs"] == 1


def test_a_planned_copy_with_truthy_ok_is_not_valid():
    rows = [
        _sample("lane", "incumbent", 100, repetition=1, receipt="inc-1"),
        _sample("lane", "candidate", 80, repetition=1, receipt="cand-1"),
        _sample("lane", "candidate", 80, repetition=2, receipt="cand-1", ok=1),
    ]
    plan = {
        "cand-1": {
            "replica": "lane",
            "workload": "clip",
            "repetition": 1,
            "side": "candidate",
        }
    }
    verdicts = [
        joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
        for order in itertools.permutations(rows)
    ]
    assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)


def test_a_partial_plan_entry_drops_the_receipt():
    candidate = _sample("lane", "candidate", 80, repetition=2, receipt="cand-1")
    candidate["receipt_binding"] = _plan_binding(2, "candidate")
    rows = [
        _sample("lane", "incumbent", 70, repetition=1, receipt="inc-1"),
        _sample("lane", "incumbent", 100, repetition=2, receipt="inc-2"),
        candidate,
    ]
    incomplete = {"cand-1": {"replica": "lane", "workload": "clip", "repetition": 1}}
    not_a_mapping = {"cand-1": "repetition-1"}
    for plan in (incomplete, not_a_mapping):
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
            for order in itertools.permutations(rows)
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)


def test_planned_copies_must_agree_on_value_and_validity():
    plan = {"candidate-1": _plan_binding(1, "candidate")}
    incumbent = _sample("lane", "incumbent", 100, repetition=1, receipt="incumbent-1")
    planned = _sample("lane", "candidate", 80, repetition=1, receipt="candidate-1")
    other_value = _sample("lane", "candidate", 120, repetition=2, receipt="candidate-1")
    other_validity = _sample(
        "lane", "candidate", 80, repetition=2, receipt="candidate-1", ok=False,
    )
    for extra in (other_value, other_validity):
        rows = [incumbent, planned, extra]
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1, receipt_plan=plan)
            for order in itertools.permutations(rows)
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)


def test_a_single_copy_on_another_key_does_not_pair():
    # The only copy says it belongs to repetition 2, but it is filed under 1.
    def rows(candidate_last):
        candidate = _sample("lane", "candidate", 80, repetition=1, receipt="c-1")
        candidate["receipt_binding"] = _plan_binding(2, "candidate")
        incumbent = _sample("lane", "incumbent", 100, repetition=1, receipt="incumbent-1")
        return [incumbent, candidate] if candidate_last else [candidate, incumbent]

    for candidate_last in (False, True):
        verdict = joint_verdict(rows(candidate_last), minimum_pairs=1)
        assert verdict["verdict"] == "retain"
        assert verdict["pairs"] == 0
        assert "conflicting receipt binding" in verdict["dropped"][0]["reason"]


def test_a_receipt_on_its_declared_binding_still_counts():
    candidate = _sample("lane", "candidate", 80, repetition=1, receipt="c-1")
    candidate["receipt_binding"] = _plan_binding(1, "candidate")
    verdict = joint_verdict(
        [
            _sample("lane", "incumbent", 100, repetition=1, receipt="incumbent-1"),
            candidate,
        ],
        minimum_pairs=1,
    )
    assert verdict["verdict"] == "promote"
    assert verdict["pairs"] == 1


def test_an_unhashable_cross_key_value_is_dropped():
    rows = [
        _sample("lane", "incumbent", 100, repetition=1, receipt="incumbent-1"),
        _sample("lane", "incumbent", 70, repetition=2, receipt="incumbent-2"),
        _sample("lane", "candidate", [80], repetition=1, receipt="candidate-1"),
        _sample("lane", "candidate", {"ms": 80}, repetition=2, receipt="candidate-1"),
    ]
    verdict = joint_verdict(rows, minimum_pairs=1)
    assert verdict["verdict"] == "retain"
    assert verdict["pairs"] == 0
    assert verdict["dropped"][0]["reason"] == "candidate invalid measurement"


def test_exact_receipt_replay_counts_as_one_pair():
    samples = [
        _sample("lane", "incumbent", 100, receipt="incumbent-1"),
        _sample("lane", "incumbent", 100, receipt="incumbent-1"),
        _sample("lane", "candidate", 80, receipt="candidate-1"),
        _sample("lane", "candidate", 80, receipt="candidate-1"),
    ]
    verdict = joint_verdict(samples, minimum_pairs=1)
    assert verdict["verdict"] == "promote"
    assert verdict["pairs"] == 1


def test_an_overflowing_integer_measurement_drops_the_pair():
    verdict = joint_verdict(
        [
            _sample("lane", "incumbent", 100),
            _sample("lane", "candidate", 10**400),
        ],
        minimum_pairs=1,
    )
    assert verdict["verdict"] == "retain"
    assert verdict["pairs"] == 0
    assert verdict["dropped"][0]["reason"] == "candidate invalid measurement"


@pytest.mark.parametrize(("better", "sign"), [("lower", -1), ("higher", 1)])
@pytest.mark.parametrize(
    ("threshold", "incumbent", "gain", "expected"),
    [
        (0.1, 1000, 1, "promote"),
        (0.2, 1000, 2, "promote"),
        (0.3, 10**19, 3 * 10**16 - 1, "retain"),
        (0.3, 10**19, 3 * 10**16, "promote"),
        (0.3, 10**19, 3 * 10**16 + 1, "promote"),
        (0.5, 1000, 5, "promote"),
    ],
)
def test_joint_verdict_compares_exact_gain_to_decimal_threshold(
    better, sign, threshold, incumbent, gain, expected
):
    samples = [
        _sample("lane", "incumbent", incumbent),
        _sample("lane", "candidate", incumbent + sign * gain),
    ]
    result = joint_verdict(samples, minimum_pairs=1, better=better, min_improvement_pct=threshold)
    assert result["verdict"] == expected


def test_joint_threshold_uses_exact_combined_median():
    # Two replicas each clear 20% alone; the combined median is only 12.5%.
    samples = [
        _sample("g0", "incumbent", 3, repetition=1),
        _sample("g0", "candidate", 3, repetition=1),
        _sample("g0", "incumbent", 4, repetition=2),
        _sample("g0", "candidate", 3, repetition=2),
        _sample("g0", "incumbent", 4, repetition=3),
        _sample("g0", "candidate", 3, repetition=3),
        _sample("g1", "incumbent", 3, repetition=1),
        _sample("g1", "candidate", 4, repetition=1),
        _sample("g1", "incumbent", 5, repetition=2),
        _sample("g1", "candidate", 4, repetition=2),
        _sample("g1", "incumbent", 5, repetition=3),
        _sample("g1", "candidate", 4, repetition=3),
    ]
    promote = joint_verdict(samples, minimum_pairs=6, min_improvement_pct=0)
    assert promote["verdict"] == "promote"
    assert promote["incumbent"] == 4
    assert promote["candidate"] == 3.5
    retain = joint_verdict(samples, minimum_pairs=6, min_improvement_pct=20)
    assert retain["verdict"] == "retain"
    assert retain["reason"] == "below min_improvement_pct"
    assert retain["incumbent"] == 4
    assert retain["candidate"] == 3.5


def test_even_float_medians_keep_order_without_binary_sum():
    near_one = joint_verdict(
        [
            _sample("g0", "incumbent", 1.0000000000000004),
            _sample("g0", "candidate", 1.0000000000000002),
            _sample("g1", "incumbent", 1.0000000000000007),
            _sample("g1", "candidate", 1.0000000000000004),
        ],
        minimum_pairs=2,
    )
    assert near_one["verdict"] == "promote"
    assert near_one["pairs"] == 2
    assert near_one["incumbent"] == 1.0000000000000004
    assert near_one["candidate"] == 1.0000000000000004
    assert near_one["improvement_pct"] == _near_one_gain()

    huge = joint_verdict(
        [
            _sample("g0", "incumbent", 1.7e308),
            _sample("g0", "candidate", 1.6e308),
            _sample("g1", "incumbent", 1.7e308),
            _sample("g1", "candidate", 1.6e308),
        ],
        minimum_pairs=2,
    )
    assert huge["verdict"] == "promote"
    assert huge["pairs"] == 2
    assert huge["incumbent"] == 1.7e308
    assert huge["candidate"] == 1.6e308
    json.dumps({"incumbent": huge["incumbent"], "candidate": huge["candidate"]})


def test_boolean_and_infinite_measurements_do_not_promote():
    boolean = joint_verdict(
        [
            _sample("lane", "incumbent", 100, receipt="incumbent-1"),
            _sample("lane", "candidate", False, receipt="candidate-1"),
        ],
        minimum_pairs=1,
    )
    infinite = joint_verdict(
        [
            _sample("lane", "incumbent", float("inf"), receipt="incumbent-1"),
            _sample("lane", "candidate", 100, receipt="candidate-1"),
        ],
        minimum_pairs=1,
    )
    assert boolean["verdict"] == infinite["verdict"] == "retain"
    assert boolean["pairs"] == infinite["pairs"] == 0
    assert boolean["dropped"][0]["reason"] == "candidate invalid measurement"
    assert infinite["dropped"][0]["reason"] == "incumbent invalid measurement"


def test_an_unkeyable_row_beside_a_valid_arm_drops_that_pair():
    listed = _sample("lane", "candidate", 120, receipt=["c-2"])
    missing = _sample("lane", "candidate", 120)
    del missing["side"]
    rows = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    for bad in (listed, missing):
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1)
            for order in itertools.permutations(rows + [bad])
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)
        assert all(item["dropped"][0]["reason"] == "unkeyable sample" for item in verdicts)
    other = [
        _sample("lane", "incumbent", 100, repetition=2),
        _sample("lane", "candidate", 70, repetition=2),
    ]
    verdict = joint_verdict(rows + [listed] + other, minimum_pairs=1)
    assert verdict["verdict"] == "promote"
    assert verdict["pairs"] == 1
    assert verdict["candidate"] == 70


def test_a_side_outside_the_two_arms_drops_that_pair():
    bad = _sample("lane", "Candidate", 120)
    rows = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    verdicts = [
        joint_verdict(list(order), minimum_pairs=1)
        for order in itertools.permutations(rows + [bad])
    ]
    assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)
    assert all(item["dropped"][0]["reason"] == "unkeyable sample" for item in verdicts)
    other = [
        _sample("lane", "incumbent", 100, repetition=2),
        _sample("lane", "candidate", 70, repetition=2),
    ]
    verdict = joint_verdict(rows + [bad] + other, minimum_pairs=1)
    assert verdict["verdict"] == "promote"
    assert verdict["pairs"] == 1
    assert verdict["candidate"] == 70


def test_mixed_key_types_do_not_abort():
    rows = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    string_repetition = _sample("lane", "candidate", 120, repetition="2")
    none_replica = _sample(None, "candidate", 120)
    int_replica = _sample(1, "incumbent", 100)
    for bad in (string_repetition, none_replica, int_replica):
        verdict = joint_verdict(rows + [bad], minimum_pairs=1)
        assert verdict["verdict"] == "retain"
        assert verdict["pairs"] == 0


def test_an_unattributable_row_drops_every_pair():
    rows = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    listed = _sample(["lane"], "candidate", 120)
    missing = _sample("lane", "candidate", 120)
    del missing["replica"]
    other = [
        _sample("lane", "incumbent", 100, repetition=2),
        _sample("lane", "candidate", 70, repetition=2),
    ]
    for bad in (listed, missing):
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1)
            for order in itertools.permutations(rows + [bad])
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)
        wider = joint_verdict(rows + other + [bad], minimum_pairs=1)
        assert wider["verdict"] == "retain"
        assert wider["pairs"] == 0
        assert {item["repetition"] for item in wider["dropped"]} == {1, 2}


def test_an_unkeyable_sample_drops_the_pair_instead_of_raising():
    listed = _sample("lane", "candidate", 80, receipt=["cand-1"])
    missing = _sample("lane", "candidate", 80)
    del missing["side"]
    unhashable_key = _sample(["lane"], "candidate", 80)
    for candidate in (listed, missing, unhashable_key):
        verdict = joint_verdict(
            [_sample("lane", "incumbent", 100), candidate],
            minimum_pairs=1,
        )
        assert verdict["verdict"] == "retain"
        assert verdict["pairs"] == 0


def test_one_complete_pair_below_the_frozen_minimum_retains():
    samples = [
        _sample("fast", "incumbent", 10, repetition=1),
        _sample("fast", "candidate", 8, repetition=1),
        _sample("slow", "incumbent", 100, repetition=1),
    ]
    verdict = joint_verdict(samples, minimum_pairs=2)
    assert verdict["verdict"] == "retain"
    assert verdict["reason"] == "below minimum complete pairs"
    assert verdict["pairs"] == 1


@pytest.mark.parametrize(
    ("better", "incumbent", "candidate", "expected_reason"),
    [
        ("lower", 100, 0, "candidate invalid measurement"),
        ("lower", 100, 0.0, "candidate invalid measurement"),
        ("lower", 100, -10, "candidate invalid measurement"),
        ("lower", 100, -(10**400), "candidate invalid measurement"),
        (
            "lower",
            -10,
            -20,
            "incumbent invalid measurement; candidate invalid measurement",
        ),
        ("higher", 0, 10, "incumbent invalid measurement"),
        ("higher", -10, 10, "incumbent invalid measurement"),
    ],
)
def test_non_positive_measurements_are_dropped_and_never_promote(
    better, incumbent, candidate, expected_reason
):
    verdict = joint_verdict(
        [
            _sample("lane", "incumbent", incumbent, receipt="inc-1"),
            _sample("lane", "candidate", candidate, receipt="cand-1"),
        ],
        minimum_pairs=1,
        better=better,
    )
    assert verdict["verdict"] == "retain"
    assert verdict["reason"] == "below minimum complete pairs"
    assert verdict["pairs"] == 0
    assert verdict["dropped"][0]["reason"] == expected_reason

    # Positive controls remain unchanged in both directions.
    lower_ok = joint_verdict(
        [_sample("lane", "incumbent", 100), _sample("lane", "candidate", 80)],
        minimum_pairs=1,
        better="lower",
    )
    assert lower_ok["verdict"] == "promote"
    assert lower_ok["improvement_pct"] == 20.0
    higher_ok = joint_verdict(
        [_sample("lane", "incumbent", 80), _sample("lane", "candidate", 100)],
        minimum_pairs=1,
        better="higher",
    )
    assert higher_ok["verdict"] == "promote"
    assert higher_ok["improvement_pct"] == 25.0


@pytest.mark.parametrize("threshold", [10**400, -(10**400)], ids=["1e400", "-1e400"])
def test_overflowing_min_improvement_pct_raises_value_error(threshold):
    samples = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    with pytest.raises(ValueError, match="min_improvement_pct must be a finite non-negative"):
        validate_joint_gate(1, "lower", threshold)
    with pytest.raises(ValueError, match="min_improvement_pct must be a finite non-negative"):
        joint_verdict(samples, minimum_pairs=1, min_improvement_pct=threshold)

    # Positive control: finite thresholds behave normally.
    assert joint_verdict(samples, minimum_pairs=1, min_improvement_pct=10)["verdict"] == "promote"
    assert joint_verdict(samples, minimum_pairs=1, min_improvement_pct=25)["verdict"] == "retain"
