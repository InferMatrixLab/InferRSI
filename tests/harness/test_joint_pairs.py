"""CPU fixture for the joint-close pairing rule. The numbers are not measurements."""

import itertools

from inferrsi.harness.manager.joint_pairs import joint_verdict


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


def test_even_count_integer_medians_keep_exact_order():
    import json

    huge_incumbent = 9007199254740993
    huge_candidate = 9007199254740992
    one = joint_verdict(
        [
            _sample("lane", "incumbent", huge_incumbent),
            _sample("lane", "candidate", huge_candidate),
        ],
        minimum_pairs=1,
    )
    assert one["verdict"] == "promote"
    assert one["pairs"] == 1
    json.dumps(one)
    two = joint_verdict(
        [
            _sample("a", "incumbent", huge_incumbent, repetition=1),
            _sample("a", "candidate", huge_candidate, repetition=1),
            _sample("b", "incumbent", huge_incumbent, repetition=1),
            _sample("b", "candidate", huge_candidate, repetition=1),
        ],
        minimum_pairs=2,
    )
    assert two["verdict"] == "promote"
    assert two["pairs"] == 2
    assert two["candidate"] < two["incumbent"]
    json.dumps(two)
    half = joint_verdict(
        [
            _sample("a", "incumbent", 1, repetition=1),
            _sample("a", "candidate", 0, repetition=1),
            _sample("b", "incumbent", 2, repetition=1),
            _sample("b", "candidate", 1, repetition=1),
        ],
        minimum_pairs=2,
    )
    assert half["verdict"] == "promote"
    assert half["incumbent"] == 1.5
    assert half["candidate"] == 0.5
    json.dumps(half)


def test_even_count_float_medians_keep_one_step_improvements():
    import json
    import math

    lower = joint_verdict(
        [
            _sample("a", "incumbent", 1.0000000000000004, repetition=1),
            _sample("a", "candidate", 1.0000000000000002, repetition=1),
            _sample("b", "incumbent", 1.0000000000000007, repetition=1),
            _sample("b", "candidate", 1.0000000000000004, repetition=1),
        ],
        minimum_pairs=2,
        better="lower",
    )
    assert lower["verdict"] == "promote"
    json.dumps(lower)
    higher = joint_verdict(
        [
            _sample("a", "incumbent", 1.0000000000000002, repetition=1),
            _sample("a", "candidate", 1.0000000000000004, repetition=1),
            _sample("b", "incumbent", 1.0000000000000004, repetition=1),
            _sample("b", "candidate", 1.0000000000000007, repetition=1),
        ],
        minimum_pairs=2,
        better="higher",
    )
    assert higher["verdict"] == "promote"
    json.dumps(higher)
    large = 1.7e308
    large_candidate = math.nextafter(large, 0.0)
    large_lower = joint_verdict(
        [
            _sample("a", "incumbent", large, repetition=1),
            _sample("a", "candidate", large_candidate, repetition=1),
            _sample("b", "incumbent", large, repetition=1),
            _sample("b", "candidate", large_candidate, repetition=1),
        ],
        minimum_pairs=2,
        better="lower",
    )
    assert large_lower["verdict"] == "promote"
    assert math.isfinite(large_lower["incumbent"])
    assert math.isfinite(large_lower["candidate"])
    json.dumps(large_lower)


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
    empty_list = _sample("lane", "candidate", 120, receipt=[])
    empty_object = _sample("lane", "candidate", 120, receipt={})
    missing = _sample("lane", "candidate", 120)
    del missing["side"]
    rows = [
        _sample("lane", "incumbent", 100),
        _sample("lane", "candidate", 80),
    ]
    other = [
        _sample("lane", "incumbent", 100, repetition=2),
        _sample("lane", "candidate", 70, repetition=2),
    ]
    for bad in (listed, empty_list, empty_object, missing):
        verdicts = [
            joint_verdict(list(order), minimum_pairs=1)
            for order in itertools.permutations(rows + [bad])
        ]
        assert all(item["verdict"] == "retain" and item["pairs"] == 0 for item in verdicts)
        assert all(item["dropped"][0]["reason"] == "unkeyable sample" for item in verdicts)
        verdict = joint_verdict(rows + [bad] + other, minimum_pairs=1)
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
    """Empty containers are present receipts."""
    listed = _sample("lane", "candidate", 80, receipt=["cand-1"])
    empty_list = _sample("lane", "candidate", 80, receipt=[])
    empty_object = _sample("lane", "candidate", 80, receipt={})
    missing = _sample("lane", "candidate", 80)
    del missing["side"]
    unhashable_key = _sample(["lane"], "candidate", 80)
    for candidate in (listed, empty_list, empty_object, missing, unhashable_key):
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
