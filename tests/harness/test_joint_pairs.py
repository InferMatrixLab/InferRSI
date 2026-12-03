"""CPU fixture for the joint-close pairing rule. The numbers are not measurements."""

from inferrsi.harness.joint_pairs import joint_verdict


def _sample(replica, side, value, repetition=1, workload="clip", ok=True):
    return {
        "replica": replica,
        "workload": workload,
        "repetition": repetition,
        "side": side,
        "value": value,
        "ok": ok,
    }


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
