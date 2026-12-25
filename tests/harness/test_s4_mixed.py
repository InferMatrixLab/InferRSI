"""Adaptive S4 task calibration, consensus and retained output replay."""

import json
from random import Random

import pytest

from inferrsi.harness.evaluator import (
    _s4_matrix,
    median_ci,
    mixed,
    mixed_task,
    s4,
    service_evidence,
)
from inferrsi.harness.executor.serving._plan import validate_service_settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.service_reuse import settings
from tests.harness.test_s4 import start, submit

CORPUS = "a" * 64
CASES = _s4_matrix.matrix("mixed")


def wave(i, rate=100, *, selected=None):
    scenario = {
        "workload": "text",
        "requests": 32,
        "successes": 32,
        "geomean_e2e_rate": rate,
        "units": {"a": "1/s"},
    }
    rows = []
    for case in CASES:
        scenario[case.kind] = {"e2e": 1000 / rate}
        row = {
            "ordinal": case.ordinal,
            "request_id": f"{i}-{case.ordinal}",
            "kind": case.kind,
            "input_tokens": case.input_tokens,
            "output_tokens": case.output_tokens,
            "top_k": 5,
        }
        if selected is None or case.ordinal in selected:
            row["sample"] = [[0, [[t, -2.0] for t in range(5)]] for _ in range(case.output_tokens)]
        rows.append(row)
    return {
        "status": "completed",
        "binding": {"service_id": "test"},
        "requests": rows,
        "scenarios": {"mixed": scenario},
    }


def calibrate(fn=wave, **opts):
    opts.setdefault("policy", mixed.Policy(ci_half_width_pct=None))
    return mixed.calibrate(fn, workload_sha256=CORPUS, **opts)


def review(plan, waves):
    return mixed.review(json.loads(json.dumps(plan)), waves, workload_sha256=CORPUS)


@pytest.mark.parametrize("bad", [0, -1, 1.01, True, float("nan"), float("inf"), "96.5"])
def test_ratio_validation(bad):
    with pytest.raises(ValueError):
        mixed.Policy(top5_coefficient=bad)


@pytest.mark.parametrize("qa", [True, False])
@pytest.mark.parametrize("n", [3, 5, 7])
def test_shortest_reproducible_median_and_automatic_warmups(qa, n):
    # Two cold outliers, then a plateau. A brief offset disturbs shorter medians.
    rates = [80, 90, 100] + [101] * (n // 2) + [100] * 14
    plan = calibrate(lambda i: wave(i, rates[i - 1]), accuracy_first=qa)
    assert plan["sampling"] == {"warmups": 3 if qa else 3 + n, "repetitions": n}
    assert plan["first_stable_pilot"] == 3
    assert plan["pilot_rates"] == rates[: 2 + 2 * n]
    assert plan["mean_overlap"] == 1 and plan["threshold"] == 0.965
    assert plan["retained_tokens"] == plan["stable_tokens"] == 928
    assert not review(plan, [wave(i) for i in range(n)])["review_required"]


def test_budget_is_a_stop_and_not_a_fallback():
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        calibrate(
            lambda i: wave(i, 100 + 5 * (i % 2)),
            policy=mixed.Policy(max_pilots=6, ci_half_width_pct=None),
        )


def test_first_divergence_counts_once_and_each_request_has_equal_weight():
    def pilot(i):
        doc = wave(i)
        if i > 1:
            row = doc["requests"][0]
            row["sample"] = [[7, [[t, -2] for t in range(5, 10)]]] + row["sample"][1:]
        return doc

    plan = calibrate(pilot, policy=mixed.Policy(top5_coefficient=0.9, ci_half_width_pct=None))
    assert plan["mean_overlap"] == 31 / 32
    assert plan["threshold"] == 0.9 * (31 / 32)
    assert plan["prefixes"]["1"] == []
    result = review(plan, [pilot(i) for i in range(2, 5)])
    assert result["comparisons"][0]["compared"]["1"] == 1
    assert result["prefix"]["missing"] == ["1"] and result["review_required"]


def test_prefix_and_overlap_are_independent_and_need_a_majority():
    plan = calibrate()
    docs = [wave(i) for i in range(3)]
    for i in range(2):
        docs[i]["requests"][0]["sample"][2][0] = 1
        report = review(plan, docs)
        assert not report["top5_alert"]
        assert report["review_required"] == bool(i)
    assert report["prefix"]["alerts"] == ["1"]
    assert report["prefix"]["first_difference"]["1"] == [3, 3, None]
    assert mixed.review_prefixes({"a": [0]}, [{"a": [0, 1]}])["alerts"] == []
    docs = [wave(i) for i in range(3)]
    for i in range(2):
        for row in docs[i]["requests"]:
            for step in row["sample"]:
                step[1][-1][0] = 99
    report = review(plan, docs)
    assert report["below_threshold"] == [1, 2]
    assert report["top5_alert"] and report["prefix"]["alerts"] == []
    assert not review(
        calibrate(policy=mixed.Policy(top5_coefficient=0.8, ci_half_width_pct=None)), docs
    )["top5_alert"]


def test_fixed_private_subset_and_incomplete_evidence():
    chosen = _s4_matrix.select(CASES, Random(0))
    plan = calibrate(lambda i: wave(i, selected=chosen))
    assert plan["retained_tokens"] == 648
    docs = [wave(i, selected=chosen) for i in range(3)]
    assert not review(plan, docs)["review_required"]
    with pytest.raises(ValueError):
        review(plan, [*docs[:2], wave(4)])
    with pytest.raises(ValueError):
        review(plan, docs[:2])
    with pytest.raises(ValueError):
        review(plan, [docs[0], *docs[:2]])
    with pytest.raises(ValueError):
        mixed.review(plan, docs, workload_sha256="b" * 64)
    with pytest.raises(ValueError):
        review({**plan, "threshold": 0}, docs)
    with pytest.raises(ValueError):
        review({**plan, "prefixes": {}}, docs)
    docs[0]["requests"][chosen[0] - 1]["sample"][0][1][1][0] = 0
    with pytest.raises(ValueError):
        review(plan, docs)


def configuration(protocol, plan):
    config = settings()
    config["scenarios"] = [
        {"id": "mixed", "requests": 32, "required_successes": 32, "workload": "text"}
    ]
    config["objectives"] = config["objectives"][:1]
    config["objectives"][0].update(
        scenario="mixed",
        key="geomean_e2e_rate",
        direction="maximize",
        unit="1/s",
        aggregate="median",
    )
    config["ranking"] = ["a"]
    if not plan["accuracy_first"]:
        config["quality"] = mixed_task.quality(plan)
    return mixed_task.configure(config, protocol, plan)


def test_business_quality_precedence_and_frozen_roles(tmp_path):
    plan = calibrate(accuracy_first=True)
    config = configuration(tmp_path, plan)
    validate_service_settings(config, new_campaign=True)
    mixed_task.check(config, {"review_required": True}, 0)
    assert mixed_task.load(config, tmp_path)["threshold"] == 0.965
    with pytest.raises(ValueError):
        s4.mode(config, "l0")
    config["sampling"]["candidate"]["warmups"] += 1
    with pytest.raises(ValueError):
        validate_service_settings(config)


@pytest.mark.parametrize("adaptive", [False, True])
def test_real_task_execution_replays_review_and_blocks_unresolved_drift(campaign, adaptive):
    protocol = campaign["repo"].parent / "protocol"
    policy = mixed.Policy(ci_half_width_pct=4.0 if adaptive else None)
    config = configuration(protocol, calibrate(policy=policy))
    (protocol / "sample.json").write_text(json.dumps(wave(0)))
    # Keep the ordinary HTTP fixture's ownership and cleanup. Only the request
    # receipts and consistency score are task-specific.
    script = protocol / "protocol.py"
    with script.open("a") as f:
        f.write("""
if phase in ("measure", "quality"):
    doc = json.loads(result_path.read_text())
    if phase == "measure":
        data = json.loads(Path(__file__).with_name("sample.json").read_text())
        i = int(result_path.parent.name.split("-")[1])
        rows = data["requests"]
        for row in rows:
            row["request_id"] += f"-{i}"
        if config["a"] == 70:
            rows[0]["sample"][0][0] = 1
        scenario = data["scenarios"]["mixed"]
        rate = 200 - config["a"]
        scenario["geomean_e2e_rate"] = rate
        for row in rows:
            scenario[row["kind"]]["e2e"] = 1000 / rate
        doc.update(scenarios=data["scenarios"], request_ids=[r["request_id"] for r in rows])
        write(result_path.with_name("requests.json"),
              dict(binding=request, repetition=i, requests=rows))
    else:
        doc.update(dataset="text", scorer="mixed-top5-overlap/v1",
                   samples=32, unit="%", quality=100)
    write(result_path, doc)
""")
    start(campaign, config)
    first = submit(campaign, a=80)["latest_observation"]
    assert first["selected"] and not first["execution"]["mixed_review"]["review_required"]
    if adaptive:
        ci = first["execution"]["mixed_review"]["median_ci"]
        assert ci["n"] == 7 and ci["converged"]
        assert first["execution"]["measurements"]["values"]["a"] == ci["median"]
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_text())
    assert service_evidence.evaluation_reason(root, plan, first) is None
    drift = submit(campaign, a=70, expected=2)["latest_observation"]
    assert drift["execution"]["mixed_review"]["prefix"]["alerts"] == ["1"]
    assert not drift["selected"] and drift["assessment"]["verdict"] == "INCONCLUSIVE"
    path = root / first["path"] / "execution/measure-001/requests.json"
    rows = json.loads(path.read_text())
    rows["requests"][0]["sample"][0][0] = 1
    path.write_text(json.dumps(rows))
    assert (
        service_evidence.evaluation_reason(root, plan, first) == "unverifiable_evaluation_evidence"
    )


def test_optional_cross_boot_prefixes_keep_the_first_schedule_and_threshold():
    initial = calibrate()
    binding = {"revision": "base", "service_id": "initial"}
    docs = [wave(i) for i in range(3)]
    for d in docs:
        d["binding"] = {**binding, "service_id": "confirmation"}
    docs[0]["requests"][0]["sample"][3][0] = 1

    def confirm(plan, pilot):
        return mixed.confirm_prefixes(plan, docs, pilot_binding=pilot, workload_sha256=CORPUS)

    confirmed = confirm(initial, binding)
    assert confirmed["sampling"] == initial["sampling"]
    assert confirmed["threshold"] == initial["threshold"]
    assert len(confirmed["prefixes"]["1"]) == 3
    assert len(initial["prefixes"]["1"]) == 24
    assert confirmed["stable_tokens"] == 907
    with pytest.raises(ValueError):
        confirm(confirmed, binding)
    with pytest.raises(ValueError):
        confirm(initial, docs[0]["binding"])
    with pytest.raises(ValueError):
        confirm(initial, {**binding, "revision": "other"})
    docs[-1].update(wave(10, 120), binding=docs[0]["binding"])
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        confirm(initial, binding)


@pytest.mark.parametrize("bad", [0, -1, True, "4.0", float("nan"), float("inf")])
def test_invalid_precision(bad):
    with pytest.raises(ValueError):
        mixed.Policy(ci_half_width_pct=bad)


def test_anytime_median_stops_only_when_both_bounds_fit():
    with pytest.raises(ValueError):
        mixed.Policy(max_pilots=6)
    for n in range(1, 7):
        assert not median_ci.interval([100] * n)["converged"]
    ci = median_ci.interval([96, 104] + [100] * 5)
    assert ci["converged"] and ci["median"] == 100 and ci["lower"] == 96 and ci["upper"] == 104
    assert not median_ci.interval([95] + [100] * 6)["converged"]
    assert not median_ci.interval([105] + [100] * 6)["converged"]
    assert median_ci.interval([105] + [100] * 6, 5)["converged"]
    for invalid in ([], [None], [False], [0], [-1], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError):
            median_ci.interval(invalid)


def test_crossing_probability_for_repeated_looks():
    # Count fair-sign paths that ever reject a true continuous median.
    # A pointwise 95% interval reused at every n would violate this bound.
    alive = [1]
    for n in range(1, 65):
        rank = median_ci._rank(n)
        counts = [x + y for x, y in zip([0] + alive, alive + [0], strict=True)]
        alive = [
            count if rank is None or rank < k < n - rank else 0 for k, count in enumerate(counts)
        ]
        assert 20 * ((1 << n) - sum(alive)) <= 1 << n


def test_aa_gives_each_independent_median_one_vote():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    a = {"revision": "base", "service_id": "a"}
    b = {**a, "service_id": "b"}
    # The slow wave delays convergence on the second boot. Its other eleven
    # waves must not give that boot more weight or move the A/A reference.
    report = mixed.summarize_aa(plan, [(a, [99] * 7), (b, [90] + [101] * 11)])
    assert report["wave_counts"] == [7, 12]
    assert report["baseline_samples"] == [99, 101]
    assert report["median"] == 100
    assert report["median_spread_pct"] == 2
    assert report["wave_spread_pct"] == pytest.approx(1100 / 101)


def test_aa_rejects_unmatched_or_unfinished_windows():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    a = {"revision": "base", "service_id": "a", "effective_config": {"tp": 2}}
    b = {**a, "service_id": "b"}
    first = (a, [100] * 7)
    with pytest.raises(ValueError, match="at least two"):
        mixed.summarize_aa(plan, [first])
    for invalid in [a, {**b, "revision": "other"}, {**b, "effective_config": {"tp": 1}}]:
        with pytest.raises(ValueError, match="independent matching"):
            mixed.summarize_aa(plan, [first, (invalid, [100] * 7)])
    with pytest.raises(median_ci.Unconverged):
        mixed.summarize_aa(plan, [first, (b, [90, 110] * 8)])
    with pytest.raises(ValueError, match="Extra"):
        mixed.summarize_aa(plan, [first, (b, [100] * 8)])
    fixed = calibrate()
    assert mixed.summarize_aa(fixed, [(a, [98.5] * 3), (b, [101.5] * 3)])["median_spread_pct"] == 3
    with pytest.raises(ValueError, match="fixed A/A"):
        mixed.summarize_aa(fixed, [(a, [100] * 3), (b, [100] * 2)])


def test_each_boot_stops_independently_and_replay_requires_earliest_stop():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    assert plan["schema"] == "mixed-baseline/v2"
    assert plan["median_ci"]["n"] == 7 and plan["sampling"] == {"warmups": 1, "repetitions": 16}
    assert plan["policy"]["ci_half_width_pct"] == 4.0
    assert plan["threshold"] == 0.965 and plan["stable_tokens"] == 928
    calls = []

    def collect_one(i):
        calls.append(i)
        return wave(i, 90 if i == 3 else 100)

    docs = mixed.collect(plan, collect_one)
    assert calls == list(range(1, 13))
    report = review(plan, docs)
    assert report["median"] == report["median_ci"]["median"] == 100
    assert report["median_ci"]["n"] == 12 and report["rates"][2] == 90
    assert len(report["comparisons"]) == 12
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        review(plan, docs[:-1])
    with pytest.raises(ValueError, match="Extra"):
        review(plan, docs + [wave(15)])
    with pytest.raises(ValueError):
        mixed.validate_plan({**plan, "median_ci": {**plan["median_ci"], "median": 101}})
    loose = mixed.calibrate(
        collect_one, workload_sha256=CORPUS, policy=mixed.Policy(ci_half_width_pct=10)
    )
    assert loose["median_ci"]["n"] == 7
    assert len(mixed.collect(loose, collect_one)) == 7


def test_unconverged_interval_is_descriptive_only():
    def alternating(i):
        return wave(i, 100 if i % 2 else 110)

    with pytest.raises(median_ci.Unconverged) as error:
        mixed.calibrate(alternating, workload_sha256=CORPUS)
    assert error.value.result["n"] == 16
    assert error.value.result["median"] == 105 and not error.value.result["converged"]
    plan = mixed.calibrate(wave, workload_sha256=CORPUS, policy=mixed.Policy(max_pilots=9))
    with pytest.raises(median_ci.Unconverged) as error:
        mixed.collect(plan, alternating)
    assert error.value.result["n"] == 9
