"""Deterministic S4 decisions under reordered arrivals, partial cohorts and tail uncertainty."""

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from random import Random
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _s4_matrix as matrix
from inferrsi.harness.evaluator import _s4_precision as precision
from inferrsi.harness.evaluator import s4
from inferrsi.harness.evaluator.service import (
    aggregate_service_measurements,
    assess_service_performance,
    prefer_service_measurements,
)
from inferrsi.harness.executor.serving import s4 as client
from tests.harness.test_s4 import configuration


@pytest.mark.parametrize(
    ("profile", "inputs", "outputs", "retained"),
    [
        ("short", 18948, 928, 648),
        ("mixed", 89092, 928, 648),
        ("long", 121860, 928, 648),
        ("media", 1152, 432, 216),
    ],
)
def test_frozen_work_and_strata(profile, inputs, outputs, retained):
    requests = matrix.matrix(profile)
    assert sum(r.input_tokens for r in requests) == inputs
    assert sum(r.output_tokens for r in requests) == outputs
    for seed in range(100):
        selected = matrix.select(requests, Random(seed))
        matrix.check_selection(requests, selected)
        assert sum(r.output_tokens for r in requests if r.ordinal in selected) == retained
        if profile != "media":
            assert sum(i <= 12 for i in selected) in (7, 8)
            assert sum(i <= 16 for i in selected) == 10
    with pytest.raises(ValueError):
        matrix.check_selection(requests, selected[:-1])


@pytest.mark.parametrize(
    "key,value",
    [
        ("phase", None),
        ("phase", "AB"),
        ("concurrency", False),
        ("concurrency", 0),
        ("concurrency", 1),
        ("top_k", 0),
        ("max_tv", float("nan")),
        ("seconds", 5),
        ("interval_ms", 10),
        ("noise_pct", [0] * 3),
        ("max_divergences", -1),
        ("require_full_tv", 1),
    ],
)
def test_only_frozen_settings(key, value):
    config = configuration()
    matrix.validate(config)
    config["sampling"]["s4"][key] = value
    with pytest.raises(ValueError):
        matrix.validate(config)


def measurement(profile="mixed"):
    config = configuration(balanced=False)
    policy = config["sampling"]["s4"]
    policy.update(profile=profile, top_k=0)
    requests = matrix.matrix(profile)
    policy["concurrency"] = len(requests)
    selected = matrix.select(requests, Random(0))
    scope = {
        "binding": {},
        "repetition": 1,
        "scenario": config["scenarios"][0],
        "reference": {str(i): [[1, None]] * requests[i - 1].output_tokens for i in selected},
        "candidate": True,
        "binding_quality": True,
        "enforce": True,
        "config": policy,
        "objectives": config["objectives"],
        "ranking": config["ranking"],
        "previous": [],
        "repetitions": 1,
        "parent": {"s4_groups": [{"e2e": 400, "goodput": 4}] * 4, "values": {"a": 500}},
    }
    scope["objectives"][0]["gain_threshold"] = 5
    return s4.Measurement(scope, selected)


def terminal(run, index, elapsed=1300, start=0):
    request = run.requests[index - 1]
    row = {
        "id": index,
        "request_id": f"wire-{index}",
        "start": start,
        "first": start + 1,
        "last": start + elapsed - 1,
        "end": start + elapsed,
        "input_tokens": request.input_tokens,
        "output_tokens": request.output_tokens,
        "top_k": 0,
        "chunks": 2,
        "overlap_steps": 4,
        "kv_tokens": request.input_tokens,
        "cached_tokens": request.prefix_tokens if request.kind == "P" else 0,
    }
    if request.media:
        row.update(media=request.media, media_tokens=10, media_owner=index)
    if index in run.selected:
        row["sample"] = [[1, None]] * request.output_tokens
    return row


def test_late_receipt_advances_two_boundaries_once():
    run = measurement()
    starts = dict.fromkeys(range(1, 17), 0)
    for i in [*range(1, 12), 13, 14, 15, 16]:
        run.finish(terminal(run, i), starts)
    assert run.prefix == 11 and run.performance_observation is None and len(run.groups) == 2
    run.finish(terminal(run, 12), starts)
    assert run.prefix == 16 and len(run.groups) == 4
    assert run.performance_observation["boundary"] == 12
    assert run.trigger is None
    with pytest.raises(ValueError, match="Incomplete S4 matrix"):
        run.result()
    run.finish(terminal(run, 12), starts)
    assert len(run.groups) == 4
    for row in (terminal(run, 12, 900), terminal(run, 17)):
        with pytest.raises(ValueError):
            run.finish(row, starts)
    with pytest.raises(ValueError, match="physical"):
        run.finish({**terminal(run, 17), "request_id": "wire-1"}, {**starts, 17: 0})


@pytest.mark.parametrize(
    "case",
    [
        "threshold",
        "gain_reachable",
        "other_gain",
        "only_b",
        "future",
        "observe",
        "in_flight",
        "mean",
        "median",
    ],
)
def test_optimistic_bound_never_spends_pending_work(case):
    run = measurement()
    scope = run.scope
    starts = dict.fromkeys(range(1, 13), 0)
    latency = 1300
    if case == "threshold":
        latency = 424
        scope["parent"]["values"]["a"] = 100
    elif case == "gain_reachable":
        # Equality with the gain requirement still permits acceptance.
        scope["parent"]["values"]["a"] = 750
        latency = 1900
    elif case == "other_gain":
        scope["objectives"].append({**scope["objectives"][0], "key": "ttft", "id": "ttft"})
    elif case == "only_b":
        run.config["phase"] = "B"
    elif case == "future":
        scope["repetitions"] = 3
    elif case == "observe":
        scope["enforce"] = False
    elif case == "in_flight":
        starts.update({13: 1000, 14: 1200})
    else:
        scope.update(previous=[{"e2e": 2000}], repetitions=5)
        scope["objectives"][0]["aggregate"] = case
    for i in range(1, 13):
        run.finish(terminal(run, i, latency), starts)
    assert run.trigger is None
    if case in ("mean", "observe", "in_flight"):
        observation = run.performance_observation
        assert observation["reason"] == "performance"
        if case == "in_flight":
            assert observation["bounds"]["a"] == 500
            assert observation["in_flight"] == [13, 14]
        with pytest.raises(ValueError, match="Incomplete S4 matrix"):
            run.result()
    else:
        assert run.performance_observation is None


def test_single_spike_resets_three_cohort_check():
    run = measurement()
    starts = dict.fromkeys(range(1, 17), 0)
    for i in range(1, 17):
        run.finish(terminal(run, i, 400 if i <= 4 else 1500), starts)
        if i < 16:
            assert run.performance_observation is None
    assert run.performance_observation["boundary"] == 16
    assert run.trigger is None


def test_performance_observation_preserves_later_precision_stop_and_replay(tmp_path):
    run = measurement()
    path = tmp_path / "s4.json"
    run.scope.update(protocol="fixture", anchor={}, ledger=str(path))
    starts = dict.fromkeys(range(1, 13), 0)
    for i in starts:
        run.finish(terminal(run, i), starts)
    assert run.performance_observation["boundary"] == 12
    assert run.trigger is None
    # The next retained stream diverges after the performance observation.
    index = min(i for i in run.selected if i > 12)
    starts.update(dict.fromkeys(range(13, index + 1), 1301))
    run.signal_point(index, [[2, None]], 1302, starts)
    assert run.trigger["reason"] == "precision"
    run.stopped_ms = 1302
    for i in range(13, index + 1):
        row = terminal(run, i, start=1301)
        if i == index:
            row["sample"][0][0] = 2
        run.finish(row, starts)
    doc = run.result()
    path.write_text(json.dumps({
        **run.scope, "selected": run.selected, "rows": list(run.rows.values()),
        "signal": run.signal, "stopped_ms": run.stopped_ms,
    }))
    summary = s4.verify(run.scope, doc, set())
    assert summary["interrupted"] and summary["performance_observation"]["boundary"] == 12
    assert s4.stop_assessment(summary)["quality_passed"] is False
    with pytest.raises(ValueError, match="precision violation"):
        s4.stop_assessment({**summary, "trigger": summary["performance_observation"]})
    with pytest.raises(ValueError, match="precision violation"):
        s4.stop_assessment({**summary, "violations": 0})
    doc["s4"]["performance_observation"] = None
    with pytest.raises(ValueError, match="does not match"):
        s4.verify(run.scope, doc, set())


@pytest.mark.parametrize(
    ("received", "key", "minimum", "maximum"),
    [
        (12, "e2e", 0, 120),
        (13, "e2e", 0, 150),  # The thirteenth receipt drains after a precision violation.
        (12, "M.e2e", 0, 299),
        (12, "throughput", 81, 100),
        (32, "e2e", 401, 600),
    ],
)
def test_interruption_cannot_bypass_metric_domains(received, key, minimum, maximum):
    run = measurement()
    run.scope.update(repetitions=2, parent={"values": {"a": 50}, "s4_groups": [{"e2e": 50}] * 4})
    objective = run.scope["objectives"][0]
    if key != "e2e":
        objective = {**objective, "id": "guard", "key": key, "gain": False}
        if key == "throughput":
            objective.update(direction="maximize", unit="req/s")
        run.scope["objectives"].append(objective)
    objective.update(domain={"min": minimum, "max": maximum})
    starts = dict.fromkeys(range(1, received + 1), 0)
    for index in starts:
        row = terminal(run, index, elapsed=400)
        if index == 12:
            row["sample"][0][0] = 2
        run.finish(row, starts)
    assert run.trigger["reason"] == "precision"
    run.stopped_ms = 400
    with pytest.raises(ValueError, match="metric domain"):
        run.result()


def test_media_is_not_eligible_for_three_cohort_stop():
    run = measurement("media")
    starts = dict.fromkeys(range(1, 19), 0)
    with pytest.raises(ValueError, match="media consumption"):
        run.finish({**terminal(run, 1), "media_owner": 2}, starts)
    for i in range(1, 19):
        run.finish(terminal(run, i), starts)
    summary = run.result()["s4"]
    assert summary["samples"] == 9 and not summary["groups"] and summary["trigger"] is None


def test_full_tv_interval_and_prefix_boundary():
    assert precision.tv_interval({1: 0.6, 2: 0.3}, {1: 0.6, 3: 0.3}) == pytest.approx((0.2, 0.4))
    cfg = configuration()["sampling"]["s4"]
    top = [[i, math.log(p)] for i, p in enumerate([0.5, 0.1, 0.05, 0.03, 0.02])]
    shifted = [[1, top[0][1]], [0, top[1][1]], *top[2:]]
    a, b = [0, top], [1, shifted]
    result = precision.compare(cfg, [a, b, b, a], [a] * 4)
    assert result["first"] == 2 and result["equal"] == [True, False, False, True]
    assert result["violations"] == 1 and result["later_tv_lower"] == pytest.approx(0.4)
    invalid = precision.compare(cfg, [b, [0, shifted]], [a, a])
    assert invalid["violations"] == 2
    assert precision.point(cfg, [1, "nonfinite"], a).violations
    cfg["require_full_tv"] = True
    assert precision.compare(cfg, [a], [a])["uncertain"]
    with pytest.raises(ValueError, match="Missing"):
        precision.compare(cfg, [[1, None]], [a])


@pytest.mark.parametrize("excess", [0, 1e-11])
def test_probability_limits_include_the_exact_boundary(excess):
    run = measurement()
    cfg = configuration()["sampling"]["s4"]
    cfg.update(max_mass_delta=0.02, mean_tv=0.02, require_full_tv=True)

    def output(first):
        return [0, [[i, math.log(p)] for i, p in enumerate([first, 0.2, 0.1, 0.06, 0.04])]]

    comparison = precision.compare(cfg, [output(0.58 - excess)], [output(0.6)])
    assert comparison["violations"] == int(bool(excess))
    assert comparison["uncertain"] == bool(excess)
    # H1 has one privately selected sample, so the point and mean bounds coincide.
    score = precision.score(
        cfg, run.requests, run.selected, {25: comparison}, complete=False, binding=True
    )
    assert score["violations"] == 2 * bool(excess)


@pytest.mark.parametrize("position", [47, 48])
def test_final_prediction_disagreement_does_not_lose_history_coverage(position):
    run = measurement()
    run.config["max_divergences"] = 1
    starts = dict.fromkeys(range(1, 33), 0)
    for index in starts:
        row = terminal(run, index, elapsed=100)
        if index == 25:
            row["sample"][position - 1] = [0, None]
        run.finish(row, starts)
    if position == 47:
        with pytest.raises(ValueError, match="coverage"):
            run.result()
    else:
        summary = run.result()["s4"]
        assert summary["aligned"]["H1"] == 1
        assert summary["divergences"] == {"H1": 1} and not summary["violations"]


def test_mean_lower_bound_uses_the_whole_selected_bucket():
    run = measurement()
    cfg = configuration()["sampling"]["s4"]
    cfg["mean_tv"] = 0.005
    bucket = [i for i in run.selected if run.requests[i - 1].kind == "M"]
    results = {}
    for index, gap, expected in zip(bucket, [0.012, 0.004, 0], [0, 1, 1], strict=True):
        results[index] = {
            **precision.compare(run.config, [[1, None]], [[1, None]]),
            "first_tv_lower": gap,
        }
        score = precision.score(
            cfg, run.requests, run.selected, results, complete=False, binding=True
        )
        assert score["violations"] == expected


def test_fixed_period_goodput_uses_joint_slos_and_full_denominator():
    run = measurement()
    run.config.update(slo_ms={"ttft": 1, "tpot": 0.01}, interval_ms=10, max_lag_ms=1)
    run.duration = 320
    run.scope["objectives"][0].update(key="goodput", direction="maximize")
    run.scope["parent"]["values"]["a"] = 90
    starts = {}
    for i in range(1, 13):
        starts[i] = (i - 1) * 10
        run.finish(terminal(run, i, elapsed=5, start=starts[i]), starts)
    assert run.performance_observation["bounds"]["a"] == 62.5
    assert run.trigger is None
    assert all(g["goodput"] == 0 for g in run.groups)


def test_full_run_preserves_all_output_work_but_only_selected_predictions():
    run = measurement()
    starts = dict.fromkeys(range(1, 33), 0)
    for i in range(1, 33):
        run.finish(terminal(run, i, elapsed=100), starts)
    doc = run.result()
    assert doc["s4"]["complete"] and not doc["s4"]["interrupted"]
    scenario = doc["scenarios"]["text"]
    assert scenario["tokens_per_second"] == 9280
    assert scenario["H2"]["tpot"] == pytest.approx(98 / 47)
    assert scenario["requests"] == 32
    assert sum(g["retained"] for g in doc["s4"]["coverage"]) == 21
    assert "goodput" not in scenario and "misses" not in scenario
    assert all("goodput" not in group for group in doc["s4"]["groups"])
    reduced = aggregate_service_measurements(configuration(balanced=False), [doc], "candidate")
    assert reduced["s4_groups"] == [{"e2e": 100}] * 4


def _balanced_trial(config, *repetitions, policy=None):
    profile = config["sampling"]["s4"]["profile"]
    documents = []
    for latencies in repetitions:
        run = measurement(profile)
        run.scope.update(candidate=False, objectives=config["objectives"],
                         scenario=config["scenarios"][0])
        starts = dict.fromkeys(range(1, len(run.requests) + 1), 0)
        for request in run.requests:
            row = terminal(run, request.ordinal, latencies.get(request.kind, 100))
            run.finish(row, starts)
        documents.append(run.result())
    if policy is None:
        config["sampling"]["candidate"]["repetitions"] = len(documents)
    return aggregate_service_measurements(config, documents, "candidate", matrix_policy=policy)


def test_fixed_matrix_explains_unsupported_metric_or_short_final_budget():
    assert matrix.freeze_policy(configuration(balanced=False)) == {
        "sampling": "fixed", "reason": "requires_median_geomean_e2e_rate",
    }
    config = configuration()
    for role, count in (("baseline", 16), ("candidate", 16), ("final", 6)):
        config["sampling"][role]["repetitions"] = count
    assert matrix.freeze_policy(config) == {
        "sampling": "fixed", "reason": "insufficient_wave_budget", "minimum_per_role": 7,
    }


@pytest.mark.parametrize("transitions", [None, [], [{"stage_id": "formal"}]],
                         ids=["absent", "empty", "planned"])
def test_appended_matrix_uses_its_bound_settings(transitions):
    config = configuration()
    for role, count in (("baseline", 7), ("candidate", 9), ("final", 8)):
        config["sampling"][role]["repetitions"] = count
    config["sampling"]["s4"]["ci_half_width_pct"] = 3
    plan = {"evaluation_settings": config}
    assert s4.sampling_policy(plan, "candidate", "extra") is None

    prior = "formal" if transitions else "initial"
    plan["s4_policy"] = {prior: {"sampling": "adaptive", "ci_half_width_pct": 8}}
    if transitions is not None:
        plan["stage_transitions"] = transitions
    assert s4.sampling_policy(plan, "candidate", "extra") == {
        "ci_half_width_pct": 3, "max_pilots": 9,
    }
    assert s4.sampling_policy(plan, "candidate", prior)["ci_half_width_pct"] == 8
    fixed = {**plan, "evaluation_settings": configuration()}
    assert matrix.frozen_policy(fixed, "extra")["reason"] == "insufficient_wave_budget"
    assert s4.sampling_policy(fixed, "candidate", "extra") is None


def test_adaptive_matrix_uses_the_first_converged_median_and_keeps_bucket_limits():
    config = configuration()
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 8
    legacy = {"evaluation_settings": config}
    assert s4.sampling_policy(legacy, "candidate") is None
    plan = {**legacy, "s4_policy": {"initial": matrix.freeze_policy(config)}}
    policy = s4.sampling_policy(plan, "candidate")
    assert policy == {"ci_half_width_pct": 4, "max_pilots": 8}
    waves = [{k: 50} for k in ("S", "M", "P", "D", "X", "H1", "H2")]
    trial = _balanced_trial(config, *waves, policy=policy)
    assert trial["values"]["a"] == trial["median_ci"]["median"] > 10
    assert set(trial["s4_e2e_ms"].values()) == {100}
    with pytest.raises(ValueError, match="after convergence"):
        _balanced_trial(config, *waves, {}, policy=policy)
    with pytest.raises(ValueError, match="did not converge"):
        _balanced_trial(config, *waves[:6], policy=policy)
    with pytest.raises(ValueError, match="did not converge"):
        _balanced_trial(config, *([{}, {"D": 400}] * 4), policy=policy)
    with pytest.raises(ValueError, match="budget exceeded"):
        _balanced_trial(config, *waves, {}, {}, policy=policy)


def test_explicit_matrix_precision_requires_a_compatible_budget_and_metric():
    config = configuration()
    config["sampling"]["s4"]["ci_half_width_pct"] = 3
    with pytest.raises(ValueError, match="seven waves"):
        matrix.validate(config)
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 7
    matrix.validate(config)
    config["objectives"][0]["aggregate"] = "mean"
    with pytest.raises(ValueError, match="median"):
        matrix.validate(config)


@pytest.mark.parametrize("profile", ["short", "mixed", "long", "media"])
def test_equal_bucket_speedup_and_independent_latency_limits(profile):
    config = configuration()
    policy = config["sampling"]["s4"]
    policy["profile"] = profile
    config["quality"] = matrix.quality(profile)
    if profile == "media":
        policy["noise_pct"] = []
        config["scenarios"][0].update(requests=18, required_successes=18)
    kinds = {r.kind for r in matrix.matrix(profile)}
    obj = config["objectives"][0]
    obj["bucket_regression_pct"] = dict.fromkeys(kinds, 10)
    matrix.validate(config)
    fast, slow = ("I", "V+") if profile == "media" else ("S", "H2")
    base = _balanced_trial(config, {})
    trial = _balanced_trial(config, {fast: 50, slow: 111})
    gate = assess_service_performance(config, trial, base, base)
    metric = gate["metrics"]["a"]
    assert metric["parent_speedup"] == pytest.approx((2 * 100 / 111) ** (1 / len(kinds)))
    assert metric["initial_speedup"] == metric["parent_speedup"]
    assert metric["gain_passed"] and not gate["passed"]
    assert not metric["buckets"][slow]["limits_passed"]
    assert metric["buckets"][fast]["limits_passed"]
    # Equality is allowed. A slower parent cannot hide drift from the initial baseline.
    limit = _balanced_trial(config, {fast: 50, slow: 110})
    assert assess_service_performance(config, limit, base, base)["passed"]
    parent = _balanced_trial(config, {slow: 110})
    assert assess_service_performance(config, trial, parent, None)["passed"]
    assert not assess_service_performance(config, trial, parent, base)["passed"]


def test_bucket_repetitions_are_reduced_before_ranking():
    config = configuration()
    trial = _balanced_trial(config, {"S": 50}, {"M": 50}, {"H2": 50})
    assert trial["values"]["a"] == pytest.approx(10)
    assert all(rate > 10 for rate in trial["samples"]["a"])
    # A large win on the most frequent workload loses to a smaller broad gain.
    narrow = _balanced_trial(config, {"S": 50})
    broad = _balanced_trial(config, {k: 88 for k in trial["s4_e2e_ms"]})
    assert prefer_service_measurements(config, broad["values"], narrow["values"])
    config["objectives"][0]["aggregate"] = "mean"
    reduced = _balanced_trial(config, {"S": 50}, {}, {})
    assert reduced["s4_e2e_ms"]["S"] == pytest.approx(250 / 3)


@pytest.mark.parametrize("bad", [None, 0, -1, float("inf"), float("nan")])
def test_bucket_score_requires_complete_positive_latencies_and_caps(bad):
    with pytest.raises(ValueError):
        matrix.geomean_rate({"S": 10, "H2": bad})
    config = configuration()
    caps = config["objectives"][0]["bucket_regression_pct"]
    if bad is None:
        del caps["H2"]
    elif bad == 0:
        caps["unknown"] = 0
    else:
        caps["H2"] = bad
    with pytest.raises(ValueError, match="regression limit"):
        matrix.validate(config)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("excess", "concurrency"),
        ("serial", "decode peer"),
        ("response_tail", "decode peer"),
        ("too_many_steps", "concurrent decode"),
        ("unordered", "dispatch order"),
        ("late", "after stop"),
        ("missing", "Missing S4 stop"),
    ],
)
def test_replay_rejects_impossible_dispatch(tmp_path, case, message):
    run = measurement()
    path = tmp_path / "private/s4.json"
    path.parent.mkdir()
    run.scope.update(protocol="fixture", anchor={}, ledger=str(path))
    run.config["concurrency"] = 2
    interrupted = case in ("late", "missing")
    latency = 1300 if interrupted else 100
    rows = []
    for i in range(13 if interrupted else 32):
        start = (i // 2) * latency
        if case == "excess":
            start = 0
        elif case == "serial":
            start = i * latency
        elif case == "late" and i == 12:
            start += 1
        rows.append(terminal(run, i + 1, latency, start))
    if interrupted:
        rows[11]["sample"][0][0] = 2
    if case == "unordered":
        rows[2], rows[3] = terminal(run, 4, 99, 100), terminal(run, 3, 99, 101)
    if case == "response_tail":
        # The prior response is still draining after its final token.
        rows[18]["last"] = 950
        rows[19] = terminal(run, 20, 50, rows[18]["last"])
    if case == "too_many_steps":
        rows[19]["overlap_steps"] = 65
    ledger = {
        **run.scope,
        "selected": run.selected,
        "rows": rows,
        "signal": None,
        "stopped_ms": 6 * latency if case == "late" else None,
    }
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match=message):
        s4.verify(run.scope, {}, set())


def test_concurrent_receipts_allow_immediate_slot_reuse():
    run = measurement()
    run.config["concurrency"] = 2
    starts = {i: ((i - 1) // 2) * 100 for i in range(1, 33)}
    for i in range(1, 33, 2):
        run.finish(terminal(run, i + 1, 90, starts[i + 1]), starts)
        run.finish(terminal(run, i, 100, starts[i]), starts)
    assert run.result()["s4"]["complete"]


def test_delayed_worker_cannot_send_after_acknowledgement(tmp_path, monkeypatch):
    scope = measurement().scope
    scope.update(protocol="fixture", anchor={}, ledger=str(tmp_path / "s4.json"))
    scope["config"]["concurrency"] = 2
    context = tmp_path / "context.json"
    context.write_text(json.dumps(scope))
    monkeypatch.setenv("INFERRSI_S4_CONTEXT", str(context))
    stopped, queued = threading.Event(), threading.Event()
    monkeypatch.setattr(
        client,
        "threading",
        SimpleNamespace(Lock=threading.Lock, Semaphore=threading.Semaphore, Event=lambda: stopped),
    )

    class DelayedPool(ThreadPoolExecutor):
        submissions = 0

        def submit(self, fn, *args):
            self.submissions += 1
            # Hold the second sender behind the first sender's precision stop.
            if self.submissions == 3:

                def delayed():
                    queued.set()
                    assert stopped.wait(3)
                    return fn(*args)

                return super().submit(delayed)
            return super().submit(fn, *args)

    monkeypatch.setattr(client, "ThreadPoolExecutor", DelayedPool)
    sent = []

    def send(request, top_k, emit):
        sent.append(request.ordinal)
        assert queued.wait(3)
        for _ in range(request.output_tokens):
            emit(0)
        assert stopped.wait(3)
        return {
            "binding": {},
            "request_id": str(request.ordinal),
            "input_tokens": request.input_tokens,
            "top_k": top_k,
            "cached_tokens": 0,
        }

    result = tmp_path / "result.json"
    client.measure(result, send)
    assert sent == [1]
    summary = s4.verify(scope, json.loads(result.read_text()), set())
    assert summary["interrupted"] and summary["unsent"] == list(range(2, 33))


def test_missing_reference_or_sample_never_yields_a_score():
    run = measurement()
    index = run.selected[0]
    row = terminal(run, index)
    del row["sample"]
    with pytest.raises(ValueError, match="retention"):
        run.finish(row, {index: 0})
    with pytest.raises(ValueError, match="Incomplete"):
        run.result()
    run.scope["reference"].pop(str(index))
    with pytest.raises(ValueError, match="selection"):
        s4.Measurement(run.scope, run.selected)


@pytest.mark.parametrize("profile", ["short", "mixed", "long", "media"])
def test_arrival_schedule_never_waits_for_a_cohort(profile):
    cfg = {"profile": profile, "interval_ms": 375, "burst_gap_ms": 2}
    times = [s4.arrival(cfg, i) for i in range(len(matrix.matrix(profile)))]
    assert times == sorted(times)
    assert times[-1] < len(times) * 375
    assert times[-1] - times[-2] == 2


@pytest.mark.parametrize("k", [5, 20])
def test_top_k_interval_covers_true_tv(k):
    random = Random(7)

    def distribution():
        raw = [random.random() for _ in range(24)]
        return {i: v / sum(raw) for i, v in enumerate(raw)}

    def project(d):
        return dict(sorted(d.items(), key=lambda pair: pair[1], reverse=True)[:k])

    for _ in range(100):
        p, q = distribution(), distribution()
        actual = sum(abs(p[i] - q[i]) for i in p) / 2
        lower, upper = precision.tv_interval(project(p), project(q))
        assert lower - 1e-12 <= actual <= upper + 1e-12


@pytest.mark.parametrize("uncertain", [False, True])
def test_media_streaming_and_replay(tmp_path, monkeypatch, uncertain):
    scope = measurement("media").scope
    scope.update(candidate=False, enforce=False, reference=None, protocol="fixture", anchor={})
    private = tmp_path / "private/s4.json"
    private.parent.mkdir()
    scope["ledger"] = str(private)
    scope["config"].update(top_k=20, noise_pct=[], interval_ms=2, burst_gap_ms=0, max_lag_ms=500)
    if uncertain:
        scope["config"]["require_full_tv"] = True
    scope["config"].pop("concurrency")
    scope["scenario"].update(requests=18, required_successes=18)
    context = private.parent / "context.json"
    context.write_text(json.dumps(scope))
    monkeypatch.setenv("INFERRSI_S4_CONTEXT", str(context))
    result = tmp_path / "execution/measure-001/result.json"
    result.parent.mkdir(parents=True)
    calls = []

    def send(request, k, emit):
        calls.append((request.ordinal, k))
        assert not hasattr(request, "selected")
        for _ in range(24):
            emit(0, [[i, -math.log(25 if uncertain else 20)] for i in range(k)])
        return {
            "binding": {},
            "request_id": str(request.ordinal),
            "media": request.media,
            "media_owner": request.ordinal,
            "media_tokens": 100,
            "input_tokens": 64,
            "top_k": k,
        }

    if uncertain:
        with pytest.raises(ValueError, match="probability mass"):
            client.measure(result, send)
        ledger = json.loads(private.read_text())
        assert len(ledger["rows"]) == 18
        assert sum("sample" in row for row in ledger["rows"]) == 9
        assert not result.exists()
        return
    client.measure(result, send)
    assert not result.with_name("s4.json").exists()
    assert sorted(calls) == [(i, 20) for i in range(1, 19)]
    summary = s4.verify(scope, json.loads(result.read_text()), set())
    assert summary["complete"] and summary["samples"] == 9 and summary["violations"] == 0
    assert sum(x["received"] for x in summary["coverage"]) == 18


@pytest.mark.parametrize("anomaly", ["duplicates", "pair", "mass", "nan", "inf", "-inf"])
@pytest.mark.parametrize("binding", [True, False])
def test_unselected_probabilities_are_checked_without_retaining_tokens(
    tmp_path, monkeypatch, binding, anomaly
):
    run = measurement("media")
    assert 1 not in run.selected and 2 in run.selected
    scope = run.scope
    scope.update(protocol="fixture", anchor={}, binding_quality=binding, enforce=False)
    scope["config"].update(top_k=5, concurrency=1, noise_pct=[], stop="observe")
    scope["scenario"].update(requests=18, required_successes=18)
    private = tmp_path / "s4.json"
    scope["ledger"] = str(private)
    valid = [[i, -math.log(5)] for i in range(5)]
    malformed = {
        "duplicates": [valid[0]] * 5,
        "pair": [[], *valid[1:]],
        "mass": [[0, 0], *valid[1:]],
    }
    if anomaly in malformed:
        bad, diagnostic = malformed[anomaly], "invalid"
    else:
        bad, diagnostic = [[0, float(anomaly)], *valid[1:]], "nonfinite"
    scope["reference"] = {str(i): [[0, valid]] * 24 for i in run.selected}
    if not binding:
        # An optional diagnostic in the baseline must not block a healthy candidate.
        scope["reference"]["2"][0] = [0, diagnostic]
    context = tmp_path / "context.json"
    context.write_text(json.dumps(scope))
    monkeypatch.setenv("INFERRSI_S4_CONTEXT", str(context))
    result = tmp_path / "result.json"

    def send(request, k, emit):
        for step in range(request.output_tokens):
            corrupt = request.ordinal == 1 or (not binding and request.ordinal == 4)
            emit(0, bad if corrupt and step == 0 else valid)
        return {
            "binding": {},
            "request_id": str(request.ordinal),
            "media": request.media,
            "media_owner": request.ordinal,
            "media_tokens": 100,
            "input_tokens": 64,
            "top_k": k,
        }

    if binding and diagnostic == "invalid":
        with pytest.raises(ValueError, match="S4 probability"):
            client.measure(result, send)
        assert not result.exists()
        return
    client.measure(result, send)
    summary = s4.verify(scope, json.loads(result.read_text()), set())
    rows = json.loads(private.read_text())["rows"]
    assert "sample" not in rows[0] and rows[0]["probability_error"] == diagnostic
    assert summary["complete"] and summary["samples"] == 9
    if binding:
        assert summary["violations"] == 1 and summary["trigger"]["reason"] == "precision"
    else:
        assert rows[3]["sample"][0] == [0, diagnostic]
        assert summary["uncertain"] and summary["trigger"] is None
        assert summary["violations"] == (2 if diagnostic == "nonfinite" else 0)


def test_performance_evidence_is_identical_for_send_and_completion_order():
    online, replay = measurement(), measurement()
    for i in range(1, 13):
        row = terminal(online, i, elapsed=1300.01 + 0.1 * (i - 1))
        online.finish(row, dict.fromkeys(range(12, 0, -1), 0))
        replay.finish(row, dict.fromkeys(range(1, 13), 0))
    assert online.performance_observation is not None
    assert online.performance_observation == replay.performance_observation
    assert online.trigger is replay.trigger is None
