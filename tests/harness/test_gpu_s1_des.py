"""CPU-only checks for FCFS replay against the frozen S4 timing and evidence rules."""

from itertools import accumulate
from statistics import geometric_mean, mean

import pytest

from inferrsi.harness.evaluator import s4
from inferrsi.harness.evaluator._s4_matrix import check_execution, matrix
from inferrsi.harness.executor.serving.gpu_s1.contracts import (
    CalibrationProfile,
    SchedulerSpec,
    StepCost,
    normalize_dtype,
)
from inferrsi.harness.executor.serving.gpu_s1.des_calibrator import Observation, fit_des
from inferrsi.harness.executor.serving.gpu_s1.des_simulator import (
    aggregate_buckets,
    compare_trajectory,
    simulate,
)


def test_dtype_requires_a_string_or_an_absent_value():
    assert normalize_dtype(None, "auto") == "auto"
    assert normalize_dtype(" BFloat16 ") == "bf16"
    for value in (False, 1, [], {}, b"fp16"):
        with pytest.raises(ValueError, match="dtype"):
            normalize_dtype(value)


def test_fitted_eager_floor_uses_the_calibrated_kernel_launch_cost():
    prior = CalibrationProfile(launch_overhead_us=1, alpha_host_ms=0.2, alpha_eager_floor_ms=2)
    cost = StepCost(0.5, 0, 0, 8, False, eager_launches=1000)
    assert cost.duration(prior) == 2
    fit = fit_des([Observation(None, [], [(cost, 2.5, 1)])], {}, prior)
    assert fit.alpha_eager_floor_ms == pytest.approx(2.5)
    assert fit.alpha_eager_launch_ms is None


def _replay(
    scheduler=SchedulerSpec(4),
    *,
    profile="mixed",
    concurrency=4,
    capacity=None,
    launch=2,
    calibration=CalibrationProfile(),
    deadline=None,
    decide_step=None,
    native_steps=None,
    **arrival,
):
    def price(step):
        step.validate()
        decode = step.phase == "decode"
        return StepCost(0.04 * sum(step.prefill_tokens), 0, 0, launch, decode, int(decode))

    return simulate(
        dict(profile=profile, concurrency=concurrency, top_k=5, **arrival),
        scheduler,
        price,
        block_size=16,
        capacity_blocks=capacity,
        calibration=calibration,
        deadline=deadline,
        decide_step=decide_step,
        native_steps=native_steps,
    )


def test_step_callback_can_change_limits_and_choose_a_non_fcfs_batch():
    steps = []

    def decide(state):
        assert state["step"] == len(steps)
        steps.append(state)
        if not state["step"]:
            assert not state["running"]
            assert [s["id"] for s in state["waiting"]] == [1, 2, 4]
            return {"batch": [[2, 256], [1, 128]]}
        return [4096, 1024]

    run = _replay(decide_step=decide)
    assert run.plan[0] == [[2, 256], [1, 128]]
    assert steps[1]["running"][0]["emitted"] == 1
    assert steps[1]["running"][1]["computed"] == 128
    assert len(steps) == run.stats["steps"]
    assert len(run.rows) == 32
    assert _replay(decide_step=lambda _: [4096, 1024]) == _replay(SchedulerSpec(4, 4096, 1024))


def test_step_state_credits_the_prefix_only_to_the_matching_request():
    waiting = {}

    def decide(state):
        for row in state["waiting"]:
            waiting[row["id"]] = row["remaining"]
        return [4096, 4096]

    _replay(decide_step=decide, concurrency=2)
    assert waiting[3] == 1024
    assert waiting[4] == 256


@pytest.mark.parametrize(
    "choice",
    [
        [True, 2],
        [4097, 512],
        [0, 1],
        {"batch": []},
        {"batch": [[1, 20], [1, 20]]},
        {"batch": [[1, 2049]]},
        {"batch": [[3, 1]]},
        {"batch": [[True, 1]]},
        {"batch": [[1, -1]]},
        {"batch": [[1, 1]], "computed": [10]},
        {"batch": [[1, 1]], "preempted": [2]},
    ],
)
def test_illegal_step_decisions_are_inconclusive(choice):
    with pytest.raises(ValueError, match="driver_incompatible"):
        _replay(decide_step=lambda _: choice)


def test_native_cache_recovers_preempted_blocks_and_can_evict_a_shared_prefix():
    base = _replay()
    plan = [[[2, 128]], [[1, 2048], [4, 256]], [[2, 128]], *base.plan[1:]]
    computed = {row["id"]: row["cached_tokens"] for row in base.rows}
    # Request 2 recovers its first 128 tokens. Request 3 loses its entire M/P prefix.
    plan[3][-1][1] += computed[3]
    computed[3] = 0
    steps = []

    def choose(state):
        i = len(steps)
        batch = plan[i]
        prior = [computed[key] for key, count in batch]
        for key, count in batch:
            computed[key] += count
        return dict(
            batch=batch,
            computed=prior,
            preempted=[2] if i == 1 else [],
            occupied=1200,
            schedule_ns=80000 if i else 500000,
        )

    result = _replay(capacity=2400, decide_step=choose, native_steps=steps)
    assert result.rows[2]["cached_tokens"] == 0
    assert result.stats["preemptions"] == 1 and result.stats["kv_peak_util"] == 0.5
    assert result.stats["schedule_ms"] == 0.08 and result.stats["schedule_mad_ms"] == 0


@pytest.mark.parametrize(
    "override", [{"computed": [True]}, {"computed": [16]}, {"occupied": 3000}, {"schedule_ns": -1}]
)
def test_native_metadata_cannot_exceed_request_or_capacity_bounds(override):
    choice = dict(batch=[[1, 128]], computed=[0], occupied=8, schedule_ns=1000)
    with pytest.raises(ValueError, match="driver_incompatible"):
        _replay(capacity=2400, decide_step=lambda _: choice | override, native_steps=[])


@pytest.mark.parametrize("profile", ["short", "mixed", "long"])
def test_client_slots_engine_queue_and_s4_counters(profile):
    result = _replay(SchedulerSpec(4, 4096, 1024), profile=profile, concurrency=8)
    assert result.stats["peak_running"] == result.stats["peak_waiting"] == 4
    assert result.stats["avg_queue_wait_ratio"] > 0
    assert result.stats["mix_step_ratio"] > 0
    assert 0 < result.stats["cg_hit_rate"] < 1
    assert result.stats["cg_pad_ratio"] > 0
    assert all(len(step) <= 4 and sum(n for _, n in step) <= 4096 for step in result.plan)
    assert max(n for batch in result.plan for _, n in batch) <= 1024
    rows = result.rows
    assert all(row["start"] == 0 for row in rows[:8])
    assert rows[8]["start"] == min(r["end"] for r in rows[:8])
    for req, row in zip(matrix(profile), rows, strict=True):
        check_execution(req, row, 5)
        assert row["kv_tokens"] == req.input_tokens + req.output_tokens - 1
        if req.kind == "P":
            assert row["first"] > rows[req.ordinal - 3]["first"]
    assert result.rate == pytest.approx(
        1000 / geometric_mean(b["e2e"] for b in result.buckets.values())
    )
    for kind, bucket in result.buckets.items():
        group = [s4._metrics(rows[r.ordinal - 1]) for r in matrix(profile) if r.kind == kind]
        assert bucket == {k: mean(m[k] for m in group) for k in ("ttft", "tpot", "e2e")}


def test_step_spans_include_one_prefill_emission_and_release_slots_after_tail():
    cal = CalibrationProfile(alpha_req_start_ms=0.2, alpha_req_tail_ms=0.1, step_host_ms=0.5)
    result = _replay(calibration=cal)
    clock = list(accumulate((c.duration(cal) + 0.5 for c in result.costs), initial=0.2))
    assert result.stats["idle_ms"] == 0
    assert not result.open_loop and result.clock_resets == {0: (0, 1, 0)}
    assert result.rows[4]["start"] == min(r["end"] for r in result.rows[:4])
    assert result.spans[1] == (0, 1, 24)
    for row in result.rows:
        start, first, last = result.spans[row["id"]]
        assert row["start"] == pytest.approx(clock[start] + 0.1 if start else 0)
        assert row["first"] == pytest.approx(clock[first])
        assert row["last"] == pytest.approx(clock[last])
        assert row["end"] == pytest.approx(clock[last] + 0.1)


def test_open_loop_uses_burst_schedule_and_advances_across_idle_gaps():
    config = dict(profile="mixed", concurrency=32, interval_ms=1000, burst_gap_ms=3)
    result = _replay(**config)
    assert [r["start"] for r in result.rows] == [s4.arrival(config, i) for i in range(32)]
    assert result.stats["idle_ms"] > 0
    assert result.open_loop
    assert set(result.clock_resets.values()) == {(0, 1, 0)}
    assert result.spans[2][0] == result.spans[1][2]
    assert result.spans[25][0] > result.spans[2][0]


def test_idle_clock_resumes_at_the_arrival_that_unblocked_the_engine():
    cal = CalibrationProfile(alpha_req_start_ms=400, alpha_req_tail_ms=2)
    result = _replay(calibration=cal)
    _, producer_first, producer_end = result.spans[1]
    assert result.clock_resets[producer_end] == (producer_first, 1, 0)
    assert result.plan[producer_end] == [[3, 1024]]
    result = _replay(calibration=cal, concurrency=2)
    assert result.clock_resets[result.spans[1][2]] == (result.spans[2][2], 1, 1)


def test_waiting_requests_fill_vacancies_before_closed_loop_replacements_arrive():
    scheduler = SchedulerSpec(4, 4096, 1024)
    cal = CalibrationProfile(alpha_req_start_ms=0.2, alpha_req_tail_ms=0.5)
    busy = _replay(scheduler, concurrency=8, calibration=cal)
    released = busy.spans[2][2]
    assert busy.rows[8]["start"] == busy.rows[1]["end"]
    # S2 and S4 finish together. S6 and S8 are already at the engine.
    assert busy.plan[released] == [[1, 1], [5, 1], [6, 256], [8, 256]]

    quiet = _replay(scheduler, concurrency=4, calibration=cal)
    released = quiet.spans[2][2]
    assert quiet.rows[4]["start"] == quiet.rows[1]["end"]
    assert quiet.plan[released] == [[1, 1], [3, 1]]
    assert quiet.plan[released + 1][-2:] == [[5, 1024], [6, 256]]


def test_smaller_chunks_trade_head_of_line_delay_for_more_launches():
    # A single change in launch cost reverses the ranking of the same schedules.
    sliced = SchedulerSpec(4, 4096, 128)
    wide, narrow = _replay(launch=0.1), _replay(sliced, launch=0.1)
    assert narrow.buckets["D"]["tpot"] < wide.buckets["D"]["tpot"]
    assert narrow.rate > wide.rate
    baseline, candidate = _replay(launch=5), _replay(sliced, launch=5)
    assert (baseline.plan, candidate.plan) == (wide.plan, narrow.plan)
    assert len(candidate.plan) > len(baseline.plan)
    assert candidate.rate < baseline.rate


def test_kv_pressure_evicts_idle_prefixes_then_recomputes_preempted_work():
    # H2 fits by itself. It cannot start while H1 holds KV, even if one H2 chunk fits.
    gated = _replay(capacity=1027)
    assert gated.spans[19][1] - 4 == gated.spans[17][2]
    assert gated.stats["preemptions"] == 0
    constrained = _replay(SchedulerSpec(4, 4096, 1024), capacity=1027)
    assert constrained.stats["prefix_evictions"] == 4
    assert constrained.stats["kv_peak_util"] == 1
    assert constrained.stats["preemptions"] > 0
    assert compare_trajectory("mixed", constrained.rows)["valid"]

    def recomputed(result):
        scheduled = sum(n for batch in result.plan for _, n in batch)
        minimum = sum(r["kv_tokens"] - r["cached_tokens"] for r in result.rows)
        return scheduled - minimum

    assert recomputed(gated) == 0
    assert recomputed(constrained) > 0
    with pytest.raises(ValueError, match="insufficient_kv_capacity"):
        _replay(capacity=1026)


def test_compare_semantic_coverage_and_per_field_matching_by_id():
    rows = _replay().rows
    observed = [dict(r) for r in reversed(rows)]
    observed[0]["overlap_steps"] -= 1
    result = compare_trajectory("mixed", rows, observed)
    assert result["valid"]
    assert result["compared"] == dict.fromkeys(
        ("chunks", "cached_tokens", "overlap_steps", "kv_tokens"), 32
    )
    assert result["matches"] == dict(result["compared"], overlap_steps=31)
    no_cache = _replay(SchedulerSpec(enable_prefix_caching=False))
    assert no_cache.plan[:2] == [
        [[1, 2048], [2, 256], [4, 256]],
        [[1, 1], [2, 1], [4, 1], [3, 2048]],
    ]
    assert compare_trajectory("mixed", no_cache.rows, rows)["violations"] == [3, 7, 11, 15]
    uncut = _replay(SchedulerSpec(4, 16384, enable_chunked_prefill=False))
    assert compare_trajectory("mixed", uncut.rows)["violations"] == [18, 22, 26, 30]
    with pytest.raises(ValueError, match="duplicate"):
        compare_trajectory("mixed", rows, [rows[0], *rows[:-1]])


def test_vllm_applies_per_request_cap_before_checking_admission_budget():
    result = _replay(SchedulerSpec(4, 1536, 1024, enable_chunked_prefill=False))
    assert result.plan[0] == [[1, 1024], [2, 256], [4, 256]]
    assert result.rows[0]["chunks"] == 2


def test_repetitions_reduce_each_bucket_metric_before_rate():
    samples = [_replay(launch=t).buckets for t in (1, 2, 9)]
    assert aggregate_buckets(samples, "median") == samples[1]
    average = aggregate_buckets(samples, "mean")
    assert average["H2"]["e2e"] == mean(s["H2"]["e2e"] for s in samples)


def test_unsupported_or_unrunnable_work_is_explicit():
    with pytest.raises(ValueError, match="unsupported_profile"):
        _replay(profile="media")
    with pytest.raises(ValueError, match="async_scheduling"):
        _replay(SchedulerSpec(async_scheduling=True))
    with pytest.raises(ValueError, match="unschedulable_request"):
        _replay(SchedulerSpec(enable_chunked_prefill=False))
    with pytest.raises(TimeoutError):
        _replay(deadline=0)
