"""Recheck full-duration RSIBench trials from the retained Harbor evidence alone."""

import json
import math
import shutil

import pytest

from inferrsi.benchmark.external import rsibench_trial as evidence
from tests.benchmark.test_rsibench_live import TASK, make_trial, update, window_performance, write
from tests.benchmark.test_rsibench_replay import _output


@pytest.fixture(params=[False, True], ids=["root", "optimize"])
def collected(request, tmp_path):
    return make_trial(tmp_path, TASK, request.param)


def _inspect(collected, perf):
    trial, step, receipt, calls = collected
    update(step / "verifier/benchmark-summary.json", performance=perf)
    receipt["files"] = evidence.fingerprints(trial)
    return evidence.inspect_trial(trial, receipt, calls)


def _unchecked(row, error="window_mismatch"):
    assert row["status"] == "graded"
    assert row["evidence_error"] == error
    assert row["receipts_verified"] is row["trial_checks_passed"] is row["formal"] is False
    assert row["optimization_attribution"] == "unverified"
    assert "call_location" not in row and "change_location" not in row


def test_consistent_report_cannot_override_received_tokens(collected):
    perf = window_performance()
    good = _inspect(collected, perf)
    assert good["receipts_verified"] and good["trial_checks_passed"]
    assert good["formal"] is False

    # The upstream score and all derived numbers still agree with each other.
    perf["window"].update(actual_received_output_tokens=60, output_tps=1)
    bad = _inspect(collected, perf)
    _unchecked(bad)
    for field in ("reward", "reason", "performance_score", "sol_score", "sol_score_valid",
                  "sol_score_status", "accuracy_within_tolerance"):
        assert bad[field] == good[field]


def test_projected_throughput_must_use_exact_quotient(collected):
    _, step, receipt, _ = collected
    perf = window_performance()
    # This difference is within the producer's tolerance for raw output_tps.
    # Only the unrounded quotient is propagated to performance and reward.
    reported = math.nextafter(2, 3)
    perf["window"]["output_tps"] = reported
    assert _inspect(collected, perf)["trial_checks_passed"]
    perf["output_throughput"] = reported
    scores = dict(performance_score=reported / 2, reward=reported / 2)
    receipt["harbor_scores"].update(scores)
    update(step / "verifier/reward.json", **scores, output_throughput=reported)
    _unchecked(_inspect(collected, perf))


def test_unrepresentable_received_token_count_is_a_window_error(collected):
    perf = window_performance()
    perf["output_tokens"] = perf["window"]["actual_received_output_tokens"] = 10**400
    _unchecked(_inspect(collected, perf))


@pytest.mark.parametrize("change", [
    {"measured": 1}, {"counter_valid": 1}, {"counter_valid": False}, {"status": "cancelled"},
    {"status": "measurement_failure"}, {"status": "completed"}, {"error": "PRIVATE_MESSAGE"},
    {"error_type": "ValueError"}, {"actual_received_output_tokens": 120.0},
    {"actual_received_output_tokens": -1}, {"actual_received_output_tokens": True},
    {"actual_elapsed_wall_sec": 0}, {"actual_elapsed_wall_sec": 59},
    {"actual_elapsed_wall_sec": math.inf}, {"actual_elapsed_wall_sec": math.nan},
    {"actual_elapsed_wall_sec": True}, {"actual_elapsed_wall_sec": 10**400},
    {"output_tps": 2.000000003}, {"output_tps": None}, {"output_tps": math.nan},
    {"selected_request_count": 2}, {"selected_request_count": 3.0},
    {"trace_request_count": 4}, {"trace_request_count": 3.0},
    {"arrival_mode": "trace"}, {"measurement_protocol": "c1-fixed-window-token-ids-v1"},
    {"request_rate": "trace"}, {"request_counts": []},
])
def test_inconsistent_raw_window(collected, change):
    perf = window_performance()
    perf["window"].update(change)
    row = _inspect(collected, perf)
    _unchecked(row)
    assert "PRIVATE_MESSAGE" not in json.dumps(row)


@pytest.mark.parametrize("change", [
    {"max_concurrency": True}, {"max_concurrency": 2}, {"num_prompts": 2},
    {"requests_selected": 2}, {"requests_attempted": 1}, {"completed": True},
    {"partial_deadline": 0}, {"not_started": 2}, {"request_failures": False},
    {"output_tokens": 119}, {"output_tokens": 120.0}, {"request_success_rate": True},
    {"window_duration_sec": 30}, {"arrival_mode": "trace"}, {"request_rate": "trace"},
    {"measurement_protocol": "other"}, {"window": []},
])
def test_invalid_projection(collected, change):
    perf = window_performance()
    perf.update(change)
    _unchecked(_inspect(collected, perf))


@pytest.mark.parametrize("change", [
    {"failure": 1, "not_started": 0}, {"partial_cancelled": 1, "not_started": 0},
    {"running": 1, "not_started": 0}, {"partial_deadline": 2, "not_started": 0},
    {"failure": False}, {"finished": 1.0}, {"finished": -1}, {"unexpected": 0},
])
def test_invalid_request_counts(collected, change):
    perf = window_performance()
    perf["window"]["request_counts"].update(change)
    _unchecked(_inspect(collected, perf))


@pytest.mark.parametrize("missing", [
    "request_counts.failure", "request_counts", "measured", "counter_valid",
    "actual_elapsed_wall_sec", "actual_received_output_tokens", "output_tps", "request_rate",
])
def test_partial_evidence_is_not_reconstructed(collected, missing):
    perf = window_performance()
    window = perf["window"]
    if missing == "request_counts.failure":
        del window["request_counts"]["failure"]
    else:
        del window[missing]
    _unchecked(_inspect(collected, perf))


@pytest.mark.parametrize("seconds", [False, 0, -1, "60", math.inf, math.nan])
def test_invalid_controller_duration_cannot_disable_replay(collected, seconds):
    collected[2]["full_window_sec"] = seconds
    _unchecked(_inspect(collected, window_performance()))


def test_completed_trace_and_legacy_count_fallback(collected):
    perf = window_performance()
    window = perf["window"]
    del window["selected_request_count"]
    for record in (window, perf):
        record.update(arrival_mode="trace", request_rate="trace",
                      measurement_protocol="c1-fixed-window-token-ids-v1")
    window.update(status="completed", output_tps=2.000000001)
    window["request_counts"].update(finished=3, partial_deadline=0, not_started=0)
    perf.update(requests_attempted=3, completed=3, partial_deadline=0, not_started=0)
    assert _inspect(collected, perf)["trial_checks_passed"]
    del window["trace_request_count"]
    _unchecked(_inspect(collected, perf))


def test_elapsed_time_uses_receipt_tolerance_but_exact_projection(collected):
    _, step, receipt, _ = collected
    perf = window_performance()
    for elapsed, valid in [(60 - 0.5e-6, True), (60 - 2e-6, False)]:
        throughput = 120 / elapsed
        score = throughput / 2
        perf.update(wall_time_sec=elapsed, output_throughput=throughput)
        perf["window"].update(actual_elapsed_wall_sec=elapsed, output_tps=throughput)
        scores = dict(performance_score=score, reward=score)
        receipt["harbor_scores"].update(scores)
        update(step / "verifier/reward.json", **scores, output_throughput=throughput,
               benchmark_wall_time_sec=elapsed)
        row = _inspect(collected, perf)
        if valid:
            assert row["trial_checks_passed"]
            perf["window"]["actual_elapsed_wall_sec"] = math.nextafter(elapsed, 0)
            _unchecked(_inspect(collected, perf))
        else:
            _unchecked(row)


@pytest.mark.parametrize("attempted", [0, 1])
def test_zero_tokens_require_a_consistent_window_even_with_a_veto(collected, attempted):
    _, step, receipt, _ = collected
    perf = window_performance()
    perf.update(output_tokens=0, output_throughput=0, request_success_rate=attempted,
                completed=0, partial_deadline=attempted, not_started=3 - attempted,
                requests_attempted=attempted)
    window = perf["window"]
    window.update(actual_received_output_tokens=0, output_tps=0)
    window["request_counts"].update(finished=0, partial_deadline=attempted,
                                    not_started=3 - attempted)
    scores = dict(performance_score=0, reward=0, sol_score=0)
    receipt["harbor_scores"].update(scores)
    reward = step / "verifier/reward.json"
    update(reward, **scores, output_throughput=0, request_success_rate=attempted,
           grm_succ_quality=0)
    good = _inspect(collected, perf)
    assert good["trial_checks_passed"] and good["reason"] == "compliance_failed"
    assert good["sol_score"] == good["reward"] == 0

    perf["request_success_rate"] = 1 - attempted
    update(reward, request_success_rate=1 - attempted)
    bad = _inspect(collected, perf)
    _unchecked(bad)
    assert bad["reason"] == "compliance_failed" and bad["reward"] == 0


@pytest.mark.parametrize("step", [False, True])
def test_legacy_summary_keeps_observation_without_embedded_window(tmp_path, step):
    out = _output(tmp_path / "first", step=step, task="infer-museglimmer-30b")
    work = out / "private"
    trial = work / "jobs/trial"
    path = trial / evidence.step_prefix(trial) / "verifier/benchmark-summary.json"
    summary = json.loads(path.read_bytes())
    window = summary["performance"].pop("window")
    # The producer also publishes a scalar view without flags or request counts.
    summary["performance"]["raw"] = {
        k: v for k, v in window.items() if type(v) in (int, float, str)
    }
    write(path, summary)
    update(work / "receipt.json", files=evidence.fingerprints(trial))
    # A separately restored diagnostic cannot replace the fingerprinted original.
    write(path.parent / "window/summary.json", window)
    copy = shutil.copytree(out, tmp_path / "copy")
    row, = evidence.summarize([copy, out])
    _unchecked(row, "missing_window_evidence")
    assert row["reason"] == "scored" and row["reward"] == 1

    update(path, performance=window_performance())
    changed, = evidence.summarize([out])
    _unchecked(changed, "trial_mismatch")
    conflict, = evidence.summarize([out, copy])
    assert conflict["reason"] == "conflicting_evidence" and "reward" not in conflict


@pytest.mark.parametrize("failure", [
    "serve_cleanup_unverified", "missing_accuracy_rule", "invalid_accuracy_rule",
    "accuracy_gate_mismatch",
])
@pytest.mark.parametrize("missing", [True, False])
def test_window_gap_preserves_existing_failure(collected, failure, missing):
    _, step, receipt, _ = collected
    perf = window_performance()
    if missing:
        del perf["window"]
    else:
        perf["window"]["counter_valid"] = False
    if failure == "serve_cleanup_unverified":
        update(step / "verifier/runtime-lifecycle.json", serve_terminal_status=None)
    elif failure == "missing_accuracy_rule":
        del receipt["accuracy_rule"]
    elif failure == "invalid_accuracy_rule":
        receipt["accuracy_rule"] = None
    else:
        receipt["accuracy_rule"].update(center=1, tolerance=0)
    row = _inspect(collected, perf)
    _unchecked(row, failure)
    assert row["serve_terminated"] is (failure != "serve_cleanup_unverified")
    assert row["reward"] == 1


@pytest.mark.parametrize("seconds", [3600, 3601])
def test_full_window_duration_limit_even_when_all_copies_agree(collected, seconds):
    _, step, receipt, _ = collected
    receipt["full_window_sec"] = seconds
    perf = window_performance()
    perf.update(window_duration_sec=seconds, wall_time_sec=seconds, output_tokens=2 * seconds)
    perf["window"].update(actual_elapsed_wall_sec=seconds,
                          actual_received_output_tokens=2 * seconds)
    update(step / "verifier/reward.json", benchmark_wall_time_sec=seconds)
    row = _inspect(collected, perf)
    if seconds == 3600:
        assert row["trial_checks_passed"]
    else:
        _unchecked(row)
