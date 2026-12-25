"""Reconcile retained RSIBench outputs without running Harbor or an agent."""

import json
import shutil
from itertools import permutations

import pytest

from inferrsi.benchmark.external import rsibench_infra as lite
from inferrsi.benchmark.external import rsibench_trial as evidence
from tests.benchmark.test_rsibench_live import TASK, make_trial, record_accuracy, update, write


def _output(path, *, step=True, task=TASK, job_id="job", trial_id="trial"):
    work = path / "private"
    trial, _, receipt, calls = make_trial(work / "jobs", task, step)
    update(trial / "config.json", job_id=job_id)
    update(trial / "result.json", id=trial_id)
    update(calls, job_id=job_id, trial_id=trial_id)
    dest = work / "inferrsi/calls.jsonl"
    dest.parent.mkdir()
    calls.rename(dest)
    write(work / "request.json", dict(task=task, model=receipt["model"]))
    write(work / "receipt.json", dict(
        receipt, job_id=job_id, trial_id=trial_id, trial="jobs/trial",
        files=evidence.fingerprints(trial), calls_sha256=evidence.digest(dest),
    ))
    write(path / "result.json", dict(status="graded"))
    return path


def _reward(output):
    trial = output / "private/jobs/trial"
    return trial / evidence.step_prefix(trial) / "verifier/reward.json"


def _conflict(reason):
    return {
        "job_id": "job", "trial_id": "trial", "status": "invalid_result", "reason": reason,
        "formal": False, "receipts_verified": False, "trial_checks_passed": False,
        "optimization_attribution": "unverified",
    }


@pytest.fixture(params=[False, True], ids=["root", "optimize"])
def original(request, tmp_path):
    return _output(tmp_path / "original", step=request.param)


@pytest.mark.parametrize("change", [
    "veto", "missing_reward", "unreadable_calls", "changed_calls", "request_mismatch",
    "trial_exception",
])
def test_equal_receipts_cannot_hide_a_disputed_copy(original, tmp_path, change):
    other = shutil.copytree(original, tmp_path / "copy")
    work = other / "private"
    if change == "veto":
        update(_reward(other), reward=0, sol_score=0, accuracy_within_tolerance=0)
    elif change == "missing_reward":
        _reward(other).unlink()
    elif change == "unreadable_calls":
        (work / "inferrsi/calls.jsonl").unlink()
    elif change == "changed_calls":
        update(work / "inferrsi/calls.jsonl", session_id="another-session")
    elif change == "request_mismatch":
        update(work / "request.json", model="different")
    elif change == "trial_exception":
        update(work / "jobs/trial/result.json", exception_info={"type": "timeout"})

    good, = evidence.summarize([original])
    disputed, = evidence.summarize([other])
    assert good["reward"] == 1 and good["trial_checks_passed"]
    assert not disputed["trial_checks_passed"]
    if change == "veto":
        assert disputed["reward"] == 0 and disputed["evidence_error"] == "trial_mismatch"
    for order in permutations([original, other]):
        assert evidence.summarize(order) == [_conflict("conflicting_evidence")]


def test_conflicting_rechecks_stay_disputed_after_another_good_copy(original, tmp_path):
    duplicate = shutil.copytree(original, tmp_path / "duplicate")
    damaged = shutil.copytree(original, tmp_path / "damaged")
    _reward(damaged).unlink()
    for order in permutations([original, damaged, duplicate]):
        assert evidence.summarize(order) == [_conflict("conflicting_evidence")]


def test_receipt_conflict_precedes_unreadable_and_differing_evidence(
    original, tmp_path, monkeypatch,
):
    missing = shutil.copytree(original, tmp_path / "missing")
    (missing / "private/inferrsi/calls.jsonl").unlink()
    changed = shutil.copytree(original, tmp_path / "changed")
    update(_reward(changed), reward=0, sol_score=0, accuracy_within_tolerance=0)
    different = shutil.copytree(original, tmp_path / "different")
    update(different / "private/receipt.json", model="other")
    (different / "private/inferrsi/calls.jsonl").unlink()

    def unexpected(*args):
        pytest.fail("Conflicting receipts do not require opening a trial")

    monkeypatch.setattr(evidence, "inspect_run", unexpected)
    for order in permutations([original, missing, changed, different]):
        assert evidence.summarize(order) == [_conflict("conflicting_receipts")]


def test_match_includes_all_recheck_fields_even_when_both_copies_fail(original, tmp_path):
    second = shutil.copytree(original, tmp_path / "second")
    update(_reward(original), reward=0, sol_score=0, accuracy_within_tolerance=0)
    update(_reward(second), reward=0, sol_score=0, grm_succ_quality=0)
    for output, reason in ((original, "accuracy_failed"), (second, "compliance_failed")):
        row, = evidence.summarize([output])
        assert row["reason"] == reason and row["reward"] == 0
        assert row["evidence_error"] == "trial_mismatch"
    for order in permutations([original, second]):
        assert evidence.summarize(order) == [_conflict("conflicting_evidence")]


@pytest.mark.parametrize("task", lite.TASKS)
@pytest.mark.parametrize("step", [False, True])
def test_equivalent_copies_keep_the_complete_single_trial_row(tmp_path, task, step):
    output = _output(tmp_path / "output", task=task, step=step)
    replay = shutil.copytree(output, tmp_path / "replay")
    receipt_path = replay / "private/receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt_path.write_text(json.dumps(receipt, indent=4, sort_keys=True), encoding="utf-8")
    work = output / "private"
    expected = evidence.inspect_run(work, json.loads((work / "request.json").read_bytes()), receipt)
    assert expected["trial_checks_passed"] and expected["receipts_verified"]
    assert expected["optimization_attribution"] == "pending_review" and not expected["formal"]
    assert "SYNTHETIC_PRIVATE_TRACE" not in json.dumps(expected)
    for order in permutations([output, replay]):
        assert evidence.summarize(order) == [expected]


@pytest.mark.parametrize("case,status,reason", [
    ("zero", "graded", "accuracy_failed"),
    ("ungraded", "ungraded", "compliance_unavailable"),
    ("missing", "invalid_result", "missing_or_invalid_trial_evidence"),
    ("unreadable", "invalid_result", "unreadable_run"),
    ("runner", "runner_failed", "trial_exception"),
])
def test_matching_non_successes_are_not_conflicts(original, tmp_path, case, status, reason):
    work = original / "private"
    trial = work / "jobs/trial"
    if case == "zero":
        record_accuracy(_reward(original).parent, 0.5, reward=0, sol_score=0,
                        accuracy_within_tolerance=0)
        scores = json.loads((work / "receipt.json").read_bytes())["harbor_scores"]
        scores.update(reward=0, sol_score=0)
        update(work / "receipt.json", files=evidence.fingerprints(trial), harbor_scores=scores)
    elif case == "ungraded":
        update(_reward(original), grm_error="SYNTHETIC_PRIVATE_JUDGE_ERROR")
    elif case == "missing":
        _reward(original).unlink()
    elif case == "unreadable":
        (work / "inferrsi/calls.jsonl").unlink()
    elif case == "runner":
        update(trial / "result.json", exception_info={"type": "timeout"})

    copy = shutil.copytree(original, tmp_path / "copy")
    row, = evidence.summarize([original])
    assert row["status"] == status and row["reason"] == reason and not row["formal"]
    assert row["trial_checks_passed"] is (case == "zero")
    if case == "zero":
        assert row["reward"] == 0
    assert "SYNTHETIC_PRIVATE_JUDGE_ERROR" not in json.dumps(row)
    assert evidence.summarize([copy, original]) == [row]


@pytest.fixture
def rechecked(monkeypatch):
    seen = []
    inspect = evidence.inspect_run

    def observe(work, request, receipt):
        seen.append(work.parent)
        return inspect(work, request, receipt)

    monkeypatch.setattr(evidence, "inspect_run", observe)
    return seen


def test_rechecks_each_distinct_output_once_from_an_iterator(original, tmp_path, rechecked):
    other = shutil.copytree(original, tmp_path / "copy")
    paths = [original, other, original / "private/..", other, original]
    row, = evidence.summarize(iter(paths))
    assert row["trial_checks_passed"]
    assert rechecked == [original.resolve(), other.resolve()]


def test_interleaved_trials_preserve_first_positions_and_independent_failures(original, tmp_path):
    first = _output(tmp_path / "first", job_id="another-job")
    last = _output(tmp_path / "last", trial_id="another-trial")
    failed = tmp_path / "failed"
    write(failed / "private/request.json", dict(task=TASK))
    write(failed / "result.json", dict(status="runner_failed"))
    second_failure = shutil.copytree(failed, tmp_path / "second-failure")
    broken = shutil.copytree(original, tmp_path / "broken")
    (broken / "private/inferrsi/calls.jsonl").unlink()
    unreadable = tmp_path / "unreadable"
    before, after = evidence.summarize([first, last])
    assert before["trial_checks_passed"] and after["trial_checks_passed"]
    assert before["job_id"] == "another-job" and after["trial_id"] == "another-trial"

    failure = dict(formal=False, receipts_verified=False, trial_checks_passed=False,
                   optimization_attribution="unverified", task=TASK, status="runner_failed")
    invalid = dict(formal=False, receipts_verified=False, trial_checks_passed=False,
                   optimization_attribution="unverified", status="invalid_result",
                   reason="unreadable_run")
    assert evidence.summarize([
        first, broken, failed, unreadable, last, original, second_failure, failed, first,
    ]) == [before, _conflict("conflicting_evidence"), failure, invalid, after, failure]


@pytest.mark.parametrize("field", ["job_id", "trial_id"])
@pytest.mark.parametrize("bad", [None, "", " ", 0, False, ["private"], {"private": "data"}])
def test_malformed_keys_do_not_group_unrelated_outputs(tmp_path, field, bad):
    output = _output(tmp_path / "output")
    update(output / "private/receipt.json", **{field: bad})
    copy = shutil.copytree(output, tmp_path / "other")
    rows = evidence.summarize([output, copy, output])
    assert len(rows) == 2
    for row in rows:
        assert row["status"] == "invalid_result" and row["reason"] == "unreadable_run"
        assert not row["trial_checks_passed"] and "reward" not in row
        assert "private" not in json.dumps(row)


@pytest.mark.parametrize("disagreement", [1, 5])
def test_layer_checks_end_at_the_first_disagreement(
    original, tmp_path, rechecked, disagreement,
):
    outputs = [original] + [shutil.copytree(original, tmp_path / str(i)) for i in range(1, 6)]
    (outputs[disagreement] / "private/inferrsi/calls.jsonl").unlink()
    rows = evidence.summarize(outputs + list(reversed(outputs)))
    assert rows == [_conflict("conflicting_evidence")]
    assert rechecked == [path.resolve() for path in outputs[:disagreement + 1]]


@pytest.mark.parametrize("replacement", [True, 1.0])
def test_receipt_comparison_preserves_value_types(original, tmp_path, replacement):
    copy = shutil.copytree(original, tmp_path / "copy")
    path = copy / "private/receipt.json"
    receipt = json.loads(path.read_bytes())
    assert type(receipt["harbor_scores"]["reward"]) is int
    receipt["harbor_scores"]["reward"] = replacement
    write(path, receipt)
    for order in permutations([original, copy]):
        assert evidence.summarize(order) == [_conflict("conflicting_receipts")]


def test_no_identifiable_receipt_cannot_dispute_a_readable_run(original, tmp_path):
    broken = shutil.copytree(original, tmp_path / "broken")
    partial = shutil.copytree(original, tmp_path / "partial")
    (broken / "private/receipt.json").write_bytes(b"{")
    write(partial / "private/receipt.json", dict(trial_id="trial"))
    first, checked, last = evidence.summarize([broken, original, partial])
    assert first == last and first["reason"] == "unreadable_run"
    assert "job_id" not in first and "trial_id" not in first
    assert checked["trial_checks_passed"] and checked["reward"] == 1


@pytest.mark.parametrize("change", ["missing_request", "bad_task", "bad_result",
                                    "missing_result", "runner_failed"])
def test_controller_failures_stay_independent_even_with_a_receipt(original, tmp_path, change):
    other = shutil.copytree(original, tmp_path / "other")
    if change == "missing_request":
        (other / "private/request.json").unlink()
    elif change == "bad_task":
        update(other / "private/request.json", task="unregistered")
    elif change == "bad_result":
        (other / "result.json").write_bytes(b"{")
    elif change == "missing_result":
        (other / "result.json").unlink()
    elif change == "runner_failed":
        update(other / "result.json", status="runner_failed")

    checked, = evidence.summarize([original])
    failure, = evidence.summarize([other])
    assert failure["status"] == ("runner_failed" if change == "runner_failed" else "invalid_result")
    assert "reward" not in failure and not failure["trial_checks_passed"]
    assert evidence.summarize([original, other]) == [checked, failure]
    assert evidence.summarize([other, original]) == [failure, checked]


def test_unresolvable_output_keeps_other_trials(original, tmp_path, monkeypatch):
    unavailable = tmp_path / "unavailable"
    resolve = type(unavailable).resolve

    def resolve_output(path, *args, **kwargs):
        if path == unavailable:
            raise OSError("SYNTHETIC_PRIVATE_PATH")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(unavailable), "resolve", resolve_output)
    failed, checked = evidence.summarize([unavailable, original])
    assert failed["reason"] == "unreadable_run" and not failed["formal"]
    assert "SYNTHETIC_PRIVATE_PATH" not in json.dumps(failed)
    assert checked["trial_checks_passed"]
