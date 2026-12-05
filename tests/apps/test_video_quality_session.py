"""The existing session runs the frozen video protocol, including independent final."""

import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark.artifacts import write_json
from inferrsi.harness.manager import read_session_records
from tests.benchmark import test_vbench_fixed_target as fixtures
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args

quality_fixture = fixtures.quality_fixture


def start(quality_fixture, capsys):
    protocol, baseline, _, _, _ = quality_fixture
    root = protocol.parent / "session"
    task = protocol.parent / "task.md"
    task.write_text("Synthetic task: fixed target, relative quality and request latency.")
    quality = ('"{python}" "{protocol}/quality.py" --candidate "{candidate}" '
               '--baseline "{baseline}" --cache "{session}/quality-cache" '
               '--phase "{evaluation_phase}" --attempt "{attempt_dir}" --side "{side}" '
               '--result "{result}"')
    arguments = ["session", "start", "project", "--directory", str(root), "--repo", str(baseline),
                 "--include", "config.json", "--protocol", str(protocol),
                 "--instructions", str(task), "--comparison", "abba",
                 "--measure-command", '"{python}" "{protocol}/adapter/measure.py" '
                 '"{candidate}" "{result}"', "--quality-command", quality,
                 "--quality-order", "after_performance", "--metric-key", "metric",
                 "--metric-unit", "synthetic-ms", "--direction", "minimize",
                 "--quality-key", "quality_passed", "--quality-benchmark", "vbench-fixed-target-v1",
                 "--scope", "synthetic complete request", "--repetitions", "2", "--warmups", "0",
                 "--min-improvement-pct", "1", "--rounds", "3", "--max-minutes", "5",
                 "--evaluation-timeout-seconds", "60", "--knowledge", "off"]
    assert main(approved_start(arguments)) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    return root


def submit(root, candidate, capsys):
    assert main(["session", "round", "--directory", str(root), "--candidate", str(candidate),
                 "--hypothesis", "Synthetic performance and quality controls"]) == 0
    return json.loads(capsys.readouterr().out)["latest_observation"]


def test_slow_candidate_skips_all_quality_workers(quality_fixture, capsys):
    root = start(quality_fixture, capsys)
    candidate = quality_fixture[2]
    write_json(candidate / "config.json", {"quality": 1, "latency": 11})
    observation = submit(root, candidate, capsys)
    assert observation["assessment"]["verdict"] == "FAIL"
    assert observation["assessment"]["reason"] == "performance_gate_not_met"
    assert observation["assessment"]["quality_status"] == "not_performed"
    assert observation["assessment"]["quality_passed"] is None
    assert not (root / "quality-cache").exists()
    assert all(step["id"].startswith("measurement") for step in observation["execution"]["steps"])
    _, state, summary = read_session_records(root)
    assert state["rounds"][0]["assessment"]["verdict"] == "FAIL"
    assert summary["completed_rounds"] == 1
    # A skip marker alone cannot authorize missing quality after passing performance.
    from inferrsi.harness.evaluator.project import assess_project

    directory = root / observation["path"]
    plan = json.loads((root / "plan.json").read_text())
    for step in observation["execution"]["steps"]:
        if step["id"].endswith("candidate"):
            write_json(directory / "execution" / step["id"] / "result.json", {"metric": 5})
    reassessed = assess_project(directory, plan["evaluation_settings"], observation["execution"])
    assert reassessed["verdict"] == "INCONCLUSIVE"
    assert reassessed["reason"] == "quality_skipped_without_failed_performance"


def test_quality_skip_does_not_block_next_round(quality_fixture, capsys):
    root = start(quality_fixture, capsys)
    candidate = quality_fixture[2]
    write_json(candidate / "config.json", {"quality": 1, "latency": 11})
    assert submit(root, candidate, capsys)["assessment"]["verdict"] == "FAIL"
    write_json(candidate / "config.json", {"quality": 0.995, "latency": 5})
    assert submit(root, candidate, capsys)["assessment"]["verdict"] == "PASS"
    _, state, summary = read_session_records(root)
    assert len(state["rounds"]) == 2 and summary["completed_rounds"] == 2


def test_full_quality_and_final_use_distinct_candidate_execution(quality_fixture, capsys):
    root = start(quality_fixture, capsys)
    candidate = quality_fixture[2]
    write_json(candidate / "config.json", {"quality": 0.995, "latency": 5})
    search = submit(root, candidate, capsys)
    assert search["assessment"]["verdict"] == "PASS"
    steps = search["execution"]["steps"]
    assert steps[0]["id"].startswith("measurement") and steps[-1]["id"] == "quality-candidate"
    search_result = root / search["path"] / "execution/quality-candidate/result.json"
    search_quality = json.loads(search_result.read_text())
    assert search_quality["completed"] == {"videos": 2, "dimensions": 16}
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "Synthetic search is complete"]) == 0
    capsys.readouterr()
    _, state, _ = read_session_records(root)
    assert state["final"]["assessment"]["verdict"] == "PASS"
    final_result = root / state["final"]["path"] / "execution/quality-candidate/result.json"
    final_quality = json.loads(final_result.read_text())
    assert final_quality["candidate_identity"]["phase"] == "final"
    assert final_quality["candidate_identity"] != search_quality["candidate_identity"]
    assert final_quality["baseline_evidence"] == search_quality["baseline_evidence"]
    assert final_quality["candidate_evidence"] != search_quality["candidate_evidence"]
    # The enclosing session verifies the raw quality evidence on subsequent reads.
    media = next((root / state["final"]["path"] / "execution/quality-candidate/"
                  "candidate-evidence/media").rglob("*.mp4"))
    media.chmod(0o644)
    media.write_bytes(b"changed retained video")
    with pytest.raises(ValueError, match="Retained task evidence changed"):
        read_session_records(root)


def test_fast_but_bad_quality_is_rejected(quality_fixture, capsys):
    root = start(quality_fixture, capsys)
    candidate = quality_fixture[2]
    write_json(candidate / "config.json", {"quality": 0.9, "latency": 5})
    observation = submit(root, candidate, capsys)
    assert observation["assessment"]["verdict"] == "FAIL"
    quality = json.loads((root / observation["path"] / "execution/quality-candidate/result.json"
                         ).read_text())
    assert quality["verdict"] == "FAIL" and quality["relative_loss_pct"] == pytest.approx(10)
