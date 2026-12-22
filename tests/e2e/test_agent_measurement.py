import json
import os
import subprocess
import sys
import time
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess

import agent_measurement
import pytest
import test_agent_optimization as omni
from agent_measurement import _measurement_args
from test_agent_optimization import _turn_summary

from inferrsi.apps.cli.arguments import parser
from inferrsi.harness import manager
from inferrsi.harness.executor import candidates
from tests.harness.test_sequential_project import one_shot as one_shot


@pytest.mark.parametrize(("outcome", "verdict"), [
    ("pass", "PASS"), ("below_threshold", "FAIL"), ("skipped", "INCONCLUSIVE"),
    ("wrong_source", "INCONCLUSIVE"), ("missing_score", "INCONCLUSIVE"),
    ("wrong_reference", "INCONCLUSIVE"), ("timeout", "INCONCLUSIVE"),
    ("false_pass", "INCONCLUSIVE"),
])
def test_hunyuan_final_accuracy(tmp_path, monkeypatch, outcome, verdict):
    config = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    campaign = tmp_path / "campaign"
    frozen = campaign / "frozen/protocol/upstream-omni"
    (frozen / "tests").mkdir(parents=True)
    (frozen / "benchmarks/accuracy").mkdir(parents=True)
    (frozen / "benchmarks/accuracy/common.py").touch()
    (frozen / "pyproject.toml").touch()
    snapshot = campaign / "selected"
    (snapshot / "vllm_omni").mkdir(parents=True)
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    monkeypatch.setenv("YIBU_API_KEY", "private-test-value")

    def run(argv, *, cwd, env, stdout, **kwargs):
        test = "test_hunyuan_image3_dit_tp4_it2i_online"
        assert "tests/e2e/accuracy/test_hunyuan_image3.py::" + test in argv
        assert "YIBU_API_KEY" not in env and env["HUNYUAN_IMAGE3_MODEL"] == "weights"
        assert (cwd / "benchmarks/accuracy/common.py").is_file()
        assert env["INFERRSI_OMNI_SOURCE"] == str(snapshot.resolve())
        stdout.write(b"private-test-value: accuracy\n")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        junit = Path(argv[argv.index("--junitxml") + 1])
        tag = {"skipped": "<skipped/>", "below_threshold": "<failure/>"}.get(outcome, "")
        junit.write_text(f'<testsuite><testcase name="{test}[server]">{tag}</testcase></testsuite>')
        results = Path(env["ACC_BENCH_RESULT_DIR"])
        source = "baseline" if outcome == "wrong_source" else str(snapshot.resolve())
        (results / "service-source-1.json").write_text(json.dumps({"snapshot": source}))
        receipt = {
            "model_id": config["model"]["repo_id"], "dataset": "image_similarity",
            "label": "dit_tp4_it2i_online", "device_profile": "default",
            "quantization": "disabled", "reference": "hunyuan_image3_dit_distill_it2i_ref_npu.png",
            "ssim": 0.1 if outcome in ("below_threshold", "false_pass") else 1.0, "psnr": "inf",
            "baseline": {"default": {"ssim": 0.95, "psnr": 29.0}},
        }
        if outcome == "wrong_reference":
            receipt["reference"] = "other.png"
        if outcome == "missing_score":
            del receipt["ssim"]
        (results / "result_acc_fixture.json").write_text(json.dumps(receipt))
        return CompletedProcess(argv, int(outcome == "below_threshold"))

    monkeypatch.setattr(subprocess, "run", run)
    artifact = tmp_path / "accuracy.json"
    report = {
        "selected_candidate": {"kind": "candidate", "verified": True, "path": snapshot.name},
        "final": {"binding": {"verified": True}},
        "acceptance": {"verdict": "FAIL"},
    }
    actual = omni._final_accuracy(
        config, report, campaign, {"INFERRSI_E2E_MODEL_SNAPSHOT": "weights"},
        tmp_path / "work", artifact, time.monotonic() + 60,
    )
    saved = json.loads(artifact.read_bytes())
    assert actual == saved["verdict"] == verdict
    if verdict == "PASS":
        assert saved["metrics"] == {"ssim": 1.0, "psnr": "inf"}
    else:
        assert "private-test-value" not in (tmp_path / saved["server_log"]).read_text()


def test_resume_after_candidate_device_error_keeps_parent_and_round_budget(one_shot, tmp_path):
    c = one_shot
    evaluator = tmp_path / "protocol/evaluate.py"
    evaluator.write_text(evaluator.read_text().replace("if mode == 'short':", """
if mode == 'measure' and data['name'] == 'broken':
    log = Path(result).parent / 'test_t2i' / 'pytest.log'
    log.parent.mkdir()
    log.write_text('RuntimeError: Expected all tensors to be on the same device')
    sys.exit(1)
if mode == 'short':"""))
    c.start(rounds=4)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("retained", 12)
    repo = tmp_path / "source"
    engine = repo / "engine.json"
    retained = engine.read_bytes()
    c.diagnose()
    c.submit("broken", 14)
    cli = [sys.executable, "-m", "inferrsi"]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    status = agent_measurement._session_status(cli, c.root, repo, env, time.monotonic() + 60, 60)
    assert status["state"] == "blocked"
    assert "Restore" in agent_measurement._resume_error(status, c.root, repo)
    engine.write_bytes(retained)
    assert agent_measurement._resume_error(status, c.root, repo) is None
    for guard in ("pending", "cleanup_unconfirmed", "reference_block_reason", "read_only"):
        assert agent_measurement._resume_error({**status, guard: True}, c.root, repo)
    args = _measurement_args({"action": "resume", "reason": "Reverted device mismatch"}, repo)
    subprocess.run([*cli, "session", "resume", "--directory", str(c.root), *args],
                   cwd=repo, env=env, check=True, timeout=60)
    assert agent_measurement._unchanged_candidate(c.root, repo)
    c.diagnose()
    result = c.submit("different", 15)
    assert result["latest_observation"]["round_number"] == 3
    parent = result["latest_observation"]["parent"]
    assert parent["candidate_id"] == "candidate-001"
    assert parent["sha256"] == status["comparison_parent"]["sha256"]
    assert result["round_limit"] == 4


@pytest.mark.parametrize("code, output", [(2, "{}"), (2, "invalid"), (1, '{"state":"blocked"}')])
def test_status_preserves_unexpected_errors(monkeypatch, tmp_path, code, output):
    monkeypatch.setattr(agent_measurement.subprocess, "run",
                        lambda *a, **kw: CompletedProcess(a, code, output, "failure"))
    with pytest.raises(CalledProcessError):
        agent_measurement._session_status(["cli"], tmp_path, tmp_path, {}, time.monotonic() + 5, 5)


def test_only_one_recovery_turn_for_same_failed_attempt(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt"
    prompt.write_text("Optimize")
    turns = []
    status = {
        "state": "blocked", "blocked_action": "investigate_then_explicit_retry_or_resume",
        "round_limit": 4, "allocated_rounds": 2, "completed_rounds": 1,
        "comparison_parent": {"kind": "candidate"}, "latest_observation": {},
    }
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: status)
    monkeypatch.setattr(agent_measurement, "_recoverable_attempt", lambda *args: "attempt-2")

    def turn(command, path, *args):
        turns.append(path.read_text())
        return 0

    monkeypatch.setattr(agent_measurement, "_run_agent_turn", turn)
    summary, _ = agent_measurement.run_agent(
        ["agent"], prompt, tmp_path / "agent.log", tmp_path, {}, {}, 60,
        ["inferrsi"], tmp_path / "campaign",
    )
    assert len(turns) == 2
    assert "attempt-2" in turns[1] and "2 round slots remain" in turns[1]
    assert "session blocked" in summary


def test_profile_cache_requires_same_round_reference_and_source(tmp_path, monkeypatch):
    state = {"rounds": [], "reference_epoch": 0, "comparison_parent": {"sha256": "original"}}
    monkeypatch.setattr(manager, "read_session_records", lambda _: ({}, state, {}))
    cache, calls = {}, []

    def collect(evidence_id, remaining):
        calls.append(evidence_id)
        return {"snapshot_sha256": state["comparison_parent"]["sha256"], "evidence_id": evidence_id}

    def request():
        return agent_measurement._profile_for_round(tmp_path, cache, collect, 60)["evidence_id"]

    first = request()
    assert request() == first
    state["rounds"].append({"selected": False})
    second = request()
    state["reference_epoch"] += 1
    third = request()
    state["comparison_parent"]["sha256"] = "new"
    fourth = request()
    assert calls == [first, second, third, fourth]
    assert len(set(calls)) == 4
    state["comparison_parent"] = None
    assert agent_measurement._profile_key(tmp_path) is None
    assert agent_measurement._profile_for_round(tmp_path, cache, collect, 60) is None
    assert not cache and len(calls) == 4


def test_agent_restart_preserves_redacted_diagnoses_without_tool_output(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize", encoding="utf-8")
    prompts = []

    def turn(command, path, output, *args):
        prompts.append(path.read_text(encoding="utf-8"))
        output.write(b'{"type":"item.completed","item":{"type":"command_execution",'
                     b'"text":"untrusted-output"}}\n')
        output.write(b'{"type":"item.completed","item":{"type":"agent_message",'
                     b'"text":"ruled out layout change private-marker"}}\n')
        return 0

    monkeypatch.setattr(agent_measurement, "_run_agent_turn", turn)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": False, "no_candidate_selected": True, "remaining_search_seconds": 30,
        "round_limit": 4, "allocated_rounds": 0, "completed_rounds": 0,
        "latest_observation": None, "summary": None, "next_action": "round",
    })
    agent_measurement.run_agent(
        ["agent"], prompt, tmp_path / "agent.log", tmp_path, {}, {}, 60,
        ["inferrsi"], tmp_path / "campaign", summarize_turn=_turn_summary,
        private_values=["private-marker"],
    )
    assert len(prompts) == 3
    assert prompts[2].count("ruled out layout change") == 2
    assert "private-marker" not in prompts[2] and "untrusted-output" not in prompts[2]


def test_round_uses_the_checkout_selected_by_pytest(tmp_path):
    project = tmp_path / "vllm-omni checkout"
    request = {"action": "round", "hypothesis": "Remove a copy", "candidate": "/other/checkout"}
    args = parser().parse_args([
        "session", "round", "--directory", str(tmp_path / "campaign"),
        *_measurement_args(request, project),
    ])
    assert args.candidate == project
    assert args.hypothesis == request["hypothesis"]


def test_final_passes_the_search_stop_reason(tmp_path):
    request = {"action": "final", "reason": "The candidate passed the round gate"}
    args = parser().parse_args([
        "session", "final", "--directory", str(tmp_path / "campaign"),
        *_measurement_args(request, tmp_path),
    ])
    assert args.reason == request["reason"]


@pytest.mark.parametrize("request_data", [
    {"action": "round", "hypothesis": " "},
    {"action": "resume", "reason": " "},
    {"action": "final"},
    {"action": "final", "reason": " "},
])
def test_relay_rejects_missing_measurement_declarations(tmp_path, request_data):
    with pytest.raises(ValueError, match="missing declaration"):
        _measurement_args(request_data, tmp_path)


def test_round_budget_exhaustion_logs_retained_baseline(tmp_path, monkeypatch, capsys):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize the project", encoding="utf-8")
    monkeypatch.setattr(agent_measurement, "_run_agent_turn", lambda *args: 0)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": True, "no_candidate_selected": True,
        "round_limit": 4, "allocated_rounds": 4, "completed_rounds": 4,
        "best": {"kind": "baseline"},
    })
    summary, initiators = agent_measurement.run_agent(
        ["agent"], prompt, tmp_path / "agent.log", tmp_path,
        {}, {}, 60, ["inferrsi"], tmp_path / "campaign",
    )
    assert "round budget exhausted" in summary
    assert "4 completed, 4/4 allocated" in summary
    assert "Selected code: baseline" in summary
    assert initiators == {}
    assert summary in capsys.readouterr().out


def test_final_retest_provenance_retains_original_initiator(tmp_path, monkeypatch):
    initiators = {}
    attempts = [{"kind": "final", "attempt_id": "first"}]
    monkeypatch.setattr(manager, "read_session_records",
                        lambda _: ({}, {"attempts": attempts}, {}))
    agent_measurement._record_final_initiator(initiators, tmp_path, "agent")
    attempts.append({"kind": "final", "attempt_id": "second"})
    agent_measurement._record_final_initiator(initiators, tmp_path, "pytest_fallback")
    assert initiators == {"first": "agent", "second": "pytest_fallback"}


@pytest.mark.parametrize("exit_code", [0, 2])
def test_run_agent_binds_pytest_fallback_to_final_attempt(
    tmp_path, monkeypatch, capsys, exit_code,
):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize the project", encoding="utf-8")
    monkeypatch.setattr(agent_measurement, "_run_agent_turn", lambda *args: 0)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": True, "no_candidate_selected": False,
        "round_limit": 4, "allocated_rounds": 1,
    })
    calls = []

    def finalize(command, **kwargs):
        calls.append(command)
        return CompletedProcess(command, exit_code, "warning: non-JSON output\n", "diagnostic\n")

    monkeypatch.setattr(agent_measurement.subprocess, "run", finalize)
    attempts = [{"kind": "final", "attempt_id": "verified"}] if not exit_code else []
    monkeypatch.setattr(manager, "read_session_records",
                        lambda _: ({}, {"attempts": attempts}, {}))
    args = (
        ["agent"], prompt, tmp_path / "agent.log", tmp_path,
        {}, {}, 60, ["inferrsi"], tmp_path / "campaign",
    )
    if exit_code:
        with pytest.raises(CalledProcessError) as error:
            agent_measurement.run_agent(*args)
        assert error.value.returncode == exit_code
        assert "Pytest fallback final retest failed." in capsys.readouterr().out
    else:
        summary, initiators = agent_measurement.run_agent(*args)
        assert summary is None
        assert initiators == {"verified": "pytest_fallback"}
    assert calls[0][:3] == ["inferrsi", "session", "final"]


@pytest.mark.parametrize("parent_kind", ["baseline", "candidate"])
def test_nightly_rejects_unchanged_source_in_frozen_scope(tmp_path, monkeypatch, parent_kind):
    engine = tmp_path / "engine.py"
    engine.write_text("version = 1", encoding="utf-8")
    includes = ["engine.py"]
    parent = {"kind": parent_kind, "sha256": candidates.identity(tmp_path, includes)}
    monkeypatch.setattr(
        manager, "read_session_records",
        lambda _: ({"candidate_includes": includes}, {"comparison_parent": parent}, {}),
    )
    (tmp_path / "notes.txt").write_text("Outside frozen scope", encoding="utf-8")
    assert agent_measurement._unchanged_candidate(tmp_path / "campaign", tmp_path)

    engine.write_text("version = 2", encoding="utf-8")
    assert not agent_measurement._unchanged_candidate(tmp_path / "campaign", tmp_path)
