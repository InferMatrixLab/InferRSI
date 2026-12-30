"""The shared driver lets the proposer select session receipts explicitly."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import optimization_artifacts
import pytest
import test_benchmark_optimization as driver

LOCAL = "knowledge/delivered_context-0123456789abcdef0123456789abcdef.json#item-a"
EARLIER = "knowledge/delivered_context-fedcba9876543210fedcba9876543210.json#item-b"


def test_selection_must_come_from_offered_receipts():
    offered = [(LOCAL, "item"), (EARLIER, "earlier")]
    assert driver.selected_receipts({"knowledge_refs": [LOCAL]}, offered) == [LOCAL]
    assert driver.selected_receipts({"knowledge_refs": []}, offered) == []
    for reply in ({"knowledge_refs": ["knowledge/other.json"]},
                  {"knowledge_refs": [LOCAL, LOCAL]},
                  {"knowledge_refs": [None]},
                  {"knowledge_refs": LOCAL},
                  {}):
        with pytest.raises(ValueError):
            driver.selected_receipts(reply, offered)
    assert driver.knowledge_arguments([LOCAL, EARLIER]) == [
        "--knowledge-ref", LOCAL, "--knowledge-ref", EARLIER]
    assert driver.knowledge_arguments([]) == ["--no-knowledge-ref"]


def run_arm(tmp_path, monkeypatch, mode, *, selection, offered, hit=True):
    root = tmp_path / f"{mode}-{len(list(tmp_path.iterdir()))}"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "vllm_ascend").mkdir()
    (root / "vllm_ascend" / "model.py").write_text("fused = False\n")
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "vllm_ascend/model.py"],
                   cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "base"], cwd=root, check=True)
    baseline = root / "base.py"
    baseline.write_text("''")
    candidate = root / "candidate.py"
    commands, prompts, receipts = [], [], []
    real_run = subprocess.run

    def run(argv, **kwargs):
        if argv[3:5] == ["session", "final"]:
            return SimpleNamespace(returncode=0, stdout=b'{"state":"completed"}',
                                   check_returncode=lambda: None)
        if argv[0] != "codex":
            return real_run(argv, **kwargs)
        prompt = kwargs["input"].decode()
        if "read-only" in argv:
            reply = {"bottleneck": "r1 MatMul 123 us", "query": "idea"}
        else:
            prompts.append(prompt)
            source = kwargs["cwd"] / "vllm_ascend"
            (source / "model.py").write_text("fused = True\n")
            reply = {"hypothesis": "fewer launches", "strategy": "fuse"}
            if mode == "rsi":
                reply["knowledge_refs"] = list(selection)
        Path(argv[-2]).write_text(json.dumps(reply))
        return SimpleNamespace(returncode=0)

    def execute(argv, **kwargs):
        command = argv[3:]
        action = command[1] if command[0] == "session" else command[0]
        if action == "start":
            return json.dumps({"state": "active", "task_instructions": str(baseline),
                               "round_limit": 1, "completed_rounds": 0,
                               "working_candidate": str(candidate),
                               "best": {"kind": "baseline", "path": str(baseline)}})
        if action == "find":
            assert mode == "rsi"
            return json.dumps({"items": [{"read_args": ["read", "hit"]}] if hit else []})
        if action == "read":
            return json.dumps({"reference": {"path": LOCAL.split("#")[0]},
                               "content": "guidance"})
        if action == "round":
            commands.append(command)
            return "{}"
        return "{}"

    def receipts_for(session):
        receipts.append(session)
        return list(offered)

    monkeypatch.setenv("INFERRSI_CODEX_MODEL", "test")
    monkeypatch.setenv("INFERRSI_CODEX_BASE_URL", "http://localhost")
    monkeypatch.setenv("YIBU_API_KEY", "test")
    monkeypatch.setenv("QWEN4_TTFT_REPO", str(root))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", execute)
    monkeypatch.setattr(driver, "session_receipts", receipts_for)
    monkeypatch.setattr(driver, "_check_sandbox", lambda *args: None)
    monkeypatch.setattr(driver, "prepare", lambda *args, **kwargs: ("--repo /src", "{}", root))
    monkeypatch.setattr(driver, "profile_retained", lambda *args, **kwargs: {
        "evidence_id": "r1", "kernels": [{"name": "MatMul", "total_us": 123}]})
    monkeypatch.setattr(driver, "_settle", lambda *args: {
        "can_finalize": False, "completed_rounds": 1,
        "latest_observation": {"assessment": {"verdict": "PASS", "status": "completed"}}})
    monkeypatch.setattr(driver, "read_session_records", lambda _: (
        {}, {"final": {"assessment": {"verdict": "PASS"}}}, {}))
    report = {}
    monkeypatch.setattr(driver, "_export_metrics",
                        lambda *args: report.update(outcome={"kind": "improved"}))
    with optimization_artifacts.record_metrics(root / "metrics.json", report) as stage:
        driver.search("qwen4-35b-ttft-npu", mode, root, report, stage,
                      str(root), root, "test_")
    return commands, prompts, receipts


def test_explicit_selection_abstention_and_no_hit(tmp_path, monkeypatch):
    commands, prompts, receipts = run_arm(
        tmp_path, monkeypatch, "rsi", selection=[EARLIER],
        offered=[(LOCAL, "round one"), (EARLIER, "round two")])
    command, = commands
    assert command[command.index("--knowledge-ref") + 1] == EARLIER
    assert "--no-knowledge-ref" not in command
    assert LOCAL in prompts[0] and EARLIER in prompts[0]
    assert receipts

    commands, _, _ = run_arm(
        tmp_path, monkeypatch, "rsi", selection=[],
        offered=[(LOCAL, "round one")], hit=False)
    command, = commands
    assert "--knowledge-ref" not in command and "--no-knowledge-ref" in command


def test_direct_mode_never_offers_receipts(tmp_path, monkeypatch):
    commands, prompts, receipts = run_arm(
        tmp_path, monkeypatch, "direct", selection=[], offered=[])
    command, = commands
    assert "--knowledge-ref" not in command and "--no-knowledge-ref" not in command
    assert not receipts and "Session receipts available" not in prompts[0]
