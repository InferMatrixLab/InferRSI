import json
import os
import shlex
import subprocess
import time
from contextlib import nullcontext

import pytest
import test_benchmark_optimization as driver

from inferrsi.apps.cli.arguments import parser


def test_h3_arm_requires_a_shared_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected measurement"))
    with pytest.raises(ValueError, match="H3_REFERENCE"):
        driver.prepare(driver.H3, tmp_path, {}, {}, tmp_path)
    assert not (tmp_path / "reference").exists()


@pytest.mark.parametrize("stop", [None, "inconclusive", "pending", "signal", "missing"])
def test_h3_arms_use_identical_evidence_and_stop_safely(tmp_path, monkeypatch, stop):
    repo = tmp_path / "repo"
    repo.mkdir()
    model, reference = tmp_path / "model root", tmp_path / "shared reference"
    (model / "FL2VA").mkdir(parents=True)
    reference.mkdir()
    baseline = {"e2e": {"8step": 10, "50step": 50}}
    (reference / "reference.json").write_text(json.dumps({**baseline, "host": "private-host"}))
    base = tmp_path / "base.py"
    base.write_text("''")
    cli = parser()
    environment = {
        "HOME": str(tmp_path), "BENCHMARK_TASK": driver.H3, "H3_REPO": str(repo),
        "H3_EFFORT": "high",
        "H3_MODEL": str(model), "H3_REFERENCE": str(reference),
        "INFERRSI_CODEX_MODEL": "test", "INFERRSI_CODEX_BASE_URL": "http://localhost",
        "YIBU_API_KEY": "test-only", "H3_TARGET_SPEEDUP": "1.2", "OPENAI_API_KEY": "unused",
    }
    monkeypatch.setattr(os, "environ", environment)
    scenarios = {"8step": {"baseline_s": 10, "median_s": 8, "samples_s": [9, 8, 7],
                           "ratio": .8, "over_cap": .8},
                 "50step": {"baseline_s": 50, "median_s": 45, "samples_s": [44, 45, 46],
                            "ratio": .9, "over_cap": .9}}
    speedup = ((10 / 8) * (50 / 45)) ** .5
    result = {"status": "completed", "eligible": True, "speedup": speedup, "score": speedup,
              "target_speedup": 1.2, "gate_ratio": .9, "candidate_sha256": "a" * 64,
              "evidence_files": {"measurement/result.json": "b" * 64},
              "quality_passed": True, "verdict": "FAIL", "target_met": False,
              "reason": "target_not_reached", "scenarios": scenarios}
    measurements = []

    def execute(argv, **kwargs):
        assert not {"INFERRSI_CODEX_BASE_URL", "INFERRSI_CODEX_MODEL", "YIBU_API_KEY",
                    "OPENAI_API_KEY"} & os.environ.keys()
        if argv[0] == "git":
            if "status" in argv:
                return subprocess.CompletedProcess(argv, 0, b"")
            revision = driver.registry.describe_task(driver.H3)["manifest"]["revision"]
            value = str(repo) if "--show-toplevel" in argv else revision
            return subprocess.CompletedProcess(argv, 0, value)
        args = argv[3:]
        options = cli.parse_args(args)
        action = args[1] if args[0] == "session" else args[0]
        calls.append(action)
        if action == "find":
            assert mode == "rsi"
            return subprocess.CompletedProcess(argv, 0, b'{"items":[]}')
        if action == "start":
            assert options.knowledge == ("on" if mode == "rsi" else "off")
            assert options.rounds == 2 and options.max_minutes == 420
            assert options.evaluation_timeout_seconds == options.final_reserve_seconds == 4800
            args = shlex.split(options.evaluation_args)
            assert args[args.index("--reference") + 1] == str(reference)
            assert args[args.index("--tier") + 1] == "strict"
            assert args[args.index("--target-speedup") + 1] == "1.2"
        elif action == "diagnose":
            raw = options.evidence.read_bytes()
            assert raw in prompts[-1] and b"private" not in raw
            assert json.loads(raw)["baseline"] == baseline
            evidence.append(raw)
        elif action == "round":
            assert kwargs["timeout"] <= 420 * 60 - 4800
            assert options.knowledge_abstain is (mode == "rsi")
            assert options.knowledge_ref is None
            if state["completed_rounds"] and stop == "pending":
                state["pending"] = {"kind": "round"}
                raise subprocess.TimeoutExpired(argv, 1)
            state["completed_rounds"] += 1
            state["best"] = {"kind": "candidate", "path": str(candidate)}
            assessment = result
            if state["completed_rounds"] == 2 and stop == "inconclusive":
                assessment = {"status": "interrupted", "verdict": "INCONCLUSIVE", "score": None}
            outcome = "adopted" if assessment is result else "interrupted"
            state["latest_observation"] = {
                "execution": "private-path", "assessment": assessment,
                "candidate_sha256": "a" * 64, "selection": {"outcome": outcome},
            }
            if state["completed_rounds"] == 2 and stop == "missing":
                del state["pending"]
        elif action == "final":
            state["state"] = "completed"
        elif action == "export":
            delivery = options.output
            delivery.mkdir()
            (delivery / "campaign-result.json").write_text(json.dumps({
                "benchmark_metrics": {}, "outcome": {"kind": "undetermined"},
            }))
        else:
            assert action == "status"
        return subprocess.CompletedProcess(argv, 0, json.dumps(state))

    def profile(task, args, snapshot, number, artifact, deadline):
        if number == 2:
            raise driver.KernelTimingError("Missing rank")
        return {"evidence_id": "r1", "kernels": [{"name": "MatMul", "total_us": 2}]}

    def ask(root, cwd, prompt, fields, command, env, deadline, **kwargs):
        assert cwd == repo and kwargs["scope"] == "vllm_omni/"
        assert 'model_reasoning_effort="high"' in command and env["YIBU_API_KEY"] == "test-only"
        assert "OPENAI_API_KEY" not in env and 0 < deadline - time.monotonic() <= 1800
        n = state["completed_rounds"] + 1
        if "bottleneck" in fields:
            prompts.append(prompt.encode())
            assert ("query" in fields) == (mode == "rsi")
            if n == 2:
                assert kwargs["evidence_id"] is None
                if stop == "signal":
                    raise subprocess.CalledProcessError(143, command)
            deadlines.append(deadline)
            return {"bottleneck": "analysis", "query": "cost"}
        assert deadlines[-1] == deadline and evidence[-1] in prompt.encode()
        reply = {"source": repr(f"patch {n}"), "hypothesis": "reduce cost", "strategy": "fuse"}
        if "knowledge_refs" in fields:
            assert "Session receipts available to cite:" in prompt
            reply["knowledge_refs"] = []
        return reply

    monkeypatch.setattr(driver, "_check_sandbox", lambda *args: None)
    monkeypatch.setattr(driver, "profile_retained", profile)
    monkeypatch.setattr(driver, "ask", ask)
    # Identical search observations need not reproduce in the independent final.
    tie = {**result, "eligible": False, "speedup": 1.0, "score": 1.0, "gate_ratio": 1.0,
           "scenarios": {name: {"baseline_s": seconds, "median_s": seconds,
                                "samples_s": [seconds] * 3, "ratio": 1.0, "over_cap": 1.0}
                         for name, seconds in baseline["e2e"].items()}}
    monkeypatch.setattr(driver, "read_session_records",
                        lambda _: ({}, {"final": {"assessment": final}}, {}))
    monkeypatch.setattr(subprocess, "run", execute)
    for mode, final, expected in (("direct", result, "target_not_reached"),
                                  ("rsi", tie, "no_improvement")):
        run = tmp_path / mode
        environment.update(BENCHMARK_MODE=mode, H3_RUN_DIR=str(run))
        candidate = tmp_path / f"{mode}.py"
        calls, deadlines, evidence, prompts = [], [], [], []
        state = {"task_instructions": str(base), "working_candidate": str(candidate),
                 "round_limit": 2, "completed_rounds": 0, "state": "active", "pending": None,
                 "can_finalize": True, "best": {"kind": "baseline", "path": str(base)}}
        error = subprocess.CalledProcessError if stop == "signal" else RuntimeError
        with pytest.raises(error) if stop else nullcontext():
            driver.test_benchmark_optimization()
        measurements.append(evidence)
        path, = (run / "artifacts").glob("*optimization-metrics.json")
        report = json.loads(path.read_bytes())
        assert report["profiles"] == ["r1", None] and report["isolation"] == "unknown"
        assert report["requested_effort"] == "high" and environment["OPENAI_API_KEY"] == "unused"
        attempt = report["attempts"][0]
        assert attempt["selected"] and attempt["profile_id"] == "r1"
        assert attempt["candidate_sha256"] == "a" * 64
        sample, = attempt["measurements"]
        assert sample["receipt_sha256"] == "b" * 64
        metrics = sample["benchmark_metrics"]
        assert metrics == {k: v for k, v in result.items()
                           if k not in ("status", "reason", "evidence_files")}
        if stop != "signal":
            second = json.loads(evidence[1])
            assert second["profile"] is None
            assert second["history"][0]["result"] == {
                **metrics, "selection": "adopted", "status": "completed",
                "reason": "target_not_reached",
            }
        assert calls.count("round") == (1 if stop == "signal" else 2)
        assert calls.count("final") == (stop is None) and "recover" not in calls
        assert report["status"] == ("INCONCLUSIVE" if stop else expected)
        if stop in ("pending", "missing"):
            assert report["pending"] is (True if stop == "pending" else None)
            assert "export" not in calls
        if stop == "inconclusive":
            assert report["rounds"] == 2 and report["stop_reason"] == "round_inconclusive"
            assert report["attempts"][1]["measurements"] == [] and "final" not in report
        with pytest.raises(FileExistsError):
            driver.test_benchmark_optimization()
        assert calls.count("start") == 1 and report == json.loads(path.read_bytes())
    assert measurements[0] == measurements[1]
