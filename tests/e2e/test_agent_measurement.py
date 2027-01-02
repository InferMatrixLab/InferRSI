import ast
import json
import os
import runpy
import shlex
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess

import agent_measurement
import benchmark_profile
import hunyuan_accuracy
import omni_accuracy
import optimization_artifacts
import pytest
import test_agent_optimization as omni
import test_benchmark_optimization as packaged
from agent_measurement import _measurement_args
from test_agent_optimization import _turn_summary
from test_benchmark_optimization import _settle, _validated_reply, ask

from inferrsi.apps.cli.arguments import parser
from inferrsi.benchmark.comparison import TOKEN_COVERAGE_RULE
from inferrsi.harness import manager
from inferrsi.harness.analyzer import diagnosis_draft
from inferrsi.harness.executor import candidates
from tests.harness.test_sequential_project import one_shot as one_shot


@pytest.mark.parametrize("verdict,kind,verified,expected", [
    ("FAIL", "candidate", True, "PASS"),
    ("PASS", "candidate", True, "PASS"),
    ("FAIL", "baseline", True, "INCONCLUSIVE"),
    ("FAIL", "candidate", False, "INCONCLUSIVE"),
    ("INCONCLUSIVE", "candidate", True, "INCONCLUSIVE"),
])
def test_accuracy_after_verified_retest(tmp_path, monkeypatch, verdict, kind, verified, expected):
    snapshot = tmp_path / "selected"
    snapshot.mkdir()
    report = {
        "selected_candidate": {"kind": kind, "verified": True, "path": snapshot.name},
        "final": {"binding": {"verified": verified}},
        "acceptance": {"verdict": verdict, "delivery_accepted": verdict == "PASS"},
    }
    calls = []

    def check(source, *args):
        calls.append(source)
        return "PASS"

    monkeypatch.setattr(omni, "check_turbo", check)
    result = omni._final_accuracy(
        {"final_accuracy": "turbo-t2i"}, report, tmp_path,
        {"INFERRSI_E2E_MODEL_SNAPSHOT": "model"}, tmp_path / "work",
        tmp_path / "accuracy.json", time.monotonic() + 60, nullcontext,
    )
    assert result == expected
    assert calls == ([snapshot.resolve()] if expected == "PASS" else [])
    assert report["acceptance"]["delivery_accepted"] == (verdict == "PASS")


@pytest.mark.parametrize("stale", [False, True])
def test_turbo_accuracy_leaves_output_creation_to_upstream(tmp_path, monkeypatch, stale):
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "revision").write_text("test")
    (tmp_path / "vllm_omni").mkdir()
    work = tmp_path / "work"
    output = work / "results"
    report = output / "accuracy/accuracy.json"
    artifact = tmp_path / "artifact.json"

    def write_report():
        report.parent.mkdir(parents=True)
        (report.parent / "native").mkdir()
        (report.parent / "native/server.log").write_text("unused")
        report.write_text(json.dumps({
            "case": "t2i", "model": "Qwen/Qwen-Image-2.1-Turbo",
            "accuracy_passed": True, "metrics": {"ssim": 1, "psnr_db": "inf"},
            "thresholds": {"ssim": 0.99, "psnr": 40},
        }))

    def run(argv, **kwargs):
        assert not stale and not output.exists()
        assert argv[-2:] == [str(output), "accuracy"]
        write_report()
        return CompletedProcess(argv, 0)

    if stale:
        write_report()
    monkeypatch.setattr(omni_accuracy, "run_measurement", run)
    result = omni.check_turbo(tmp_path, "model", work, artifact, 60, suite=suite)
    assert result == ("INCONCLUSIVE" if stale else "PASS")
    assert json.loads(artifact.read_bytes())["verdict"] == result
    assert not artifact.with_name("artifact-server.log").exists()


@pytest.mark.parametrize("failure", ["startup", "timeout", "quality", "missing", "symlink",
                                     "empty", "contradiction"])
def test_failed_accuracy_preserves_only_current_redacted_server_log(tmp_path, monkeypatch, failure):
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "revision").write_text("test")
    (tmp_path / "vllm_omni").mkdir()
    artifact = tmp_path / "task_20261218_step_accuracy.json"
    monkeypatch.setenv("HF_TOKEN", "fake-credential")

    def run(argv, **kwargs):
        assert "HF_TOKEN" not in kwargs["env"]
        root = Path(argv[-2]) / "accuracy"
        root.mkdir(parents=True)
        if failure == "symlink":
            (tmp_path / "server.log").write_text("not from this run")
            (root / "native").symlink_to(tmp_path, target_is_directory=True)
        elif failure != "missing":
            (root / "native").mkdir()
            (root / "native/server.log").write_text(
                "fake-credential /private/model\nRuntimeError: server failed\n"
            )
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 60)
        if failure in ("empty", "contradiction"):
            (root / "accuracy.json").write_text(json.dumps({
                "case": "t2i", "model": "Qwen/Qwen-Image-2.1-Turbo",
                "accuracy_passed": True, "metrics": {"ssim": 0.98, "psnr_db": 42},
                "thresholds": {} if failure == "empty" else {"ssim": 0.99, "psnr": 40},
            }))
            return CompletedProcess(argv, 0)
        if failure == "quality":
            (root / "accuracy.json").write_text(json.dumps({
                "case": "t2i", "model": "Qwen/Qwen-Image-2.1-Turbo",
                "accuracy_passed": False, "metrics": {"ssim": 0.98, "psnr_db": 42},
                "thresholds": {"ssim": 0.99, "psnr": 40},
            }))
        return CompletedProcess(argv, 1)

    monkeypatch.setattr(omni_accuracy, "run_measurement", run)
    verdict = omni.check_turbo(tmp_path, "model", tmp_path / "work", artifact, 60, suite=suite)
    result = json.loads(artifact.read_bytes())
    assert verdict == result["verdict"] == ("FAIL" if failure == "quality" else "INCONCLUSIVE")
    log = artifact.with_name("task_20261218_step_accuracy-server.log")
    if failure in ("missing", "symlink"):
        assert not log.exists() and result["server_log_error"] == "unavailable"
    else:
        assert result["server_log"] == log.name
        text = log.read_text()
        assert "RuntimeError: server failed" in text
        assert "fake-credential" not in text and "/private/model" not in text


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux Docker bind mount")
def test_handoff_only_transfers_regular_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = Path("buildkite-artifacts")
    output.mkdir(mode=0o700)
    usage = output / "agent-usage.json"
    usage.write_text("{}")
    usage.chmod(0o600)
    private = tmp_path / "private"
    private.write_text("not an artifact")
    (output / "link").symlink_to(private)
    os.link(private, output / "hardlink")
    handed = {}
    owner = tmp_path.stat()

    def handoff(fd, uid, gid):
        handed[os.fstat(fd).st_ino] = (uid, gid)

    monkeypatch.setattr(os, "fchown", handoff)
    monkeypatch.setattr(optimization_artifacts, "_artifact_owner", lambda _: owner)
    metrics = output / "metrics.json"
    with pytest.raises(RuntimeError, match="agent exited"), optimization_artifacts.record_metrics(
        metrics, {},
    ):
        raise RuntimeError("agent exited")
    assert handed == {
        p.stat().st_ino: (owner.st_uid, owner.st_gid) for p in (output, usage, metrics)
    }
    assert usage.stat().st_mode & 0o777 == 0o600


def test_handoff_failure_preserves_original_error(tmp_path, monkeypatch, capsys):
    def fail(*args):
        raise PermissionError(1, "private")

    monkeypatch.setattr(optimization_artifacts, "_artifact_owner", fail)
    with pytest.raises(RuntimeError, match="agent exited"), optimization_artifacts.record_metrics(
        tmp_path / "metrics.json", {},
    ):
        raise RuntimeError("agent exited")
    text = capsys.readouterr().out
    assert "ownership transfer failed (errno 1)" in text and "private" not in text


def test_codex_failure_only_reports_current_turn_category(tmp_path, monkeypatch, capsys):
    prompt = tmp_path / "prompt"
    prompt.write_text("test")
    errors = iter(["unexpected status 401: private", "stream disconnected", "unknown private"])

    def turn(command, prompt, output, *args):
        event = {"type": "turn.failed", "error": {"message": next(errors)}}
        output.write(json.dumps(event).encode() + b"\n")
        output.write(b'{"type":"item.completed","item":{"text":"HTTP 503 private"}}\n')
        return 1

    monkeypatch.setattr(agent_measurement, "_run_agent_turn", turn)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": False, "remaining_search_seconds": 30, "round_limit": 4,
        "allocated_rounds": 0, "completed_rounds": 0, "latest_observation": None,
        "summary": None, "next_action": "round",
    })
    with pytest.raises(CalledProcessError) as failure:
        agent_measurement.run_agent(
            ["codex", "private"], prompt, tmp_path / "log", tmp_path, {}, {}, 60,
            ["inferrsi"], tmp_path / "campaign",
        )
    text = capsys.readouterr().out
    assert text.count("provider HTTP 401") == 1 and "connection error" in text
    assert "unclassified failure" in text and "agent retries made no progress" in text
    assert "503" not in text and "private" not in text + str(failure.value)


def test_packaged_codex_failure_summary(tmp_path, monkeypatch, capsys):
    def fail(argv, **kwargs):
        kwargs["stdout"].write(b"ERROR: Permission denied /private/file\n")
        raise CalledProcessError(1, argv)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(CalledProcessError):
        ask(tmp_path, tmp_path, "test", ["query"], ["codex"], {}, time.monotonic() + 60)
    text = capsys.readouterr().out
    assert "permission denied" in text and "/private" not in text


def test_query_retry_keeps_deadline_and_redacts_log(tmp_path, monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(kwargs)
        kwargs["stdout"].write(b"test-secret\n")
        reply = {"bottleneck": "prefill", "query": "  " if len(calls) == 1 else "prefill tiling"}
        Path(argv[-2]).write_text(json.dumps(reply))

    monkeypatch.setattr(subprocess, "run", run)
    result = ask(tmp_path, tmp_path, "diagnose", ["bottleneck", "query"], ["codex"], {},
                 time.monotonic() + 60)
    assert result["query"] == "prefill tiling"
    assert len(calls) == 2
    assert b"non-blank string for query" in calls[1]["input"]
    assert 0 < calls[1]["timeout"] <= calls[0]["timeout"] <= 60
    output = tmp_path / "redacted.log"
    agent_measurement.save_redacted_log(tmp_path / "agent.jsonl", output,
                                        private_values=["test-secret"])
    assert "test-secret" not in output.read_text()
    assert "query" in output.read_text()


@pytest.mark.parametrize("fields", [["bottleneck"], ["bottleneck", "query"]])
def test_diagnosis_retries_before_submission(tmp_path, monkeypatch, fields):
    limit = "r1" + "算" * 4094
    answers = iter([limit + "x", "r1\ndiff --git a/x b/x", limit])
    calls = []

    def run(argv, **kwargs):
        calls.append(kwargs)
        schema = json.loads(Path(argv[argv.index("--output-schema") + 1]).read_bytes())
        assert schema["properties"]["bottleneck"]["maxLength"] == 4096
        reply = {"bottleneck": next(answers)}
        if "query" in fields:
            reply["query"] = "prefill tiling"
        Path(argv[-2]).write_text(json.dumps(reply))

    monkeypatch.setattr(subprocess, "run", run)
    result = ask(tmp_path, tmp_path, "diagnose", fields, ["codex"], {},
                 time.monotonic() + 60, evidence_id="r1")
    assert b"Shorten" in calls[1]["input"]
    assert b"without code blocks or patches" in calls[2]["input"]
    assert 0 < calls[2]["timeout"] <= calls[1]["timeout"] <= calls[0]["timeout"] <= 60
    evidence = tmp_path / "measurement.txt"
    evidence.write_text("r1 MatMul 12 us")
    assert diagnosis_draft(result["bottleneck"], evidence)["bottleneck"] == limit


@pytest.mark.skipif(os.name != "posix", reason="The relay requires POSIX file flags")
def test_omni_preflight_and_agent_use_same_staged_relay(tmp_path, monkeypatch):
    project = tmp_path / "project"
    campaign = tmp_path / "campaign"
    project.mkdir()
    campaign.mkdir()
    env = {"PATH": os.environ["PATH"], "YIBU_API_KEY": "test-only"}
    run = subprocess.run
    probes = []

    def sandbox(argv, **kwargs):
        assert argv[0] == "codex" and argv[-1] == "check"
        assert kwargs["cwd"] == project
        assert "YIBU_API_KEY" not in kwargs["env"]
        probes.append(argv)
        return run(argv[argv.index("--") + 1:], **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", sandbox)
        command, relay = omni._prepare_agent_relay(["codex", "exec", "-"], project, campaign, env)
    client = shlex.split(relay)
    assert probes == [[*command[:command.index("exec")], "sandbox", "--", *client, "check"]]
    assert Path(client[-2]).parent == Path(env["HOME"]) == tmp_path / "agent-home"
    assert not any((tmp_path / "agent-measurement").iterdir())

    monkeypatch.setattr(agent_measurement, "_profile_key", lambda *_: (0, 0, "retained"))
    monkeypatch.setattr(agent_measurement, "_unchanged_candidate", lambda *_: True)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *_: {"state": "completed"})
    prompt, log = tmp_path / "prompt", tmp_path / "agent.log"
    prompt.write_text("profile", encoding="utf-8")
    agent_measurement.run_agent(
        [*client, "profile"], prompt, log, project, {}, env, 15, [], campaign,
        profile=lambda eid, deadline: {"evidence_id": eid, "snapshot_sha256": "retained"},
    )
    response = json.loads(log.read_bytes())
    assert response["evidence_id"] and response["snapshot_sha256"] == "retained"


def test_omni_preflight_rejects_inaccessible_relay(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: CompletedProcess(
        a[0], 2, "", "Permission denied",
    ))
    with pytest.raises(RuntimeError, match="before baseline.*Permission denied"):
        omni._prepare_agent_relay(["codex", "exec", "-"], tmp_path, tmp_path / "campaign", {})


def test_publication_downloads_from_its_experiment():
    uploader = Path(__file__).resolve().parents[2] / ".buildkite/upload_pipeline.py"
    pipeline = runpy.run_path(str(uploader))["pipeline_for"]({})
    jobs = {job["key"]: job for group in pipeline["steps"] for job in group["steps"]}
    publishers = [job for key, job in jobs.items() if key.endswith("-publish")]
    assert publishers
    for job in publishers:
        experiment = job["env"]["EXPERIMENT_STEP"]
        assert experiment == job["depends_on"]
        task = jobs[experiment]["env"]["INFERRSI_TEST_AGENT_TASK"]
        assert job["env"]["INFERRSI_TEST_AGENT_TASK"] == task


def test_benchmark_jobs_share_omni_sandbox():
    uploader = Path(__file__).resolve().parents[2] / ".buildkite/upload_pipeline.py"
    pipeline = runpy.run_path(str(uploader))["pipeline_for"]({})
    jobs = [job for group in pipeline["steps"] for job in group["steps"]]

    def options(job):
        assert "agent_sandbox" not in job
        return next(config["security-opts"] for plugin in job["plugins"]
                    for name, config in plugin.items() if name.startswith("docker#"))

    expected = options(next(job for job in jobs if job["key"] == "qwen-image-agent-a2"))
    arms = [job for job in jobs if "BENCHMARK_MODE" in job.get("env", {})]
    assert expected and len(arms) == 8
    assert all(options(job) == expected for job in arms)


@pytest.fixture
def patch_repo(tmp_path):
    repo = tmp_path / "engine"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "engine").mkdir()
    (repo / "engine/file").write_bytes(b"original\n")
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "engine/file"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "base"], cwd=repo, check=True)
    return repo


def test_proposal_retries_in_fresh_workspace_and_retains_changes(tmp_path, monkeypatch, patch_repo):
    real_run = subprocess.run
    calls = []

    def run(argv, **kwargs):
        if argv[0] == "git":
            return real_run(argv, **kwargs)
        calls.append(kwargs)
        work = kwargs["cwd"]
        assert work != patch_repo
        assert (work / "engine/file").read_bytes() == b"original\n"
        if len(calls) == 1:
            (work / "engine/file").write_bytes(b"discarded\n")
            raise CalledProcessError(1, argv)
        if len(calls) == 3:
            (work / "engine/file").write_bytes(b"updated\n")
        # Hand-written diff headers or placeholder replies cannot override the actual edits.
        Path(argv[-2]).write_text(json.dumps({"source": "diff --git a/x b/x", "strategy": "s"}))

    monkeypatch.setattr(subprocess, "run", run)
    result = ask(tmp_path, patch_repo, "propose", ["strategy"], ["codex"], {},
                 time.monotonic() + 60, retained=b"", scope="engine/")
    assert b"No new engine changes" in calls[2]["input"]
    assert 0 < calls[2]["timeout"] <= calls[1]["timeout"] <= calls[0]["timeout"] <= 60
    patch = ast.literal_eval(result["source"]).encode()
    assert b"+updated" in patch and b"discarded" not in patch
    assert all(not c["cwd"].exists() for c in calls)

    def edit(work):
        assert (work / "engine/file").read_bytes() == b"updated\n"
        (work / "engine/second").write_bytes(b"new\n")

    cumulative = packaged._propose(patch_repo, patch, "engine/", edit, time.monotonic() + 60)
    diff = ast.literal_eval(cumulative).encode()
    assert b"+updated" in diff and b"+new" in diff
    subprocess.run(["git", "apply", "--check", "--index", "-"], cwd=patch_repo,
                   input=diff, check=True)
    assert (patch_repo / "engine/file").read_bytes() == b"original\n"
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=patch_repo)


def test_proposal_rejects_unrelated_changes_and_baseline_reversion(patch_repo):
    def propose(retained, path, value):
        return packaged._propose(
            patch_repo, retained, "engine/", lambda w: (w / path).write_bytes(value),
            time.monotonic() + 60,
        )

    with pytest.raises(ValueError, match="Only change"):
        propose(b"", "unrelated", b"outside\n")
    retained = ast.literal_eval(propose(b"", "engine/file", b"updated\n")).encode()
    for data in (b"original\n", b"updated\n"):
        with pytest.raises(ValueError, match="No new engine changes"):
            propose(retained, "engine/file", data)


def test_failed_knowledge_preflight_stops_before_baseline(tmp_path, monkeypatch):
    monkeypatch.setenv("YIBU_API_KEY", "test")
    monkeypatch.setenv("QWEN4_TTFT_REPO", str(tmp_path))
    monkeypatch.setattr(packaged, "_check_sandbox", lambda *args: None)
    monkeypatch.setattr(packaged, "prepare", lambda *args: pytest.fail("started baseline"))

    def fail_find(argv, **kwargs):
        assert argv[3:5] == ["find", "qwen4-35b-ttft-npu"]
        assert "--no-external" in argv and "--session" not in argv
        assert kwargs["check"] and kwargs["stdout"] == subprocess.DEVNULL
        raise CalledProcessError(2, argv)

    monkeypatch.setattr(subprocess, "run", fail_find)
    report = {"status": "inconclusive"}
    output = tmp_path / "metrics.json"
    with pytest.raises(CalledProcessError), optimization_artifacts.record_metrics(
        output, report
    ) as stage:
        packaged.search("qwen4-35b-ttft-npu", "rsi", tmp_path, report, stage,
                        str(tmp_path), tmp_path, "test_")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["stop_reason"] == "knowledge_preflight_failed"
    assert saved["timing"]["baseline_seconds"] == 0


@pytest.mark.parametrize("mode,edits", [("direct", True), ("rsi", True), ("direct", False)])
def test_empty_proposals_replan_before_submitting_a_round(tmp_path, monkeypatch, patch_repo,
                                                        mode, edits):
    monkeypatch.setenv("YIBU_API_KEY", "test")
    monkeypatch.setenv("INFERRSI_CODEX_BASE_URL", "http://localhost")
    monkeypatch.setenv("INFERRSI_CODEX_MODEL", "test")
    monkeypatch.setenv("QWEN4_TTFT_REPO", str(patch_repo))
    monkeypatch.setattr(packaged, "_check_sandbox", lambda *args: None)
    monkeypatch.setattr(packaged, "prepare", lambda *args: ("--repo /src", "timing", patch_repo))
    monkeypatch.setattr(packaged, "profile_retained", lambda *args: {
        "evidence_id": "r1", "kernels": [{"name": "MatMul", "total_us": 123}],
    })
    baseline = tmp_path / "base.py"
    baseline.write_text("''")
    candidate = tmp_path / "candidate.py"
    report, actions, proposals, diagnoses, timeouts = {}, [], [], [], []
    real_run = subprocess.run

    def run(argv, **kwargs):
        if argv[3:4] == ["find"]:
            actions.append("preflight")
            return CompletedProcess(argv, 0)
        if argv[3:5] == ["session", "final"]:
            actions.append("final")
            return CompletedProcess(argv, 0, b'{"state":"completed"}')
        if argv[0] != "codex":
            return real_run(argv, **kwargs)
        prompt = kwargs["input"].decode()
        assert "MatMul" in prompt and "r1" in prompt
        if proposals or "workspace-write" in argv:
            timeouts.append(kwargs["timeout"])
        if "read-only" in argv:
            diagnoses.append(prompt)
            reply = {"bottleneck": f"r1 MatMul 123 us, direction {len(diagnoses)}"}
            if mode == "rsi":
                reply["query"] = f"idea-{len(diagnoses)}"
        else:
            proposals.append(prompt)
            reply = {"hypothesis": "fewer launches", "strategy": "unused idea"}
            if mode == "rsi":
                reply["knowledge_refs"] = []
            if edits and len(proposals) == 4:
                source = kwargs["cwd"] / "vllm_ascend"
                source.mkdir()
                (source / "model.py").write_text("fused = True\n")
                reply["strategy"] = "fuse"
        Path(argv[-2]).write_text(json.dumps(reply))

    def execute(argv, **kwargs):
        command = argv[3:]
        action = command[1] if command[0] == "session" else command[0]
        actions.append(action)
        if action == "start":
            return json.dumps({"task_instructions": str(baseline), "round_limit": 1,
                               "completed_rounds": 0,
                               "working_candidate": str(candidate),
                               "best": {"kind": "baseline", "path": str(baseline)}})
        if action == "find":
            assert command[1] == f"idea-{len(diagnoses)}"
            return json.dumps({"items": [{"read_args": ["read", command[1]]}]})
        if action == "read":
            return json.dumps({"reference": {"path": command[1]}, "content": command[1]})
        if action == "round":
            assert "fused = True" in ast.literal_eval(candidate.read_text())
            assert command[command.index("--strategy") + 1] == "fuse"
            if mode == "rsi":
                assert "--knowledge-ref" not in command and "--no-knowledge-ref" in command
        return b"{}"

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", execute)
    monkeypatch.setattr(packaged, "_settle", lambda *args: {
        "can_finalize": False, "completed_rounds": 1 if edits else 0,
        "latest_observation": {"assessment": {}},
    })
    monkeypatch.setattr(packaged, "read_session_records",
                        lambda _: ({}, {"final": {"assessment": {"verdict": "PASS"}}}, {}))
    monkeypatch.setattr(packaged, "_export_metrics",
                        lambda *args: report.update(outcome={"kind": "improved"}))
    expected = nullcontext() if edits else pytest.raises(packaged.NoEngineChanges)
    output = tmp_path / "metrics.json"
    with expected, optimization_artifacts.record_metrics(output, report) as stage:
        packaged.search("qwen4-35b-ttft-npu", mode, tmp_path, report, stage,
                        str(tmp_path), tmp_path, "test_")
    assert len(proposals) == (4 if edits else 9)
    assert actions.count("preflight") == int(mode == "rsi")
    assert actions.count("diagnose") == (2 if edits else 3)
    assert actions.count("find") == actions.count("read") == (2 if mode == "rsi" else 0)
    assert actions.count("round") == actions.count("final") == int(edits)
    assert report["profiles"] == ["r1"]
    assert "unused idea" in diagnoses[1] and "different optimization direction" in diagnoses[1]
    assert "unused idea" not in json.dumps(report)
    assert report["empty_proposals"][0] == {
        "round": 1, "direction": 1, "attempts": 3, "profile_id": "r1",
    }
    assert timeouts == sorted(timeouts, reverse=True) and timeouts[0] <= 3600
    if not edits:
        assert report["stop_reason"] == "no_engine_changes" and not candidate.exists()


def test_static_errors_retry_before_measurement(tmp_path, monkeypatch, patch_repo):
    real_run = subprocess.run
    prompts = []
    edits = iter(["def broken(:", "cached = getattr(object(), _cache, None)  # noqa: F821",
                  "cached = getattr(object(), '_cache', None)"])

    def run(argv, **kwargs):
        if argv[0] != "codex":
            return real_run(argv, **kwargs)
        prompts.append(kwargs["input"])
        (kwargs["cwd"] / "engine/test.py").write_text(next(edits), encoding="utf-8")
        Path(argv[-2]).write_text('{"strategy":"cache"}')

    monkeypatch.setattr(subprocess, "run", run)
    result = ask(tmp_path, patch_repo, "fix", ["strategy"], ["codex"], {},
                 time.monotonic() + 60, retained=b"", scope="engine/")
    assert b"engine/test.py:1" in prompts[1] and b"syntax" in prompts[1]
    assert b"F821" in prompts[2] and b"_cache" in prompts[2]
    assert "'_cache'" in ast.literal_eval(result["source"])


@pytest.mark.parametrize(("previous", "source", "error"), [
    (
        "def old(get=lambda: missing):\n    return get()\n\n"
        "def live(get=lambda: 0):\n    return get()\n",
        "def live(get=lambda: missing):\n    return get()\n\n"
        "def old(get=lambda: 0):\n    return get()\n",
        "1 F821",
    ),
    (
        "def old(get=lambda: missing):\n    return get()\n\n"
        "def live(get=lambda: 0):\n    value = get()\n    return value\n",
        "def live(get=lambda: 0):\n    value = get()\n    return value\n\n"
        "def old(get=lambda: missing):\n    return get()\n",
        None,
    ),
    (
        "async def old(\n    get=lambda: missing,\n):\n    return get()\n",
        "# shifted\nasync def live(\n    get=lambda: missing,\n):\n    return get()\n",
        "3 F821",
    ),
    (
        "async def old(\n    get=lambda: missing,\n):\n    return get()\n",
        "# shifted\nasync def old(\n    get=lambda: missing,\n):\n    return get()\n",
        None,
    ),
    (
        "@missing\nclass Old:\n    pass\n\nclass Live:\n    pass\n",
        "@missing\nclass Live:\n    pass\n\nclass Old:\n    pass\n",
        "1 F821",
    ),
    (
        "v = 0\ndef outer():\n    def old(f=v):\n        pass\n    v = 1\n",
        "v = 0\ndef outer():\n    def live(f=v):\n        pass\n    v = 1\n",
        "3 F823",
    ),
    (
        "def old(f=lambda: missing, x=0):\n    pass\n",
        "def old(f=lambda: missing, x=1):\n    pass\n",
        None,
    ),
    (
        "def old(f=lambda: missing, x=0): pass\n",
        "def old(f=lambda: missing, x=1): pass\n",
        None,
    ),
    (
        "def old(f=lambda: missing, x=0): return f()\n",
        "def old(f=lambda: 0, x=missing): return f()\n",
        "1 F821",
    ),
    (
        "def old(f=lambda: missing): return 0\n",
        "def old(f=lambda: 0): return missing\n",
        "1 F821",
    ),
    (
        "def old(f=lambda: 0): return missing\n",
        "def old(f=lambda: missing): return 0\n",
        "1 F821",
    ),
    (
        "def old(\n    μ=missing, x=0): return μ\n",
        "def old(\n    μ=missing, x=1): return μ\n",
        None,
    ),
    ("x = missing\npass\n", "class C(missing):\n    pass\n", "1 F821"),
    (
        "def f(x=missing, y=0):\n    pass\n",
        "def f(x=0, y=missing):\n    pass\n",
        "1 F821",
    ),
    (
        "def f(x=missing):\n    return x\ndef f(y=0):\n    return y\n",
        "def f(y=missing):\n    return y\ndef f(x=0):\n    return x\n",
        "1 F821",
    ),
    (
        "def f(x=missing):\n    return x\ndef f(y=0):\n    return y\n",
        "def f(y=0):\n    return y\ndef f(x=missing):\n    return x\n",
        None,
    ),
    (
        "x = missing\ndef middle():\n    return 1\nx = 0\n",
        "x = 0\ndef middle():\n    return 1\nx = missing\n",
        "4 F821",
    ),
    (
        "def old(f=missing): return f\ndef live():\n    return 0\n",
        "def live():\n    return 0\ndef old(f=missing): return f\n",
        None,
    ),
    (
        "def old():\n    return missing\ndef live():\n    return 0\n",
        "def old():\n    return 0\ndef live():\n    return missing\n",
        "4 F821",
    ),
    (
        "value = 0\ndef old():\n    print(value)\n    value = 1\n"
        "def live():\n    print(0)\n    value = 1\n",
        "value = 0\ndef old():\n    print(0)\n    value = 1\n"
        "def live():\n    print(value)\n    value = 1\n",
        "6 F823",
    ),
    (
        "def f(x):\n    if x:\n        return missing\n    else:\n        return 0\n",
        "def f(x):\n    if x:\n        return 0\n    else:\n        return missing\n",
        "5 F821",
    ),
    (
        "def f():\n    return missing\ndef f():\n    return 0\n",
        "def f():\n    return 0\ndef f():\n    return missing\n",
        "4 F821",
    ),
    (
        "try:\n    pass\nexcept ValueError:\n    x = missing\nexcept TypeError:\n    x = 0\n",
        "try:\n    pass\nexcept ValueError:\n    x = 0\nexcept TypeError:\n    x = missing\n",
        "6 F821",
    ),
    (
        "match 0:\n    case 0:\n        x = missing\n    case 1:\n        x = 0\n",
        "match 0:\n    case 0:\n        x = 0\n    case 1:\n        x = missing\n",
        "5 F821",
    ),
    ("a = missing; b = 0\n", "a = 0; b = missing\n", "1 F821"),
    (
        "def old():\n    return 0\n\ndef live():\n    return missing\n",
        "def old():\n    return missing\n\ndef live():\n    return missing\n",
        "2 F821",
    ),
    (
        "value = 0\n\ndef old():\n    print(0)\n    value = 1\n\n"
        "def live():\n    print(value)\n    value = 1\n",
        "value = 0\n\ndef old():\n    print(value)\n    value = 1\n\n"
        "def live():\n    print(value)\n    value = 1\n",
        "4 F823",
    ),
    (
        "if True:\n    x = missing\nif False:\n    y = 0\n",
        "if None:\n    z = 0\nif True:\n    x = missing\nif False:\n    y = 0\n",
        None,
    ),
    (
        "def f():\n    for k in (1,):\n        x = missing\n",
        "def f():\n    for j in (2,):\n        z = 0\n    for k in (1,):\n        x = missing\n",
        None,
    ),
    (
        "try:\n    x = missing\nexcept ValueError:\n    pass\n",
        "try:\n    z = 0\nexcept TypeError:\n    pass\n"
        "try:\n    x = missing\nexcept ValueError:\n    pass\n",
        None,
    ),
    (
        "if True:\n    x = missing\n",
        "if True:\n    x = 0\nif True:\n    x = missing\n",
        None,
    ),
    ("if True:\n    x = missing\n", "if False:\n    x = missing\nif True:\n    x = 0\n", "2 F821"),
    ("if True:\n    x = missing\n", "if None:\n    x = 0\nif True:\n    x = (missing)\n", None),
    (
        "def f(x):\n    return missing\n",
        "def f(y):\n    return missing\ndef f(x):\n    return 0\n",
        "2 F821",
    ),
    ("x = missing\n", "x = missing + 1\n", None),
    ("x = missing\n", "x = 0\ny = missing\n", "2 F821"),
    ("x = (\n", "x = missing\n", "1 F821"),
    ("x = missing\n", "# shifted\nx = missing\n", None),
    ("x = missing\n", "x = (missing)\n", None),
    ("x = missing\n", "# shifted\nx = 'μ' + missing\n", None),
    ("x = missing, missing\n", "x = 0, missing\n", None),
    ("x = missing, missing\n", "x = missing, missing, missing\n", "1 F821"),
    ("x = missing\n", "x = missing, missing\n", "1 F821"),
    ("x = missing\n", "x = another\n", "1 F821"),
])
def test_python_preflight_matches_diagnostic_sites(tmp_path, monkeypatch, patch_repo,
                                                   previous, source, error):
    name = "engine/test.py"
    (patch_repo / name).write_text(previous, encoding="utf-8")
    subprocess.run(["git", "add", name], cwd=patch_repo, check=True)
    retained = subprocess.check_output(["git", "diff", "--cached", "HEAD"], cwd=patch_repo)
    work = tmp_path / "work"
    (work / "engine").mkdir(parents=True)
    (work / name).write_text(source, encoding="utf-8")
    monkeypatch.setattr(manager, "read_session_records", lambda _: (
        {"candidate_includes": ["engine"]}, {"comparison_parent": {"path": patch_repo.name}}, {},
    ))
    deadline = time.monotonic() + 60
    project_error = agent_measurement._check_project_changes(tmp_path, work, deadline)
    prompts = []
    real_run = subprocess.run

    def run(argv, **kwargs):
        if argv[0] != "codex":
            return real_run(argv, **kwargs)
        prompts.append(kwargs["input"])
        edit = source if len(prompts) == 1 else "x = 1\n"
        (kwargs["cwd"] / name).write_text(edit, encoding="utf-8")
        Path(argv[-2]).write_text('{"strategy":"retry"}')

    monkeypatch.setattr(subprocess, "run", run)
    result = ask(tmp_path, patch_repo, "edit", ["strategy"], ["codex"], {}, deadline,
                 retained=retained, scope="engine/")
    if error:
        assert project_error is not None and f"{name}:{error}" in project_error
        assert project_error.count(f"{name}:") == 1
        assert len(prompts) == 2 and project_error.encode() in prompts[1]
        assert "+x = 1" in ast.literal_eval(result["source"])
    else:
        assert project_error is None and len(prompts) == 1


def test_python_preflight_checks_deadline_after_matching(monkeypatch):
    deadline = time.monotonic() + 60
    previous = b"x = missing\n"
    source = b"# shifted\n" + previous
    real_lint = agent_measurement._python_issues

    def lint(name, data, deadline):
        issues = real_lint(name, data, deadline)
        if data == previous:
            monkeypatch.setattr(time, "monotonic", lambda: deadline)
        return issues

    monkeypatch.setattr(agent_measurement, "_python_issues", lint)
    with pytest.raises(subprocess.TimeoutExpired):
        agent_measurement.check_python_change("engine/test.py", source, previous, deadline)


def test_check_new_vllm_imports_without_loading_engine(tmp_path, monkeypatch):
    vllm = tmp_path / "vllm"
    vllm.mkdir()
    (vllm / "__init__.py").write_text("raise AssertionError('engine imported')")
    (vllm / "available.py").write_text("raise AssertionError('submodule imported')")
    (vllm / "namespace").mkdir()
    (vllm / "namespace/backend.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    deadline = time.monotonic() + 60
    missing = b"from vllm.attention import AttentionMetadata\n"
    check = agent_measurement.check_python_change
    with pytest.raises(ValueError, match=r"model.py:1.*vllm\.attention"):
        check("model.py", missing, None, deadline)
    check("model.py", b"import vllm.available\n", missing, deadline)
    check("model.py", b"import vllm.namespace.backend\n", None, deadline)
    check("model.py", b"# unchanged import\n" + missing, missing, deadline)
    check("model.py", b"try:\n    import vllm.attention\nexcept ImportError:\n    pass\n",
          None, deadline)


def test_omni_static_check_uses_retained_scope_and_includes_new_files(tmp_path, monkeypatch):
    parent, work = tmp_path / "parent", tmp_path / "work"
    for source in (parent, work):
        (source / "engine").mkdir(parents=True)
        (source / "engine/existing.py").write_text("x = dynamic_symbol")
    monkeypatch.setattr(manager, "read_session_records", lambda _: (
        {"candidate_includes": ["engine"]}, {"comparison_parent": {"path": "parent"}}, {},
    ))
    new = work / "engine/new.py"
    (work / "engine/existing.py").write_text("# edited\nx = dynamic_symbol")
    new.write_text("cached = getattr(object(), _cache, None)")
    deadline = time.monotonic() + 60
    error = agent_measurement._check_project_changes(tmp_path, work, deadline)
    assert "engine/new.py:1" in error and "F821" in error
    new.write_text("cached = getattr(object(), '_cache', None)")
    assert agent_measurement._check_project_changes(tmp_path, work, deadline) is None


@pytest.mark.parametrize("task", ["qwen4-35b-ttft-npu", "vllm-omni-qwen-image-npu"])
def test_retained_profile_retries_in_isolation_and_requires_citation(tmp_path, monkeypatch, task):
    retained = tmp_path / "best.py"
    retained.write_text("''")
    artifact = tmp_path / "profile.json"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == "msprof"
        assert ("evaluate" in command) == task.startswith("qwen4")
        assert command[command.index("--candidate") + 1] == str(retained)
        output = Path(command[-1])
        output.mkdir()
        (output / "result.json").write_text("{}")
        if len(calls) == 2:
            trace = Path(command[1].split("=", 1)[1]) / "op_summary_1.csv"
            trace.write_text("Op Name,Task Duration(us)\nMatMul,5\nMatMul,7\n")

    monkeypatch.setattr(subprocess, "run", run)
    profile = benchmark_profile.profile_retained(
        task, "--repo /source", retained, 2, artifact, time.monotonic() + 60)
    assert calls[0][-1] != calls[1][-1]
    assert json.loads(artifact.read_bytes())["kernels"][0]["total_us"] == 12
    response = tmp_path / "diagnosis.json"
    response.write_text('{"bottleneck":"old trace"}')
    with pytest.raises(ValueError, match="Cite"):
        _validated_reply(response, ["bottleneck"], profile["evidence_id"])


def test_recovery_checks_committed_state_without_replaying_round(tmp_path):
    calls = []
    state = {"state": "active", "completed_rounds": 0, "pending": {"id": 1}}

    def cli(_, action, *args):
        calls.append(action)
        if action == "recover":
            state.update(pending=None, completed_rounds=1)
        return state

    report = {}
    _settle(cli, tmp_path / "session", nullcontext, report)
    assert calls == ["status", "recover", "status"]
    assert report["rounds"] == 1
    state.update(state="blocked", cleanup_unconfirmed=True)
    with pytest.raises(RuntimeError, match="cannot safely continue"):
        _settle(cli, tmp_path / "session", nullcontext, report)
    assert calls[-2:] == ["status", "status"]


@pytest.mark.parametrize("export_fails", [False, True])
def test_packaged_round_measurements_survive_failure_without_duplicates(tmp_path, export_fails):
    path = tmp_path / "test_optimization-metrics.json"
    session = tmp_path / "session"
    report = {"profiles": ["profile-1"]}
    assessment = {
        "status": "candidate_failure", "reason": "accuracy_rejected", "verdict": "FAIL",
        "baseline_s": 12.0, "candidate_s": 9.0, "reduction_pct": 25.0, "speedup": 12 / 9,
        "ssim": 0.8, "psnr_db": 32.0, "quality_passed": False, "target_met": False,
        "evidence_files": {"measurement/result.json": "a" * 64, "private-path": "unused"},
    }
    state = {
        "state": "active", "completed_rounds": 1,
        "latest_observation": {"candidate_id": "candidate-001", "elapsed_seconds": 51.0,
                               "selection": {"outcome": "not_eligible"}, "assessment": assessment},
    }

    def cli(*args):
        if args[0] == "export":
            delivery = tmp_path / "delivery"
            assert args == ("export", "--input", str(session), "--output", str(delivery))
            if export_fails:
                raise CalledProcessError(1, args)
            delivery.mkdir()
            (delivery / "campaign-result.json").write_text(json.dumps({
                "benchmark_metrics": {"assessed_steps": 1, "step_acceptance_rate": 0.0},
                "outcome": {"kind": "inconclusive"},
            }))
            return
        assert args[:2] == ("session", "status")
        return state

    with pytest.raises(RuntimeError, match="cannot safely continue"):
        with optimization_artifacts.record_metrics(path, report) as stage:
            _settle(cli, session, stage, report)
            report["profiles"].append("profile-2")
            _settle(cli, session, stage, report)
            state.update(state="blocked", completed_rounds=2, latest_observation={
                "assessment": {"verdict": "INCONCLUSIVE", "status": "infrastructure_failure",
                               "reason": "RuntimeError: private-path"},
            })
            _settle(cli, session, stage, report)
    saved = json.loads(path.read_bytes())
    assert saved["session_state"] == "blocked" and "final" not in saved
    if export_fails:
        assert "benchmark_metrics" not in saved
    else:
        assert saved["benchmark_metrics"] == {"assessed_steps": 1, "step_acceptance_rate": 0.0}
    first, second = saved["attempts"]
    assert first["round"] == 1 and first["profile_id"] == "profile-1"
    assert first["elapsed_seconds"] == 51.0 and first["selected"] is False
    assert first["reason"] == "accuracy_rejected"
    sample, = first["measurements"]
    assert sample["receipt_sha256"] == "a" * 64
    assert sample["benchmark_metrics"] == {
        key: value for key, value in assessment.items()
        if key not in {"status", "reason", "evidence_files"}
    }
    assert second["round"] == 2 and second["measurements"] == []
    assert second["reason"] == "infrastructure_failure"
    assert "private-path" not in path.read_text()


def test_h3_turn_usage_is_never_a_complete_session(tmp_path):
    log = tmp_path / "agent.jsonl"

    def usage():
        return optimization_artifacts.h3_usage(agent_measurement.codex_usage(log))

    assert usage()["coverage"] == "unknown" and usage()["observed_tokens"] is None
    start = '{"type":"turn.started"}\n'
    counts = {"input_tokens": 10, "cached_input_tokens": 7, "output_tokens": 3}
    log.write_text(start + json.dumps({"type": "turn.completed", "usage": counts}) + "\n")
    measured = usage()
    assert measured["token_coverage_rule"] == TOKEN_COVERAGE_RULE
    assert measured["source"] == "codex_exec_turn_completed"
    assert measured["turn_coverage"] == "complete" and measured["coverage"] == "partial"
    assert measured["observed_tokens"] == 13 and measured["total_tokens"] is None
    with log.open("a") as stream:
        stream.write(start)
    assert usage()["turn_coverage"] == "partial" and usage()["observed_tokens"] == 13


def test_packaged_h3_rejected_media_keeps_only_diagnostic_timings_and_safe_reasons():
    rejected = {
        "failure": "candidate_failure", "raw_samples_s": [6, 5, 7], "raw_median_s": 6,
        "request_failures": [
            {"stage": "warmup", "index": 1, "http_code": 200, "reasons": ["audio_mismatch"]},
            {"stage": "run", "index": 2, "http_code": 200, "reasons": ["layout_mismatch"]},
        ],
    }
    assessment = {
        "status": "candidate_failure", "verdict": "FAIL", "reason": "invalid_output_50step,8step",
        "candidate_sha256": "a" * 64, "quality_passed": None, "gate_ratio": None,
        "score": None, "speedup": None, "violations": [], "diagnostic": "/private/log",
        "scenarios": {"8step": {**rejected, "ratio": .1, "median_s": 6},
                      "50step": {"failure": "candidate_failure"}, "/private/input": {}},
    }
    record = {"assessment": assessment, "candidate_sha256": "a" * 64}
    attempt = optimization_artifacts.packaged_attempt(record, 2, None)
    for candidate in (None, "c" * 64):
        unbound = {**record, "candidate_sha256": candidate}
        with pytest.raises(ValueError, match="different candidate"):
            optimization_artifacts.packaged_attempt(unbound, 2, None)
    assert attempt["reason"] == assessment["reason"] and attempt["candidate_sha256"] == "a" * 64
    sample, = attempt["measurements"]
    metrics = sample["benchmark_metrics"]
    assert metrics["score"] is metrics["speedup"] is metrics["gate_ratio"] is None
    assert metrics["quality_passed"] is None and "target_met" not in metrics
    assert metrics["scenarios"]["8step"] == rejected
    assert metrics["scenarios"]["50step"] == {"failure": "candidate_failure"}
    assert "private" not in json.dumps(attempt, allow_nan=False)
    assessment["reason"] = "invalid_output_8step,private_log"
    assert optimization_artifacts.packaged_reason(assessment) == "candidate_failure"


def test_packaged_h3_final_retains_quality_failures_without_paths_or_logs():
    failure = {"stage": "quality", "index": 2, "http_code": 200, "reasons": ["invalid_audio"]}
    decision = {"determinism_psnr_db": "inf", "psnr_db": 35., "ssim": .995, "passed": False,
                "reasons": ["audio_mismatch", "psnr_below_threshold"]}
    assessment = {
        "scenarios": {"50step": {"median_s": 5, "ratio": .5, "prompt": "/private/request"}},
        "quality_passed": False, "verdict": "FAIL", "score": None, "speedup": 2,
        "quality": {"passed": False, "tier": "strict", "scenarios": {"50step": {
            **decision, "reference_video": "/private/clip",
            "request_failures": [{**failure, "log": "/private/log", "reasons": [
                "invalid_audio", "/private/audio"]}],
        }}},
    }
    metrics = optimization_artifacts.packaged_metrics(assessment)
    assert metrics["score"] is None and metrics["speedup"] == 2
    assert metrics["quality"]["scenarios"]["50step"] == {**decision, "request_failures": [failure]}
    assert "private" not in json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize(("interrupted", "rejected", "final_failure"), [
    (True, False, None), (False, False, None), (False, True, None),
    ("no_engine_changes", False, None),
    (False, False, "quality_or_guardrail_rejected"),
    (False, False, "target_not_reached"),
    (False, False, "invalid_response"),
])
def test_packaged_full_search_after_target_or_agent_exit(tmp_path, monkeypatch, interrupted,
                                                        rejected, final_failure):
    monkeypatch.setenv("YIBU_API_KEY", "test")
    monkeypatch.setenv("QWEN4_TTFT_REPO", str(tmp_path))
    monkeypatch.setenv("INFERRSI_CODEX_BASE_URL", "http://localhost")
    monkeypatch.setenv("INFERRSI_CODEX_MODEL", "test")
    monkeypatch.setattr(packaged, "prepare", lambda *args: ("--repo /src", "timing", tmp_path))
    baseline = tmp_path / "original"
    baseline.write_text("''")
    candidate = tmp_path / "candidate.py"
    profiles = []
    actions = []
    report = {}
    cli = parser()
    case = {
        "concurrency": 1,
        "baseline": {"ttft_median_ms": 1000, "tpot_median_ms": 20, "needle_recall": 1.0},
        "candidate": {"ttft_median_ms": 800, "tpot_median_ms": 19, "needle_recall": 1.0},
        "observed_speedup": 1.25, "ttft_improvement_pct": 20,
    }
    measured = {"target_met": True, "verdict": "PASS", "speedup": 1.25, "cases": [case]}
    blocked = final_failure == "quality_or_guardrail_rejected"
    final = measured
    if final_failure:
        retest = {**case, "candidate": {**case["candidate"], "ttft_median_ms": 1000,
                                        "tpot_median_ms": 21 if blocked else 20},
                  "observed_speedup": 1.0, "ttft_improvement_pct": 0}
        final = {"verdict": "FAIL", "target_met": False, "quality_passed": not blocked,
                 "reason": final_failure, "speedup": 1.0, "cases": [retest]}

    def preflight(command, **kwargs):
        if command[3:5] == ["session", "status"]:
            return CompletedProcess(command, 0, execute(command))
        if command[3:5] == ["session", "final"]:
            actions.append("final")
            assert command[-1] == report["stop_reason"]
            if final_failure == "invalid_response":
                return CompletedProcess(command, 2, b'{"error":"invalid command"}')
            state = "blocked" if blocked else "completed"
            return CompletedProcess(command, 2 if blocked else 0,
                                    json.dumps({"state": state, "next_action": state}))
        assert "YIBU_API_KEY" not in kwargs["env"]
        assert 'shell_environment_policy.inherit="none"' in command
        assert "sandbox" in command and "python3" in command[-1]
        setting = next(x for x in command if x.startswith("shell_environment_policy.set.PATH="))
        path = json.loads(setting.split("=", 1)[1]).split(os.pathsep)
        assert str(Path(sys.executable).parent) in path and "/usr/bin" in path
        return CompletedProcess(command, 0)

    def profile(task, args, snapshot, index, output, deadline):
        profiles.append(snapshot.read_text())
        return {"evidence_id": f"r{index}", "kernels": []}

    def ask(*args, **kwargs):
        prompt, fields, command = args[2:5]
        if rejected and len(profiles) == 2:
            assert "KeyError at vllm_ascend/model.py:14" in prompt
            assert "empty-cache" in prompt
            assert "Do not resubmit" in prompt
        assert 'shell_environment_policy.inherit="none"' in command
        assert set(packaged._sandbox_command()).issubset(command)
        if "bottleneck" in fields:
            assert "Diagnosis only" in prompt and "4096" in prompt
            assert "read-only" in command and kwargs["retained"] is None
        else:
            assert "workspace-write" in command and "Edit the writable workspace" in prompt
            assert kwargs["retained"] == (b"" if len(profiles) <= 1 + rejected else b"updated")
        if interrupted and len(profiles) == 2:
            if interrupted == "no_engine_changes":
                if "bottleneck" not in fields:
                    raise packaged.NoEngineChanges([{}] * 3)
                return {"bottleneck": "r2"}
            raise CalledProcessError(1, ["codex"])
        return {"bottleneck": "r1", "source": repr("updated"), "hypothesis": "h", "strategy": "s"}

    def execute(argv, **kwargs):
        command = argv[3:]
        if command[0] == "export":
            actions.append("export")
            delivery = tmp_path / "delivery"
            delivery.mkdir()
            (delivery / "campaign-result.json").write_text(json.dumps({
                "outcome": {"kind": "undetermined" if final_failure else "improved"},
                "benchmark_metrics": {"final_speedup": None if final_failure else 1.25},
            }))
            return b"{}"
        cli.parse_args(command)
        actions.append(command[1])
        if command[1] == "start":
            assert command[command.index("--round-mode") + 1] == "up_to"
            return json.dumps({"task_instructions": str(baseline), "round_limit": 4,
                               "working_candidate": str(candidate), "completed_rounds": 0,
                               "best": {"kind": "baseline", "path": str(baseline)}})
        if command[1] == "status":
            if rejected and actions.count("round") == 1:
                return json.dumps({
                    "state": "active", "can_finalize": False, "completed_rounds": 1,
                    "best": {"kind": "baseline", "path": str(baseline)},
                    "latest_observation": {"assessment": {
                        "status": "candidate_failure", "reason": "candidate_code_error",
                        "diagnostic": "KeyError at vllm_ascend/model.py:14",
                    }},
                })
            return json.dumps({
                "state": "active", "can_finalize": True, "completed_rounds": actions.count("round"),
                "best": {"kind": "candidate", "path": str(candidate)},
                "latest_observation": {"selection": {"outcome": "adopted"},
                                       "assessment": {**measured, "cases": [
                                           {**case, "prompt": "private-request"}
                                       ]}},
            })
        return b"{}"

    monkeypatch.setattr(packaged, "profile_retained", profile)
    monkeypatch.setattr(packaged, "ask", ask)
    monkeypatch.setattr(subprocess, "run", preflight)
    monkeypatch.setattr(subprocess, "check_output", execute)
    records = {"final": {"assessment": final}}
    monkeypatch.setattr(packaged, "read_session_records", lambda _: ({}, records, {}))
    path = tmp_path / "test_optimization-metrics.json"
    if final_failure == "invalid_response":
        expected = pytest.raises(CalledProcessError)
    elif final_failure:
        expected = pytest.raises(RuntimeError, match=final_failure)
    else:
        expected = nullcontext()
    with expected, optimization_artifacts.record_metrics(path, report) as stage:
        packaged.search("qwen4-35b-ttft-npu", "direct", tmp_path, report, stage,
                        str(tmp_path), tmp_path, "test_")
    assert actions.count("final") == 1
    if final_failure == "invalid_response":
        assert "export" not in actions
        return
    assert actions[-2:] == ["final", "export"]
    report = json.loads(path.read_bytes())
    assert report["session_state"] == ("blocked" if blocked else "completed")
    assert report["benchmark_metrics"]["final_speedup"] == (None if final_failure else 1.25)
    assert actions.count("round") == (1 if interrupted else 4)
    attempts = report["attempts"]
    assert [row["round"] for row in attempts] == list(range(1, actions.count("round") + 1))
    assert attempts[-1]["measurements"][0]["benchmark_metrics"] == measured
    assert attempts[-1]["selected"] and report["final"] == final
    assert "private-request" not in json.dumps(report)
    assert profiles == ["''"] * (1 + rejected) + [repr("updated")] * (
        1 if interrupted else 3 - rejected)
    if rejected:
        assert report["rejected_candidates"][0]["round"] == 1
        assert attempts[0]["measurements"] == []
    if not interrupted:
        assert report["stop_reason"] == "round_budget_exhausted"
    elif interrupted == "no_engine_changes":
        assert report["stop_reason"] == "no_engine_changes"
        assert [item["round"] for item in report["empty_proposals"]] == [2, 2, 2]
    assert report["status"] == ("FAIL" if final_failure else "improved")


def test_invalid_replies_stop_before_measurement(tmp_path, monkeypatch):
    replies = iter(["{", "{}", '{"bottleneck":" "}'])

    def run(argv, **kwargs):
        Path(argv[-2]).write_text(next(replies))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="non-blank"):
        ask(tmp_path, tmp_path, "diagnose", ["bottleneck"], ["codex"], {},
            time.monotonic() + 60)
    assert (tmp_path / "agent.jsonl").read_text().count("rejected") == 3


def test_timing_excludes_nested_measurements_and_survives_timeout(tmp_path, monkeypatch):
    from types import SimpleNamespace

    ticks = iter([0, 1, 3, 4, 7, 9, 10, 15, 16, 20, 21, 22])
    monkeypatch.setattr(optimization_artifacts, "time", SimpleNamespace(monotonic=ticks.__next__))
    path = tmp_path / "metrics.json"
    with pytest.raises(TimeoutError):
        with optimization_artifacts.record_metrics(path, {"verdict": "INCONCLUSIVE"}) as stage:
            with stage("baseline"):
                pass
            with stage("optimization"):
                with stage("profile"):
                    pass
                with stage("round"):
                    pass
                with stage("final"):
                    raise TimeoutError
    report = json.loads(path.read_bytes())
    assert report["verdict"] == "INCONCLUSIVE"
    timing = report["timing"]
    assert timing["total_seconds"] == 22
    assert timing["optimization_seconds"] == 6
    assert timing["performance_seconds"] == 11
    assert timing["other_seconds"] == 3
    assert timing["events"][-1] == {"stage": "final", "seconds": 4}


def test_device_error_requires_edited_frame(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("RuntimeError: Expected all tensors to be on the same device")
    assert agent_measurement._candidate_error(log, tmp_path, tmp_path) is None
    model = tmp_path / "vllm_omni/model.py"
    model.parent.mkdir()
    model.write_text("x = 1")
    log.write_text('File "vllm_omni/model.py", line 1\n' + log.read_text())
    assert agent_measurement._candidate_error(log, tmp_path, tmp_path) is None


def test_resume_after_candidate_device_error_keeps_parent_and_round_budget(one_shot, tmp_path):
    c = one_shot
    evaluator = tmp_path / "protocol/evaluate.py"
    evaluator.write_text(evaluator.read_text().replace("if mode == 'short':", """
if mode == 'measure' and data['name'] == 'broken':
    log = Path(result).parent / 'test_t2i' / 'pytest.log'
    log.parent.mkdir()
    log.write_text('File "/engine/vllm_omni/model.py", line 1\\n'
                   'RuntimeError: Expected all tensors to be on the same device')
    sys.exit(1)
if mode == 'short':"""))
    model = tmp_path / "source/vllm_omni/model.py"
    model.parent.mkdir()
    model.write_text("x = 1")
    c.start(rounds=4, include=["engine.json", "vllm_omni"])
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("retained", 12)
    repo = tmp_path / "source"
    engine = repo / "engine.json"
    retained = engine.read_bytes()
    c.diagnose()
    model.write_text("x = 2")
    c.submit("broken", 14)
    cli = [sys.executable, "-m", "inferrsi"]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    status = agent_measurement._session_status(cli, c.root, repo, env, time.monotonic() + 60, 60)
    assert status["state"] == "blocked"
    assert "Restore" in agent_measurement._resume_error(status, c.root, repo)
    engine.write_bytes(retained)
    model.write_text("x = 1")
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
    monkeypatch.setattr(agent_measurement, "_recoverable_attempt", lambda *args: {
        "attempt_id": "attempt-2", "diagnostic": "tensor device mismatch",
    })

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


def test_diagnostic_feedback_does_not_assume_all_runtime_errors_are_device_failures():
    feedback = agent_measurement.candidate_feedback("RuntimeError at vllm_omni/model.py:2")
    assert "shapes" in feedback and "Tensor device mismatch" not in feedback
    assert "retained source" in feedback


@pytest.mark.parametrize("log_name", ["pytest.log", "server.log"])
@pytest.mark.parametrize(("edit", "error"), [
    ("broken()", "TypeError: private details"),
    ("bad_index()", "IndexError: private details"),
    ("bad_input()", "ValueError: private details"),
    ("bad_tensor()", '  File "/lib/torch/nn/functional.py", line 3\n'
                      "RuntimeError: expected scalar type Float but found Long"),
    ('cached_key = branch_cache["key"]', "KeyError: 'key'"),
    ("from vllm.attention import AttentionMetadata",
     "ModuleNotFoundError: No module named 'vllm.attention'"),
    ("from vllm import Missing", "ImportError: cannot import name 'Missing' from 'vllm'"),
])
def test_omni_recovery_requires_failure_in_current_candidate_edit(tmp_path, edit, error, log_name):
    action = "investigate_then_explicit_retry_or_resume"
    step = {"id": "measurement-001-candidate", "status": "failed",
            "returncode": 1, "cleanup_verified": True}
    status = {
        "state": "blocked", "next_action": action, "blocked_action": action,
        "comparison_parent": {"path": "retained"}, "remaining_seconds": 120,
        "allocated_rounds": 2, "latest_observation": {
            "kind": "round", "round_number": 2, "attempt_id": "test",
            "execution": {"steps": [step]},
            "assessment": {"verdict": "INCONCLUSIVE", "reason": "failed_execution"},
        },
    }
    attempt = tmp_path / "rounds/round-02/attempt-test"
    log = attempt / "execution/measurement-001-candidate/test_t2i" / log_name
    log.parent.mkdir(parents=True)
    path = "vllm_omni/model.py"
    for root, code in [(tmp_path / "retained", "ok()"), (attempt / "candidate", edit)]:
        (root / path).parent.mkdir(parents=True)
        (root / path).write_text("common()\n" + code)
    for row, unrelated in [
        (1, error), (2, "OutOfMemoryError: details"), (2, "TimeoutError: details"),
        (2, "RuntimeError: failed to allocate tensor of shape [64, 4096]"),
        (2, "RuntimeError: device unavailable"),
        (2, "ModuleNotFoundError: No module named 'driver'"),
        (2, "ImportError: cannot import name 'Other' from 'vllm'"),
        (2, "ImportError: shared library failed to load"),
    ]:
        log.write_text(f'  File "/work/{path}", line {row}, in call\n{unrelated}')
        assert not agent_measurement._recoverable_attempt(status, tmp_path)
    log.write_text(f'  File "/work/{path}", line 2, in call\n{error}')
    assert agent_measurement._recoverable_attempt(status, tmp_path) == {
        "attempt_id": "test",
        "diagnostic": f"{error.splitlines()[-1].split(':')[0]} at vllm_omni/model.py:2",
    }
    for guard in ("pending", "cleanup_unconfirmed", "reference_block_reason", "read_only"):
        assert not agent_measurement._recoverable_attempt({**status, guard: True}, tmp_path)
    for change in ({"id": "measurement-002-candidate"}, {"cleanup_verified": False},
                   {"status": "timeout"}, {"returncode": -9}):
        status["latest_observation"]["execution"]["steps"] = [{**step, **change}]
        assert not agent_measurement._recoverable_attempt(status, tmp_path)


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


@pytest.mark.skipif(os.name != "posix", reason="The relay requires POSIX file flags")
@pytest.mark.parametrize("action", ["idle", "profile", "final", "early_final", "early_timeout"])
def test_search_deadline_protects_retest_budget(tmp_path, monkeypatch, action):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    prompt = tmp_path / "prompt"
    prompt.write_text("Optimize")
    now = 100
    mailbox = tmp_path / "agent-measurement"
    calls = []

    def start(*args, **kwargs):
        if action != "idle":
            request = {"action": "final" if action.endswith("final") else "profile",
                       "reason": "ready"}
            (mailbox / "one.request.json").write_text(json.dumps(request))
        return agent

    def advance(_):
        nonlocal now
        now = 110

    def profile(evidence_id, deadline):
        assert deadline == 110
        if action != "early_timeout":
            advance(None)
        raise subprocess.TimeoutExpired(["profile"], 10)

    def finalize(command, **kwargs):
        assert command[1:3] == ["session", "final"]
        calls.append(kwargs["timeout"])
        return CompletedProcess(command, 0, "", "")

    agent = MagicMock()
    agent.__enter__.return_value = agent
    agent.poll.return_value = None
    monkeypatch.setattr(agent_measurement, "time", SimpleNamespace(
        monotonic=lambda: now, sleep=advance,
    ))
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(subprocess, "run", finalize)
    monkeypatch.setattr(agent_measurement, "_unchanged_candidate", lambda *args: True)
    monkeypatch.setattr(agent_measurement, "_profile_key", lambda *_: (1, 0, "snapshot"))
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "completed" if calls else "active", "blocked_action": None,
        "remaining_seconds": 130 - now, "remaining_search_seconds": 110 - now,
        "can_finalize": True, "no_candidate_selected": False, "round_limit": 4,
        "allocated_rounds": 4 if action == "final" else 2, "best": {"score": 1.06},
    })
    monkeypatch.setattr(manager, "read_session_records", lambda _: (
        {}, {"attempts": [{"kind": "final", "attempt_id": "verified"}]}, {},
    ))
    args = (["agent"], prompt, tmp_path / "agent.log", tmp_path, {}, {}, 30,
            ["inferrsi"], tmp_path / "campaign")
    options = dict(profile=profile, search_deadline=110)
    if action == "early_timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            agent_measurement.run_agent(*args, **options)
        assert not calls
        return
    summary, initiators = agent_measurement.run_agent(*args, **options)
    assert summary is None
    if action == "early_final":
        response = json.loads((mailbox / "one.response.json").read_bytes())
        assert response["returncode"] == 2
        assert "search time budget" in response["stderr"]
    assert calls == [30 if action == "final" else 20]
    assert initiators == {"verified": "agent" if action == "final" else "pytest_fallback"}
    agent.kill.assert_called_once()


@pytest.mark.parametrize("exit_code", [0, 2])
def test_run_agent_binds_pytest_fallback_to_final_attempt(
    tmp_path, monkeypatch, capsys, exit_code,
):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize the project", encoding="utf-8")
    turns = []

    def turn(*args):
        turns.append(prompt.read_text(encoding="utf-8"))
        return 0

    monkeypatch.setattr(agent_measurement, "_run_agent_turn", turn)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": True, "no_candidate_selected": False,
        "round_limit": 4, "allocated_rounds": 2 * len(turns), "completed_rounds": 2 * len(turns),
        "remaining_search_seconds": 30, "best": {"kind": "candidate", "score": 1.06},
        "next_action": "round", "latest_observation": {}, "summary": {},
    })
    calls = []

    def finalize(command, **kwargs):
        assert len(turns) == 2
        assert "Round slots remaining: 2" in turns[1]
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


@pytest.mark.parametrize(("outcome", "verdict"), [
    ("pass", "PASS"), ("below_threshold", "FAIL"), ("skipped", "INCONCLUSIVE"),
    ("wrong_source", "INCONCLUSIVE"), ("missing_score", "INCONCLUSIVE"),
    ("wrong_reference", "INCONCLUSIVE"), ("timeout", "INCONCLUSIVE"),
    ("false_pass", "INCONCLUSIVE"), ("false_failure", "INCONCLUSIVE"),
    ("missing_log", "INCONCLUSIVE"), ("log_error", "INCONCLUSIVE"),
    ("high_ssim", "INCONCLUSIVE"), ("low_ssim", "INCONCLUSIVE"),
    ("high_threshold", "INCONCLUSIVE"), ("low_threshold", "INCONCLUSIVE"),
    ("huge_ssim", "INCONCLUSIVE"), ("huge_threshold", "INCONCLUSIVE"),
    ("huge_psnr", "INCONCLUSIVE"), ("lower_bound", "PASS"),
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
        assert "hunyuan_inputs" in argv and (cwd / "hunyuan_inputs.py").is_file()
        assert "YIBU_API_KEY" not in env and env["HUNYUAN_IMAGE3_MODEL"] == "weights"
        assert (cwd / "benchmarks/accuracy/common.py").is_file()
        assert env["INFERRSI_OMNI_SOURCE"] == str(snapshot.resolve())
        stdout.write(b"private-test-value: accuracy\n")
        if outcome in ("timeout", "missing_log", "log_error"):
            raise subprocess.TimeoutExpired(argv, 1)
        junit = Path(argv[argv.index("--junitxml") + 1])
        tag = {"skipped": "<skipped/>", "below_threshold": "<failure/>"}.get(outcome, "")
        if outcome == "false_failure":
            tag = "<failure/>"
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
        invalid = {"high": 1.5, "low": -1.5, "huge": 10**400}
        kind, _, field = outcome.partition("_")
        if kind in invalid:
            if field == "threshold":
                receipt["baseline"]["default"]["ssim"] = invalid[kind]
            else:
                receipt[field] = invalid[kind]
        if outcome == "lower_bound":
            receipt["ssim"] = receipt["baseline"]["default"]["ssim"] = -1
        if outcome == "wrong_reference":
            receipt["reference"] = "other.png"
        if outcome == "missing_score":
            del receipt["ssim"]
        (results / "result_acc_fixture.json").write_text(json.dumps(receipt))
        return CompletedProcess(argv, int(outcome in ("below_threshold", "false_failure")))

    def save_log(*args):
        if outcome == "log_error":
            raise OSError("log unavailable")
        return False

    if outcome in ("missing_log", "log_error"):
        monkeypatch.setattr(omni_accuracy, "save_redacted_log", save_log)
    monkeypatch.setattr(hunyuan_accuracy, "run_measurement", run)
    artifact = tmp_path / "accuracy.json"
    report = {
        "selected_candidate": {"kind": "candidate", "verified": True, "path": snapshot.name},
        "final": {"binding": {"verified": True}},
        "acceptance": {"verdict": "FAIL"},
    }
    actual = omni._final_accuracy(
        config, report, campaign, {"INFERRSI_E2E_MODEL_SNAPSHOT": "weights"},
        tmp_path / "work", artifact, time.monotonic() + 60, nullcontext,
    )
    saved = json.loads(artifact.read_bytes())
    assert actual == saved["verdict"] == verdict
    if verdict == "PASS":
        expected = -1 if outcome == "lower_bound" else 1.0
        assert saved["metrics"] == {"ssim": expected, "psnr": "inf"}
    elif outcome in ("false_pass", "false_failure"):
        assert saved["error"] == "InconsistentAccuracyResult"
    elif outcome in ("missing_log", "log_error"):
        assert saved["error"] == "TimeoutExpired"
        assert saved["server_log_error"] == ("OSError" if outcome == "log_error" else "unavailable")
    elif outcome.startswith(("high_", "low_", "huge_")):
        assert "metrics" not in saved and "thresholds" not in saved
    else:
        assert "private-test-value" not in (tmp_path / saved["server_log"]).read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux NPU job process groups")
@pytest.mark.parametrize("timeout", [False, True])
def test_measurement_reaps_workers_after_runner_exit(tmp_path, timeout):
    from inferrsi.harness.executor import process_group_empty

    marker = tmp_path / "group"
    script = """
import os, subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path("group").write_text(str(os.getpgrp()))
if sys.argv[1] == "True":
    time.sleep(30)
sys.exit(1)
"""
    command = [sys.executable, "-c", script, str(timeout)]
    if timeout:
        with pytest.raises(subprocess.TimeoutExpired):
            agent_measurement.run_measurement(command, timeout=2, cwd=tmp_path)
    else:
        result = agent_measurement.run_measurement(command, timeout=10, cwd=tmp_path)
        assert result.returncode == 1
    group = int(marker.read_text())
    assert group != os.getpgrp()
    assert process_group_empty(group) is True


@pytest.mark.skipif(sys.platform != "linux", reason="Linux NPU job session inspection")
def test_profile_guard_allows_cli_parent_and_blocks_live_worker(tmp_path):
    runner = """
import subprocess, sys
from inferrsi.benchmark.omni_http.trial import _check_profile_cleanup
_check_profile_cleanup()
with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
    try:
        _check_profile_cleanup()
    except RuntimeError as error:
        assert "1 live processes" in str(error)
    else:
        raise AssertionError("unexpected retry with a live worker")
    finally:
        child.kill()
_check_profile_cleanup()
"""
    cli = "import subprocess,sys; subprocess.check_call([sys.executable, '-c', sys.argv[1]])"
    env = {**os.environ, "PYTHONPATH": str(omni.REPOSITORY / "src")}
    omni._run_profile([sys.executable, "-c", cli, runner], tmp_path, env, time.monotonic() + 15)
