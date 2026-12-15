"""Offline CLI coverage for the OpenRSI-AI-Infra-Bench adapter."""

import json
import subprocess
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import external_benchmark
from inferrsi.benchmark.external import openrsi

TASK = "example-tts-dual-mode"


@pytest.fixture
def suite(tmp_path):
    for kind in ("tts", "asr"):
        slug = f"example-{kind}-dual-mode"
        path = tmp_path / "tasks" / slug
        path.mkdir(parents=True)
        (path / "task.toml").write_text(
            f'[task]\nname = "rsi/{slug}"\ndescription = "Example"\n'
            f'[metadata]\ntags = ["sglang-omni", "{kind}"]\n[agent]\ntimeout_sec = 86400\n',
            encoding="utf-8",
        )
    (tmp_path / "manifest.json").write_text('{"task_count": 2}', encoding="utf-8")
    (tmp_path / "tasks" / "README.md").write_text("Task index", encoding="utf-8")
    return tmp_path


def cli(root, action, *options):
    args = ["benchmarks", "external", action, "--suite", "openrsi", "--root", str(root)]
    if action != "list":
        args.extend(["--task", TASK, "--output", str(root / "out"), "--gpus", "0"])
    return main([*args, *options])


@pytest.fixture
def harness(monkeypatch):
    result = dict(status="completed", best_score=1.0, best_round="agent-1", total_rounds=1)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        logs = Path(argv[argv.index("--logs-root") + 1])
        path = logs / "runs" / "example-run" / TASK / "final_result.json"
        path.parent.mkdir(parents=True)
        if result:
            data = {"agent": argv[argv.index("--agent") + 1], **result}
            if "raw" in data:
                path.write_text(data["raw"], encoding="utf-8")
            else:
                path.write_text(json.dumps(data), encoding="utf-8")
        return subprocess.CompletedProcess(argv, result.get("returncode", 0))

    monkeypatch.setattr(external_benchmark.subprocess, "run", run)
    return result, calls


def test_list(suite, capsys):
    assert cli(suite, "list") == 0
    tasks = json.loads(capsys.readouterr().out)
    assert [task["kind"] for task in tasks] == ["asr", "tts"]
    assert tasks[1]["task"] == TASK
    (suite / "tasks" / TASK / "task.toml").write_text("[task]", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli(suite, "list")
    assert exc.value.code == 2


def test_selfcheck(suite, harness, capsys):
    _, calls = harness
    assert cli(suite, "selfcheck") == 0
    directory = suite / "out" / "oracle"
    assert calls == [
        [
            "rsi-harness",
            "run",
            str(suite / "tasks" / TASK),
            "--agent",
            "oracle",
            "--gpus",
            "0",
            "--logs-root",
            str(directory / "logs"),
        ]
    ]
    result = json.loads(capsys.readouterr().out)
    assert result["verdict"] == "PASS"
    assert result == json.loads((suite / "out" / "selfcheck.json").read_text())
    assert (directory / result["final_result"]).is_file()
    with pytest.raises(SystemExit) as exc:
        cli(suite, "selfcheck")
    assert exc.value.code == 2
    assert len(calls) == 1


@pytest.mark.parametrize("score", [0.0, 1.23])
def test_agent(suite, harness, score, capsys):
    result, calls = harness
    result.update(best_score=score, timed_out=True)
    options = ["--model", "example-model", "--reasoning-effort", "high", "--agent-auth", "local"]
    assert cli(suite, "run", "--mode", "agent", "--agent", "codex", *options) == 0
    assert calls[0][-len(options) :] == options
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "graded" and report["best_score"] == score
    assert report["run_id"] == "example-run" and "verdict" not in report
    assert report["timed_out"] is True
    assert report["warnings"] == ["Agent budget exhausted; retaining completed score"]


@pytest.mark.parametrize(
    "update",
    [
        None,
        {"returncode": 1},
        {"agent": "other"},
        {"status": "no_valid_submission"},
        {"best_score": True},
        {"best_score": float("nan")},
        {"best_score": -1},
        {"best_round": "agent-2"},
        {"total_rounds": False},
    ],
)
def test_invalid_run(suite, harness, update, capsys):
    result, _ = harness
    if update is None:
        result.clear()
    else:
        result.update(update)
    assert cli(suite, "selfcheck") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "INCONCLUSIVE" and "best_score" not in report
    if report["status"] == "invalid_result":
        assert report["result_error"]
        assert "private-marker" not in report["result_error"]


@pytest.mark.parametrize(
    "raw,reason",
    [
        ('{"secret":"private-marker"', "RSI-Harness result is not valid JSON"),
        (
            '{"agent":"codex","status":"completed"}',
            "Missing or mismatched completed RSI-Harness run",
        ),
    ],
)
def test_invalid_result_records_safe_reason(suite, harness, raw, reason, capsys):
    harness[0].clear()
    harness[0].update(raw=raw)
    assert cli(suite, "selfcheck") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "invalid_result"
    assert report["result_error"] == reason
    assert "private-marker" not in (suite / "out" / "oracle" / "result.json").read_text()


def test_oracle_wrong_score(suite, harness, capsys):
    harness[0]["best_score"] = 0
    assert cli(suite, "run", "--mode", "oracle") == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "args",
    [
        ("--mode", "candidate"),
        ("--mode", "agent"),
        ("--mode", "oracle", "--runner-arg=--dry-run"),
        ("--mode", "oracle", "--gpus", "0,1"),
        ("--mode", "oracle", "--task", "../other"),
        ("--mode", "oracle", "--executor", "rootless"),
        ("--mode", "oracle", "--model", "example-model"),
        ("--mode", "agent", "--agent", "oracle"),
    ],
)
def test_reject_unsupported_before_execution(suite, harness, args):
    with pytest.raises(SystemExit) as exc:
        cli(suite, "run", *args)
    assert exc.value.code == 2
    assert not harness[1] and not (suite / "out").exists()


@pytest.mark.parametrize(
    "change", ["unmatched", "missing", "malformed", "count", "no_index", "no_tasks"]
)
def test_discovery_fails_closed(suite, change):
    manifest = suite / "tasks" / TASK / "task.toml"
    if change == "unmatched":
        (suite / "tasks" / "new-task").mkdir()
    elif change == "missing":
        manifest.unlink()
    elif change == "malformed":
        manifest.write_text("[invalid", encoding="utf-8")
    elif change == "count":
        (suite / "manifest.json").write_text('{"task_count": 3}', encoding="utf-8")
    elif change == "no_index":
        (suite / "manifest.json").unlink()
    else:
        (suite / "tasks").rename(suite / "tasks-away")
    with pytest.raises(
        ValueError,
        match="Invalid OpenRSI task|OpenRSI manifest|task count|tasks directory",
    ):
        openrsi.list_tasks(suite)


@pytest.mark.parametrize("flag", ["gpus", "agent", "model", "reasoning-effort", "agent-auth"])
def test_phibench_rejects_openrsi_flags(suite, harness, flag):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "benchmarks",
                "external",
                "run",
                "--root",
                str(suite),
                "--task",
                TASK,
                "--output",
                str(suite / "out"),
                "--mode",
                "agent",
                "--" + flag,
                "local" if flag == "agent-auth" else "example",
            ]
        )
    assert exc.value.code == 2
    assert not harness[1]


def test_runner_unavailable_is_retained(suite, monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("rsi-harness")

    monkeypatch.setattr(external_benchmark.subprocess, "run", unavailable)
    assert cli(suite, "selfcheck") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "runner_failed" and result["verdict"] == "INCONCLUSIVE"
    assert result == json.loads((suite / "out" / "oracle" / "result.json").read_text())


@pytest.mark.parametrize(
    "status,score,verdict",
    [
        ("graded", 1.0, "PASS"),
        ("graded", 0.0, "FAIL"),
        ("runner_failed", None, "INCONCLUSIVE"),
        ("invalid_result", None, "INCONCLUSIVE"),
    ],
)
def test_oracle_assessment_owned_by_benchmark(status, score, verdict):
    assert openrsi.assess_oracle({"status": status, "best_score": score})["verdict"] == verdict
