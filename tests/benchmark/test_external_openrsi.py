"""Offline CLI coverage for the OpenRSI-AI-Infra-Bench adapter."""

import json
import subprocess
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import external_benchmark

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
    ],
)
def test_reject_unsupported_before_execution(suite, harness, args):
    with pytest.raises(SystemExit) as exc:
        cli(suite, "run", *args)
    assert exc.value.code == 2
    assert not harness[1] and not (suite / "out").exists()
