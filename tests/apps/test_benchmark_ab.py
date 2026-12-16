"""End-to-end A/B CLI using the task's real frozen protocol and CPU stand-in."""

import inspect
import json
import shlex
import shutil

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
from tests.benchmark.test_h3_optimization import TASK, _fixture_runner


def test_ab_freezes_inputs_runs_both_orders_and_uses_the_task_assessor(
    tmp_path, monkeypatch, capsys
):
    task = tmp_path / "task"
    shutil.copytree(registry.task_resources(TASK), task)
    (task / "runner.py").write_text(
        inspect.getsource(_fixture_runner) + "\nmain = _fixture_runner\n"
    )
    monkeypatch.setattr(registry, "task_resources", lambda _: task)
    base = task / "baseline.py"
    edits = tmp_path / "edits"
    assert (
        main(
            [
                "benchmarks",
                "variants",
                "--base",
                str(base),
                "--new",
                "a",
                "--new",
                "b",
                "--out",
                str(edits),
            ]
        )
        == 0
    )
    capsys.readouterr()
    for label, change in (("a", b"# good"), ("b", b"# reject")):
        (edits / f"{label}.py").write_bytes(base.read_bytes() + change)
    out = tmp_path / "ab"
    arguments = shlex.join(
        [
            "--model",
            str(tmp_path / "model"),
            "--omni",
            str(tmp_path / "omni"),
            "--gpus",
            "0,1",
            "--mode",
            "resident",
            "--queue",
            str(tmp_path / "q"),
        ]
    )
    assert (
        main(
            [
                "benchmarks",
                "ab",
                TASK,
                "--out",
                str(out),
                "--reverse",
                "--candidate",
                f"a={edits / 'a.py'}",
                "--candidate",
                f"b={edits / 'b.py'}",
                "--evaluation-args",
                arguments,
            ]
        )
        == 0
    )
    attempts = json.loads(capsys.readouterr().out)["attempts"]
    assert [r["name"] for r in attempts] == ["a", "b", "b", "a"]
    assert [r["score"] for r in attempts] == [2.0, None, None, 2.0]
    assert attempts[0]["sha256"] == attempts[-1]["sha256"]
    for attempt in attempts:
        folder = out / attempt["attempt"]
        assert (folder / "candidate.py").read_bytes() == (
            edits / (attempt["name"] + ".py")
        ).read_bytes()
        argv = json.loads((folder / "execution/execution.json").read_bytes())["argv"]
        assert "--fresh" in argv and "--final" not in argv
        assert json.loads((folder / "assessment.json").read_bytes())["status"] == attempt["status"]


def test_ab_disallows_unrelated_tasks(tmp_path):
    from types import SimpleNamespace

    from inferrsi.apps.workflows.benchmark_ab import run_ab

    with pytest.raises(ValueError, match="does not support"):
        run_ab(SimpleNamespace(task="qwen3-tts-npu", out=tmp_path / "ab"))
