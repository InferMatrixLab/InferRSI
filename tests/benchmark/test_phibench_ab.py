"""One-command Φ-Bench A/B: draw, run identity, partial exit and score quality."""

import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


def load(name, directory=REPO / "tools/phibench"):
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AB = load("ab")
TASK = load("worker")


def entry(task, gpus=0):
    return {"bench": task.split("/")[0], "task": task.split("/")[1],
            "task_id": task, "gpus": gpus, "ref_speedup": 1.0,
            "reward_class": "performance", "package_root": "tasks/x/task"}


def plan():
    rows = []
    for index in range(4):
        rows.append(entry(f"kfc/g{index}", 1))
    for index in range(2):
        rows.append(entry(f"kfc/c{index}", 0))
    for index in range(2):
        rows.append(entry(f"lh/g{index}", 1))
    rows.append(entry("lh/c0", 0))
    for index in range(2):
        rows.append(entry(f"e2e/g{index}", 1))
    for row in rows:
        row["task"] = f"{row['bench']}/{row['task']}"
    return rows


def test_allocate_largest_remainder():
    assert AB.allocate({"a": 5, "b": 3, "c": 2}, 5) == {"a": 3, "b": 1, "c": 1}
    assert AB.allocate({"a": 1, "b": 1}, 1) == {"a": 1, "b": 0}


def test_select_keeps_the_suite_mix():
    suite = plan()
    for n in range(1, len(suite) + 1):
        chosen = AB.select(suite, n, 0)
        assert len(chosen) == n
        for bench in ("kfc", "lh", "e2e"):
            size = sum(row["task"].startswith(bench + "/") for row in suite)
            got = sum(row["task"].startswith(bench + "/") for row in chosen)
            assert abs(got - n * size / len(suite)) < 1


def test_select_is_reproducible_and_seed_changes_the_draw():
    suite = plan()
    first = [row["task"] for row in AB.select(suite, 5, 0)]
    assert first == [row["task"] for row in AB.select(suite, 5, 0)]
    assert first != [row["task"] for row in AB.select(suite, 5, 1)]


@pytest.mark.parametrize("n", [0, -1, 12])
def test_n_out_of_range(n):
    with pytest.raises(ValueError):
        AB.select(plan(), n, 0)


def arm(reward, patch=10, timed_out=False):
    return {"status": "graded", "reward": reward, "speedup": 1.0, "hard": [],
            "patch_bytes": patch, "tokens": 100, "landing_timed_out": timed_out}


def write_summary(out, task, *, run_id="run", plan_sha="plan", plugin_sha="plugin",
                  control=0.0, inferrsi=0.0, selfcheck="PASS", ref=1.0,
                  patch=10, finished=True):
    summary = {
        "task": task, "run_id": run_id, "plan_sha256": plan_sha,
        "plugin_sha256": plugin_sha,
        "steps": {"selfcheck": {"verdict": selfcheck}, "calibration": {"median": ref},
                  "probe": {"rc": 0, "status": "graded", "landing_exit": 0}},
    }
    if control is not None:
        summary["steps"]["control"] = arm(control, patch)
    if inferrsi is not None:
        summary["steps"]["inferrsi"] = arm(inferrsi, patch)
    if finished:
        summary["finished"] = "2026-11-28T00:00:00"
    path = out / "runs" / task.replace("/", "__") / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary))


def test_score_reports_quality_and_sensitivity(tmp_path):
    suite = plan()[:5]
    write_summary(tmp_path, "kfc/g0", control=0.0, inferrsi=0.5, patch=10)
    write_summary(tmp_path, "kfc/g1", control=0.4, inferrsi=0.4, selfcheck="FAIL", patch=10)
    write_summary(tmp_path, "kfc/g2", control=0.2, inferrsi=0.1, ref=None, patch=0)
    write_summary(tmp_path, "kfc/g3", control=None, inferrsi=0.3)
    result = AB.score_tasks(suite, tmp_path)
    assert result["scored"] == 3
    assert result["score"] == pytest.approx((0.5 + 0.4 + 0.1) / 3 - (0.0 + 0.4 + 0.2) / 3)
    assert result["quality"] == {
        "selfcheck_pass": 2, "selfcheck_fail": 1, "selfcheck_inconclusive": 0,
        "selfcheck_missing": 0, "no_calibration": 1, "empty_patch": 1, "timed_out": 0,
        "probe_exposed": 0,
        "source_anchor_unverified": 1,
    }
    assert result["sensitivity"]["exclude_no_calibration"] == pytest.approx(0.45 - 0.2)
    assert result["sensitivity"]["exclude_selfcheck_not_pass"] == pytest.approx(0.3 - 0.1)
    assert result["sensitivity"]["exclude_empty_patch"] == pytest.approx(0.45 - 0.2)
    assert [item["task"] for item in result["unscored"]] == ["kfc/g3", "kfc/c0"]


def test_reward_none_is_unscored_not_zero(tmp_path):
    write_summary(tmp_path, "kfc/g0", control=0.0, inferrsi=None)
    result = AB.score_tasks(plan()[:1], tmp_path)
    assert result["scored"] == 0 and result["score"] is None
    assert result["unscored"][0]["task"] == "kfc/g0"


def test_finished_requires_the_same_run_plan_and_plugin(tmp_path):
    ident = {"run_id": "run", "plan_sha256": "plan", "plugin_sha256": "plugin"}
    write_summary(tmp_path, "kfc/g0")
    assert AB.finished(AB.task_summary(tmp_path, "kfc/g0"), ident)
    assert not AB.finished(AB.task_summary(tmp_path, "kfc/g0"),
                           {**ident, "run_id": "other"})
    assert not AB.finished(AB.task_summary(tmp_path, "kfc/g0"),
                           {**ident, "plan_sha256": "other"})
    assert not AB.finished(AB.task_summary(tmp_path, "kfc/g0"),
                           {**ident, "plugin_sha256": "other"})
    write_summary(tmp_path, "kfc/c0", finished=False)
    assert not AB.finished(AB.task_summary(tmp_path, "kfc/c0"), ident)


def make_suite(tmp_path):
    root = tmp_path / "phibench"
    package = root / "tasks" / "kfc" / "fake" / "task"
    package.mkdir(parents=True)
    (package / "task.toml").write_text("[verifier]\ntimeout_sec = 60\n")
    (package / "tests").mkdir()
    (package / "tests" / "ref_speedup.txt").write_text("1.0\n")
    (package / "tests" / "verifier-correctness-manifest.json").write_text(
        json.dumps({"ref_speedup": 1.0}))
    (root / "tasks_index.json").write_text(json.dumps({"tasks": [{
        "bench": "kfc", "task": "fake", "package_root": "tasks/kfc/fake/task",
        "gpus": 0, "ref_speedup": 1.0, "reward_class": "performance",
    }]}))
    return root


@pytest.mark.parametrize("batch", [True, False], ids=["batch", "standalone"])
@pytest.mark.parametrize(("executable", "cli"), [
    ("/opt/bin/python", None),
    ("/tmp/RSI Workspace/bin/python", None),
    ("/tmp/RSI's/bin/python", None),
    (r"C:\RSI\venv\python.exe", None),
    ("/tmp/unused python", 'wrapper "two words" -m inferrsi'),
])
def test_cli_preserves_interpreter_and_explicit_arguments(tmp_path, monkeypatch, batch,
                                                          executable, cli):
    root = make_suite(tmp_path)
    monkeypatch.setattr(sys, "executable", executable)
    commands = []

    def capture(worker):
        if cli is not None:
            assert worker.args.cli == cli
        for action in ("selfcheck", "run"):
            commands.append(worker.cli_base(action, tmp_path / "result.json"))
        return 0

    def dispatch(args, chosen, run_dir, ident):
        argv = AB.worker_argv(args, chosen[0]["task"], run_dir, ident)
        assert TASK.main(argv[2:]) == 0

    monkeypatch.setattr(TASK.Worker, "run", capture)
    monkeypatch.setattr(AB, "run", dispatch)
    argv = ["--root", str(root), "--venv", str(root), "--agent-command", "unused"]
    if cli is not None:
        argv += ["--cli", cli]
    if batch:
        plugin = tmp_path / "plugin"
        plugin.mkdir()
        assert AB.main([*argv, "--plugin", str(plugin), "--out", str(tmp_path / "run"),
                        "--allow-partial"]) == 0
    else:
        assert TASK.main([*argv, "--runs", str(tmp_path / "runs"), "--task", "kfc/fake",
                          "--run-id", "run", "--plan-sha", "plan"]) == 0

    prefix = shlex.split(cli) if cli is not None else [executable, "-m", "inferrsi"]
    assert [cmd[:len(prefix) + 3] for cmd in commands] == [
        [*prefix, "benchmarks", "external", action] for action in ("selfcheck", "run")
    ]


@pytest.mark.parametrize("module", [AB, TASK])
def test_interrupted_atomic_write_preserves_the_old_file(tmp_path, monkeypatch, module):
    path = tmp_path / "nested" / "report.json"
    module.atomic_write(path, "原始")

    def interrupt(source, destination):
        assert destination == path
        assert source.parent == path.parent and source != path
        assert source.read_bytes() == "替换".encode()
        raise OSError("interrupted replacement")

    monkeypatch.setattr(module.os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted replacement"):
        module.atomic_write(path, "替换")
    assert path.read_bytes() == "原始".encode()


@pytest.mark.parametrize("truncated", [False, True])
def test_file_launch_and_real_worker_from_outside_checkout(tmp_path, monkeypatch, truncated):
    scripts = tmp_path / "standalone"
    scripts.mkdir()
    launcher, worker = (shutil.copy2(module.__file__, scripts) for module in (AB, TASK))
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.chdir(caller)
    scheduler = load(Path(launcher).stem, scripts)
    task = load(Path(worker).stem, scripts)
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    out = tmp_path / "run data"
    probe = Path(__file__).with_name("phibench_worker_probe.py")
    write_summary(tmp_path, "kfc/fake", finished=False)
    seed = "truncated" if truncated else str(tmp_path / "runs/kfc__fake/summary.json")
    prefix = shlex.join([sys.executable, str(probe), seed])
    result = subprocess.run([
        sys.executable, launcher, "--root", str(root), "--plugin", str(plugin),
        "--out", "../run data", "--cpu-prefix", prefix, "--max-attempts", "1",
        "--venv", str(root), "--agent-command", "unused", "--cli", "unused",
        "--no-calibration",
    ], cwd=caller, capture_output=True, timeout=30)
    log = (out / "logs/kfc__fake.log").read_text(encoding="utf-8")
    assert f"worker-start {out.resolve()}\n" in log
    assert f"worker-exit {int(truncated)}\n" in log, log
    assert result.returncode == (2 if truncated else 0), (log, result.stderr)
    assert not list(caller.iterdir())
    assert json.loads((out / "score.json").read_bytes())["scored"] == int(not truncated)
    summary = scheduler.task_summary(out, "kfc/fake")
    base = out / "runs/kfc__fake"
    if truncated:
        assert summary == {}
        assert "JSONDecodeError" in log and Path(worker).name in log
        assert (base / "summary.json").read_bytes() == b'{"steps":'
        with pytest.raises(json.JSONDecodeError):
            task.read_json(base / "summary.json")
        assert not (base / "suite").exists()
    else:
        assert scheduler.finished(summary, json.loads((out / "run.json").read_bytes()))
        assert (base / "suite/package/task.toml").is_file()


def test_task_worker_runs_the_whole_sequence_with_a_fake_cli(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_HOME", "HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(name, "test")
    root = make_suite(tmp_path)
    fake = tmp_path / "fake_cli.py"
    fake.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "def value(flag):\n"
        "    return args[args.index(flag) + 1]\n"
        "out = Path(value('--output'))\n"
        "if args[2] == 'selfcheck':\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    (out / 'selfcheck.json').write_text(json.dumps({'verdict': 'PASS'}))\n"
        "else:\n"
        "    mode = value('--mode')\n"
        "    target = out / mode\n"
        "    target.mkdir(parents=True, exist_ok=True)\n"
        "    reward = 1.0 if mode == 'oracle' else 0.5\n"
        "    (target / 'result.json').write_text(json.dumps({\n"
        "        'status': 'graded',\n"
        "        'score': {'reward': reward, 'speedup': 2.0, 'hard_fail_reasons': []},\n"
        "        'model_patch_bytes': 10,\n"
        "        'landing': {'exit_code': 0, 'seconds': 1},\n"
        "    }))\n"
        "    if mode == 'agent':\n"
        "        (target / 'landing.log').write_text('tokens used\\n100\\n')\n",
        encoding="utf-8",
    )
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "SKILL.md").write_text("x")
    runs = tmp_path / "runs"
    argv = [
        "--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
        "--plugin", str(plugin), "--executor", "docker",
        "--agent-command", "true",
        "--cli", shlex.join([sys.executable, str(fake)]), "--run-id", "run", "--plan-sha", "plan",
        "--plugin-sha", "plugin",
    ]
    code = TASK.main(argv)
    assert code == 0
    summary = json.loads((runs / "kfc__fake" / "summary.json").read_text())
    assert summary["finished"] and summary["run_id"] == "run"
    assert summary["steps"]["selfcheck"]["verdict"] == "PASS"
    assert summary["steps"]["calibration"]["median"] == 2.0
    assert (root / "tasks/kfc/fake/task/tests/ref_speedup.txt").read_text().strip() == "1.0"
    calibrated = runs / "kfc__fake" / "suite" / "package" / "tests" / "ref_speedup.txt"
    assert calibrated.read_text().strip() == "2"
    manifest = "tests/verifier-correctness-manifest.json"
    assert json.loads((root / "tasks/kfc/fake/task" / manifest).read_text())["ref_speedup"] == 1.0
    assert json.loads((calibrated.parent.parent / manifest).read_text())["ref_speedup"] == 2.0
    from inferrsi.benchmark.external.phibench import get_task
    assert get_task(runs / "kfc__fake/suite", "kfc/fake").package_root == calibrated.parent.parent
    assert summary["anchor_sha256"]["tests/ref_speedup.txt"]
    assert summary["steps"]["control"]["reward"] == 0.5
    assert summary["steps"]["inferrsi"]["reward"] == 0.5
    assert summary["steps"]["control"]["tokens"] == 100
    # A later run uses the same source clone without inheriting the calibrated anchor.
    second = tmp_path / "uncalibrated"
    uncalibrated_argv = list(argv)
    uncalibrated_argv[uncalibrated_argv.index("--runs") + 1] = str(second)
    assert TASK.main(uncalibrated_argv + ["--no-calibration"]) == 0
    other = json.loads((second / "kfc__fake" / "summary.json").read_text())
    assert "calibration" not in other["steps"]
    assert (second / "kfc__fake/suite/package/tests/ref_speedup.txt").read_text().strip() == "1.0"
    assert other["anchor_sha256"] != summary["anchor_sha256"]
    # A resume uses the persistent snapshot, and refuses unexpected anchor edits.
    assert TASK.main(argv) == 0
    calibrated.write_text("3.0\n")
    with pytest.raises(ValueError, match="anchors changed"):
        TASK.main(argv)


def test_task_worker_rejects_another_run(tmp_path):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    summary = runs / "kfc__fake" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"run_id": "other", "plan_sha256": "plan"}))
    args = SimpleNamespace(
        root=root, runs=runs, task="kfc/fake", venv=None, taskenv=None, plugin=None,
        agent_env=[], executor="docker", proot="proot", cli="x", pythonpath=None,
        bind=[], oracle_tolerance=0.03, max_attempts=1, no_calibration=False,
        run_id="run", plan_sha="plan", plugin_sha="plugin", agent_command="x",
    )
    with pytest.raises(SystemExit):
        TASK.Worker(args)


def test_main_score_only_uses_the_saved_task_list(tmp_path):
    root = make_suite(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({
        "run_id": "run", "plan_sha256": "plan", "plugin_sha256": None,
        "tasks": ["kfc/fake"], "n": 1, "seed": 3,
    }))
    write_summary(out, "kfc/fake", plugin_sha=None)
    assert AB.main(["--root", str(root), "--out", str(out), "--score-only"]) == 0
    result = json.loads((out / "score.json").read_text())
    assert result["tasks"] == 1 and result["scored"] == 1
    assert (result["n"], result["seed"]) == (1, 3)


def test_main_requires_allow_partial_for_an_unfinished_run(tmp_path, capsys):
    root = make_suite(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({
        "run_id": "run", "plan_sha256": "plan", "plugin_sha256": None,
        "tasks": ["kfc/fake"],
    }))
    assert AB.main(["--root", str(root), "--out", str(out), "--score-only"]) == 2
    assert AB.main(["--root", str(root), "--out", str(out), "--score-only",
                    "--allow-partial"]) == 0
    assert "未跑完或未出分" in capsys.readouterr().err


def test_main_refuses_an_existing_run_without_resume(tmp_path):
    root = make_suite(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({
        "run_id": "run", "plan_sha256": "plan", "plugin_sha256": "plugin",
        "tasks": ["kfc/fake"],
    }))
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    with pytest.raises(SystemExit):
        AB.main(["--root", str(root), "--out", str(out), "--plugin", str(plugin),
                 "--agent-command", "true"])


def test_main_resume_reuses_finished_tasks(tmp_path, monkeypatch, capsys):
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "SKILL.md").write_text("x")
    out = tmp_path / "run"
    calls = []

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        calls.append(tasks)
        for item in tasks:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"],
                          plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    argv = ["--root", str(root), "--out", str(out), "--plugin", str(plugin),
            "--agent-command", "true", "--executor", "rootless", "--n", "1",
            "--agent-env", "OPENAI_API_KEY", "--gpu-prefix", "gpu run --", "--no-calibration"]
    assert AB.main(argv) == 0
    assert any(calls)
    saved = json.loads((out / "run.json").read_text())
    assert saved["agent_env"] == ["OPENAI_API_KEY"]
    assert saved["gpu_prefix"] == "gpu run --" and saved["no_calibration"] is True
    first = capsys.readouterr().out
    assert "新跑 1 道" in first
    assert AB.main(["--resume", "--out", str(out)]) == 0
    second = capsys.readouterr().out
    assert "新跑 0 道、复用 1 道" in second


def test_a_new_seed_runs_a_new_sample(tmp_path, monkeypatch):
    root = tmp_path / "suite"
    root.mkdir()
    rows = [{"bench": "kfc", "task": f"t{index}", "gpus": index % 2,
             "package_root": f"tasks/kfc/t{index}", "ref_speedup": 1.0}
            for index in range(6)]
    (root / "tasks_index.json").write_text(json.dumps({"tasks": rows}))
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "SKILL.md").write_text("x")
    runs = []

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        for item in tasks:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"],
                          plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    for seed in (1, 2):
        out = tmp_path / f"ab-{seed}"
        assert AB.main(["--root", str(root), "--out", str(out), "--n", "3",
                        "--seed", str(seed), "--plugin", str(plugin),
                        "--agent-command", "true", "--executor", "rootless"]) == 0
        runs.append(json.loads((out / "run.json").read_text())["tasks"])
    assert runs[0] != runs[1]
    assert all(len(tasks) == 3 for tasks in runs)


def test_task_worker_retries_the_failed_arm_on_the_next_invocation(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_HOME", "HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(name, "test")
    root = make_suite(tmp_path)
    counter = tmp_path / "counter"
    counter.write_text("0")
    fake = tmp_path / "fake_cli.py"
    fake.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "def value(flag):\n"
        "    return args[args.index(flag) + 1]\n"
        "out = Path(value('--output'))\n"
        "if args[2] == 'selfcheck':\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    (out / 'selfcheck.json').write_text(json.dumps({'verdict': 'PASS'}))\n"
        "else:\n"
        "    mode = value('--mode')\n"
        "    target = out / mode\n"
        "    target.mkdir(parents=True, exist_ok=True)\n"
        "    arm = '--inferrsi-plugin' in args\n"
        f"    count = Path({str(counter)!r}).read_text()\n"
        "    status = 'graded'\n"
        "    if arm and count == '0':\n"
        "        status = 'error'\n"
        f"        Path({str(counter)!r}).write_text('1')\n"
        "    (target / 'result.json').write_text(json.dumps({\n"
        "        'status': status,\n"
        "        'score': {'reward': 0.5, 'speedup': 1.0, 'hard_fail_reasons': []},\n"
        "        'model_patch_bytes': 10,\n"
        "        'landing': {'exit_code': 0, 'seconds': 1},\n"
        "    }))\n",
        encoding="utf-8",
    )
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "SKILL.md").write_text("x")
    runs = tmp_path / "runs"
    argv = [
        "--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
        "--plugin", str(plugin), "--executor", "docker", "--agent-command", "true",
        "--cli", shlex.join([sys.executable, str(fake)]), "--run-id", "run", "--plan-sha", "plan",
        "--plugin-sha", "plugin", "--max-attempts", "2",
    ]
    assert TASK.main(argv) == 1
    first = json.loads((runs / "kfc__fake" / "summary.json").read_text())
    assert "finished" not in first
    assert first["attempts"]["inferrsi"] == 1
    assert TASK.main(argv) == 0
    second = json.loads((runs / "kfc__fake" / "summary.json").read_text())
    assert second["finished"] and second["attempts"]["inferrsi"] == 2


def test_main_refuses_a_non_empty_out_without_a_run(tmp_path):
    root = make_suite(tmp_path)
    out = tmp_path / "not-a-run"
    out.mkdir()
    (out / "keep.txt").write_text("do not clobber")
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    with pytest.raises(SystemExit):
        AB.main(["--root", str(root), "--out", str(out), "--plugin", str(plugin),
                 "--agent-command", "true"])
    assert (out / "keep.txt").read_text() == "do not clobber"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux /proc and signals")
@pytest.mark.parametrize("ignore_term,detached,late_fork", [
    (False, False, False), (True, False, False), (True, True, False), (False, True, True),
])
def test_run_process_kills_the_whole_group_on_timeout(
        tmp_path, monkeypatch, ignore_term, detached, late_fork):
    monkeypatch.setattr(TASK, "TERMINATE_GRACE", 0.3)
    pid_file = tmp_path / "child.pid"
    fork_file = tmp_path / "fork.pid"
    script = tmp_path / "hang.py"
    child = ("import os,signal,time;"
             + ("signal.signal(signal.SIGTERM, signal.SIG_IGN);" if ignore_term else "")
             + f"open({str(pid_file)!r},'w').write(str(os.getpid()));time.sleep(30)")
    if late_fork:
        grandchild = ("import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                      f"open({str(fork_file)!r},'w').write(str(os.getpid()));time.sleep(30)")
        child = ("import os,signal,subprocess,sys,time\n"
                 f"signal.signal(signal.SIGTERM, lambda *_: subprocess.Popen("
                 f"[sys.executable,'-c',{grandchild!r}]))\n"
                 f"open({str(pid_file)!r},'w').write(str(os.getpid()))\n"
                 "time.sleep(30)\n")
    script.write_text("import subprocess,sys,time\n"
                      f"subprocess.Popen([sys.executable, '-c', {child!r}], "
                      f"start_new_session={detached!r})\n"
                      "time.sleep(30)\n", encoding="utf-8")
    code, timed_out = TASK.run_process([sys.executable, str(script)], tmp_path / "hang.log",
                                       1.0, tmp_path, dict(os.environ))
    assert code is None and timed_out
    time.sleep(0.5)
    pids = [int(pid_file.read_text())]
    if late_fork:
        assert fork_file.is_file(), "child must fork during the SIGTERM grace period"
        pids.append(int(fork_file.read_text()))
    try:
        for pid in pids:
            state = TASK.process_state(pid)
            assert state is None or state[0] == "Z"
    finally:
        for pid in pids:
            state = TASK.process_state(pid)
            if state is not None and state[0] != "Z":
                os.kill(pid, signal.SIGKILL)


def test_a_probe_that_exposes_grading_assets_is_not_scored(tmp_path):
    write_summary(tmp_path, "kfc/g0", control=0.0, inferrsi=0.5)
    path = tmp_path / "runs" / "kfc__g0" / "summary.json"
    summary = json.loads(path.read_text())
    summary["steps"]["probe"] = {"status": "graded", "grading_assets_exposed": True}
    path.write_text(json.dumps(summary))
    result = AB.score_tasks(plan()[:1], tmp_path)
    assert result["scored"] == 0 and result["score"] is None
    assert result["quality"]["probe_exposed"] == 1
    assert result["unscored"][0]["state"] == "probe_failed"


def test_resume_rejects_a_different_plan(tmp_path):
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    out = tmp_path / "run"

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        for item in tasks:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"],
                          plugin_sha=ident["plugin_sha256"])

    original = AB.run_pool
    AB.run_pool = fake_run_pool
    try:
        assert AB.main(["--root", str(root), "--out", str(out), "--n", "1",
                        "--plugin", str(plugin), "--agent-command", "true",
                        "--executor", "rootless"]) == 0
    finally:
        AB.run_pool = original
    with pytest.raises(SystemExit):
        AB.main(["--resume", "--out", str(out), "--n", "2"])


def test_a_real_run_with_an_unfinished_task_exits_2(tmp_path, monkeypatch, capsys):
    root = tmp_path / "suite"
    root.mkdir()
    rows = [{"bench": "kfc", "task": f"t{index}", "gpus": 0,
             "package_root": f"tasks/kfc/t{index}", "ref_speedup": 1.0}
            for index in range(2)]
    (root / "tasks_index.json").write_text(json.dumps({"tasks": rows}))
    plugin = tmp_path / "plugin"
    plugin.mkdir()

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        done = [item for item in tasks if item["task"] == "kfc/t0"]
        for item in done:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"],
                          plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    argv = ["--root", str(root), "--out", str(tmp_path / "run"), "--plugin", str(plugin),
            "--agent-command", "true", "--executor", "rootless"]
    assert AB.main(argv) == 2
    assert "未跑完或未出分" in capsys.readouterr().err
    assert AB.main(argv + ["--resume", "--allow-partial"]) == 0


def test_main_rejects_docker_for_the_ab_run(tmp_path):
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    with pytest.raises(SystemExit):
        AB.main(["--root", str(root), "--out", str(tmp_path / "run"), "--plugin", str(plugin),
                 "--agent-command", "true", "--executor", "docker"])


def test_resume_reruns_an_unfinished_task_with_saved_options(tmp_path, monkeypatch, capsys):
    root = tmp_path / "suite"
    root.mkdir()
    rows = [
        {"bench": "kfc", "task": "t0", "gpus": 0, "package_root": "tasks/kfc/t0",
         "ref_speedup": 1.0},
        {"bench": "kfc", "task": "t1", "gpus": 1, "package_root": "tasks/kfc/t1",
         "ref_speedup": 1.0},
    ]
    (root / "tasks_index.json").write_text(json.dumps({"tasks": rows}))
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    calls = []

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        calls.append((workers, prefix, list(args.agent_env)))
        target = "kfc/t0" if len(calls) <= 2 else "kfc/t1"
        for item in tasks:
            if item["task"] == target:
                write_summary(run_dir, item["task"], run_id=ident["run_id"],
                              plan_sha=ident["plan_sha256"],
                              plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    out = tmp_path / "run"
    argv = ["--root", str(root), "--out", str(out), "--plugin", str(plugin),
            "--agent-command", "true", "--executor", "rootless",
            "--gpu-workers", "1", "--cpu-workers", "1", "--gpu-prefix", "gpu run --",
            "--agent-env", "OPENAI_API_KEY", "--max-attempts", "1"]
    assert AB.main(argv) == 2
    capsys.readouterr()
    assert AB.main(["--resume", "--out", str(out)]) == 0
    assert calls and all(worker == 1 for worker, _, _ in calls)
    assert any(prefix == "gpu run --" for _, prefix, _ in calls)
    assert all(env == ["OPENAI_API_KEY"] for _, _, env in calls)


def test_venv_copy_does_not_share_writable_files(tmp_path):
    venv = tmp_path / "venv"
    (venv / "lib").mkdir(parents=True)
    (venv / "lib" / "value.py").write_text("original")
    copy = TASK.venv_copy(venv, tmp_path / "scratch", [])
    (copy / "lib" / "value.py").write_text("changed in the step")
    assert (venv / "lib" / "value.py").read_text() == "original"


def test_timeout_escalates_after_parent_exit_without_killing_a_recycled_pid(tmp_path, monkeypatch):
    class Process:
        pid = 10

        def __init__(self):
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("fake-cli", timeout)
            return 0

        def poll(self):
            return 0  # The CLI has exited, but its detached child is alive.

    states = {10: ("Z", "parent"), 11: ("S", "child"), 12: ("S", "recycled")}
    signals = []

    def send(pid, sig):
        signals.append((pid, sig))
        states[pid] = ("Z", states[pid][1])

    monkeypatch.setattr(TASK.subprocess, "Popen", lambda *a, **kw: Process())
    monkeypatch.setattr(TASK, "kill_tree", lambda *a: {10: "parent", 11: "child", 12: "old"})
    monkeypatch.setattr(TASK, "kill_group", lambda *a: {})
    monkeypatch.setattr(TASK, "process_state", states.get)
    monkeypatch.setattr(TASK, "TERMINATE_GRACE", 0)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(TASK.os, "kill", send)
    assert TASK.run_process(["fake-cli"], tmp_path / "step.log", 1, tmp_path, {}) == (None, True)
    assert signals == [(11, signal.SIGKILL)]


@pytest.mark.parametrize("change", [
    {"landing_exit": 1}, {"landing_exit": None}, {"rc": 1}, {"rc": None},
    {"timed_out": True}, {"landing_timed_out": True}, {"status": "error"},
    {"grading_assets_exposed": True},
])
@pytest.mark.parametrize("resume", [False, True])
def test_failed_probe_stops_new_and_resumed_workers(tmp_path, monkeypatch, change, resume):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    probe = {"rc": 0, "status": "graded", "landing_exit": 0,
             "grading_assets_exposed": False, **change}
    if resume:
        path = runs / "kfc__fake" / "summary.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"run_id": "run", "plan_sha256": "plan",
                                    "steps": {"probe": probe}}))
    calls = []

    def mode(self, mode, out, extra, step, timeout):
        calls.append(step)
        assert step == "probe", "failed probe must never launch an arm or calibration"
        return probe

    monkeypatch.setattr(TASK.Worker, "mode", mode)
    assert TASK.main(["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
                      "--executor", "docker", "--agent-command", "true",
                      "--run-id", "run", "--plan-sha", "plan"]) == 1
    assert calls == ([] if resume else ["probe"])
    saved = json.loads((runs / "kfc__fake" / "summary.json").read_text())
    assert saved["probe_failed"] is True
    assert set(saved["steps"]) == {"probe"}


@pytest.mark.parametrize("probe", [None, {}, {"rc": 0, "status": "graded", "landing_exit": 1},
                                      {"rc": 0, "status": "graded", "landing_exit": 0,
                                       "landing_timed_out": True}])
def test_scoring_rejects_failed_or_missing_probe_even_with_graded_arms(tmp_path, probe):
    write_summary(tmp_path, "kfc/g0", control=0.1, inferrsi=0.9)
    path = tmp_path / "runs" / "kfc__g0" / "summary.json"
    summary = json.loads(path.read_text())
    summary["steps"]["probe"] = probe
    path.write_text(json.dumps(summary))
    result = AB.score_tasks(plan()[:1], tmp_path)
    assert result["scored"] == 0 and result["score"] is None
    assert result["unscored"][0]["state"] == "probe_failed"


@pytest.mark.parametrize("field,value", [("gpus", 1), ("package_root", "tasks/changed"),
                                         ("reward_class", "changed"), ("revision", "new")])
def test_resume_rejects_same_name_task_index_drift(tmp_path, monkeypatch, field, value):
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    out = tmp_path / "run"
    calls = []

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        calls.extend(tasks)
        for item in tasks:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"], plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    assert AB.main(["--root", str(root), "--out", str(out), "--plugin", str(plugin),
                    "--agent-command", "true"]) == 0
    saved = json.loads((out / "run.json").read_text())
    assert saved["task_entries"][0]["gpus"] == 0
    assert saved["task_index_sha256"]
    index_path = root / "tasks_index.json"
    index = json.loads(index_path.read_text())
    if field == "revision":
        index[field] = value  # Top-level suite identity is covered too.
    else:
        index["tasks"][0][field] = value
    index_path.write_text(json.dumps(index))
    calls.clear()
    with pytest.raises(SystemExit, match="2"):
        AB.main(["--resume", "--out", str(out)])
    assert not calls
    assert json.loads((out / "run.json").read_text()) == saved
    assert AB.main(["--score-only", "--out", str(out)]) == 0
    score = json.loads((out / "score.json").read_text())
    assert score["rows"][0]["device"] == "CPU"
    assert score["rows"][0]["class"] == "performance"


@pytest.mark.parametrize("override", [
    ["--cli", "different-command -m inferrsi"],
    ["--taskenv-change"], ["--executor", "docker"], ["--oracle-tolerance", "0.2"],
    ["--max-attempts", "2"], ["--max-attempts", "3"], ["--gpu-workers", "4"], ["--seed", "0"],
])
def test_resume_rejects_taskenv_edits_and_explicit_overrides(tmp_path, monkeypatch, override):
    root = make_suite(tmp_path)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    taskenv = tmp_path / "taskenv.json"
    taskenv.write_text(json.dumps({"kfc/fake": {"replace": ["original"]}}))
    out = tmp_path / "run"
    calls = []

    def fake_run_pool(args, tasks, run_dir, ident, workers, prefix):
        calls.extend(tasks)
        for item in tasks:
            write_summary(run_dir, item["task"], run_id=ident["run_id"],
                          plan_sha=ident["plan_sha256"], plugin_sha=ident["plugin_sha256"])

    monkeypatch.setattr(AB, "run_pool", fake_run_pool)
    assert AB.main(["--root", str(root), "--out", str(out), "--plugin", str(plugin),
                    "--agent-command", "true", "--taskenv", str(taskenv), "--max-attempts", "1",
                    "--cli", 'runner "saved argument" -m inferrsi',
                    "--gpu-workers", "1", "--seed", "1", "--oracle-tolerance", "0.1"]) == 0
    saved = json.loads((out / "run.json").read_text())
    assert saved["taskenv_sha256"]
    # The unchanged file and omitted flags resume normally.
    assert AB.main(["--resume", "--out", str(out)]) == 0
    calls.clear()
    if override == ["--taskenv-change"]:
        taskenv.write_text(json.dumps({"kfc/fake": {"replace": ["changed"]}}))
        override = []
    with pytest.raises(SystemExit, match="2"):
        AB.main(["--resume", "--out", str(out), *override])
    assert not calls
    assert json.loads((out / "run.json").read_text()) == saved


def test_worker_refuses_taskenv_changed_after_batch_planning(tmp_path):
    root = make_suite(tmp_path)
    taskenv = tmp_path / "taskenv.json"
    taskenv.write_text("{}")
    with pytest.raises(SystemExit, match="taskenv content changed"):
        TASK.main(["--root", str(root), "--runs", str(tmp_path / "runs"),
                   "--task", "kfc/fake", "--executor", "docker", "--agent-command", "true",
                   "--run-id", "run", "--plan-sha", "plan", "--taskenv", str(taskenv),
                   "--taskenv-sha", "not-the-current-digest"])


@pytest.mark.parametrize("copy_kind", ["deepcopy", "copybinds"])
def test_copy_failure_is_saved_as_a_failed_probe(tmp_path, monkeypatch, copy_kind):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    taskenv = tmp_path / "taskenv.json"
    taskenv.write_text(json.dumps({"kfc/fake": {"copybinds": [["source", "/model"]]}}))

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["cp", "-a"])

    if copy_kind == "deepcopy":
        monkeypatch.setattr(TASK, "venv_copy", fail)
        options = ["--executor", "rootless", "--venv", str(tmp_path / "venv")]
    else:
        monkeypatch.setattr(TASK.subprocess, "run", fail)
        options = ["--executor", "docker", "--taskenv", str(taskenv)]
    assert TASK.main(["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
                      "--agent-command", "true", "--run-id", "run", "--plan-sha", "plan",
                      *options]) == 1
    summary = json.loads((runs / "kfc__fake" / "summary.json").read_text())
    assert summary["probe_failed"]
    assert summary["steps"]["probe"]["error"] == "step_setup_failed"
    assert summary["steps"]["probe"]["error_type"] == "CalledProcessError"
    assert "control" not in summary["steps"]


def test_failed_cleanup_retains_environment_and_blocks_retry_and_score(tmp_path, monkeypatch):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    environment = runs / "kfc__fake" / ".scratch" / "venv"
    calls = []

    def copy(*args):
        environment.mkdir(parents=True)
        (environment / "keep").write_text("still owned by a surviving process")
        return environment

    def fail(*args):
        calls.append(True)
        raise TASK.ProcessCleanupError("surviving process")

    monkeypatch.setattr(TASK, "venv_copy", copy)
    monkeypatch.setattr(TASK, "run_process", fail)
    argv = ["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
            "--venv", str(tmp_path / "base-venv"), "--agent-command", "true",
            "--run-id", "run", "--plan-sha", "plan"]
    with pytest.raises(TASK.ProcessCleanupError):
        TASK.main(argv)
    assert (environment / "keep").is_file()
    summary_path = runs / "kfc__fake" / "summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["cleanup_failed"] and summary["finished"]
    assert TASK.main(argv) == 1
    assert calls == [True]
    # Even existing graded arms cannot credit a task with failed cleanup.
    summary["steps"].update(control=arm(0.1), inferrsi=arm(0.9),
                             probe={"rc": 0, "status": "graded", "landing_exit": 0})
    summary_path.write_text(json.dumps(summary))
    result = AB.score_tasks([{"task": "kfc/fake"}], tmp_path)
    assert result["scored"] == 0 and result["unscored"][0]["state"] == "cleanup_failed"


def test_group_cleanup_includes_a_later_fork_after_its_leader_exited(monkeypatch):
    signals = []
    states = {11: ("S", "later-fork")}
    monkeypatch.setattr(TASK, "process_state", states.get)
    monkeypatch.setattr(TASK, "_children", lambda pid, **kw: [11])
    monkeypatch.setattr(TASK.os, "killpg", lambda pid, sig: signals.append((pid, sig)),
                        raising=False)
    assert TASK.kill_group(10, signal.SIGTERM, "original-leader") == {11: "later-fork"}
    assert signals == [(10, signal.SIGTERM)]
    states[10] = ("S", "recycled-leader")
    assert TASK.kill_group(10, signal.SIGTERM, "original-leader") == {}
    assert len(signals) == 1


@pytest.mark.parametrize("interruption", ["between_anchors", "after_anchors", "receipt_save"])
def test_interrupted_calibration_refuses_resume_and_scoring(tmp_path, monkeypatch, interruption):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    calls = []

    def mode(self, mode, out, extra, step, timeout):
        calls.append(step)
        if mode == "oracle":
            target = out / "oracle"
            target.mkdir(parents=True)
            (target / "result.json").write_text(json.dumps({
                "status": "graded", "score": {"speedup": 2.0, "reward": 1,
                                               "hard_fail_reasons": []}}))
        return {"rc": 0, "status": "graded", "landing_exit": 0}

    original_write = TASK.atomic_write
    original_ref = TASK.Worker.write_ref
    original_save = TASK.Worker.save

    def write(path, text):
        if path.name == "verifier-correctness-manifest.json":
            raise KeyboardInterrupt("interrupted between anchor writes")
        original_write(path, text)

    def write_ref(self, measured):
        original_ref(self, measured)
        raise KeyboardInterrupt("interrupted after anchor writes")

    def save(self):
        if "calibration" in self.summary["steps"]:
            raise KeyboardInterrupt("interrupted before receipt replace")
        original_save(self)

    monkeypatch.setattr(TASK.Worker, "mode", mode)
    if interruption == "between_anchors":
        monkeypatch.setattr(TASK, "atomic_write", write)
    elif interruption == "after_anchors":
        monkeypatch.setattr(TASK.Worker, "write_ref", write_ref)
    else:
        monkeypatch.setattr(TASK.Worker, "save", save)
    argv = ["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
            "--executor", "docker", "--agent-command", "true", "--run-id", "run",
            "--plan-sha", "plan"]
    with pytest.raises(KeyboardInterrupt):
        TASK.main(argv)
    summary_path = runs / "kfc__fake" / "summary.json"
    saved = json.loads(summary_path.read_text())
    assert saved["calibration_pending"] and saved["anchor_sha256"]
    assert "calibration" not in saved["steps"]
    package = runs / "kfc__fake/suite/package"
    assert (package / "tests/ref_speedup.txt").read_text().strip() == "2"
    manifest = json.loads((package / "tests/verifier-correctness-manifest.json").read_text())
    assert manifest["ref_speedup"] == (1.0 if interruption == "between_anchors" else 2.0)
    assert (root / "tasks/kfc/fake/task/tests/ref_speedup.txt").read_text().strip() == "1.0"
    calls.clear()
    assert TASK.main(argv) == 1
    assert not calls
    assert json.loads(summary_path.read_text()) == saved
    ident = {"run_id": "run", "plan_sha256": "plan", "plugin_sha256": None}
    assert AB.finished(saved, ident)  # No wrapper/resource allocation on an outer retry.
    monkeypatch.setattr(AB, "run_pool", lambda *args: pytest.fail("blocked task launched a pool"))
    counts = AB.run(SimpleNamespace(max_attempts=3), [{"task": "kfc/fake"}], tmp_path, ident)
    assert counts["new"] == [] and counts["reused"] == ["kfc/fake"]
    result = AB.score_tasks([{"task": "kfc/fake"}], tmp_path, ident)
    assert result["scored"] == 0
    assert result["unscored"][0]["state"] == "calibration_pending"


@pytest.mark.parametrize("anchor", ["ref_speedup.txt", "verifier-correctness-manifest.json"])
def test_no_calibration_rejects_source_anchor_mismatching_index(tmp_path, monkeypatch, anchor):
    root = make_suite(tmp_path)
    source = root / "tasks/kfc/fake/task/tests" / anchor
    source.write_text("4.0\n" if anchor.endswith(".txt") else json.dumps({"ref_speedup": 4.0}))
    monkeypatch.setattr(TASK.Worker, "mode", lambda *args: pytest.fail("must not launch a step"))
    runs = tmp_path / "runs"
    assert TASK.main(["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
                      "--executor", "docker", "--no-calibration", "--agent-command", "true",
                      "--run-id", "run", "--plan-sha", "plan"]) == 1
    summary = json.loads((runs / "kfc__fake/summary.json").read_text())
    assert summary["source_anchor_matches_index"] is False
    assert summary["anchor_source_failed"]
    result = AB.score_tasks([{"task": "kfc/fake"}], tmp_path)
    assert result["scored"] == 0 and result["unscored"][0]["state"] == "anchor_source_failed"


def test_unknown_source_anchor_is_visible_in_score_quality(tmp_path):
    write_summary(tmp_path, "kfc/g0", ref=None)
    result = AB.score_tasks(plan()[:1], tmp_path)
    assert result["quality"]["no_calibration"] == 1
    assert result["quality"]["source_anchor_unverified"] == 1
    assert "源锚点未验证 1" in AB.render(result, None)


def test_existing_snapshot_without_anchor_receipt_refuses_resume(tmp_path, monkeypatch):
    root = make_suite(tmp_path)
    runs = tmp_path / "runs"
    args = SimpleNamespace(root=root, runs=runs, task="kfc/fake", taskenv=None,
                           venv=None, executor="docker", plugin=None, agent_env=[],
                           run_id="run", plan_sha="plan", plugin_sha=None)
    worker = TASK.Worker(args)
    worker.prepare_suite()
    del worker.summary["anchor_sha256"]
    worker.save()
    monkeypatch.setattr(TASK.Worker, "mode", lambda *args: pytest.fail("must not launch a step"))
    with pytest.raises(ValueError, match="no durable anchor receipt"):
        TASK.Worker(args).run()


@pytest.mark.parametrize("unknown_source", ["ref", "manifest"])
@pytest.mark.parametrize("unknown_value", ["not-a-number", float("nan"), float("inf"),
                                          -float("inf"), None],
                         ids=["malformed", "nan", "inf", "negative-inf", "missing-value"])
def test_known_anchor_conflict_dominates_unknown_source(
        tmp_path, monkeypatch, unknown_source, unknown_value):
    root = make_suite(tmp_path)
    package = root / "tasks/kfc/fake/task"
    ref = package / "tests/ref_speedup.txt"
    manifest = package / "tests/verifier-correctness-manifest.json"
    ref.write_text(str(unknown_value) if unknown_source == "ref" else "4.0\n")
    manifest.write_text(json.dumps({
        "ref_speedup": unknown_value if unknown_source == "manifest" else 4.0}))
    monkeypatch.setattr(TASK.Worker, "mode", lambda *a: pytest.fail("must not launch a step"))
    runs = tmp_path / "runs"
    assert TASK.main(["--root", str(root), "--runs", str(runs), "--task", "kfc/fake",
                      "--executor", "docker", "--no-calibration", "--agent-command", "true",
                      "--run-id", "run", "--plan-sha", "plan"]) == 1
    path = runs / "kfc__fake/summary.json"
    summary = json.loads(path.read_text())
    assert summary["source_anchor_matches_index"] is False
    assert summary["anchor_source_failed"] and not summary["steps"]
    # A known conflict must reject scoring even if graded arm records already exist.
    summary["steps"].update(control=arm(0.1), inferrsi=arm(0.9),
                             probe={"rc": 0, "status": "graded", "landing_exit": 0})
    path.write_text(json.dumps(summary))
    result = AB.score_tasks([{"task": "kfc/fake"}], tmp_path)
    assert result["scored"] == 0 and result["score"] is None
    assert result["unscored"][0]["state"] == "anchor_source_failed"


@pytest.mark.parametrize("unknown_source", ["ref", "manifest"])
def test_unknown_anchor_without_conflict_stays_unknown(tmp_path, unknown_source):
    root = make_suite(tmp_path)
    package = root / "tasks/kfc/fake/task"
    if unknown_source == "ref":
        (package / "tests/ref_speedup.txt").write_text("NaN")
    else:
        (package / "tests/verifier-correctness-manifest.json").write_text(
            json.dumps({"ref_speedup": "invalid"}))
    worker = SimpleNamespace(root=root, entry=TASK.task_entry(root, "kfc/fake"))
    assert TASK.Worker.anchors_match_index(worker) is None
