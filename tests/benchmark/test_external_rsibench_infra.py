"""Offline contracts for the RSIBench-Infra source adapter. No vendored task data."""

import hashlib
import json
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import external_benchmark, rsibench_preview
from inferrsi.benchmark.external import openrsi
from inferrsi.benchmark.external import rsibench_infra as lite

TASK = "infer-qwen3p8-27b"
MARKER = "SYNTHETIC_PRIVATE_SOLUTION"
TRAJECTORY = "SYNTHETIC_PRIVATE_TRAJECTORY"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def suite(tmp_path, monkeypatch):
    root = tmp_path / "suite"
    for name, engine in lite.TASKS.items():
        write(root / "tasks" / name / "task.yaml", {
            "schema_version": "1.4",
            "task": {"name": "rsibench/" + name},
            "environment": {"gpu_types": ["original"], "gpus": 1},
            "verifier": {"environment": {"gpus": 1}, "scoring": {"engine_repo": "/" + engine}},
        })
    write(root / "tasks" / TASK / "solution" / "example.json", MARKER)
    write(root / lite.PRESET, {
        "tasks": [{"path": f"tasks/{name}"} for name in lite.TASKS],
        "runtime": {"resources": {k: {"gpu_types": ["selected"]}
                                  for k in ("agent", "benchmark", "serve")}},
    })
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    monkeypatch.setattr(lite, "REVISION", git(root, "rev-parse", "HEAD"))
    return root


def cli(root, *extra, action="run", suite=lite.SUITE):
    args = ["benchmarks", "external", action, "--root", str(root)]
    if suite:
        args += ["--suite", suite]
    if action != "list":
        args += ["--task", TASK, "--output", str(root.parent / "out")]
    return main([*args, *extra])


def test_list(suite, capsys):
    assert cli(suite, action="list") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["upstream_revision"] == data["pinned_revision"] == lite.REVISION
    assert data["revision_match"]
    assert {t["task"]: t["engine"] for t in data["tasks"]} == lite.TASKS
    row = data["tasks"][0]
    assert row["declared_resources"]["serve"]["gpu_types"] == ["original"]
    assert row["effective_resources"]["serve"]["gpu_types"] == ["selected"]


@pytest.mark.parametrize("change", ["absent", "revision", "dirty", "untracked"])
def test_bad_checkout(suite, capsys, monkeypatch, change):
    if change == "absent":
        suite = suite.parent
    elif change == "revision":
        monkeypatch.setattr(lite, "REVISION", "0" * 40)
    elif change == "dirty":
        write(suite / lite.PRESET, {})
    else:
        write(suite / "extra.py", MARKER)
    assert cli(suite, action="list") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["revision_match"] == (change in ("dirty", "untracked"))
    assert report["error"] and report["tasks"] == []
    assert cli(suite, "--mode", "oracle", "--print-config") == 1
    assert not (suite.parent / "out").exists()


@pytest.mark.parametrize("change", ["id", "engine", "schema", "preset", "directory"])
def test_bad_contract(suite, change):
    path = suite / "tasks" / TASK / "task.yaml"
    obj = json.loads(path.read_text())
    if change == "id":
        obj["task"]["name"] = "wrong"
    elif change == "engine":
        obj["verifier"]["scoring"]["engine_repo"] = "other"
    elif change == "schema":
        obj["schema_version"] = "2"
    elif change == "preset":
        write(suite / lite.PRESET, {"tasks": []})
    else:
        (suite / "tasks" / "extra").mkdir()
    write(path, obj)
    with pytest.raises(ValueError):
        lite.list_tasks(suite)


@pytest.mark.parametrize("suite,options", [
    ("phibench", ["--print-config"]), (None, ["--print-config"]),
    ("openrsi", ["--print-config"]), (lite.SUITE, []),
    (lite.SUITE, ["--print-config", "--executor", "docker"]),
    (lite.SUITE, ["--print-config", "--agent", "example"]),
    (lite.SUITE, ["--print-config", "--gpus", "0"]),
    (lite.SUITE, ["--print-config", "--task", "../escape"]),
    (lite.SUITE, ["--print-config", "--runner-arg=--help"]),
    (lite.SUITE, ["--print-config", "--mode", "agent", "--agent", "example"]),
    (lite.SUITE, ["--print-config", "--mode", "candidate"]),
])
def test_reject_before_dispatch(tmp_path, monkeypatch, suite, options):
    def forbidden(*args, **kwargs):
        pytest.fail("dispatch should have stopped before suite access")
    monkeypatch.setattr(external_benchmark, "_openrsi_command", forbidden)
    monkeypatch.setattr(external_benchmark.phibench, "get_task", forbidden)
    monkeypatch.setattr(rsibench_preview, "_inspect", forbidden)
    with pytest.raises(SystemExit) as exc:
        cli(tmp_path / "source", "--mode", "oracle", *options, suite=suite)
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_reject_unknown_python_suite_and_selfcheck(tmp_path):
    with pytest.raises(ValueError, match="Unknown external"):
        external_benchmark.command(Namespace(suite="unknown"))
    with pytest.raises(SystemExit):
        cli(tmp_path / "source", action="selfcheck")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("executor", [[], ["--executor", "docker"]])
def test_existing_executor_defaults(tmp_path, monkeypatch, executor):
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["executor"])
        return {"status": "graded"}

    monkeypatch.setattr(external_benchmark.phibench, "get_task", lambda *args: TASK)
    monkeypatch.setattr(external_benchmark, "run_mode", capture)
    assert cli(tmp_path / "phi", "--mode", "noop", *executor, suite=None) == 0
    assert calls == ["docker"]
    monkeypatch.setattr(openrsi, "list_tasks", lambda _: [{"task": TASK}])

    def harness(argv, **kwargs):
        calls.append(argv[0])
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(external_benchmark.subprocess, "run", harness)
    assert cli(tmp_path / "open", "--mode", "oracle", "--gpus", "0", *executor,
               suite="openrsi") == 1
    assert calls == ["docker", "rsi-harness"]


@pytest.mark.parametrize("mode", ["oracle", "agent"])
def test_preview(suite, monkeypatch, capsys, mode):
    calls = []
    monkeypatch.setenv("FAKE_API_KEY", MARKER)
    monkeypatch.setattr(rsibench_preview.sys, "platform", "linux")

    def supervise(argv, cwd, env, stdout, stderr, deadline):
        calls.append(cwd)
        assert argv[:4] == ["/usr/bin/unshare", "--user", "--map-root-user", "--net"]
        assert "--print-config" in argv and "FAKE_API_KEY" not in env
        assert not list(Path(env["HOME"]).iterdir())
        assert (cwd / "tasks" / TASK / "solution/example.json").exists()
        assert argv[argv.index("--agent") + 1] == ("oracle" if mode == "oracle" else "codex")
        write(cwd / ".agents/workdir/agent/trajectory.json", TRAJECTORY)
        data = {"tasks": [{"path": str(cwd / "tasks" / TASK)}], "env": {"key": MARKER},
                "trajectory": TRAJECTORY,
                "verifier": {"kwargs": {"mode": "score"}}}
        if mode == "agent":
            assert argv[argv.index("--model") + 1] == "example/model"
            data["agents"] = [{"name": "codex", "model_name": "example/model"}]
        write(stdout, data)
        return {"status": "completed", "returncode": 0, "domain_empty": True}

    monkeypatch.setattr(rsibench_preview, "_supervise", supervise)
    extra = ["--agent", "codex", "--model", "example/model"] if mode == "agent" else []
    assert cli(suite, "--mode", mode, "--print-config", *extra) == 0
    out = suite.parent / "out"
    assert list(out.iterdir()) == [out / "preview.json"]
    text = (out / "preview.json").read_text()
    combined = text + capsys.readouterr().out
    assert MARKER not in combined and TRAJECTORY not in combined
    assert json.loads(text)["formal"] is False
    assert len(calls) == 1 and not calls[0].exists()


def test_isolation_failure_has_no_fallback(suite, monkeypatch, capsys):
    monkeypatch.setattr(rsibench_preview.sys, "platform", "linux")
    calls = []

    def fail(argv, *args):
        calls.append(argv)
        raise OSError(MARKER)

    monkeypatch.setattr(rsibench_preview, "_supervise", fail)
    assert cli(suite, "--mode", "oracle", "--print-config") == 1
    assert len(calls) == 1 and MARKER not in capsys.readouterr().out
    assert not (suite.parent / "out").exists()


@pytest.mark.parametrize("step", [True, False])
def test_read_trial(tmp_path, step):
    trial = tmp_path / "trial"
    root = trial / "steps/optimize" if step else trial
    write(trial / "config.json", {"task": {"path": f"tasks/{TASK}"},
                                 "verifier": {"kwargs": {"mode": "score"}}})
    write(trial / "result.json", {"task_name": TASK, "exception_info": None})
    path = root / "verifier/reward.json"
    scores = dict(deploy_success=1, accuracy_within_tolerance=1, grm_succ_quality=1.0,
                  performance_score=1.0, reward=1.0, sol_score=0.5, sol_score_valid=1,
                  sol_score_status="computed")
    write(path, scores)
    write(root / "agent/trajectory.json", TRAJECTORY)
    blob = b"synthetic compressed layer"
    digest = "sha256:" + hashlib.sha256(blob).hexdigest()
    diff = "sha256:" + "a" * 64
    meta = dict(layer_artifact="submit_oci.tar.gz", layer_sha256=digest, diff_id=diff)
    write(root / "artifacts/patch-metadata.json", meta)
    layer = root / "artifacts/submit_oci.tar.gz"
    layer.write_bytes(blob)

    def read(**kwargs):
        return lite.read_result(trial, TASK, upstream_revision=lite.REVISION, **kwargs)

    result = read()
    assert result["status"] == "graded" and result["formal"] is False
    assert result["layer_sha256"] == digest and result["diff_id"] == diff
    assert result["reward_file"] == path.relative_to(trial).as_posix()
    assert TRAJECTORY not in json.dumps(result)
    assert all(result[k] == v for k, v in scores.items())
    assert read(returncode=1)["status"] == "runner_failed"
    assert lite.read_result(trial, TASK, upstream_revision="wrong")["status"] == "invalid_result"
    write(trial / "result.json", {"task_name": TASK, "exception_info": {"message": MARKER}})
    assert read()["status"] == "runner_failed"
    write(trial / "result.json", {"task_name": "wrong"})
    assert read()["status"] == "invalid_result"
    write(trial / "result.json", {"task_name": TASK})
    layer.write_bytes(b"wrong layer")
    assert read()["status"] == "invalid_result"
    layer.write_bytes(blob)
    path.unlink()
    assert read()["status"] == "invalid_result"
    path.write_text("broken")
    assert read()["status"] == "invalid_result"
    write(path.parent / "infrastructure-error.json", {"message": MARKER})
    assert read()["status"] == "runner_failed"


@pytest.mark.parametrize("mode", ["smoke", "calibrate"])
def test_no_nonformal_grades(mode):
    data = lite._scores({f"{mode}_complete": 1}, mode)
    assert data["status"] == "ungraded"
    assert "reward" not in data and "sol_score" not in data


@pytest.mark.parametrize("gate", ["accuracy_within_tolerance", "grm_succ_quality",
                                  "rollout_gate_passed"])
def test_graded_zero(gate):
    raw = dict(deploy_success=1, accuracy_within_tolerance=1, grm_succ_quality=1,
               performance_score=1.5, reward=0, sol_score=0, sol_score_valid=1,
               sol_score_status="computed")
    raw[gate] = 0
    data = lite._scores(raw, "score")
    assert data["status"] == "graded"
    assert data["performance_score"] > 0 and data["sol_score"] == data["reward"] == 0


def test_deployment_failure_and_compliance_evidence():
    raw = dict(deploy_success=0, performance_score=0, reward=0, sol_score=0,
               sol_score_valid=1, sol_score_status="computed")
    assert lite._scores(raw, "score")["status"] == "ungraded"
    assert lite._scores(raw | {"grm_error": MARKER}, "score")["status"] == "ungraded"
    raw.update(deploy_success=1, accuracy_within_tolerance=1, performance_score=1.5,
               grm_gate_failed="grm_transferable_infra_optimization")
    data = lite._scores(raw, "score")
    assert data["status"] == "graded" and data["reason"] == "compliance_failed"
    assert data["grm_gate_failed"] == raw["grm_gate_failed"]
    with pytest.raises(ValueError):
        lite._scores(raw | {"grm_succ_quality": 1}, "score")
    with pytest.raises(ValueError):
        lite._scores(raw | {"grm_gate_failed": True}, "score")


def test_undefined_is_not_zero_or_missing():
    raw = dict(deploy_success=1, accuracy_within_tolerance=1, grm_succ_quality=1,
               performance_score=4, reward=4, sol_score=None, sol_score_valid=0,
               sol_score_status="undefined_nonpositive_or_nonfinite_denominator")
    result = lite._scores(raw, "score")
    assert result["status"] == "graded" and result["sol_score"] is None
    assert result["sol_score_valid"] == 0 and result["reward"] == 4
    del raw["grm_succ_quality"]
    assert lite._scores(raw, "score")["status"] == "ungraded"
    raw["grm_error"] = MARKER
    data = lite._scores(raw, "score")
    assert data["status"] == "ungraded" and MARKER not in json.dumps(data)
    for invalid in ({"reward": True}, {"reward": float("nan")}, {"performance_score": -1},
                    {"sol_score_valid": 1}, {"sol_score": 0}, {"sol_score_status": "computed"}):
        with pytest.raises(ValueError):
            lite._scores(raw | invalid, "score")
    del raw["sol_score"]
    with pytest.raises(KeyError):
        lite._scores(raw, "score")
