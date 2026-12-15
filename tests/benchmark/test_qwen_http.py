"""Device-free contract tests for the full HTTP task and its two Codex conditions."""

import json
import py_compile
import runpy
import shutil

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import benchmark_compare
from inferrsi.harness.executor import run_task_protocol
from tools.experiments import qwen_http_pair as pair


def put(root, name, obj):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pair.write(path, obj)


def fixture_ci(path, model, *, latency=5, ssim=0.99, psnr=40, skip=False, patch=""):
    passed = ssim >= 0.99 and float(psnr) >= 40
    problem = "" if passed else "<failure/>"
    path.mkdir(parents=True)
    (path / "pytest.xml").write_text(
        '<testsuites><testsuite><testcase name="test_turbo_http_performance">'
        + ("<skipped/>" if skip else "") + '</testcase>'
        '<testcase name="test_qwen_image_21_matches_reference">' + problem
        + '</testcase></testsuite></testsuites>', encoding="utf-8")
    status = "M  vllm_omni/a.py" if patch else ""
    for file in ("performance/server.json", "accuracy/native/server.json"):
        put(path, file, {"commit": pair.SPEC["revision"], "status": status,
                         "checkout": "/engine", "import": "/engine/vllm_omni/__init__.py",
                         "command": ["python", "-m", "vllm_omni.entrypoints.cli.main", "serve",
                                     str(model), "--omni", "--host", "127.0.0.1", "--port", "8000",
                                     "--served-model-name", pair.SPEC["model"], "--enforce-eager",
                                     "--dtype", "bfloat16", "--num-gpus", "1",
                                     "--tensor-parallel-size", "1", "--usp", "1",
                                     "--max-num-seqs", "1"]})
    counts = {"completed_requests": 6, "failed_requests": 0}
    put(path, "performance/summary.json", {
        **counts, "model": pair.SPEC["model"], "latency_median_s": latency,
        "png_level": 6, "output_compression": 33})
    client = {**counts, "latency_median": latency, "model": pair.SPEC["model"],
              "endpoint": "/v1/images/generations", "task": "t2i"}
    put(path, "performance/prompts.json", client)
    put(path, "performance/warmup.json", {**client, "completed_requests": 2})
    assets = {"path": str(model)}
    put(path, "performance/protocol.json", {"assets": assets, "sigmas": pair.SPEC["sigmas"]})
    put(path, "performance/manifest.json",
        [{"seed": seed, "size": [1024, 1024], "mode": "RGBA"} for seed in range(42, 48)])
    put(path, "accuracy/accuracy.json", {
        "model": pair.SPEC["model"], "case": "t2i", "metrics": {"ssim": ssim, "psnr_db": psnr},
        "accuracy_passed": passed})
    put(path, "accuracy/reference/reference.json", {
        "assets": assets, "device": "Ascend910B1", "versions": {"diffusers": "0.42.0"},
        "generator_device": "cpu", "use_kv_cache": True,
        "sigmas": pair.SPEC["sigmas"], "requests": [pair.SPEC["case"]]})
    if patch is not None:
        put(path, "receipt.json", {
            "checkout": "/engine", "status": status, "tree": "1" * 40,
            "patch_sha256": pair.hashlib.sha256(patch.encode()).hexdigest(),
            "files": {name: pair.digest(path / name) for name in pair.SPEC["reference_files"]
                      if name != "receipt.json"}})


@pytest.fixture
def protocol(tmp_path):
    model = tmp_path / "model"
    put(model, "model_index.json", {})
    fixture_ci(tmp_path / "clean", model)
    args = ["--reference", str(tmp_path / "clean"), "--model", str(model),
            "--repo", str(tmp_path)]
    module = runpy.run_path(str(pair.TASK / "optimization.py"))
    return module, args


def test_managed_task_and_round_ceiling(tmp_path, protocol, capsys):
    _, args = protocol
    target = tmp_path / "managed"
    command = ["session", "start", "benchmark", pair.NAME, "--session", str(target),
               "--evaluation-args", " ".join("'" + x + "'" for x in args),
               "--condition", "smoke", "--max-minutes", "10",
               "--evaluation-timeout-seconds", "60", "--rounds"]
    with pytest.raises(SystemExit) as error:
        main([*command, "9"])
    assert error.value.code == 2
    assert "at most 8" in capsys.readouterr().err
    with pytest.raises(ValueError, match="at most 8"):
        benchmark_compare._validate_config({
            "schema_version": 1, "rounds": 9, "repeats": 1, "tasks": [pair.NAME],
            "max_minutes": 10, "evaluation_timeout_seconds": 120, "final_reserve_seconds": 180,
            "job_max_minutes": 12, "task_arguments": {pair.NAME: ""}})
    assert not target.exists()
    assert main([*command, "2"]) == 0
    plan = json.loads((target / "plan.json").read_bytes())
    assert plan["task_source"] == "benchmark" and plan["round_limit"] == 2
    assert plan["selection"]["metric"] == "speedup"
    assert (target / "work/candidate.py").read_bytes() == (pair.TASK / "baseline.py").read_bytes()


@pytest.mark.parametrize("latency,ssim,psnr,valid,hit", [
    (2.5, 0.99, 40, True, True), (2.51, 1, "inf", True, False),
    (2.0, 0.989, 45, False, False), (2.0, 1, 39.99, False, False),
])
def test_replay_candidate(tmp_path, protocol, latency, ssim, psnr, valid, hit):
    mod, args = protocol
    settings = mod["validate_arguments"](args)
    out = tmp_path / "measurement"
    shutil.copytree(tmp_path / "clean", out / "baseline")
    patch = ("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
             "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n@@ -1 +1 @@\n-x\n+y\n")
    fixture_ci(out / "ci", tmp_path / "model", latency=latency, ssim=ssim, psnr=psnr, patch=patch)
    (out / "engine.patch").write_bytes(patch.encode())
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(patch), encoding="utf-8")
    result = mod["evaluate"](out, candidate, settings)
    pair.write(out / "result.json", result)
    assessment = run_task_protocol(
        pair.TASK, pair.digest(pair.TASK / "optimization.py"), "assess",
        directory=tmp_path, settings=settings, execution={"status": "completed", "returncode": 0},
    )
    assert assessment["target_met"] is hit and assessment["quality_passed"] is valid
    assert assessment["score"] == (5 / latency if valid else None)
    assert assessment["eligible"] is valid
    pair.write(out / "result.json", {**result, "speedup": 99})
    with pytest.raises(ValueError, match="mismatch"):
        mod["assess"](tmp_path, settings, {"returncode": 0, "status": "completed"})
    (out / "baseline/pytest.xml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Baseline changed"):
        mod["evaluate"](out, candidate, settings)


def test_baseline_retest_and_swapped_measurement(tmp_path, protocol):
    mod, args = protocol
    settings = mod["validate_arguments"](args)
    out = tmp_path / "measurement"
    shutil.copytree(tmp_path / "clean", out / "baseline")
    fixture_ci(out / "ci", tmp_path / "model", latency=2, patch="")
    candidate = tmp_path / "candidate.py"
    candidate.write_text('""')
    (out / "engine.patch").write_bytes(b"")
    shutil.copytree(tmp_path / "clean", out / "ci", dirs_exist_ok=True)
    with pytest.raises(ValueError, match="reused"):
        mod["evaluate"](out, candidate, settings)
    fresh = tmp_path / "fresh"
    fixture_ci(fresh, tmp_path / "model", latency=2, patch="")
    shutil.copytree(fresh, out / "ci", dirs_exist_ok=True)
    result = mod["evaluate"](out, candidate, settings)
    assert result["speedup"] == 1 and result["raw_speedup"] == 2.5
    assert not result["target_met"]
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate.write_text(repr(patch))
    (out / "engine.patch").write_bytes(patch.encode())
    with pytest.raises(ValueError, match="measured checkout"):
        mod["evaluate"](out, candidate, settings)


def test_skipped_incomplete_and_injected_code(tmp_path, protocol):
    mod, args = protocol
    fixture_ci(tmp_path / "skip", tmp_path / "model", skip=True)
    with pytest.raises(ValueError, match="Skipped"):
        mod["inspect_ci"](tmp_path / "skip")
    put(tmp_path / "clean", "performance/warmup.json", {
        "completed_requests": 1, "failed_requests": 1})
    with pytest.raises(ValueError, match="measured checkout"):
        mod["validate_arguments"](args)
    candidate = tmp_path / "candidate.py"
    candidate.write_text("print('should not execute')", encoding="utf-8")
    with pytest.raises(ValueError):
        mod["read_patch"](candidate)


def test_standalone_agent_does_not_inherit_desktop_identity(monkeypatch):
    desktop = ("CODEX_APP_TOOLS_PIPE_PATH", "CODEX_WINDOWS_REGISTERED_CORE",
               "CODEX_WINDOWS_SANDBOX_PACKAGE_FAMILY", "PYTHONPATH", "PYTHONHOME")
    for name in desktop:
        monkeypatch.setenv(name, "parent")
    monkeypatch.setenv("PATH", "tools")
    env = pair.agent_environment()
    assert not set(desktop).intersection(env)
    assert env["PATH"] == "tools"


def test_pair_defaults_limits_and_plugin_use():
    base = ["--repo", ".", "--image", "local", "--model-path", "/weights",
            "--plugin", "plugin", "--out", "pair", "--model", "test"]
    args = pair.parse_args(base)
    assert pair.parse_args(base[2:]).repo is None
    assert (args.steps, args.repeats) == (2, 1)
    assert not args.privileged
    assert pair.parse_args([*base, "--steps", "4", "--repeats", "2"]).steps == 4
    for option, value in (("--steps", "0"), ("--steps", "9"), ("--repeats", "0")):
        with pytest.raises(SystemExit):
            pair.parse_args([*base, option, value])


def test_plugin_receipts_are_ordered_and_pinned():
    prefix = f"python -X utf8 {pair.PLUGIN_CLI} "

    def event(args, output):
        return {"type": "command_execution", "exit_code": 0,
                "command": f"pwsh -Command '{prefix}{args}'",
                "aggregated_output": json.dumps(output)}

    task = event("read --task task-performance", {"name": "task-performance", "instructions": "ok"})
    search = event("find attention --no-external --json", {
        "items": [{"ref": "shell", "read_args": ["read", "checkout:x", "--revision", "v"]}]})
    material = {"ref": "checkout:x", "content": "guide", "revision": "v"}
    read = event("read checkout:x --revision v", material)
    records = [task, search, read]
    assert pair.plugin_events(records, True) == [x["command"] for x in records]
    unrelated = event("find old --no-external --json", {"items": [
        {"read_args": ["read", "checkout:y", "--revision", "w"]}]})
    assert pair.plugin_events([task, unrelated, search, read], True)[1] == search["command"]
    assert pair.plugin_events([], False) == []
    for invalid in ([{**task, "command": "echo " + task["command"]}, search, read],
                    [task, read, search], [search, task, read],
                    [task, {**search, "aggregated_output": "{}"}, read],
                    [task, search, {**read, "exit_code": 1}],
                    [task, search, event("read checkout:x", {**material, "revision": "other"})]):
        with pytest.raises(ValueError, match="Missing task"):
            pair.plugin_events(invalid, True)
    for command in ("inferrsi find x", "python -m inferrsi read entry", read["command"]):
        with pytest.raises(ValueError, match="plain Codex"):
            pair.plugin_events([{**task, "command": command}], False)


def test_transport_is_supervised_with_remote_deadline(tmp_path, monkeypatch):
    from inferrsi.harness.executor import local_process

    args = pair.parse_args(["--reference", ".", "--transport", "host.py",
                            "--model-path", "/weights", "--plugin", "plugin", "--out", "out",
                            "--model", "test", "--privileged", "--grade-timeout", "100"])

    def transport(command, cwd, trial_dir, deadline, *, environment, include_cleanup):
        assert include_cleanup and deadline >= pair.time.monotonic() + 180
        assert environment["QWEN_PRIVILEGED"] == "1"
        assert environment["QWEN_RUN_ID"] == (tmp_path / "transport-id").read_text()
        assert int(environment["QWEN_DEADLINE"]) >= int(pair.time.time()) + 98
        return {"status": "timeout", "returncode": None, "cleanup_verified": False}

    monkeypatch.setattr(local_process, "execute_command", transport)
    with pytest.raises(RuntimeError, match="remote cleanup"):
        pair.transport_run(args, tmp_path, "candidate", "output")
    assert (tmp_path / "transport.json").is_file()


def test_container_identity_and_unique_retests(tmp_path):
    meta = {"image-id": "sha256:" + "f" * 64, "container-id": "b" * 64,
            "exit-code": "0", "privileged": "true"}
    for name, value in meta.items():
        (tmp_path / name).write_text(value)
    assert pair.container_evidence(tmp_path, True) == meta
    with pytest.raises(ValueError, match="Invalid container"):
        pair.container_evidence(tmp_path, False)
    with pytest.raises(ValueError, match="Invalid container"):
        pair.container_evidence(tmp_path, True, "sha256:" + "0" * 64)
    for key in ("threads", "containers", "receipts"):
        first = run_ids(1)
        second = run_ids(2)
        second["identifiers"][key] = first["identifiers"][key]
        with pytest.raises(ValueError, match="Reused"):
            pair.check_independent([first, second])
    reused = run_ids(1)
    reused["identifiers"]["receipts"] = ["base"]
    with pytest.raises(ValueError, match="Reused"):
        pair.check_independent([reused])


def run_ids(n):
    return {"plan": {"baseline_container": "id", "reference_files": {"receipt.json": "base"}},
            "identifiers": {k: [str(n)] for k in ("threads", "receipts", "containers")}}


@pytest.mark.parametrize("privileged", [True, False])
def test_container_mode_is_explicit_and_verified(tmp_path, monkeypatch, privileged):
    args = pair.parse_args(["--repo", ".", "--image", "local", "--model-path", "/weights",
                            "--plugin", "plugin", "--out", str(tmp_path), "--model", "test",
                            *(["--privileged"] if privileged else [])])
    monkeypatch.setenv("QWEN_PRIVILEGED", "1")
    (tmp_path / "image-id").write_text(args.image)
    mode = tmp_path / "privileged"

    def run(command, *, env, **kwargs):
        assert env["QWEN_PRIVILEGED"] == str(int(privileged))

    monkeypatch.setattr(pair, "run_container_script", run)
    mode.write_text(str(privileged).lower())
    assert pair.container_run(args, tmp_path) == tmp_path / "result"
    mode.write_text(str(not privileged).lower())
    with pytest.raises(ValueError, match="privilege mode"):
        pair.container_run(args, tmp_path)


@pytest.mark.parametrize("copying", [True, False])
def test_timeout_terminates_group_and_only_removes_owned_container(tmp_path, monkeypatch, copying):
    signals, removed, environment = [], [], {}
    cid = "a" * 64

    class Process:
        pid = 100

        def __init__(self, command, *, env, start_new_session):
            assert start_new_session
            environment.update(env)

        def wait(self, timeout):
            if not signals:
                raise pair.subprocess.TimeoutExpired("docker exec", timeout)
            return 130

        def poll(self):
            return None

    def docker_ps(command, **_):
        assert command[-1] == "label=inferrsi.run=" + environment["QWEN_RUN_ID"]
        return cid + "\n"

    if copying:
        (tmp_path / "copy-pending").touch()
    monkeypatch.setattr(pair.subprocess, "Popen", Process)
    monkeypatch.setattr(pair.os, "killpg", lambda p, s: signals.append((p, s)), raising=False)
    monkeypatch.setattr(pair.subprocess, "check_output", docker_ps)
    monkeypatch.setattr(pair.subprocess, "run", lambda cmd, **_: removed.append(cmd))
    with pytest.raises(pair.subprocess.TimeoutExpired):
        pair.run_container_script(["bash"], folder=tmp_path, env={}, timeout=1)
    assert signals == [(100, pair.signal.SIGTERM)]
    assert removed == ([] if copying else [["docker", "rm", "-f", cid]])


def test_syntax_checks_do_not_submit_bytecode(tmp_path):
    source, tree = tmp_path / "source", tmp_path / "work"
    (source / "vllm_omni").mkdir(parents=True)
    for name in ("README.md", "pyproject.toml", "LICENSE", "vllm_omni/a.py"):
        (source / name).write_text("")
    pair.prepare(tree, source, None)
    module = tree / "vllm_omni/a.py"
    module.write_text("changed = True\n")
    py_compile.compile(str(module), doraise=True)
    pair.git(tree, "add", "-A", "--", "vllm_omni")
    assert pair.git(tree, "diff", "--cached", "--name-only").splitlines() == [b"vllm_omni/a.py"]


def test_fetch_engine_pins_branch_and_reuses_checkout_offline(tmp_path, monkeypatch):
    source = tmp_path / "fork"
    source.mkdir()
    pair.git(source, "init", "-q", "-b", pair.SPEC["branch"])
    for version in ("baseline", "later"):
        (source / "engine.py").write_text(version, encoding="utf-8")
        pair.git(source, "add", "engine.py")
        pair.git(source, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-q", "-m", version)
        if version == "baseline":
            revision = pair.git(source, "rev-parse", "HEAD").decode().strip()
    monkeypatch.setitem(pair.SPEC, "repository", source.as_uri())
    monkeypatch.setitem(pair.SPEC, "revision", revision)
    parent = tmp_path / "run"
    engine = pair.fetch_engine(parent)
    assert (engine / "engine.py").read_text(encoding="utf-8") == "baseline"
    source.rename(tmp_path / "offline")
    assert pair.fetch_engine(parent) == engine
    # The device grader must also be able to clone a shallow, detached input.
    pair.git(parent, "clone", "--no-local", "--no-checkout", str(engine), "measurement")
    pair.git(parent / "measurement", "checkout", "--detach", revision)
    assert (parent / "measurement/engine.py").read_text(encoding="utf-8") == "baseline"
    monkeypatch.setitem(pair.SPEC, "revision", "0" * 40)
    with pytest.raises(ValueError, match="pinned revision"):
        pair.fetch_engine(parent)


@pytest.mark.parametrize("arm", pair.ARMS)
def test_select_and_retest_with_rejections(tmp_path, monkeypatch, arm):
    args = pair.parse_args(["--repo", ".", "--image", "local", "--model-path", "/weights",
                            "--plugin", "plugin", "--out", str(tmp_path), "--model", "test",
                            "--steps", "4"])
    args.source = tmp_path
    args.frozen = {"baseline": {"latency_median_s": 5}, "plugin": {}}
    calls = []

    def mock_propose(tree, folder, history, *, step, assisted, **_):
        assert len(history) == step
        assert assisted == (arm == "codex-inferrsi")
        folder.mkdir(parents=True)
        commands = ["ir read --task task-performance", "ir find x --no-external", "ir read x"]
        pair.write(folder / "turn.json", {
            "thread": f"{arm}-{step}", "summary": f"step {step}",
            "plugin_commands": commands if assisted else [],
            "usage": {"input_tokens": 8, "output_tokens": 2, "cached_input_tokens": 5}})
        # Final submission repeats the best patch and still consumes the turn budget.
        for file in ("candidate.py", "engine.patch"):
            (folder / file).write_text(str(1 if step == 4 else step), encoding="utf-8")
        return json.loads((folder / "turn.json").read_bytes())

    def mock_grade(args, folder):
        calls.append(folder.name)
        index = int((folder / "candidate.py").read_text(encoding="utf-8"))
        speedup = 1.3 if folder.name == "final" else {1: 1.4, 2: 2.1, 3: 1.2}[index]
        return {"quality_passed": index != 2, "speedup": speedup,
                "patch_sha256": pair.digest(folder / "engine.patch")}

    monkeypatch.setattr(pair, "prepare", lambda *args: None)
    monkeypatch.setattr(pair, "git", lambda *args: None)
    monkeypatch.setattr(pair, "propose", mock_propose)
    monkeypatch.setattr(pair, "grade", mock_grade)
    report = pair.run_arm(args, arm)
    assert calls == ["step01", "step02", "step03", "final"]
    assert report["selected"] == "step01" and report["final"]["speedup"] == 1.3
    assert report["submitted_steps"] == 4 and report["accepted_steps"] == 1
    assert report["usage"]["total_tokens"] == 40


def test_repeats_have_separate_roots_and_only_valid_pairs_count(tmp_path, monkeypatch):
    args = pair.parse_args(["--repo", ".", "--image", "local", "--model-path", "/weights",
                            "--plugin", "plugin", "--out", str(tmp_path), "--model", "test",
                            "--repeats", "3"])
    seen = []

    def mock_run_pair(args, number):
        seen.append(args.out)
        return {**run_ids(number), "arms": [{"arm": arm, "usage": {"total_tokens": 100},
                          "step_acceptance_rate": 0.5,
                          "final": {"quality_passed": number != 2,
                                    "speedup": number if arm == pair.ARMS[1] else 1}}
                         for arm in pair.ARMS]}

    monkeypatch.setattr(pair, "parse_args", lambda: args)
    monkeypatch.setattr(pair.subprocess, "check_output", lambda *args, **kwargs: "sha256:example")
    monkeypatch.setattr(pair, "run_pair", mock_run_pair)
    pair.main()
    assert seen == [tmp_path / f"repeat-{n:03d}" for n in range(1, 4)]
    report = json.loads((tmp_path / "comparison.json").read_bytes())
    assert report["valid_pairs"] == 2 and report["median_relative_speedup"] is None
    observed = report["metrics"]["performance_benefit_ratio"]["observed_only"]
    assert observed == pytest.approx(3**0.5)
    assert report["metrics"]["token_consumption_ratio"]["value"] == 1


def test_model_integrity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(pair.TASK))
    bench = runpy.run_path(str(pair.TASK / "benchmark.py"))
    (tmp_path / "test").write_bytes(b"weights")
    monkeypatch.setitem(bench["SPEC"], "model_sha256", {"test": pair.digest(tmp_path / "test")})
    bench["verify_model"](tmp_path)
    (tmp_path / "test").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        bench["verify_model"](tmp_path)
