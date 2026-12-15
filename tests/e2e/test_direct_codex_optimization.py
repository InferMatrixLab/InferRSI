"""Manually compare a direct Codex candidate against the pinned Omni baseline."""

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import median

import pytest
from omni_bench_trial import compare_metrics
from test_agent_optimization import _codex_command, _find_omni_checkout, _model_environment
from upstream_omni import freeze_runner, run_upstream

TASK = Path(__file__).parent / "task" / "qwen-image-21-turbo-agent.json"
PRIMARY = "mean_e2el_ms"
MINIMUM_GAIN = 5
FINAL_REPEATS = 3


def _git(project, *args, input=None):
    return subprocess.check_output(["git", "-C", str(project), *args], input=input)


def _checkout(project, revision, destination, patch=b""):
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(project), str(destination)],
        check=True, stdout=subprocess.DEVNULL,
    )
    _git(destination, "checkout", "--detach", revision)
    if patch:
        _git(destination, "apply", "--binary", "-", input=patch)
    return destination


def _candidate_patch(project, baseline):
    assert _git(project, "rev-parse", "HEAD").decode().strip() == baseline
    status = _git(project, "-c", "status.renames=false", "status", "--porcelain=v1", "-z",
                  "--untracked-files=all")
    for entry in status.split(b"\0"):
        if not entry:
            continue
        assert entry.startswith((b" M vllm_omni/", b"M  vllm_omni/", b"MM vllm_omni/")), (
            "Codex may only modify tracked vllm_omni files"
        )
        assert not (project / os.fsdecode(entry[3:])).is_symlink()
    _git(project, "diff", "--check", baseline)
    return _git(project, "diff", "--binary", baseline, "--", "vllm_omni")


def _compare(before, after, directions):
    assert before.keys() == after.keys()
    comparison = {load: compare_metrics(after[load], before[load], directions) for load in before}
    gains = [-(metrics[PRIMARY]["change_pct"] or 0) for metrics in comparison.values()]
    guardrails_pass = all(
        (row["candidate"] >= row["baseline"] if row["direction"] == "maximize"
         else row["candidate"] <= row["baseline"])
        for metrics in comparison.values() for name, row in metrics.items() if name != PRIMARY
    )
    return min(gains), guardrails_pass, comparison


def _aggregate(sweeps, directions):
    return {
        load: {name: median(sweep[load][name] for sweep in sweeps) for name in directions}
        for load in sweeps[0]
    }


def test_direct_codex_optimization(tmp_path, monkeypatch):
    """Run only when an operator supplies the exact upstream revision."""
    revision = os.getenv("INFERRSI_TEST_DIRECT_CODEX_COMMIT")
    if not revision:
        pytest.skip("Set INFERRSI_TEST_DIRECT_CODEX_COMMIT to opt into the direct arm")
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert not os.getenv("BUILDKITE"), "The draft direct arm is manual-only"
    config = json.loads(TASK.read_text(encoding="utf-8"))
    bench = config["omni_bench"]
    directions = bench["metrics"]
    project = _find_omni_checkout()
    baseline = _checkout(project, revision, tmp_path / "baseline")
    frozen = tmp_path / "frozen"
    freeze_runner(
        baseline, frozen, bench["upstream_cases"], config["model"]["repo_id"],
        serve_args=bench["serve_args"], concurrency=bench["concurrency"],
    )
    agent_env = {
        key: value for key, value in os.environ.items()
        if not any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD",
                                                    "CREDENTIAL", "CI_POLICY"))
        or key in ("INFERRSI_CODEX_API_KEY", "YIBU_API_KEY")
    }
    original_environ = dict(os.environ)
    model_env = _model_environment(config["model"])
    for key in original_environ:
        if key not in agent_env or key in ("INFERRSI_CODEX_API_KEY", "YIBU_API_KEY"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", model_env["INFERRSI_E2E_MODEL_SNAPSHOT"])
    command = _codex_command(
        ["codex", "--ask-for-approval", "never", "exec", "--sandbox", "workspace-write", "-"],
        agent_env, prepare=False,
    )
    deadline = time.monotonic() + config["session"]["max_minutes"] * 60
    search_deadline = deadline - config["session"]["final_reserve_seconds"]

    def measure(snapshot, name, cutoff):
        return run_upstream(snapshot, tmp_path / name, frozen, collect_only=False, deadline=cutoff)

    baseline_metrics = measure(baseline, "initial-baseline", search_deadline)
    feedback = {}
    best_patch = b""
    best_gain = 0
    for index in range(config["session"]["rounds"]):
        if time.monotonic() >= search_deadline:
            break
        candidate = _checkout(project, revision, tmp_path / f"candidate-{index}", best_patch)
        prompt = (
            "Optimize Qwen-Image 2.1 Turbo on Ascend A2. Aim for 2x speed (100% faster): "
            "halve mean HTTP E2E latency in each scenario. The acceptance floor is a 5% "
            "latency reduction in each scenario with no regression in other configured metrics. "
            "Edit only tracked vllm_omni files and leave the patch uncommitted. Preserve the "
            "model weights, output resolution, native eight-step schedule and request settings. "
            "The driver measures changes. Do not run or change the benchmark. "
            f"Baseline metrics: {json.dumps(_aggregate([baseline_metrics], directions))}. "
            f"Last measured feedback: {json.dumps(feedback)}."
        )
        with (tmp_path / f"agent-{index}.log").open("wb") as log:
            subprocess.run(
                command, input=prompt.encode(), cwd=candidate, env=agent_env,
                stdout=log, stderr=subprocess.STDOUT, check=True,
                timeout=max(1, search_deadline - time.monotonic()),
            )
        patch = _candidate_patch(candidate, revision)
        if not patch or patch == best_patch:
            continue
        snapshot = _checkout(project, revision, tmp_path / f"measure-source-{index}", patch)
        metrics = measure(snapshot, f"measurement-{index}", search_deadline)
        gain, guards, feedback = _compare(baseline_metrics, metrics, directions)
        if guards and gain > best_gain:
            best_gain, best_patch = gain, patch
    assert best_patch, "No candidate improved both scenarios without metric regression"

    final_baselines = []
    final_candidates = []
    for index in range(FINAL_REPEATS):
        final_base = _checkout(project, revision, tmp_path / f"final-baseline-source-{index}")
        final_candidate = _checkout(
            project, revision, tmp_path / f"final-candidate-source-{index}", best_patch,
        )
        pair = ((final_base, "baseline", final_baselines),
                (final_candidate, "candidate", final_candidates))
        for snapshot, arm, results in (reversed(pair) if index % 2 else pair):
            results.append(measure(snapshot, f"final-{index}-{arm}", deadline))
    gain, guards, comparison = _compare(
        _aggregate(final_baselines, directions),
        _aggregate(final_candidates, directions),
        directions,
    )
    (tmp_path / "direct-final.json").write_text(json.dumps({
        "baseline_revision": revision,
        "patch_sha256": hashlib.sha256(best_patch).hexdigest(),
        "comparison": comparison,
        "passed": guards and gain >= MINIMUM_GAIN,
    }, indent=2), encoding="utf-8")
    assert guards and gain >= MINIMUM_GAIN, comparison
