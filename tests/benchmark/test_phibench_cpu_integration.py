"""Opt-in regression against an upstream CPU task through its Docker grader."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SUITE_REVISION = "90d7251b03f51ebf30a3ffdf0323aed764fd920e"
TASK = "kfc/insea-cpu-int4xint8-quantized-dot-loop1"
RESOURCE_VAR = "INFERRSI_TEST_PHIBENCH_CPU_ROOT"


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux and Docker")
def test_phibench_cpu_task_scores_baseline_and_reference_candidate(tmp_path):
    """Set INFERRSI_TEST_PHIBENCH_CPU_ROOT to a clean, pinned Φ-Bench checkout."""
    checkout = os.environ.get(RESOURCE_VAR)
    if not checkout:
        pytest.skip(f"set {RESOURCE_VAR} to enable the external CPU integration test")
    assert shutil.which("docker"), "Docker is required when the CPU test is enabled"
    root = Path(checkout).resolve()
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    assert revision == SUITE_REVISION
    assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    package = root / "tasks" / TASK / "task"
    # Docker rejects CPU limits above the host's available CPUs.
    cpu_limit = min(8, len(os.sched_getaffinity(0)))

    for mode in ("noop", "oracle"):
        completed = subprocess.run(
            [
                sys.executable, "-m", "inferrsi", "benchmarks", "external", "run",
                "--root", str(root), "--task", TASK, "--executor", "docker",
                "--mode", mode, "--output", str(tmp_path),
                f"--runner-arg=--cpus={cpu_limit}",
            ],
            capture_output=True,
            text=True,
        )
        mode_dir = tmp_path / mode
        runner_log = mode_dir / "runner.log"
        assert completed.returncode == 0, (
            completed.stdout,
            completed.stderr,
            runner_log.read_text(encoding="utf-8", errors="replace")[-4000:]
            if runner_log.is_file() else "",
        )
        result = json.loads((mode_dir / "result.json").read_text(encoding="utf-8"))
        assert result["status"] == "graded", result
        assert result["grade"]["exit_code"] == 0, result
        assert result["task"]["task"] == TASK
        assert result["task"]["gpus"] == 0
        assert result["mode"] == mode
        assert math.isfinite(result["score"]["reward"]), result
        # The unchanged baseline can legitimately miss the speedup gate.
        # This integration test checks grading, without requiring a speedup.
        assert set(result["score"]["hard_fail_reasons"]) <= {"speedup_not_above_baseline"}, (
            result
        )
        run_dir = (mode_dir / f"{TASK.split('/')[-1]}-{mode}").resolve()
        assert run_dir.parent == mode_dir.resolve()
        assert Path(result["verifier_dir"]).resolve() == run_dir / "verifier"
        assert Path(result["artifacts"]).resolve() == run_dir / "artifacts"
        reward_file = run_dir / "verifier" / "reward.json"
        assert reward_file.resolve() == reward_file
        raw_reward = json.loads(reward_file.read_text(encoding="utf-8"))
        assert raw_reward["reward"] == result["score"]["reward"]
        patch_file = run_dir / "artifacts" / "model.patch"
        assert patch_file.resolve() == patch_file
        assert patch_file.is_file(), f"missing patch artifact: {patch_file}"
        captured_patch = patch_file.read_bytes()
        assert result["model_patch_bytes"] == len(captured_patch)
        if mode == "oracle":
            # The upstream and captured diffs can use different hunk context.
            baseline = (package / "environment/repo/blocked_dot.py").read_bytes()
            postimages = []
            for label, patch in (
                ("reference", (package / "solution/oracle.patch").read_bytes()),
                ("captured", captured_patch),
            ):
                replay = tmp_path / label
                replay.mkdir()
                source = replay / "blocked_dot.py"
                source.write_bytes(baseline)
                subprocess.run(["git", "apply", "-"], cwd=replay, input=patch, check=True)
                assert list(replay.iterdir()) == [source]
                postimages.append(source.read_bytes())
            assert postimages[0] == postimages[1] != baseline
        else:
            assert captured_patch == b""
