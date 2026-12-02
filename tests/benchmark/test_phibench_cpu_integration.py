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

    for mode in ("noop", "oracle"):
        completed = subprocess.run(
            [
                sys.executable, "-m", "inferrsi", "benchmarks", "external", "run",
                "--root", str(root), "--task", TASK, "--executor", "docker",
                "--mode", mode, "--output", str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        result = json.loads((tmp_path / mode / "result.json").read_text(encoding="utf-8"))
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
        assert (Path(result["verifier_dir"]) / "reward.json").is_file()
        if mode == "oracle":
            assert result["model_patch_bytes"] > 0, result
