"""Prefab dual-candidate CPU CLI end-to-end test; metrics are synthetic controls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps.delivery import read_bundle
from inferrsi.harness.manager import read_session_records
from tests.fixtures.campaign_intake import write_start_record
from tests.fixtures.diagnosis import diagnosis_args

SRC = Path(__file__).resolve().parents[2] / "src"


def _run_cli(args: list[str], *, cwd: Path, expected: int = 0) -> dict:
    pythonpath = os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": pythonpath}
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "inferrsi", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == expected, (
        f"CLI exited {proc.returncode} (expected {expected}) for {args!r}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return json.loads(proc.stdout)


def _make_project(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "engine.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
    (repo / "config.json").write_text(json.dumps({"latency_ms": 10.0}), encoding="utf-8")

    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "measure.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "cfg = json.loads((Path(sys.argv[1]) / 'config.json').read_text(encoding='utf-8'))\n"
        "Path(sys.argv[2]).write_text(\n"
        "    json.dumps({'latency_ms': cfg['latency_ms']}), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    (protocol / "quality.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "compute = runpy.run_path(str(Path(sys.argv[1]) / 'engine.py'))['compute']\n"
        "payload = {'correct': compute(16) == 32, 'dataset': 'prefab-exact-v1'}\n"
        "Path(sys.argv[2]).write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )

    instructions = tmp_path / "task.md"
    instructions.write_text(
        "Synthetic prefab CPU control; preserve compute(16) == 32.\n", encoding="utf-8"
    )
    guard = tmp_path / "reference-guard.json"
    guard.write_text(json.dumps({"max_rounds_without_refresh": 3}), encoding="utf-8")
    return repo, protocol, instructions, guard, tmp_path / "session"


def test_cli_prefab_dual_candidate_rejects_quality_failure_and_finalizes_winner(tmp_path: Path):
    repo, protocol, instructions, guard, root = _make_project(tmp_path)
    start_args = [
        "session", "start", "project",
        "--session", str(root),
        "--repo", str(repo),
        "--include", "engine.py",
        "--include", "config.json",
        "--protocol", str(protocol),
        "--instructions", str(instructions),
        "--reference-guard", str(guard),
        "--measure-command", '"{python}" "{protocol}/measure.py" "{candidate}" "{result}"',
        "--quality-command", '"{python}" "{protocol}/quality.py" "{candidate}" "{result}"',
        "--metric-key", "latency_ms",
        "--metric-unit", "ms",
        "--direction", "minimize",
        "--min-improvement-pct", "10",
        "--quality-benchmark", "prefab-exact-v1",
        "--quality-key", "correct",
        "--scope", "prefab-cpu-control",
        "--repetitions", "2",
        "--warmups", "0",
        "--rounds", "2",
        "--round-mode", "up_to",
        "--max-minutes", "5",
        "--evaluation-timeout-seconds", "30",
    ]

    intake_path = write_start_record(start_args)
    prepared = _run_cli(
        [*start_args, "--intake", str(intake_path), "--prepare-intake"], cwd=tmp_path
    )
    assert not root.exists()
    _run_cli(
        [
            "task", "intake", "answer",
            "--record", str(intake_path),
            "--question", prepared["task_brief"]["id"],
            "--value", "approve",
            "--json",
        ],
        cwd=tmp_path,
    )

    started = _run_cli([*start_args, "--intake", str(intake_path)], cwd=tmp_path)
    assert started["state"] == "needs_baseline"
    assert started["next_action"] == "campaign_baseline"
    assert started["comparison"]["protocol"] == "reference_then_candidate"

    baseline = _run_cli(["session", "baseline", "--session", str(root)], cwd=tmp_path)
    assert baseline["state"] == "active"
    assert baseline["best"]["kind"] == "baseline"
    assert baseline["best"]["score"] == pytest.approx(10.0)
    assert baseline["next_action"] == "record_bottleneck_diagnosis"

    _run_cli(diagnosis_args(root, "session"), cwd=tmp_path)

    # Round 1: 5x faster than baseline, but breaks output quality -> rejected and retained.
    (repo / "engine.py").write_text("def compute(x):\n    return 0\n", encoding="utf-8")
    (repo / "config.json").write_text(json.dumps({"latency_ms": 2.0}), encoding="utf-8")
    round1 = _run_cli(
        [
            "session", "round",
            "--session", str(root),
            "--candidate", str(repo),
            "--hypothesis", "Faster prefab candidate with broken output quality",
        ],
        cwd=tmp_path,
    )
    obs1 = round1["latest_observation"]
    assert round1["state"] == "active"
    assert round1["completed_rounds"] == 1
    assert obs1["assessment"]["status"] == "candidate_failure"
    assert obs1["assessment"]["verdict"] == "FAIL"
    assert obs1["assessment"]["quality_passed"] is False
    assert obs1["assessment"]["score"] is None
    assert obs1["selected"] is False
    assert round1["best"]["kind"] == "baseline"
    assert round1["best"]["score"] == pytest.approx(10.0)
    rejected_obs_path = root / obs1["path"] / "observation.json"
    rejected_obs_bytes = rejected_obs_path.read_bytes()
    assert (root / obs1["path"] / "execution/execution.json").is_file()

    # Round 2: 2x faster than baseline with intact quality -> adopted as best.
    (repo / "engine.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
    (repo / "config.json").write_text(json.dumps({"latency_ms": 5.0}), encoding="utf-8")
    round2 = _run_cli(
        [
            "session", "round",
            "--session", str(root),
            "--candidate", str(repo),
            "--hypothesis", "Qualified prefab candidate meeting speed and quality gates",
        ],
        cwd=tmp_path,
    )
    obs2 = round2["latest_observation"]
    assert round2["state"] == "active"
    assert round2["completed_rounds"] == 2
    assert obs2["assessment"]["verdict"] == "PASS"
    assert obs2["assessment"]["quality_passed"] is True
    assert obs2["selected"] is True
    assert round2["best"]["kind"] == "candidate"
    assert round2["best"]["candidate_id"] == obs2["candidate_id"]
    assert round2["best"]["sha256"] == obs2["candidate_sha256"]
    assert round2["best"]["score"] == pytest.approx(5.0)
    assert round2["can_finalize"] is True
    assert (root / obs2["path"] / "execution/execution.json").is_file()

    # Dirty the workspace after Round 2; independent final must retest the retained snapshot.
    (repo / "engine.py").write_text("raise RuntimeError('unsubmitted edit')\n", encoding="utf-8")
    final_view = _run_cli(
        [
            "session", "final",
            "--session", str(root),
            "--reason", "Prefab search budget complete",
        ],
        cwd=tmp_path,
    )
    assert final_view["state"] == "completed"
    assert final_view["can_finalize"] is False
    assert final_view["final"]["candidate_id"] == obs2["candidate_id"]
    assert final_view["final"]["candidate_sha256"] == obs2["candidate_sha256"]
    assert final_view["final"]["assessment"]["verdict"] == "PASS"
    assert final_view["final"]["assessment"]["quality_passed"] is True
    assert final_view["final"]["assessment"]["score"] == pytest.approx(5.0)
    assert final_view["delivery"]["status"] == "published"
    assert (root / final_view["final"]["path"] / "execution/execution.json").is_file()

    status_view = _run_cli(["session", "status", "--session", str(root)], cwd=tmp_path)
    assert status_view["state"] == "completed"
    assert status_view["completed_rounds"] == 2
    assert status_view["best"]["candidate_id"] == obs2["candidate_id"]
    assert status_view["final"]["attempt_id"] == final_view["final"]["attempt_id"]

    receipt1 = _run_cli(
        ["session", "status", "--session", str(root), "--round-receipt", "1"], cwd=tmp_path
    )
    receipt2 = _run_cli(
        ["session", "status", "--session", str(root), "--round-receipt", "2"], cwd=tmp_path
    )
    assert receipt1["latest_observation"] == {
        "path": obs1["path"],
        "observation_sha256": obs1["observation_sha256"],
    }
    assert receipt2["latest_observation"] == {
        "path": obs2["path"],
        "observation_sha256": obs2["observation_sha256"],
    }

    # Verify on-disk records, summary, retained rejected evidence, and published delivery bundle.
    _, state, summary = read_session_records(root)
    assert state["final"]["candidate_sha256"] == state["best"]["sha256"] == obs2["candidate_sha256"]
    assert rejected_obs_path.read_bytes() == rejected_obs_bytes

    disk_summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    assert disk_summary["state"] == "completed"
    assert disk_summary["completed_rounds"] == 2
    assert disk_summary["selected_candidate"]["candidate_id"] == obs2["candidate_id"]
    assert disk_summary["selected_candidate"]["sha256"] == obs2["candidate_sha256"]
    assert disk_summary["final_assessment"]["verdict"] == "PASS"
    assert disk_summary["optimization_speedup"] == pytest.approx(2.0)
    assert [
        (row["round"], row["assessment"]["verdict"], row["best_score"])
        for row in disk_summary["curve"]
    ] == [(1, "FAIL", pytest.approx(10.0)), (2, "PASS", pytest.approx(5.0))]

    bundle_dir = root / "delivery" / final_view["delivery"]["export_id"]
    bundle = read_bundle(bundle_dir)
    assert bundle["completion"]["status"] == "completed"
    assert bundle["acceptance"]["verdict"] == "PASS"
    assert bundle["acceptance"]["delivery_accepted"] is True
    assert bundle["outcome"]["kind"] == "improved"
    assert bundle["selected_candidate"]["candidate_id"] == obs2["candidate_id"]
    assert bundle["final"]["attempt_id"] == state["final"]["attempt_id"]
    assert bundle["final"]["fingerprint"] == obs2["candidate_sha256"]
    assert [
        (row["round"], row["verdict"], row["selection_decision"], row["record_verified"])
        for row in bundle["rounds"]
    ] == [(1, "FAIL", "not_retained", True), (2, "PASS", "retained", True)]
    assert (bundle_dir / "report.md").is_file()
