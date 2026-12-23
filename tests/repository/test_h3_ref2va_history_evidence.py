import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "trace/evidence/h3-ref2va-ascend-history-20261118"


def run_validator(bundle):
    return subprocess.run(
        [sys.executable, str(bundle / "validator/recompute.py")],
        capture_output=True,
        text=True,
        check=False,
    )


def test_h3_history_recomputation_passes():
    result = run_validator(BUNDLE)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["trial_rows"] == 448
    assert output["nonzero_return_code_rows"] == 7


def test_h3_history_has_no_external_archive_dependency():
    assert not (BUNDLE / "results/artifacts.json").exists()
    lineage = json.loads((BUNDLE / "results/archive-lineage.json").read_text(encoding="utf-8"))
    assert lineage["availability"] == "unavailable"
    assert lineage["authority"] is None


def test_h3_history_recomputation_rejects_summary_only_speedup_edit(tmp_path):
    bundle = tmp_path / BUNDLE.name
    shutil.copytree(BUNDLE, bundle)
    path = bundle / "results/summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["performance"]["deepseek_seed_group_speedups"] = [1.0]
    summary["performance"]["deepseek_10step_cachedit_recorded_speedup"] = 1.0
    path.write_text(json.dumps(summary), encoding="utf-8")
    result = run_validator(bundle)
    assert result.returncode != 0
