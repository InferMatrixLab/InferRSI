"""Checks on the public historical record, without controlled inputs or a service."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BUNDLE = Path(__file__).resolve().parents[2] / "evidence/dsv41-flash-ascend950-history-20261126"


def run_check(bundle):
    return subprocess.run(
        [sys.executable, str(bundle / "validator/recompute.py")],
        capture_output=True,
        text=True,
        check=False,
    )


def test_dsv41_accounting():
    check = run_check(BUNDLE)
    assert check.returncode == 0, check.stderr
    summary = json.loads(check.stdout)
    assert summary["campaign_verdict"] == "INCONCLUSIVE"
    assert summary["v21_gpqa_single_pass"]["accuracy"] == 179 / 198
    assert summary["evaluations"]["invalid_credits"] == 568
    assert summary["evaluations"]["runs_with_invalid_credits"] == 17
    assert summary["short_load_requests"] == 1280
    for name, expected in (
        ("E022", (1048400, 176)),
        ("E029", (1048400, 176)),
        ("I073", (231216, 9)),
        ("I074", (None, None)),
    ):
        ctx = summary["context"][name]
        assert (ctx["prompt_tokens"], ctx["completion_tokens"]) == expected
    assert summary["context"]["I074"]["total_tokens"] is None


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing_attempt", "missing or duplicate record"),
        ("duplicate_note", "missing or duplicate observation"),
        ("wrong_tree", "launch-final"),
        ("long_request_tree", "history-I074"),
        ("unknown_variant", "history-I074"),
        ("wrong_pool", "perf-F099.5"),
        ("moved_token", "index and retained summary differ"),
        ("failure_credit", "eval-20261111_142454"),
        ("changed_score", "v21 totals"),
        ("overlap", "output length intervals"),
        ("wrong_mode", "DSpark scope"),
        ("fabricated_usage", "missing final usage"),
        ("summary_only", "index and retained summary differ"),
    ],
)
def test_dsv41_rejects_inconsistent_evidence(tmp_path, fault, reason):
    root = tmp_path / BUNDLE.name
    shutil.copytree(BUNDLE, root)
    path = root / "results/trials.jsonl"
    rows = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    if fault == "missing_attempt":
        del rows["eval-20261125_104719"]
    elif fault == "duplicate_note":
        rows["topic-r002"]["record_ids"][0] = rows["topic-r001"]["record_ids"][0]
    elif fault == "wrong_tree":
        rows["launch-final"]["configuration"]["tree_sha256"] = "0" * 64
    elif fault == "long_request_tree":
        rows["history-I074"]["configuration"]["tree_sha256"] = rows["launch-final"][
            "configuration"
        ]["tree_sha256"]
    elif fault == "unknown_variant":
        rows["history-I074"]["configuration"]["variant"] = "unknown"
    elif fault == "wrong_pool":
        rows["perf-F099.5"]["configuration"]["indexer"] = "history_switch"
    elif fault == "moved_token":
        usage = rows["history-E029"]["usage"]
        usage["prompt_tokens"] -= 1
        usage["completion_tokens"] += 1
    elif fault == "failure_credit":
        rows["eval-20261111_142454"]["failure_text_credited"] -= 1
    elif fault == "changed_score":
        rows["eval-20261125_145626"]["output_length_groups"][0]["correct"] -= 1
    elif fault == "overlap":
        rows["eval-20261125_145626"]["output_length_groups"][1]["output_min"] = 1024
    elif fault == "wrong_mode":
        rows["history-E029"]["configuration"]["dspark"] = 5
    elif fault == "fabricated_usage":
        rows["history-I074"]["usage"]["total_tokens"] = 1048576
    elif fault == "summary_only":
        summary = root / "results/summary.json"
        data = json.loads(summary.read_text(encoding="utf-8"))
        data["campaign_verdict"] = "PASS"
        summary.write_text(json.dumps(data), encoding="utf-8")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    check = run_check(root)
    assert check.returncode != 0
    assert reason in check.stderr
