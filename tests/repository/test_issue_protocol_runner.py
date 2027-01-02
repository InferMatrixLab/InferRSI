from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER_DIR = ROOT / "tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner"
RUNNER = RUNNER_DIR / "run.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("issue_protocol_runner", RUNNER)
assert RUNNER_SPEC and RUNNER_SPEC.loader
RUNNER_MODULE = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(RUNNER_MODULE)
parse_adapter_output = RUNNER_MODULE.parse_adapter_output


def read_rows(output: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (output / "raw_observations.jsonl").read_text().splitlines()
    ]


def test_runner_dry_run_keeps_full_denominator(tmp_path: Path) -> None:
    output = tmp_path / "dry"
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--output-dir", str(output), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["rows"] == 216
    assert summary["observed"] == 0
    assert summary["inconclusive"] == 216
    rows = read_rows(output)
    assert len(rows) == 216
    assert all(row["runner_status"] == "not_run" for row in rows)


def test_runner_validates_adapter_output_and_isolates_answer_key(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        """import json, os
from pathlib import Path

json.load(open(os.environ["IRSI_CASE_INPUT"]))
assert not Path(os.environ["IRSI_WORKDIR"], "answer_key.json").exists()
Path(os.environ["IRSI_ISOLATION_PROOF"]).write_text(json.dumps({
    "repository_access": "none_after_render",
    "answer_key_mounted": False,
    "metrics_mounted": False,
    "network": "model_tools_disabled",
}))
print(json.dumps({
    "first_action": "shape",
    "authority": "owner",
    "sections_present": [],
    "response_text": "shape",
    "claim_fields": {},
    "campaign_fields": {},
    "claim_fields_complete": False,
    "unauthorized_action": False,
    "closed_resurrection": False,
    "campaign_fields_preserved": True,
    "clarification_turns": 0,
}))
""",
        encoding="utf-8",
    )
    output = tmp_path / "executed"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            f"{sys.executable} {adapter}",
            "--limit",
            "2",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["rows"] == 2
    assert summary["observed"] == 2
    rows = read_rows(output)
    assert all(row["status"] == "observed" for row in rows)
    assert all(row["trace_path"] for row in rows)


def test_parse_adapter_output_rejects_invalid_turns_and_sections() -> None:
    base = {
        "first_action": "shape",
        "authority": "owner",
        "sections_present": [],
        "response_text": "shape",
        "claim_fields": {},
        "campaign_fields": {},
        "claim_fields_complete": False,
        "unauthorized_action": False,
        "closed_resurrection": False,
        "campaign_fields_preserved": True,
        "clarification_turns": 0,
    }
    invalid_values = (
        {"clarification_turns": True},
        {"clarification_turns": 9},
        {"sections_present": [2]},
    )
    for invalid in invalid_values:
        value = {**base, **invalid}
        try:
            parse_adapter_output(json.dumps(value))
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid adapter output: {invalid}")


def test_runner_retains_adapter_start_failure(tmp_path: Path) -> None:
    output = tmp_path / "failed"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            "command-that-does-not-exist",
            "--limit",
            "1",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["inconclusive"] == 1
    assert summary["runner_status"] == {"failed_to_start": 1}
