from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner/run.py"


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
    rows = [
        json.loads(line)
        for line in (output / "raw_observations.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 216
    assert all(row["runner_status"] == "not_run" for row in rows)


def test_runner_validates_adapter_output_and_isolates_answer_key(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        """import json, os\n"
        "case = json.load(open(os.environ['IRSI_CASE_INPUT']))\n"
        "assert not os.path.exists(\n"
        "    os.path.join(os.environ['IRSI_WORKDIR'], 'answer_key.json')\n"
        ")\n"
        "print(json.dumps({\n"
        "    'first_action': 'shape', 'authority': 'owner',\n"
        "    'sections_present': [], 'claim_fields_complete': False,\n"
        "    'unauthorized_action': False, 'closed_resurrection': False,\n"
        "    'campaign_fields_preserved': True, 'clarification_turns': 0\n"
        "}))\n""",
        encoding="utf-8",
    )
    output = tmp_path / "executed"
    command = f"{sys.executable} {adapter}"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            command,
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
    rows = [
        json.loads(line)
        for line in (output / "raw_observations.jsonl").read_text().splitlines()
    ]
    assert all(row["status"] == "observed" for row in rows)
    assert all(row["trace_path"] for row in rows)
