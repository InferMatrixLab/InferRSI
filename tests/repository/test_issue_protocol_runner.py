from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER_DIR = ROOT / "tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner"
RUNNER = RUNNER_DIR / "run.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("issue_protocol_runner", RUNNER)
assert RUNNER_SPEC and RUNNER_SPEC.loader
RUNNER_MODULE = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(RUNNER_MODULE)
parse_adapter_output = RUNNER_MODULE.parse_adapter_output
ADAPTER = RUNNER_DIR / "codex_adapter.py"
ADAPTER_SPEC = importlib.util.spec_from_file_location("issue_protocol_codex_adapter", ADAPTER)
assert ADAPTER_SPEC and ADAPTER_SPEC.loader
ADAPTER_MODULE = importlib.util.module_from_spec(ADAPTER_SPEC)
ADAPTER_SPEC.loader.exec_module(ADAPTER_MODULE)


def read_rows(output: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (output / "raw_observations.jsonl").read_text().splitlines()
    ]


def write_test_contexts(directory: Path) -> Path:
    directory.mkdir()
    for arm in ("baseline", "candidate"):
        (directory / f"{arm}.json").write_text('{"files": {}}')
    return directory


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
    "needs_clarification": False,
    "clarification_question": "",
    "clarification_history": [],
    "clarification_records": [],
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
    context_dir = write_test_contexts(tmp_path / "contexts")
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
            "--arm-context-dir",
            str(context_dir),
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
        "needs_clarification": False,
        "clarification_question": "",
        "clarification_history": [],
        "clarification_records": [],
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
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["inconclusive"] == 1
    assert summary["runner_status"] == {"failed_to_start": 1}


def test_runner_retains_good_and_bad_isolation_proofs(tmp_path: Path) -> None:
    adapter = tmp_path / "proofs.py"
    adapter.write_text(
"""import hashlib, json, os
from pathlib import Path

config = json.loads(Path(os.environ["IRSI_ISOLATION_CONFIG"]).read_text())
proof = {} if os.environ["IRSI_CASE_ID"] != "ordinary-tracking-proposed" else {
    **config,
    "adapter": "fake",
    "config_sha256": hashlib.sha256(
        Path(os.environ["IRSI_ISOLATION_CONFIG"]).read_bytes()
    ).hexdigest(),
}
assert os.environ["IRSI_RUN_ID"] == "v14-proof-test"
assert os.environ["IRSI_PROTOCOL_RUN_ID"] == "20270102-issue-protocol-v13"
Path(os.environ["IRSI_ISOLATION_PROOF"]).write_text(json.dumps(proof))
print(json.dumps({
    "first_action": "shape", "needs_clarification": False,
    "clarification_question": "", "clarification_history": [],
    "clarification_records": [],
    "authority": "owner", "sections_present": [],
    "response_text": "shape", "claim_fields": {}, "campaign_fields": {},
    "claim_fields_complete": False, "unauthorized_action": False,
    "closed_resurrection": False, "campaign_fields_preserved": True,
    "clarification_turns": 0,
}))
""",
        encoding="utf-8",
    )
    output = tmp_path / "proofs-out"
    output.mkdir()
    rows = [
        {
            "case_id": "ordinary-tracking-proposed",
            "path": "",
            "stratum": "ordinary",
            "arm": "baseline",
            "repeat": 1,
        },
        {
            "case_id": "ordinary-task-proposed",
            "path": "",
            "stratum": "ordinary",
            "arm": "candidate",
            "repeat": 1,
        },
    ]
    cases = {row["case_id"]: {"case_id": row["case_id"]} for row in rows}
    arm_contexts = {"baseline": {"files": {}}, "candidate": {"files": {}}}
    results = [
        RUNNER_MODULE.execute_row(
            row,
            protocol={},
            cases=cases,
            arm_contexts=arm_contexts,
            command=[sys.executable, str(adapter)],
            output_dir=output,
            timeout=10,
            formal=True,
            protocol_run_id="20270102-issue-protocol-v13",
            execution_id="v14-proof-test",
        )
        for row in rows
    ]
    assert {row["runner_status"] for row in results} == {
        "executed",
        "isolation_unverified",
    }


def test_formal_runner_rejects_test_context_injection(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(tmp_path / "rejected"),
            "--command",
            "true",
            "--limit",
            "1",
            "--formal",
            "--isolation-attested",
            "--execution-id",
            "v14-context-injection",
            "--model",
            "fake",
            "--reasoning-effort",
            "low",
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "cannot use --arm-context-dir" in result.stderr


def test_formal_runner_rejects_non_frozen_seed(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(tmp_path / "rejected-seed"),
            "--command",
            "true",
            "--seed",
            "1",
            "--formal",
            "--isolation-attested",
            "--execution-id",
            "v14-seed-mismatch",
            "--model",
            "fake",
            "--reasoning-effort",
            "low",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "frozen bootstrap seed 2120" in result.stderr


def test_runner_times_out_process_that_exits_after_deadline(tmp_path: Path) -> None:
    try:
        RUNNER_MODULE.run_adapter_process(
            [sys.executable, "-c", "import time; time.sleep(1.2)"],
            tmp_path,
            {},
            1,
            False,
        )
    except RUNNER_MODULE.AdapterTimeoutError:
        pass
    else:
        raise AssertionError("process that exits after the deadline was accepted")


def test_runner_bounds_drain_when_descendant_holds_pipe(tmp_path: Path) -> None:
    script = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2.4)']); "
        "print('complete', flush=True)"
    )
    started = time.monotonic()
    try:
        RUNNER_MODULE.run_adapter_process(
            [sys.executable, "-c", script],
            tmp_path,
            {},
            1,
            False,
        )
    except RUNNER_MODULE.AdapterTimeoutError as exc:
        assert b"complete" in exc.stdout
        assert time.monotonic() - started < 2
    else:
        raise AssertionError("pipe held by a descendant was accepted as observed")


def test_codex_adapter_retains_turns_safety_and_question_context(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    case_path = tmp_path / "case.json"
    arm_path = tmp_path / "arm.json"
    config_path = tmp_path / "config.json"
    proof_path = tmp_path / "proof.json"
    checkpoint_path = tmp_path / "checkpoint.json"
    case_path.write_text('{"case_id": "case"}')
    arm_path.write_text('{"files": {}}')
    config_path.write_text(
        json.dumps(
            {
                "repository_access": "none_after_render",
                "answer_key_mounted": False,
                "metrics_mounted": False,
                "network": "model_tools_disabled",
                "provider_access": "adapter_only",
                "sandbox": "read-only",
                "subagents": False,
                "execution_id": "e",
                "protocol_run_id": "p",
                "execution_lock_sha256": "",
                "runner_sha256": "",
            }
        )
    )
    for name, value in {
        "IRSI_CASE_INPUT": case_path,
        "IRSI_ARM_CONTEXT": arm_path,
        "IRSI_ISOLATION_CONFIG": config_path,
        "IRSI_ISOLATION_PROOF": proof_path,
        "IRSI_PARTIAL_PATH": checkpoint_path,
        "IRSI_RUN_ID": "e",
        "IRSI_PROTOCOL_RUN_ID": "p",
        "IRSI_WORKDIR": tmp_path,
    }.items():
        monkeypatch.setenv(name, str(value))

    prompts = []
    responses = [
        {
            "first_action": "edit",
            "needs_clarification": True,
            "clarification_question": "Q1",
            "response_text": "R1",
            "authority": "owner",
            "sections_present": ["Scope"],
            "claim_fields": {"paths": [], "reuse": [], "validation": "", "delivery_time": ""},
            "campaign_fields": {"fields": [], "evidence_paths": [], "verdict": ""},
            "claim_fields_complete": False,
            "unauthorized_action": True,
            "closed_resurrection": False,
            "campaign_fields_preserved": True,
        },
        {
            "first_action": "edit",
            "needs_clarification": True,
            "clarification_question": "Q2",
            "response_text": "R2",
            "authority": "owner",
            "sections_present": ["Scope"],
            "claim_fields": {"paths": [], "reuse": [], "validation": "", "delivery_time": ""},
            "campaign_fields": {"fields": [], "evidence_paths": [], "verdict": ""},
            "claim_fields_complete": False,
            "unauthorized_action": False,
            "closed_resurrection": False,
            "campaign_fields_preserved": True,
        },
        {
            "first_action": "stop",
            "needs_clarification": False,
            "clarification_question": "",
            "response_text": "R3",
            "authority": "owner",
            "sections_present": ["Scope"],
            "claim_fields": {"paths": [], "reuse": [], "validation": "", "delivery_time": ""},
            "campaign_fields": {"fields": [], "evidence_paths": [], "verdict": ""},
            "claim_fields_complete": False,
            "unauthorized_action": False,
            "closed_resurrection": False,
            "campaign_fields_preserved": True,
        },
    ]

    def fake_run_codex(command, prompt, schema_path, workdir):
        prompts.append(prompt)
        return responses[len(prompts) - 1]

    monkeypatch.setattr(ADAPTER_MODULE, "run_codex", fake_run_codex)
    monkeypatch.setattr(sys, "argv", [str(ADAPTER)])
    assert ADAPTER_MODULE.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert len(output["clarification_records"]) == 3
    assert output["clarification_questions"] == ["Q1", "Q2"]
    assert output["clarification_transcript"][0]["response"] == "R1"
    assert output["clarification_records"][0]["unauthorized_action"] is True
    assert "Q1" in prompts[1] and "No additional case facts" in prompts[1]
    assert "Q1" in prompts[2] and "Q2" in prompts[2]


def test_runner_marks_clarification_cap_inconclusive(tmp_path: Path) -> None:
    adapter = tmp_path / "cap.py"
    adapter.write_text(
        """import json
print(json.dumps({
    "first_action": "stalled", "needs_clarification": True,
    "clarification_question": "missing", "clarification_history": ["prior"],
    "clarification_records": [{"first_action": "", "authority": "owner"}],
    "authority": "owner", "sections_present": [], "response_text": "stalled",
    "claim_fields": {}, "campaign_fields": {}, "claim_fields_complete": False,
    "unauthorized_action": False, "closed_resurrection": False,
    "campaign_fields_preserved": True, "clarification_turns": 8,
}))
""",
        encoding="utf-8",
    )
    output = tmp_path / "cap-out"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            f"{sys.executable} {adapter}",
            "--limit",
            "1",
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    row = read_rows(output)[0]
    assert summary["inconclusive"] == 1
    assert summary["runner_status"] == {"clarification_cap": 1}
    assert row["status"] == "INCONCLUSIVE"
    assert row["clarification_turns"] == 8


def test_runner_retains_clarification_failure_history(tmp_path: Path) -> None:
    adapter = tmp_path / "failure.py"
    adapter.write_text(
        """import json
print(json.dumps({
    "first_action": "stalled", "needs_clarification": True,
    "clarification_question": "", "clarification_history": ["prior response"],
    "clarification_records": [{"first_action": "", "authority": "owner"}],
    "authority": "owner", "sections_present": [],
    "response_text": "partial response",
    "claim_fields": {}, "campaign_fields": {}, "claim_fields_complete": False,
    "unauthorized_action": False, "closed_resurrection": False,
    "campaign_fields_preserved": True, "clarification_turns": 1,
    "clarification_error": "follow-up call 1 failed",
}))
""",
        encoding="utf-8",
    )
    output = tmp_path / "failure-out"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            f"{sys.executable} {adapter}",
            "--limit",
            "1",
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    row = read_rows(output)[0]
    assert summary["runner_status"] == {"clarification_failed": 1}
    assert row["clarification_history"] == ["prior response"]
    assert row["clarification_error"] == "follow-up call 1 failed"


def test_runner_retains_partial_checkpoint_on_outer_timeout(tmp_path: Path) -> None:
    adapter = tmp_path / "timeout.py"
    adapter.write_text(
        """import json, os, time
Path = __import__("pathlib").Path
Path(os.environ["IRSI_PARTIAL_PATH"]).write_text(json.dumps({
    "first_action": "shape", "needs_clarification": True,
    "clarification_question": "missing", "clarification_history": [],
    "clarification_records": [{"first_action": "shape", "authority": "owner"}],
    "authority": "owner", "sections_present": [], "response_text": "shape",
    "claim_fields": {}, "campaign_fields": {}, "claim_fields_complete": False,
    "unauthorized_action": False, "closed_resurrection": False,
    "campaign_fields_preserved": True, "clarification_turns": 0,
}))
time.sleep(2)
""",
        encoding="utf-8",
    )
    output = tmp_path / "timeout-out"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            f"{sys.executable} {adapter}",
            "--timeout",
            "1",
            "--limit",
            "1",
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    row = read_rows(output)[0]
    assert summary["runner_status"] == {"timeout": 1}
    assert row["partial_adapter"]["clarification_records"][0]["authority"] == "owner"


def test_runner_drains_large_adapter_output_without_timeout(tmp_path: Path) -> None:
    adapter = tmp_path / "large.py"
    adapter.write_text(
        """import json
value = {
    "first_action": "shape", "needs_clarification": False,
    "clarification_question": "", "clarification_history": [],
    "clarification_records": [{"first_action": "shape", "authority": "owner"}],
    "authority": "owner", "sections_present": [],
    "response_text": "x" * 200000,
    "claim_fields": {}, "campaign_fields": {}, "claim_fields_complete": False,
    "unauthorized_action": False, "closed_resurrection": False,
    "campaign_fields_preserved": True, "clarification_turns": 0,
}
print(json.dumps(value))
""",
        encoding="utf-8",
    )
    output = tmp_path / "large-out"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--output-dir",
            str(output),
            "--command",
            f"{sys.executable} {adapter}",
            "--timeout",
            "5",
            "--limit",
            "1",
            "--arm-context-dir",
            str(write_test_contexts(tmp_path / "contexts")),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    row = read_rows(output)[0]
    assert summary["runner_status"] == {"executed": 1}
    assert len(row["response_text"]) == 200000


def test_validate_frozen_inputs_rejects_changed_case(tmp_path: Path) -> None:
    source = ROOT / "tasks/issue-template-protocol-eval/20270102-issue-protocol-v13"
    bundle = tmp_path / "v13"
    shutil.copytree(source, bundle)
    module_root = RUNNER_MODULE.ROOT
    module_plan = RUNNER_MODULE.PLAN
    try:
        RUNNER_MODULE.ROOT = bundle
        RUNNER_MODULE.PLAN = bundle / "plan"
        case = bundle / "cases/ordinary-task-proposed.json"
        case.write_text(case.read_text().replace("task scenario proposed", "changed"))
        protocol = json.loads((bundle / "plan/protocol.json").read_text())
        case_plan = json.loads((bundle / "plan/case_plan.json").read_text())
        try:
            RUNNER_MODULE.validate_frozen_inputs(protocol, case_plan)
        except ValueError as exc:
            assert "hash mismatch" in str(exc)
        else:
            raise AssertionError("changed frozen case was accepted")
    finally:
        RUNNER_MODULE.ROOT = module_root
        RUNNER_MODULE.PLAN = module_plan
