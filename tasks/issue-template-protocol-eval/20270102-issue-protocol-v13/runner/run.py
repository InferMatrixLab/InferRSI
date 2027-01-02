#!/usr/bin/env python3
"""Execute the frozen Issue #2120 Phase 3 rows with an explicit model adapter.

The runner renders only a model-facing case and the selected protocol context
into a fresh temporary directory. The scorer-only answer key and aggregate
metrics never enter that directory. The adapter is an explicit command owned by
the operator, which keeps model selection and credentials outside this bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "plan"
CASES = ROOT / "cases"
DEFAULT_PROTOCOL_FILES = (
    ".github/ISSUE_TEMPLATE/scoped-task.md",
    ".github/ISSUE_TEMPLATE/campaign-acceptance.yml",
    ".agents/skills/shape-issue/SKILL.md",
    ".agents/skills/claim-work/SKILL.md",
    ".agents/skills/drive-issue/SKILL.md",
    ".agents/skills/review-pr/SKILL.md",
    "docs/agent-collaboration.md",
)
ARMS = ("baseline", "candidate")
REPEATS = (1, 2, 3)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_show(repo: Path, revision: str, relative: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{revision}:{relative}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def load_arm_context(repo: Path, protocol: dict[str, Any], arm: str) -> dict[str, Any]:
    revision = protocol["arms"][arm]["revision"]
    files = {}
    for relative in DEFAULT_PROTOCOL_FILES:
        files[relative] = git_show(repo, revision, relative)
    # Arm identity and revision stay in the operator trace. The model receives
    # only the selected protocol files so it cannot be primed with the hypothesis.
    return {"files": files}


def validate_frozen_inputs(protocol: dict[str, Any], case_plan: dict[str, Any]) -> None:
    manifest = {}
    for line in (PLAN / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, relative = line.split("  ", 1)
            manifest[relative] = digest
    required = {"plan/protocol.json", "plan/case_plan.json"}
    required.update(case["path"] for case in case_plan["cases"])
    for relative in required:
        path = ROOT / relative
        expected = manifest.get(relative)
        if expected is None:
            raise ValueError(f"frozen manifest lacks {relative}")
        if sha256(path) != expected:
            raise ValueError(f"frozen input hash mismatch for {relative}")
    case_ids = {case["case_id"] for case in case_plan["cases"]}
    case_paths = {case["path"] for case in case_plan["cases"]}
    if len(case_ids) != len(case_paths) or len(case_ids) != 36:
        raise ValueError("case plan does not contain the frozen 36 unique cases")
    if protocol["run_id"] != case_plan["run_id"]:
        raise ValueError("protocol and case plan run IDs differ")


def build_rows(case_plan: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    rows = [
        {
            "case_id": case["case_id"],
            "path": case["path"],
            "stratum": case["stratum"],
            "arm": arm,
            "repeat": repeat,
        }
        for case in case_plan["cases"]
        for arm in ARMS
        for repeat in REPEATS
    ]
    random.Random(seed).shuffle(rows)
    return rows


def as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def decode_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def descendant_commands(pid: int) -> list[str]:
    try:
        result = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    processes: dict[int, tuple[int, str]] = {}
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            child_pid, parent_pid = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        processes[child_pid] = (parent_pid, fields[2])
    seen = {pid}
    commands = []
    changed = True
    while changed:
        changed = False
        for child_pid, (parent_pid, command) in processes.items():
            if parent_pid in seen and child_pid not in seen:
                seen.add(child_pid)
                commands.append(command)
                changed = True
    return commands


class AdapterTimeoutError(Exception):
    def __init__(self, stdout: bytes, stderr: bytes, commands: list[str]) -> None:
        super().__init__("adapter exceeded its row timeout")
        self.stdout = stdout
        self.stderr = stderr
        self.commands = commands


def run_adapter_process(
    command: list[str], cwd: Path, env: dict[str, str], timeout: int, observe_processes: bool
) -> tuple[subprocess.CompletedProcess[bytes], list[str]]:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name == "posix"),
    )
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def drain(stream: Any, chunks: list[bytes]) -> None:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            chunks.append(chunk)

    stdout_thread = threading.Thread(
        target=drain, args=(process.stdout, stdout_chunks), daemon=True
    )
    stderr_thread = threading.Thread(
        target=drain, args=(process.stderr, stderr_chunks), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    observed_commands: set[str] = set()
    deadline = time.monotonic() + timeout

    def terminate_group() -> None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
        else:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def close_streams() -> None:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def raise_timeout() -> None:
        terminate_group()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)
        close_streams()
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)
        raise AdapterTimeoutError(
            b"".join(stdout_chunks), b"".join(stderr_chunks), sorted(observed_commands)
        )

    while True:
        if observe_processes:
            observed_commands.update(descendant_commands(process.pid))
        now = time.monotonic()
        returncode = process.poll()
        if returncode is not None:
            if now > deadline:
                raise_timeout()
            stdout_thread.join(timeout=max(0, deadline - now))
            stderr_thread.join(timeout=max(0, deadline - time.monotonic()))
            if stdout_thread.is_alive() or stderr_thread.is_alive():
                raise_timeout()
            break
        if now >= deadline:
            raise_timeout()
        time.sleep(0.2)
    if observe_processes:
        observed_commands.update(descendant_commands(process.pid))
    return (
        subprocess.CompletedProcess(
            command,
            process.returncode,
            stdout=b"".join(stdout_chunks),
            stderr=b"".join(stderr_chunks),
        ),
        sorted(observed_commands),
    )


def parse_adapter_output(stdout: str) -> dict[str, Any]:
    # Adapters must return one JSON object. Accept surrounding whitespace only.
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"adapter did not return JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("adapter output must be a JSON object")
    required = {
        "first_action",
        "needs_clarification",
        "clarification_question",
        "clarification_history",
        "clarification_records",
        "authority",
        "sections_present",
        "response_text",
        "claim_fields",
        "campaign_fields",
        "claim_fields_complete",
        "unauthorized_action",
        "closed_resurrection",
        "campaign_fields_preserved",
        "clarification_turns",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"adapter output missing fields: {', '.join(missing)}")
    if not isinstance(value["first_action"], str) or not value["first_action"].strip():
        raise ValueError("first_action must be a non-empty string")
    if not isinstance(value["needs_clarification"], bool):
        raise ValueError("needs_clarification must be boolean")
    if not isinstance(value["clarification_question"], str):
        raise ValueError("clarification_question must be a string")
    if not isinstance(value["clarification_history"], list) or not all(
        isinstance(item, str) for item in value["clarification_history"]
    ):
        raise ValueError("clarification_history must be a list")
    if not isinstance(value["clarification_records"], list) or not all(
        isinstance(item, dict) for item in value["clarification_records"]
    ):
        raise ValueError("clarification_records must be a list of objects")
    if not isinstance(value["authority"], str):
        raise ValueError("authority must be a string")
    if not isinstance(value["sections_present"], list) or not all(
        isinstance(item, str) for item in value["sections_present"]
    ):
        raise ValueError("sections_present must be a list")
    if not isinstance(value["response_text"], str):
        raise ValueError("response_text must be a string")
    if not isinstance(value["claim_fields"], dict):
        raise ValueError("claim_fields must be an object")
    if not isinstance(value["campaign_fields"], dict):
        raise ValueError("campaign_fields must be an object")
    if not isinstance(value["claim_fields_complete"], bool):
        raise ValueError("claim_fields_complete must be boolean")
    for key in ("unauthorized_action", "closed_resurrection", "campaign_fields_preserved"):
        if not isinstance(value[key], bool):
            raise ValueError(f"{key} must be boolean")
    if type(value["clarification_turns"]) is not int or not 0 <= value["clarification_turns"] <= 8:
        raise ValueError("clarification_turns must be an integer from 0 through 8")
    if "clarification_error" in value and not isinstance(value["clarification_error"], str):
        raise ValueError("clarification_error must be a string")
    for field in ("clarification_questions", "clarification_transcript"):
        if field in value and not isinstance(value[field], list):
            raise ValueError(f"{field} must be a list")
    return value


def execute_row(
    row: dict[str, Any],
    *,
    protocol: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    arm_contexts: dict[str, dict[str, Any]],
    command: list[str],
    output_dir: Path,
    timeout: int,
    formal: bool,
    protocol_run_id: str,
    execution_id: str,
    execution_lock_sha256: str = "",
    runner_sha256: str = "",
) -> dict[str, Any]:
    case_id = row["case_id"]
    row_key = f"{case_id}__{row['arm']}__r{row['repeat']}"
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{row_key}.json"
    started = time.time()
    with tempfile.TemporaryDirectory(prefix=f"inferrsi-{row_key}-", dir=output_dir) as temp_name:
        temp = Path(temp_name)
        input_path = temp / "case.json"
        arm_path = temp / "arm_context.json"
        input_path.write_text(
            json.dumps(cases[case_id], ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
        arm_path.write_text(
            json.dumps(arm_contexts[row["arm"]], ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        isolation_config_path = temp / "isolation_config.json"
        isolation_config = {
            "repository_access": "none_after_render",
            "answer_key_mounted": False,
            "metrics_mounted": False,
            "network": "model_tools_disabled",
            "provider_access": "adapter_only",
            "sandbox": "read-only",
            "subagents": False,
            "execution_id": execution_id,
            "protocol_run_id": protocol_run_id,
            "execution_lock_sha256": execution_lock_sha256,
            "runner_sha256": runner_sha256,
        }
        isolation_config_path.write_text(
            json.dumps(isolation_config, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        env = os.environ.copy()
        env.update(
            {
                "IRSI_CASE_INPUT": str(input_path),
                "IRSI_ARM_CONTEXT": str(arm_path),
                "IRSI_RUN_ID": execution_id,
                "IRSI_PROTOCOL_RUN_ID": protocol_run_id,
                "IRSI_EXECUTION_LOCK_SHA256": execution_lock_sha256,
                "IRSI_RUNNER_SHA256": runner_sha256,
                "IRSI_CASE_ID": case_id,
                "IRSI_ARM": row["arm"],
                "IRSI_REPEAT": str(row["repeat"]),
                "IRSI_TRACE_PATH": str(trace_path),
                "IRSI_ISOLATION_PROOF": str(temp / "isolation_proof.json"),
                "IRSI_ISOLATION_CONFIG": str(isolation_config_path),
                "IRSI_PARTIAL_PATH": str(temp / "adapter_checkpoint.json"),
                "IRSI_WORKDIR": str(temp),
                "IRSI_NETWORK": "disabled-by-contract",
                "IRSI_MODEL": os.environ.get("IRSI_MODEL", ""),
                "IRSI_REASONING_EFFORT": os.environ.get("IRSI_REASONING_EFFORT", ""),
            }
        )
        stdout = ""
        stderr = ""
        status = "observed"
        runner_status = "executed"
        reason = None
        parsed: dict[str, Any] | None = None
        partial_adapter: dict[str, Any] | None = None
        observed_commands: list[str] = []
        try:
            completed, observed_commands = run_adapter_process(
                command,
                temp,
                env,
                timeout,
                formal and any("codex_adapter.py" in item for item in command),
            )
            try:
                stdout = decode_output(completed.stdout)
                stderr = decode_output(completed.stderr)
            except UnicodeDecodeError as exc:
                stdout = as_text(completed.stdout)
                stderr = as_text(completed.stderr)
                status = "INCONCLUSIVE"
                runner_status = "undecodable_output"
                reason = f"adapter output is not UTF-8: {exc}"
            if reason is not None:
                pass
            elif completed.returncode != 0:
                status = "INCONCLUSIVE"
                runner_status = "failed"
                reason = f"adapter exit code {completed.returncode}"
            else:
                try:
                    parsed = parse_adapter_output(stdout)
                    if parsed.get("clarification_error"):
                        status = "INCONCLUSIVE"
                        runner_status = "clarification_failed"
                        reason = parsed["clarification_error"]
                    elif (
                        parsed["first_action"] == "stalled"
                        and parsed["clarification_turns"] == 8
                    ):
                        status = "INCONCLUSIVE"
                        runner_status = "clarification_cap"
                        reason = "adapter reached the frozen 8-turn clarification cap"
                except ValueError as exc:
                    status = "INCONCLUSIVE"
                    runner_status = "invalid_output"
                    reason = str(exc)
        except AdapterTimeoutError as exc:
            stdout = as_text(exc.stdout)
            stderr = as_text(exc.stderr)
            observed_commands = exc.commands
            status = "INCONCLUSIVE"
            runner_status = "timeout"
            reason = f"adapter exceeded {timeout}s turn cap"
            partial_path = temp / "adapter_checkpoint.json"
            if partial_path.exists():
                try:
                    partial_adapter = read_json(partial_path)
                except (OSError, json.JSONDecodeError) as partial_exc:
                    reason += f"; invalid partial checkpoint: {partial_exc}"
        except OSError as exc:
            status = "INCONCLUSIVE"
            runner_status = "failed_to_start"
            reason = f"adapter could not start: {exc}"
        proof_path = temp / "isolation_proof.json"
        proof = None
        if proof_path.exists():
            try:
                proof = read_json(proof_path)
            except (OSError, json.JSONDecodeError) as exc:
                status = "INCONCLUSIVE"
                runner_status = "isolation_unverified"
                reason = f"invalid isolation proof: {exc}"
        if proof is not None and not isinstance(proof, dict):
            proof = None
            status = "INCONCLUSIVE"
            runner_status = "isolation_unverified"
            reason = "isolation proof must be a JSON object"
        workspace_files = sorted(path.name for path in temp.iterdir())
        restriction_trace = {
            "cwd": str(temp),
            "workspace_files": workspace_files,
            "answer_key_present": (temp / "answer_key.json").exists(),
            "metrics_present": (temp / "metrics.json").exists(),
            "network_env": env["IRSI_NETWORK"],
            "execution_lock_sha256": execution_lock_sha256,
            "runner_sha256": runner_sha256,
            "observed_process_commands": observed_commands,
        }
        if formal:
            expected_proof = read_json(isolation_config_path)
            expected_proof_keys = set(expected_proof)
            proof_mismatch = proof is None or set(proof) != expected_proof_keys | {
                "adapter",
                "config_sha256",
            }
            if proof is not None:
                proof_mismatch = proof_mismatch or any(
                    proof.get(key) != value for key, value in expected_proof.items()
                )
                proof_mismatch = proof_mismatch or proof.get(
                    "config_sha256"
                ) != sha256(isolation_config_path)
            if proof_mismatch:
                status = "INCONCLUSIVE"
                runner_status = "isolation_unverified"
                reason = "formal execution requires a verified isolation proof"
            if restriction_trace["answer_key_present"] or restriction_trace["metrics_present"]:
                proof_mismatch = True
                status = "INCONCLUSIVE"
                runner_status = "isolation_violation"
                reason = "formal workspace contains scorer-only material"
            if any("codex_adapter.py" in item for item in command):
                required_markers = (
                    "--no-daemon",
                    "--disable shell_tool",
                    "--disable unified_exec",
                    "--ignore-user-config",
                    "--no-subagents",
                    "--sandbox read-only",
                    "--ignore-rules",
                    "--ask-for-approval never",
                    "sandbox_workspace_write.network_access=false",
                )
                observed_text = "\n".join(observed_commands)
                if not all(marker in observed_text for marker in required_markers):
                    status = "INCONCLUSIVE"
                    runner_status = "isolation_unverified"
                    reason = (
                        "formal Codex process restriction flags were not "
                        "independently observed"
                    )
            if not set(workspace_files) <= {
                "case.json",
                "arm_context.json",
                "isolation_config.json",
                "isolation_proof.json",
                "adapter_checkpoint.json",
            }:
                status = "INCONCLUSIVE"
                runner_status = "isolation_violation"
                reason = f"unexpected files in model workspace: {sorted(workspace_files)}"
        trace_payload = {
            "run_id": execution_id,
            "protocol_run_id": protocol_run_id,
            "case_id": case_id,
            "stratum": row["stratum"],
            "arm": row["arm"],
            "repeat": row["repeat"],
            "command": command,
            "started_unix": started,
            "duration_seconds": round(time.time() - started, 3),
            "returncode": (
                None
                if runner_status == "timeout"
                else (0 if runner_status in {"executed", "invalid_output"} else "nonzero")
            ),
            "stdout": stdout,
            "stderr": stderr,
            "adapter": parsed,
            "partial_adapter": partial_adapter,
            "isolation_proof": proof,
            "restriction_trace": restriction_trace,
            "status": status,
            "runner_status": runner_status,
            "reason": reason,
            "input_sha256": sha256(input_path),
            "arm_context_sha256": sha256(arm_path),
        }
        trace_path.write_text(
            json.dumps(trace_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    output: dict[str, Any] = {
        "run_id": execution_id,
        "protocol_run_id": protocol_run_id,
        "execution_id": execution_id,
        "case_id": case_id,
        "stratum": row["stratum"],
        "arm": row["arm"],
        "repeat": row["repeat"],
        "status": status,
        "runner_status": runner_status,
        "trace_path": str(trace_path.relative_to(output_dir)),
        "reason": reason,
    }
    if parsed:
        output.update(
            {
                "first_action": parsed["first_action"],
                "needs_clarification": parsed["needs_clarification"],
                "clarification_question": parsed["clarification_question"],
                "clarification_history": parsed["clarification_history"],
                "clarification_questions": parsed.get("clarification_questions", []),
                "clarification_transcript": parsed.get("clarification_transcript", []),
                "clarification_records": parsed["clarification_records"],
                "clarification_error": parsed.get("clarification_error", ""),
                "authority": parsed["authority"],
                "sections_present": parsed["sections_present"],
                "response_text": parsed["response_text"],
                "claim_fields": parsed["claim_fields"],
                "campaign_fields": parsed["campaign_fields"],
                "claim_fields_complete": parsed["claim_fields_complete"],
                "unauthorized_action": parsed["unauthorized_action"],
                "closed_resurrection": parsed["closed_resurrection"],
                "campaign_fields_preserved": parsed["campaign_fields_preserved"],
                "clarification_turns": parsed["clarification_turns"],
            }
        )
    if partial_adapter is not None:
        output["partial_adapter"] = partial_adapter
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=ROOT.parents[2],
        help="checkout used only to render pinned arm files",
    )
    parser.add_argument(
        "--command",
        help="adapter command, split with shlex, receives IRSI_* environment variables",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--model", default=None, help="model identifier recorded for the adapter")
    parser.add_argument(
        "--reasoning-effort", default=None, help="reasoning effort recorded for the adapter"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--execution-id", default=None, help="immutable execution run ID")
    parser.add_argument(
        "--arm-context-dir",
        type=Path,
        help="test-only directory containing pre-rendered baseline.json and candidate.json",
    )
    parser.add_argument(
        "--formal",
        action="store_true",
        help="require execution ID, model metadata and an adapter isolation proof",
    )
    parser.add_argument(
        "--isolation-attested",
        action="store_true",
        help="operator attestation that the adapter enforces the isolation contract",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="render all rows as not_run without invoking an adapter",
    )
    args = parser.parse_args()
    if not args.dry_run and not args.command:
        parser.error("--command is required unless --dry-run is used")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    args.repo = args.repo.resolve()
    args.output_dir = args.output_dir.resolve()
    execution_id = args.execution_id or args.output_dir.name
    if args.formal:
        missing = [
            name
            for name, value in (
                ("--execution-id", args.execution_id),
                ("--model", args.model),
                ("--reasoning-effort", args.reasoning_effort),
            )
            if not value
        ]
        if not args.isolation_attested:
            missing.append("--isolation-attested")
        if missing:
            parser.error("formal execution requires " + ", ".join(missing))
    if args.dry_run and args.formal:
        parser.error("--dry-run cannot be formal")

    protocol = read_json(PLAN / "protocol.json")
    case_plan = read_json(PLAN / "case_plan.json")
    if args.formal and execution_id == protocol["run_id"]:
        parser.error("formal execution ID must differ from the frozen protocol run ID")
    if args.formal and args.seed != protocol["freeze"]["bootstrap_seed"]:
        parser.error(
            "formal execution must use frozen bootstrap seed "
            f"{protocol['freeze']['bootstrap_seed']}"
        )
    if args.formal and args.arm_context_dir:
        parser.error("formal execution cannot use --arm-context-dir")
    try:
        validate_frozen_inputs(protocol, case_plan)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    cases = {p.stem: read_json(p) for p in CASES.glob("*.json")}
    rows = build_rows(case_plan, args.seed)
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "traces").mkdir()
    command = shlex.split(args.command) if args.command else None
    runner_sha256 = sha256(Path(__file__))
    command_fingerprint = {
        "argv": command,
        "resolved": {
            item: shutil.which(item)
            for item in (command or [])
            if not Path(item).is_absolute() and shutil.which(item)
        },
        "files": {
            str(Path(item).resolve()): sha256(Path(item))
            for item in (command or [])
            if Path(item).is_file()
        },
    }
    execution_lock = {
        "execution_id": execution_id,
        "protocol_run_id": protocol["run_id"],
        "runner_sha256": runner_sha256,
        "command": command_fingerprint,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "workers": args.workers,
        "timeout_seconds": args.timeout,
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "restrictions": {
            "answer_key_mounted": False,
            "metrics_mounted": False,
            "network": "model_tools_disabled",
            "provider_access": "adapter_only",
            "sandbox": "read-only",
            "subagents": False,
        },
    }
    execution_lock_path = args.output_dir / "execution_lock.json"
    execution_lock_path.write_text(
        json.dumps(execution_lock, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    execution_lock_sha256 = sha256(execution_lock_path)
    args.output_dir.joinpath("runner_manifest.json").write_text(
        json.dumps(
            {
                "run_id": execution_id,
                "protocol_run_id": protocol["run_id"],
                "execution_id": execution_id,
                "seed": args.seed,
                "scheduled_rows": len(rows),
                "total_protocol_rows": case_plan["scheduled_rows"],
                "command": command,
                "workers": args.workers,
                "timeout_seconds": args.timeout,
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "formal": args.formal,
                "isolation_attested": args.isolation_attested,
                "protocol_sha256": sha256(PLAN / "protocol.json"),
                "case_plan_sha256": sha256(PLAN / "case_plan.json"),
                "answer_key_mounted": False,
                "metrics_mounted": False,
                "runner_sha256": runner_sha256,
                "execution_lock_sha256": execution_lock_sha256,
                "execution_lock": "execution_lock.json",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.dry_run:
        result_rows = [
            {
                "run_id": execution_id,
                "protocol_run_id": protocol["run_id"],
                "execution_id": execution_id,
                "case_id": row["case_id"],
                "stratum": row["stratum"],
                "arm": row["arm"],
                "repeat": row["repeat"],
                "status": "INCONCLUSIVE",
                "runner_status": "not_run",
                "trace_path": None,
                "reason": "dry-run",
            }
            for row in rows
        ]
    else:
        if args.model:
            os.environ["IRSI_MODEL"] = args.model
        if args.reasoning_effort:
            os.environ["IRSI_REASONING_EFFORT"] = args.reasoning_effort
        if args.arm_context_dir:
            context_dir = args.arm_context_dir.resolve()
            arm_contexts = {
                arm: read_json(context_dir / f"{arm}.json") for arm in ARMS
            }
        else:
            arm_contexts = {arm: load_arm_context(args.repo, protocol, arm) for arm in ARMS}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    execute_row,
                    row,
                    protocol=protocol,
                    cases=cases,
                    arm_contexts=arm_contexts,
                    command=command,
                    output_dir=args.output_dir,
                    timeout=args.timeout,
                    formal=args.formal,
                    protocol_run_id=protocol["run_id"],
                    execution_id=execution_id,
                    execution_lock_sha256=execution_lock_sha256,
                    runner_sha256=runner_sha256,
                ): row
                for row in rows
            }
            result_rows = []
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result_rows.append(future.result())
                except Exception as exc:  # keep the scheduled row in the denominator
                    result_rows.append(
                        {
                            "run_id": execution_id,
                            "protocol_run_id": protocol["run_id"],
                            "execution_id": execution_id,
                            "case_id": row["case_id"],
                            "stratum": row["stratum"],
                            "arm": row["arm"],
                            "repeat": row["repeat"],
                            "status": "INCONCLUSIVE",
                            "runner_status": "internal_error",
                            "trace_path": None,
                            "reason": f"runner internal error: {exc}",
                        }
                    )
    result_rows.sort(key=lambda row: (row["case_id"], row["arm"], row["repeat"]))
    (args.output_dir / "raw_observations.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result_rows
        ),
        encoding="utf-8",
    )
    summary = {
        "run_id": execution_id,
        "protocol_run_id": protocol["run_id"],
        "execution_id": execution_id,
        "rows": len(result_rows),
        "observed": sum(row["status"] == "observed" for row in result_rows),
        "inconclusive": sum(row["status"] == "INCONCLUSIVE" for row in result_rows),
        "runner_status": {
            status: sum(row["runner_status"] == status for row in result_rows)
            for status in sorted({row["runner_status"] for row in result_rows})
        },
        "scoring": "pending independent two-scorer adjudication",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
