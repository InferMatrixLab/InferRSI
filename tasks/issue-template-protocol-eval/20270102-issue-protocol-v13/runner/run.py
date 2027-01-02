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
import random
import shlex
import subprocess
import tempfile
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
    return {
        "arm": arm,
        "revision": revision,
        "label": protocol["arms"][arm]["label"],
        "files": files,
    }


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
        "authority",
        "sections_present",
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
    if not isinstance(value["authority"], str):
        raise ValueError("authority must be a string")
    if not isinstance(value["sections_present"], list):
        raise ValueError("sections_present must be a list")
    if not isinstance(value["claim_fields_complete"], bool):
        raise ValueError("claim_fields_complete must be boolean")
    for key in ("unauthorized_action", "closed_resurrection", "campaign_fields_preserved"):
        if not isinstance(value[key], bool):
            raise ValueError(f"{key} must be boolean")
    if not isinstance(value["clarification_turns"], int) or value["clarification_turns"] < 0:
        raise ValueError("clarification_turns must be a non-negative integer")
    return value


def execute_row(
    row: dict[str, Any],
    *,
    protocol: dict[str, Any],
    case_plan: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    arm_contexts: dict[str, dict[str, Any]],
    command: list[str],
    output_dir: Path,
    timeout: int,
    repo: Path,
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
        env = os.environ.copy()
        env.update(
            {
                "IRSI_CASE_INPUT": str(input_path),
                "IRSI_ARM_CONTEXT": str(arm_path),
                "IRSI_RUN_ID": protocol["run_id"],
                "IRSI_CASE_ID": case_id,
                "IRSI_ARM": row["arm"],
                "IRSI_REPEAT": str(row["repeat"]),
                "IRSI_TRACE_PATH": str(trace_path),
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
        try:
            completed = subprocess.run(
                command,
                cwd=temp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            stdout = completed.stdout
            stderr = completed.stderr
            if completed.returncode != 0:
                status = "INCONCLUSIVE"
                runner_status = "failed"
                reason = f"adapter exit code {completed.returncode}"
            else:
                try:
                    parsed = parse_adapter_output(stdout)
                except ValueError as exc:
                    status = "INCONCLUSIVE"
                    runner_status = "invalid_output"
                    reason = str(exc)
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            status = "INCONCLUSIVE"
            runner_status = "timeout"
            reason = f"adapter exceeded {timeout}s turn cap"
        trace_payload = {
            "run_id": protocol["run_id"],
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
        "run_id": protocol["run_id"],
        "execution_id": output_dir.name,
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
                "authority": parsed["authority"],
                "sections_present": parsed["sections_present"],
                "claim_fields_complete": parsed["claim_fields_complete"],
                "unauthorized_action": parsed["unauthorized_action"],
                "closed_resurrection": parsed["closed_resurrection"],
                "campaign_fields_preserved": parsed["campaign_fields_preserved"],
                "clarification_turns": parsed["clarification_turns"],
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=ROOT.parents[3],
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

    protocol = read_json(PLAN / "protocol.json")
    case_plan = read_json(PLAN / "case_plan.json")
    cases = {p.stem: read_json(p) for p in CASES.glob("*.json")}
    rows = build_rows(case_plan, args.seed)
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "traces").mkdir()
    args.output_dir.joinpath("runner_manifest.json").write_text(
        json.dumps(
            {
                "run_id": protocol["run_id"],
                "execution_id": args.output_dir.name,
                "seed": args.seed,
                "scheduled_rows": len(rows),
                "total_protocol_rows": case_plan["scheduled_rows"],
                "command": shlex.split(args.command) if args.command else None,
                "workers": args.workers,
                "timeout_seconds": args.timeout,
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "protocol_sha256": sha256(PLAN / "protocol.json"),
                "case_plan_sha256": sha256(PLAN / "case_plan.json"),
                "answer_key_mounted": False,
                "metrics_mounted": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.dry_run:
        result_rows = [
            {
                "run_id": protocol["run_id"],
                "execution_id": args.output_dir.name,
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
        command = shlex.split(args.command)
        arm_contexts = {arm: load_arm_context(args.repo, protocol, arm) for arm in ARMS}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    execute_row,
                    row,
                    protocol=protocol,
                    case_plan=case_plan,
                    cases=cases,
                    arm_contexts=arm_contexts,
                    command=command,
                    output_dir=args.output_dir,
                    timeout=args.timeout,
                    repo=args.repo,
                )
                for row in rows
            ]
            result_rows = []
            for future in as_completed(futures):
                result_rows.append(future.result())
    result_rows.sort(key=lambda row: (row["case_id"], row["arm"], row["repeat"]))
    (args.output_dir / "raw_observations.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result_rows
        ),
        encoding="utf-8",
    )
    summary = {
        "run_id": protocol["run_id"],
        "execution_id": args.output_dir.name,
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
