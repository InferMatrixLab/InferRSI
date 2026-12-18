"""Read OpenRSI-AI-Infra-Bench tasks and the local RSI-Harness verdict."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


SUITE = "openrsi"


def list_tasks(root: Path) -> list[dict]:
    try:
        index = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        expected = index["task_count"]
        if type(expected) is not int or expected < 1:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Invalid OpenRSI manifest task_count") from exc
    tasks = []
    tasks_root = root / "tasks"
    try:
        entries = sorted(tasks_root.iterdir())
    except OSError as exc:
        raise ValueError("Invalid OpenRSI tasks directory") from exc
    for directory in entries:
        if directory.name == "README.md" and directory.is_file():
            continue
        if (
            directory.resolve().parent != (root / "tasks").resolve()
            or not directory.is_dir()
            or not directory.name.endswith("-dual-mode")
        ):
            raise ValueError(f"Invalid OpenRSI task: {directory.name}")
        try:
            with (directory / "task.toml").open("rb") as stream:
                manifest = tomllib.load(stream)
            task = manifest["task"]
            tags = manifest["metadata"]["tags"]
            if not isinstance(tags, list) or "sglang-omni" not in tags:
                raise ValueError
            (kind,) = [tag for tag in tags if tag in ("tts", "asr")]
            if task["name"] != f"rsi/{directory.name}":
                raise ValueError
            tasks.append(
                {
                    "suite": SUITE,
                    "task": directory.name,
                    "kind": kind,
                    "description": task["description"],
                    "timeout_sec": manifest["agent"]["timeout_sec"],
                }
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid OpenRSI task: {directory.name}") from exc
    if len(tasks) != expected:
        raise ValueError(f"OpenRSI task count mismatch: expected {expected}, found {len(tasks)}")
    return tasks


def assess_oracle(result: dict) -> dict:
    if result["status"] != "graded":
        return {"verdict": "INCONCLUSIVE", "reason": result["status"]}
    if result["best_score"] != 1.0:
        return {"verdict": "FAIL", "reason": "Expected unmodified oracle reward of 1.0"}
    return {"verdict": "PASS", "reason": "Oracle matched the reference reward"}


def read_result(logs: Path, task: str, agent: str) -> dict:
    """Schema: OpenRSI-Index@1223c5f3542b RSI-Harness/src/rsi_harness/runtime/artifacts.py."""
    # RSI-Harness stores local results under the short task name, not 'rsi/<name>'.
    runs = list((logs / "runs").iterdir())
    if len(runs) != 1:
        raise ValueError("Expected one RSI-Harness run")
    path = runs[0] / task / "final_result.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("status") != "completed"
        or data.get("agent") != agent
    ):
        raise ValueError("Missing or mismatched completed RSI-Harness run")
    score, best, count = data.get("best_score"), data.get("best_round"), data.get("total_rounds")
    if (
        type(score) not in (int, float)
        or not math.isfinite(score)
        or score < 0
        or not isinstance(best, str)
        or not re.fullmatch(r"agent-[1-9][0-9]*", best)
        or type(count) is not int
        or not 1 <= int(best[6:]) <= count
    ):
        raise ValueError("Invalid RSI-Harness score or round")
    timed_out = data.get("timed_out", False)
    if type(timed_out) is not bool:
        raise ValueError("Invalid RSI-Harness timed_out flag")
    return {
        "run_id": runs[0].name,
        "timed_out": timed_out,
        "warnings": ["Agent budget exhausted; retaining completed score"] if timed_out else [],
        "best_score": score,
        "best_round": best,
        "total_rounds": count,
        "final_result": path.relative_to(logs.parent).as_posix(),
    }
