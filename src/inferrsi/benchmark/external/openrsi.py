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


def list_tasks(root: Path) -> list[dict]:
    tasks = []
    for directory in sorted((root / "tasks").glob("*-dual-mode")):
        if not directory.is_dir():
            continue
        if directory.resolve().parent != (root / "tasks").resolve():
            raise ValueError(f"Task outside OpenRSI tasks directory: {directory.name}")
        with (directory / "task.toml").open("rb") as stream:
            manifest = tomllib.load(stream)
        try:
            task = manifest["task"]
            tags = manifest["metadata"]["tags"]
            if not isinstance(tags, list) or "sglang-omni" not in tags:
                raise ValueError
            (kind,) = [tag for tag in tags if tag in ("tts", "asr")]
            if task["name"] != f"rsi/{directory.name}":
                raise ValueError
            tasks.append(
                {
                    "task": directory.name,
                    "kind": kind,
                    "description": task["description"],
                    "timeout_sec": manifest["agent"]["timeout_sec"],
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid OpenRSI task: {directory.name}") from exc
    if not tasks:
        raise ValueError("No OpenRSI-AI-Infra-Bench tasks found under <root>/tasks")
    return tasks


def read_result(logs: Path, task: str, agent: str) -> dict:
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
    return {
        "run_id": runs[0].name,
        "best_score": score,
        "best_round": best,
        "total_rounds": count,
        "final_result": path.relative_to(logs.parent).as_posix(),
    }
