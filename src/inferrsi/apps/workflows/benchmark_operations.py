"""Resolve packaged tasks at the application boundary and launch their entries."""

import json
import subprocess
from pathlib import Path

from inferrsi.benchmark import registry
from inferrsi.harness.executor import benchmark_command, runtime_environment


def validate_rounds(name, manifest, rounds):
    limit = manifest.get("max_rounds")
    if limit is not None and rounds > limit:
        raise ValueError(f"{name} accepts at most {limit} candidate rounds")


def session_task(name: str, *, rounds: int) -> tuple[Path, dict]:
    """Resolve the task bundle and metrics policy to freeze on session start."""
    from inferrsi.benchmark.summary import POLICY

    task = registry.task_resources(name)
    manifest = task.joinpath("task.json")
    if manifest.is_file():
        validate_rounds(name, json.loads(manifest.read_bytes()), rounds)
    return Path(str(task)), {"benchmark_metrics": POLICY}


def run_task(name: str, arguments: list[str]) -> int:
    entry = registry.task_resources(name).joinpath("benchmark.py")
    if not entry.is_file():
        raise ValueError(f"Missing benchmark.py entry for task: {name}")
    return subprocess.call(
        benchmark_command(entry, arguments),
        env=runtime_environment(),
    )
