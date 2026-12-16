"""Public A/B development screens using the installed benchmark protocol."""

import json
import math
import shlex
import sys
import time
from pathlib import Path

from ...benchmark import registry
from ...harness.executor import assess_packaged_task, execute_ordinary, prepare_task_protocol
from ...harness.executor._ordinary import validate_frozen_files
from ...harness.manager.ab import screen_candidates
from ...harness.records.atomic_json import atomic_write_json
from .benchmark_operations import validate_rounds
from .benchmark_variants import _load_edit


def run_ab(args):
    """Keep the packaged task responsible for all score and correctness decisions."""
    task = Path(str(registry.task_resources(args.task))).resolve()
    manifest = json.loads((task / "task.json").read_bytes())
    if manifest.get("public_ab") is not True:
        raise ValueError("task does not support public A/B screens")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.capacity < 1:
        raise ValueError("expected positive timeout and capacity")
    validate_rounds(args.task, manifest, len(args.candidates) * (2 if args.reverse else 1))
    base = (task / "baseline.py").read_bytes()
    variants = [_load_edit(spec, base)[0] for spec in args.candidates]
    arguments = shlex.split(args.evaluation_args)
    if args.reverse or args.fresh:
        arguments.append("--fresh")
    root = args.out.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = prepare_task_protocol(task, root / "frozen", arguments)
    plan.update(
        task_source="benchmark",
        task=args.task,
        python=sys.executable,
        evaluation_prefix=[],
        evaluation_timeout_seconds=args.timeout,
    )
    if plan["frozen_files"]["baseline.py"] != variants[0].base_sha256:
        raise ValueError("task baseline changed while preparing public candidates")
    atomic_write_json(root / "plan.json", plan)

    def evaluate(directory):
        validate_frozen_files(root / "frozen", plan["frozen_files"])
        execution = execute_ordinary(root, directory, plan, time.time() + args.timeout)
        validate_frozen_files(root / "frozen", plan["frozen_files"])
        return assess_packaged_task(root, directory, plan, execution)

    attempts = screen_candidates(
        root, variants, evaluate, capacity=args.capacity, reverse=args.reverse
    )
    result = dict(
        task=args.task,
        stage="public_screen",
        attempts=attempts,
        output=str(root),
        reverse=args.reverse,
    )
    atomic_write_json(root / "summary.json", result)
    return result, 0 if any(a["status"] == "completed" for a in attempts) else 2
