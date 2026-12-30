# SPDX-License-Identifier: Apache-2.0
"""Evaluate two trusted OneRec checkouts, or assess retained evidence offline."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from baseline import _digest, _inputs, _options, _prompt_ids, public_options
from grader import (
    ARMS,
    METRIC,
    SHAPES,
    assess,
    atomic_write_json,
    checked_sources,
    protocol,
    read_metric,
    require,
    sha256,
    slots,
)

ASSETS = ("model", "prompts", "catalog", "gr_config", "constraint_table")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="operation")
    run = commands.add_parser("evaluate", help="Collect independent, alternating pairs on one NPU")
    for field in (*ARMS, *ASSETS):
        run.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    for field in ("warmup", "samples", "pairs"):
        run.add_argument("--" + field, type=int, required=True)
    run.add_argument("--timeout-seconds", type=float, required=True)
    run.add_argument("--min-improvement-pct", type=float, required=True)
    replay = commands.add_parser("assess", help="Recheck retained measurements without a device")
    replay.add_argument("--plan-sha256", required=True)
    for command in (run, replay):
        command.add_argument("--output-dir", type=Path, required=True)
    session = commands.add_parser("iterate", help="Internal Harness candidate measurement")
    session.add_argument("--candidate", type=Path, required=True)
    session.add_argument("--output-dir", type=Path, required=True)
    session.add_argument("--settings", type=json.loads, required=True)
    return cli


def prepare(args, sources, assets):
    require(
        args.warmup >= 1 and args.samples >= 1 and args.pairs >= 2,
        "Need positive warmup, samples and at least two alternating pairs",
    )
    require(0 <= args.min_improvement_pct < 100, "Improvement must be in [0, 100)")
    require(math.isfinite(args.timeout_seconds) and args.timeout_seconds > 0, "Invalid timeout")
    gr, rows, hashes = _inputs(assets)
    opts = _options(dict(assets, shapes=SHAPES, seed=0), gr)
    return dict(
        protocol=protocol(),
        shapes=SHAPES,
        inputs=hashes,
        options=public_options(opts, hashes),
        sources=checked_sources(**sources),
        prompts={
            f"b{b}n{n}": [
                _digest(_prompt_ids(rows, b, n, i)) for i in range(args.warmup + args.samples)
            ]
            for b, n in SHAPES
        },
        warmup=args.warmup,
        samples=args.samples,
        pairs=args.pairs,
        min_improvement_pct=args.min_improvement_pct,
        timeout_seconds=args.timeout_seconds,
    )


def evaluate(args, root, execute, *, identity=None, expected_inputs=None):
    require(execute is not None, "Launch via inferrsi benchmarks run vllm-gr-onerec-npu")
    deadline = time.monotonic() + args.timeout_seconds
    sources = {name: getattr(args, name).resolve(strict=True) for name in ARMS}
    assets = {name: str(getattr(args, name).resolve(strict=True)) for name in ASSETS}
    plan = prepare(args, sources, assets)
    if identity is not None:
        require(plan["inputs"] == expected_inputs, "Frozen inputs changed")
        plan.update(identity)
    path = root / "plan.json"
    atomic_write_json(path, plan)
    digest = sha256(path)
    print(f"plan_sha256={digest}", file=sys.stderr, flush=True)
    for slot, arm in slots(args.pairs):
        source = sources[arm]
        env = os.environ.copy()
        env.update(
            PYTHONPATH=os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH")))),
            PYTHONDONTWRITEBYTECODE="1",
            INFERRSI_ONEREC_ASSETS=json.dumps(assets),
        )
        for key in (
            "VLLM_CACHE_ROOT",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "ASCEND_CACHE_PATH",
        ):
            cache = root / "cache" / arm / key
            cache.mkdir(parents=True, exist_ok=True)
            env[key] = str(cache)
        print(f"Running {slot}", file=sys.stderr, flush=True)
        cmd = (
            sys.executable,
            "-B",
            str(Path(__file__).resolve().with_name("worker.py")),
            str(path),
            digest,
            slot,
            arm,
        )
        record = execute(
            cmd,
            source,
            root / "trials" / slot,
            deadline,
            METRIC,
            metric=read_metric,
            environment=env,
            include_cleanup=True,
        )
        require(
            record["status"] == "completed"
            and record["cleanup_verified"] is True
            and record["metric_error"] is None,
            f"Check execution and logs for {slot}",
        )
    return digest


def main(execute=None):
    args = parser().parse_args()
    root = args.output_dir.resolve()
    new = args.operation == "evaluate"
    digest = None
    try:
        if args.operation == "iterate":
            from optimization import run

            root.mkdir(parents=True, exist_ok=False)
            return run(args.candidate, root, args.settings, execute, evaluate)
        if new:
            root.mkdir(parents=True, exist_ok=False)
            digest = evaluate(args, root, execute)
        else:
            digest = args.plan_sha256
        result = assess(root, digest)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, EOFError) as exc:
        print(json.dumps({"verdict": "INCONCLUSIVE", "error": str(exc)}))
        return 2
    result["plan_sha256"] = digest
    if new:
        atomic_write_json(root / "result.json", result)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(globals().get("execute_trial")))
