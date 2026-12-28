"""Measure isolated Round-0 CUDA steps using an explicitly supplied trusted baseline."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from time import monotonic


def main() -> None:
    from inferrsi.harness.executor.serving._gpu_s1 import _resolve_paths_from_policy, resolve_policy
    from inferrsi.harness.executor.serving.gpu_s1 import StepSpec, collect_probe
    from inferrsi.harness.executor.serving.gpu_s1.micro_probe import case_target, probe_deployment

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--factory",
        required=True,
        type=Path,
        help="Trusted Python file defining build_step(deployment, step, capture_width)",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--custom-hw", type=Path)
    parser.add_argument("--hf-config", type=Path)
    args = parser.parse_args()

    settings = json.loads(args.evaluation.read_bytes())
    case = json.loads(args.case.read_bytes())
    target = case_target(case, custom_hw_path=args.custom_hw, hf_config_path=args.hf_config)
    policy = resolve_policy(dict(settings, gpu_screening=target))
    if policy is None:
        raise ValueError("Incompatible GPU deployment or model configuration")
    hw, _ = _resolve_paths_from_policy(policy)
    deployment = probe_deployment(policy["identity"], hw)
    steps = [StepSpec.from_dict(step) for step in case["steps"]]
    started = monotonic()
    # Only the operator supplies executable code. Neither JSON file selects an adapter.
    build_step = runpy.run_path(str(args.factory))["build_step"]
    result = collect_probe(
        deployment, steps, build_step, warmup=args.warmup, repetitions=args.repetitions
    )
    result["elapsed_seconds"] = monotonic() - started
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
