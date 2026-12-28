"""Generate a standalone service protocol and its initial single-file ReLU workspace."""

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def settings(lease):
    """Freeze the cold service policy and the single-device binding together."""
    return {
        "schema_version": 1,
        "protocol_id": "opencl-relu-cold-v1",
        "cold_device_lease": lease,
        "box_zygote": {"enabled": False},
        "box_resident": {"enabled": False},
        "conditions": {
            "id": "cold-relu", "workload": "relu-fp32", "model": "operator-only",
            "precision": "fp32", "topology": "single-device", "runtime": "OpenCL",
            "timing_scope": "kernel invocation and synchronization",
            "effective_config": {"lease": lease},
        },
        "commands": {
            phase: ["{python}", "-I", "-B", "{protocol}/protocol.py", phase,
                    "{candidate}", "{attempt_dir}", "{service_receipt}", "{result}"]
            for phase in ("precheck", "service", "ready", "warmup", "measure", "quality", "stop")
        },
        "sampling": {
            "stage_timeout_seconds": 60,
            **{role: {"warmups": 1, "repetitions": 1}
               for role in ("baseline", "candidate", "final")},
        },
        "scenarios": [
            {"id": "relu", "workload": "relu-fp32", "requests": 1, "required_successes": 1}
        ],
        "objectives": [{
            "id": "compute", "scenario": "relu", "key": "seconds", "unit": "s",
            "domain": {"min": 0, "max": 1e6}, "direction": "minimize", "aggregate": "median",
            "threshold_type": "relative_percent", "gain": True, "gain_threshold": 0,
            "parent_regression_limit": 0, "cumulative_regression_limit": 0,
        }],
        "ranking": ["compute"],
        "quality": {
            "mode": "absolute", "dataset": "relu-513", "scorer": "exact",
            "unit": "points", "samples": 1, "key": "quality",
            "direction": "maximize", "threshold": 1,
        },
        "stagnation": {"disabled": True},
        "reference_guard": {"max_age_seconds": 600},
    }


def prepare(root, lease):
    root.mkdir(parents=True, exist_ok=False)
    for name in ("protocol", "project"):
        (root / name).mkdir()
    shutil.copyfile(HERE / "relu.cl", root / "project" / "relu.cl")
    for name in ("protocol.py", "kernel.py"):
        shutil.copyfile(HERE / name, root / "protocol" / name)
    (root / "evaluation.json").write_text(json.dumps(settings(lease), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lease", default="pocl-cpu")
    args = parser.parse_args()
    prepare(args.directory, args.lease)
