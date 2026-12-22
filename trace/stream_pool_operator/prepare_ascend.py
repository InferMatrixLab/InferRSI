"""Freeze a profiled Ascend hotspot, its source baseline and one trusted device compiler."""

import argparse
import json
import math
import re
import shutil
from pathlib import Path

if __package__:
    from .prepare import HERE, settings
else:
    from prepare import HERE, settings


def _number(value, *, positive=False):
    return (type(value) in (float, int) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def select(profile):
    fields = ("model", "workload", "trace", "soc", "cann", "driver", "lease")
    if not all(isinstance(profile.get(k), str) and profile[k].strip() for k in fields):
        raise ValueError("Incomplete hotspot provenance")
    if (not re.fullmatch("0|[1-9][0-9]*", profile["lease"])
            or profile.get("visible_device", profile["lease"]) not in ("0", profile["lease"])
            or not _number(profile["probe_seconds"], positive=True)):
        raise ValueError("Invalid physical lease or probe budget")
    rows = [r for r in profile["hotspots"] if r["operator"] in ("rmsnorm", "swiglu", "rope")]
    if not rows or not all(_number(r["duration_us"], positive=True) for r in rows):
        raise ValueError("Missing measured operator durations")
    selected = max(rows, key=lambda r: r["duration_us"])
    if (selected["precision"] not in ("fp16", "bf16", "fp32")
            or not all(type(selected[k]) is int and selected[k] > 0 for k in ("rows", "width"))
            or (selected["operator"] == "rope" and selected["width"] % 2)
            or not all(_number(selected[k]) for k in ("atol", "rtol"))):
        raise ValueError("Invalid shape, precision or tolerance")
    config = {k: profile[k] for k in (*fields, "probe_seconds")}
    config["visible_device"] = profile.get("visible_device", profile["lease"])
    config.update({k: selected[k] for k in
                   ("operator", "precision", "rows", "width", "atol", "rtol", "duration_us")})
    if selected["operator"] == "rmsnorm":
        if not _number(selected["epsilon"], positive=True):
            raise ValueError("Expected a positive RMSNorm epsilon")
        config["epsilon"] = selected["epsilon"]
    return config


def prepare(root, profile, baseline, compiler):
    config = select(profile)
    name = config["operator"]
    policy = settings(config["lease"])
    policy.update(protocol_id="ascend-hotspot-cold-v1", verify_cold_operator=True)
    policy["conditions"].update(
        id="cold-ascend", model=config["model"], workload=config["workload"],
        precision=config["precision"], runtime="CANN", effective_config=config,
    )
    policy["scenarios"][0].update(id=name, workload=config["workload"])
    policy["objectives"][0]["scenario"] = name
    policy["quality"].update(dataset=name, scorer="frozen_tolerance")
    policy["commands"]["precheck"].append("--continue-on-coverage")
    root.mkdir(parents=True, exist_ok=False)
    protocol = root / "protocol"
    protocol.mkdir()
    (root / "project").mkdir()
    shutil.copyfile(baseline, root / "project/hotspot.cpp")
    shutil.copyfile(compiler, protocol / "build.py")
    for path in ("protocol.py", "cann.py"):
        shutil.copyfile(HERE / path, protocol / path)
    shutil.copyfile(HERE / "ascend.py", protocol / "kernel.py")
    (protocol / "profile.json").write_text(json.dumps(profile, indent=2))
    (root / "evaluation.json").write_text(json.dumps(policy, indent=2))
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "profile", "baseline", "compiler"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.directory, json.loads(args.profile.read_bytes()), args.baseline, args.compiler)
