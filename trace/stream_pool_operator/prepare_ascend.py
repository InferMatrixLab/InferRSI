"""Freeze a profiled Ascend hotspot, its source baseline and one trusted device compiler."""

import argparse
import json
import re
import shutil
from pathlib import Path

from inferrsi.harness.evaluator._operator_diff import validate_config
from inferrsi.harness.records.service_io import positive_number

if __package__:
    from .prepare import HERE, settings
else:
    from prepare import HERE, settings


def select(profile):
    fields = ("model", "workload", "trace", "soc", "cann", "driver", "lease")
    if not all(isinstance(profile.get(k), str) and profile[k].strip() for k in fields):
        raise ValueError("Incomplete hotspot provenance")
    if (not re.fullmatch("0|[1-9][0-9]*", profile["lease"])
            or profile.get("visible_device", profile["lease"]) not in ("0", profile["lease"])):
        raise ValueError("Invalid physical lease")
    rows = profile["hotspots"]
    if not rows or not all(positive_number(r["duration_us"]) for r in rows):
        raise ValueError("Missing measured operator durations")
    selected = max(rows, key=lambda r: r["duration_us"])
    if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", selected["operator"])
            or selected["precision"] not in ("fp16", "bf16", "fp32")):
        raise ValueError("Invalid operator or precision")
    config = {k: profile.get(k) for k in (*fields, "probe_seconds")}
    for key in ("quantization", "kv_cache_dtype", "engram_cpu_offload"):
        if key in profile:
            config[key] = profile[key]
    if "occurrence_key" in selected:
        config["occurrence_key"] = selected["occurrence_key"]
    config["visible_device"] = profile.get("visible_device", profile["lease"])
    config["output_initialization"] = "aa55"
    config.update({k: selected.get(k) for k in
                   ("operator", "precision", "arguments", "atol", "rtol", "duration_us")})
    validate_config(config)
    return config


def prepare(root, profile, baseline, compiler):
    config = select(profile)
    name = config["operator"]
    policy = settings(config["lease"])
    policy.update(protocol_id="ascend-hotspot-cold-v2", verify_cold_operator=True)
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
    original = baseline.read_bytes()
    (root / "project/hotspot.cpp").write_bytes(original)
    (protocol / "reference.cpp").write_bytes(original)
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
