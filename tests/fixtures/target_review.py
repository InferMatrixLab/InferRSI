"""Preparation inputs for project campaign tests with synthetic metric values."""

import json
import shlex
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from inferrsi.apps.cli.arguments import _session_parser, parser
from inferrsi.harness.executor import service_revision
from inferrsi.harness.executor.candidates import identity
from inferrsi.harness.manager import StartProjectSession
from inferrsi.harness.records.artifact_primitives import sha256


def calibration(unit, direction):
    return {
        "metric": "metric",
        "direction": direction,
        "unit": unit,
        "threshold_type": "relative_percent",
        "method": "workload_measurement",
        "baseline_samples": [10, 10],
        "attainable_value": 20 if direction == "maximize" else 5,
        "calibration_evidence": "Both synthetic controls return fixed metric values.",
    }


def write_review(path, context, measurements, targets):
    receipt = path.with_suffix(".calibration.json")
    receipt.write_text(json.dumps({"context": context, "objectives": measurements}))
    goals = {
        key: {"source": "derived", "target_reference": "Synthetic protocol", "target": value}
        for key, value in targets.items()
    }
    path.write_text(json.dumps({"calibration": receipt.name, "objectives": goals}))
    return str(path)


def service_review(root, conditions, revision, config, protocol, *, python, evaluation_prefix,
                   attainable_value=None):
    objectives = [obj for obj in config["objectives"] if obj["gain"]]
    measurements = {
        obj["id"]: {
            **calibration(obj["unit"], obj["direction"]),
            "metric": obj["key"], "baseline_samples": [100, 100],
            "attainable_value": (attainable_value if attainable_value is not None
                                 else 110 if obj["direction"] == "maximize" else 90),
            "aggregate": obj["aggregate"], "scenario": obj["scenario"],
            "threshold_type": obj["threshold_type"],
        }
        for obj in objectives
    }
    context = {
        "conditions": conditions, "baseline_revision": revision, "scenarios": config["scenarios"],
        "python": python, "evaluation_prefix": evaluation_prefix,
        **{key: config[key] for key in ("protocol_id", "commands", "sampling", "quality")},
    }
    snapshot = root.with_suffix(".review.calibration.json.protocol")
    if snapshot.exists():
        shutil.rmtree(snapshot)
    shutil.copytree(protocol, snapshot)
    return write_review(
        root.with_suffix(".review.json"), context, measurements,
        {obj["id"]: obj["gain_threshold"] for obj in objectives},
    )


def functional_cpu_calibration(root, protocol):
    """Bind fixed planning samples to the real CPU revision and service protocol."""
    assert not (root / "calibration/measurements.json").exists(), "Unexpected host calibration"
    config = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    revision = service_revision(root / "project", ["config.json"])
    return Path(service_review(
        root / "session", config["conditions"], revision, config, protocol,
        python=getattr(sys, "_base_executable", sys.executable), evaluation_prefix=[],
        attainable_value=25,
    ))


def parse_project_start(arguments):
    words = list(arguments)
    build = _session_parser if words[:3] == ["session", "start", "project"] else parser
    return build().parse_args(words)


def calibrated_start(arguments):
    args = parse_project_start(arguments)
    if args.evaluation_config is not None:
        config = json.loads(args.evaluation_config.read_text())
        path = service_review(
            args.session, config["conditions"], service_revision(args.repo, args.include),
            config, args.protocol, python=args.python,
            evaluation_prefix=shlex.split(args.evaluation_prefix),
        )
        return [*arguments, "--target-review", path]
    device = args.device_scope or "synthetic CPU"
    path = one_shot_review(args, device)
    return [*arguments, "--target-review", path, "--device-scope", device]


def one_shot_review(args, device):
    context = {
        "scope": args.scope, "device_scope": device,
        "baseline_snapshot": identity(args.repo, args.include),
        "protocol_files": {p.relative_to(args.protocol).as_posix(): sha256(p)
                           for p in args.protocol.rglob("*") if p.is_file()},
        "comparison": args.comparison or ("abba" if args.evaluation_mode == "abba"
                                          else "reference_then_candidate"),
        "decision": args.decision, "measure_command": shlex.split(args.measure_command),
        "quality_command": shlex.split(args.quality_command),
        "quality_benchmark": args.quality_benchmark, "quality_key": args.quality_key,
        "python": args.python, "evaluation_prefix": shlex.split(args.evaluation_prefix),
        "repetitions": args.repetitions, "warmups": args.warmups,
    }
    return write_review(
        args.session.with_suffix(".review.json"), context,
        {args.metric_key: {**calibration(args.metric_unit, args.direction),
                           "metric": args.metric_key}},
        {args.metric_key: args.min_improvement_pct},
    )


def calibrated_request(**kwargs):
    request = StartProjectSession(**kwargs, device_scope="synthetic CPU")
    return replace(request, target_review=Path(one_shot_review(request, request.device_scope)))
