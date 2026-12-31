"""Prepare an isolated CPU example. This script never starts a session or service."""

import argparse
import json
import runpy
import shutil
import subprocess
import sys
import time
import timeit
from pathlib import Path
from statistics import median


def calibrate(root, protocol):
    """Use the same stdlib interpreter for calibration and service measurements."""
    python = getattr(sys, "_base_executable", sys.executable)
    subprocess.run([python, "-I", __file__, str(root), "--calibrate-protocol", str(protocol)],
                   check=True)
    return root / "calibration/target.json"


def write_calibration(root, protocol):
    config = json.loads((root / "project/config.json").read_text())
    settings = json.loads((root / "evaluation.json").read_text())
    revision = subprocess.check_output(
        ["git", "-C", str(root / "project"), "rev-parse", "HEAD"], text=True
    ).strip()
    driver = runpy.run_path(str(protocol / "protocol.py"))
    compute = driver["compute"]
    manifest = None
    if settings["schema_version"] == 2:
        expected = settings["scenarios"][0]["fixed_requests"]
        actual = json.loads((protocol / "fixed-requests.json").read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError("CPU driver fixed requests differ from the evaluated plan")
        manifest = actual["manifest"]
    faster = {**config, "algorithm": "formula"}
    assert compute(config) == compute(faster)

    def samples(variant):
        if manifest is not None:
            return [driver["measure_fixed_requests"](
                variant, manifest, clock=time.thread_time,
            )["seconds"] for _ in range(3)]
        timer = timeit.Timer(lambda: compute(variant), timer=time.thread_time)
        return [median(timer.repeat(repeat=5, number=32)) / 32 for _ in range(3)]

    baseline, candidate = samples(config), samples(faster)
    directory = root / "calibration"
    directory.mkdir()
    shutil.copytree(protocol, directory / "measurements.json.protocol")
    context = {
        k: settings[k]
        for k in ("conditions", "scenarios", "protocol_id", "commands", "sampling", "quality")
    }
    context.update(baseline_revision=revision, python=sys.executable, evaluation_prefix=[])
    objective = settings["objectives"][0]
    measured = {
        k: objective[k] for k in ("unit", "direction", "threshold_type", "aggregate", "scenario")
    }
    measured.update(
        metric=objective["key"],
        method="calibrated_projection",
        baseline_samples=baseline,
        attainable_value=median(candidate),
        calibration_evidence=(
            "Per-thread CPU time projects compute latency while scheduled. "
            "The service independently measures wall time, including descheduling."
        ),
    )
    receipt = {
        "context": context,
        "objectives": {"compute": measured},
        "formula_samples": candidate,
    }
    (directory / "measurements.json").write_text(json.dumps(receipt), encoding="utf-8")
    target = {
        "source": "derived",
        "target_reference": "Loop versus formula on this CPU",
        "target": objective["gain_threshold"],
    }
    path = directory / "target.json"
    path.write_text(
        json.dumps({"calibration": "measurements.json", "objectives": {"compute": target}}),
        encoding="utf-8",
    )


def prepare(root, *, with_calibration=True, fixed_requests=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    project, protocol = root / "project", root / "protocol"
    project.mkdir()
    protocol.mkdir()
    shutil.copyfile(Path(__file__).with_name("protocol.py"), protocol / "protocol.py")
    (project / "config.json").write_text(
        json.dumps(
            {
                "label": "A",
                "algorithm": "loop",
                "units": 10000,
                "allow": True,
            }
        ),
        encoding="utf-8",
    )
    for args in [
        ["init", "-q"],
        ["add", "config.json"],
        [
            "-c",
            "user.name=CPU example",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Initial CPU example",
        ],
    ]:
        subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True)
    (root / "TASK.md").write_text(
        "CPU integration example only. Compare exact integer implementations. "
        "No model quality, hardware qualification or service performance claim.",
        encoding="utf-8",
    )
    settings = {
        "schema_version": 1,
        "protocol_id": "external-cpu-example-v1",
        "conditions": {
            "id": "cpu-example",
            "workload": "integer-sum-squares",
            "model": "none",
            "precision": "integers",
            "topology": "one-local-process",
            "runtime": "python-stdlib",
            "timing_scope": "server-compute-seconds",
            "effective_config": {"units": 10000},
        },
        "commands": {
            stage: [
                "{python}",
                "{protocol}/protocol.py",
                stage,
                "{candidate}",
                str(project),
                "{attempt_dir}/request.json",
                "{service_receipt}",
                "{result}",
            ]
            for stage in ("precheck", "service", "ready", "warmup", "measure", "quality", "stop")
        },
        "sampling": {
            "stage_timeout_seconds": 8,
            **{
                role: {
                    "repetitions": 1,
                    "warmups": 0,
                    "warmup_reason": "CPU integration demonstration, no device state",
                }
                for role in ("baseline", "candidate", "final")
            },
        },
        "scenarios": [
            {"id": "sum", "workload": "integer-sum-squares", "requests": 1, "required_successes": 1}
        ],
        "objectives": [
            {
                "id": "compute",
                "scenario": "sum",
                "key": "seconds",
                "unit": "s",
                "domain": {"min": 0, "max": 1e6},
                "direction": "minimize",
                "aggregate": "median",
                "threshold_type": "relative_percent",
                "gain": True,
                "gain_threshold": 50,
                "parent_regression_limit": 0,
                "cumulative_regression_limit": 0,
            }
        ],
        "ranking": ["compute"],
        "stagnation": {"disabled": True},
        "reference_guard": {"max_age_seconds": 600},
        "quality": {
            "mode": "absolute",
            "dataset": "integer-sum-squares-v1",
            "scorer": "exact-integer-v1",
            "unit": "points",
            "samples": 1,
            "key": "quality",
            "direction": "maximize",
            "threshold": 1,
        },
    }
    if fixed_requests:
        manifest = {f"{group}-{index}": group for group in ("short", "long") for index in range(5)}
        specification = {"manifest": manifest, "timing_unit": "s", "percentile": "nearest_rank_p95"}
        settings.update(schema_version=2, protocol_id="external-cpu-fixed-requests-v2")
        settings["scenarios"][0].update(requests=len(manifest), required_successes=8,
                                        fixed_requests=specification)
        for role in ("baseline", "candidate", "final"):
            settings["sampling"][role]["repetitions"] = 3
        (protocol / "fixed-requests.json").write_text(json.dumps(specification), encoding="utf-8")
    (root / "evaluation.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if with_calibration:
        calibrate(root, protocol)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory outside the InferRSI checkout")
    parser.add_argument("--fixed-requests", action="store_true", help="prepare the v2 P95 example")
    parser.add_argument("--calibrate-protocol", type=Path, help="measure a prepared CPU protocol")
    args = parser.parse_args()
    if args.calibrate_protocol:
        write_calibration(args.directory, args.calibrate_protocol)
    else:
        print(prepare(args.directory, fixed_requests=args.fixed_requests))
