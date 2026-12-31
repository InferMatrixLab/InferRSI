# SPDX-License-Identifier: Apache-2.0
"""Paired measurements and independent report replay for the Omni HTTP package."""

import argparse
import json
import os
import re
import runpy
import shutil
import sys
import time
from pathlib import Path
from statistics import median
from types import ModuleType, SimpleNamespace
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
SHARED = ROOT if (ROOT / "iteration_sources.py").exists() else ROOT.parents[1]
sources = SimpleNamespace(**runpy.run_path(str(SHARED / "iteration_sources.py")))
arguments = sources.arguments
MODEL_ENV = "INFERRSI_E2E_MODEL_SNAPSHOT"


def _protocol():
    # The shared, frozen modules use relative imports. Give them a private
    # package during import, without putting the candidate on sys.path.
    package = ModuleType("_frozen_omni")
    package.__path__ = [str(ROOT if SHARED == ROOT else SHARED / "omni_http")]
    sys.modules[package.__name__] = package
    try:
        from _frozen_omni import trial, upstream_omni

        return trial, upstream_omni
    finally:
        for name in ("_frozen_omni", "_frozen_omni.trial", "_frozen_omni.upstream_omni"):
            sys.modules.pop(name, None)


trial, upstream = _protocol()
read = trial.read_json


def _config(protocol):
    config = read(protocol / "omni-bench.json")
    runner = protocol / "upstream-omni"
    cases = read(runner / "cases.json")
    names = [case["test_name"] for case in cases]
    if (not names or names != config["upstream_cases"] or len(names) != len(set(names))
            or not all(re.fullmatch("[A-Za-z0-9_]+", name) for name in names)
            or not (runner / upstream.RUNNER).is_file()
            or not (runner / "pyproject.toml").is_file()):
        raise ValueError("A complete frozen upstream runner and matching cases are required")
    metrics = config["metrics"]
    gate = config["performance_gate"]
    limits = [gate["max_regression_pct"], gate.get("min_improvement_pct", 0)]
    if (not config["dataset_id"] or type(config["repetitions"]) is not int
            or config["repetitions"] < 1 or gate["primary_metric"] not in metrics
            or set(gate.get("no_regression_metrics", ())) - metrics.keys()
            or any(d not in ("minimize", "maximize") for d in metrics.values())
            or any(not trial.finite_number(v) or v < 0 for v in limits)):
        raise ValueError("Invalid Omni repetitions, metrics or performance gate")
    audio = trial.quality_metric(config) == "seed_tts_passed"
    if audio and any(metrics.get(k) != v for k, v in trial._AUDIO_METRICS.items()):
        raise ValueError("Seed-TTS requires WER and similarity metrics")
    loads = set()
    for case in cases:
        name = case["test_name"]
        if not case["benchmark_params"] or not case["server_params"]["model"]:
            raise ValueError("Missing Omni workload or model")
        for params in case["benchmark_params"]:
            if (not params["max_concurrency"] or (audio and not trial._scores_audio(params))
                    or any(params.get(k) != v for k, v in
                           config.get("expected_params", {}).items())):
                raise ValueError("Upstream workload differs from frozen expectations")
            for load, count in zip(params["max_concurrency"], params["num_prompts"], strict=True):
                key = f"{name}.c{load}"
                if (type(load) is not int or load <= 0 or type(count) is not int or count <= 0
                        or load != config.get("concurrency", load) or key in loads):
                    raise ValueError("Invalid or duplicated Omni scenario")
                loads.add(key)
    return config, cases, loads


def _model_identity(model):
    # Cached model snapshots may point to immutable blobs. Check the resolved
    # file identities without copying weights or reading them on the control plane.
    entries = {}
    for path in model.rglob("*"):
        if path.is_dir() and not path.is_symlink():
            continue
        if not path.is_file():
            raise ValueError("Incomplete model snapshot")
        stat = path.stat()
        entries[path.relative_to(model).as_posix()] = (
            str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns,
        )
    if not entries:
        raise ValueError("Empty model snapshot")
    return sources.digest(entries)


def _validate(settings):
    engine = Path(settings["snapshot"]) / "vllm_omni"
    protocol = Path(settings["protocol"])
    if not (engine / "__init__.py").is_file():
        raise ValueError("Missing vllm_omni source package")
    _config(protocol)
    return {
        "engine": sources.digest(sources.files(engine, source=True)),
        "protocol": sources.digest(sources.files(protocol, source=True)),
        "model": _model_identity(Path(settings["model"])),
    }


def validate_arguments(arguments):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", required=True, type=Path)
    cli.add_argument("--snapshot", required=True, type=Path)
    cli.add_argument("--model", type=Path, default=os.environ.get(MODEL_ENV))
    cli.add_argument("--timeout-seconds", required=True, type=float)
    args = cli.parse_args(arguments)
    if (not args.model or not trial.finite_number(args.timeout_seconds)
            or args.timeout_seconds <= 0):
        raise ValueError("A cached local model and a positive finite timeout are required")
    settings = {k: str(v.resolve(strict=True)) if isinstance(v, Path) else v
                for k, v in vars(args).items()}
    return {**settings, "inputs": _validate(settings)}


def checkout(candidate, settings):
    if settings["inputs"] != _validate(settings):
        raise ValueError("Frozen Omni protocol, source or cached model changed")
    inputs = {"vllm_omni": Path(settings["snapshot"]) / "vllm_omni"}
    return sources.patched_source(
        candidate, ROOT / "baseline.py", inputs,
        lambda name: name.startswith("vllm_omni/") and name.endswith(".py"),
    )


def measure(source, output, settings):
    """Run the original observer on both sides using fresh upstream pytest launches."""
    protocol = Path(settings["protocol"])
    config, _, _ = _config(protocol)
    previous = os.environ.get(MODEL_ENV)
    os.environ[MODEL_ENV] = settings["model"]
    try:
        with checkout(ROOT / "baseline.py", settings) as (baseline, _):
            for index in range(config["repetitions"]):
                for side, snapshot in (("baseline", baseline), ("candidate", source)):
                    directory = output / str(index) / side
                    directory.mkdir(parents=True)
                    trial.run_trial(snapshot, directory / "result.json", protocol,
                                    deadline=time.monotonic() + settings["timeout_seconds"])
                    # The runner has a link into the temporary source checkout.
                    # Retain reports and source receipts, not the staging area.
                    shutil.rmtree(directory / "upstream-runner")
                    engine = sources.digest(sources.files(snapshot / "vllm_omni"))
                    (directory / "snapshot.json").write_text(
                        json.dumps({"path": str(snapshot), "engine": engine}), encoding="utf-8",
                    )
    finally:
        if previous is None:
            os.environ.pop(MODEL_ENV, None)
        else:
            os.environ[MODEL_ENV] = previous


def _sample(directory, settings, config, cases, loads, engine):
    reports = {}
    source = read(directory / "snapshot.json")
    if source["engine"] != engine:
        raise ValueError("Mismatched staged Omni engine")
    snapshot = source["path"]
    for case in cases:
        name = case["test_name"]
        path = directory / name
        actual = read(path / "case.json")
        expected = {**case, "server_params": {**case["server_params"], "model": settings["model"]}}
        if actual != [expected]:
            raise ValueError("Omni workload or server configuration mismatch")
        tests = ElementTree.parse(path / "pytest.xml").findall(".//testcase")
        if not tests or any(t.find(tag) is not None for t in tests
                            for tag in ("skipped", "error", "failure")):
            raise ValueError("Omni scenario was not executed successfully")
        receipts = list(path.glob("service-source-*.json"))
        if not receipts or any(read(p) != {"snapshot": snapshot, "module": "vllm_omni/__init__.py"}
                               for p in receipts):
            raise ValueError("Missing or inconsistent Omni service source receipt")
        upstream._read_reports(path / "reports", name, case, reports)
    for row in reports.values():
        trial.compare_metrics(row, row, config["metrics"])
    sample = read(directory / "result.json")
    if reports.keys() != loads or sample != {
        "dataset": config["dataset_id"],
        "benchmark_metrics": {k: trial.numeric_report_metrics(r) for k, r in reports.items()},
        "metrics": {k: {m: r[m] for m in config["metrics"]} for k, r in reports.items()},
    }:
        raise ValueError("Incomplete or inconsistent Omni measurements")
    return sample


def grade(source, output, settings, identity):
    """Recompute the baseline and every configured per-scenario gate from raw reports."""
    config, cases, loads = _config(Path(settings["protocol"]))
    engines = {"baseline": settings["inputs"]["engine"],
               "candidate": sources.digest(sources.files(source / "vllm_omni"))}
    samples = {
        side: [_sample(output / str(i) / side, settings, config, cases, loads, engines[side])
               for i in range(config["repetitions"])]
        for side in ("baseline", "candidate")
    }
    metrics = config["metrics"]
    baseline = {load: {m: median(r["metrics"][load][m] for r in samples["baseline"])
                       for m in metrics} for load in loads}
    gates, regressions = [], []
    gate = config["performance_gate"]
    for sample in samples["candidate"]:
        comparison = {load: trial.compare_metrics(row, baseline[load], metrics)
                      for load, row in sample["metrics"].items()}
        gates.append(trial.performance_gate(
            comparison, gate["max_regression_pct"], primary_metric=gate["primary_metric"],
            min_improvement_pct=gate.get("min_improvement_pct", 0),
            no_regression_metrics=gate.get("no_regression_metrics", ()),
        ))
        if trial.quality_metric(config) == "seed_tts_passed":
            regressions.extend(trial._audio_regressions(sample, baseline))
    quality = not regressions
    eligible = identity["changed"] and quality and not any(g["regressions"] for g in gates)
    passed = eligible and all(g["passed"] for g in gates)
    score = median(g["score"] for g in gates) if eligible else 1.0
    return {"status": "completed" if quality else "candidate_failure",
            "verdict": "PASS" if passed else "FAIL", "quality_passed": quality,
            "eligible": eligible and score > 1, "target_met": passed,
            "score": score if quality else None, "quality_regressions": regressions,
            "performance_gates": gates}


def run(argv, *, measure_fn=None):
    return sources.run(argv, checkout, measure if measure_fn is None else measure_fn)


def assess(directory, settings, execution):
    return sources.assess(directory, settings, execution, checkout, grade)
