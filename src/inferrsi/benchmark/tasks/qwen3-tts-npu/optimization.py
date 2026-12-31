# SPDX-License-Identifier: Apache-2.0
"""Sealed standalone TTS submissions. Only the service subprocess loads a candidate."""

import argparse
import json
import math
import runpy
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
# Apps supplies this file beside the frozen protocol. Validation precedes that copy.
SHARED = ROOT if (ROOT / "iteration_sources.py").exists() else ROOT.parents[1]
sources = SimpleNamespace(**runpy.run_path(str(SHARED / "iteration_sources.py")))
TASK = runpy.run_path(str(ROOT / "benchmark.py"))
READ = TASK["read"]
WRITABLE = ("inference.py", "service.py")
RUNTIME = ("baseline.py", *WRITABLE)
SCHEDULE = {"ab": ("baseline", "candidate"), "ba": ("candidate", "baseline")}


def _validate(settings):
    prepared = Path(settings["prepared"])
    policy, _, policy_sha = TASK["load_prepared"](prepared)
    with tempfile.TemporaryDirectory() as temporary:
        expected = TASK["prepare"](
            Path(temporary) / "reference", concurrencies=policy["concurrencies"],
            warmups=policy["warmups"], gates=policy["gates"], scorer_id=policy["quality_scorer_id"],
        )
    if policy != expected:
        raise ValueError("Prepared reference differs from the frozen TTS task")
    return {"policy_sha256": policy_sha, "scorer_sha256": sources.sha(Path(settings["scorer"]))}


def validate_arguments(arguments):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", required=True, type=Path)
    cli.add_argument("--model-path", required=True, type=Path)
    cli.add_argument("--quality-scorer", dest="scorer", required=True, type=Path)
    cli.add_argument("--timeout-seconds", type=float, required=True)
    args = cli.parse_args(arguments)
    if not TASK["positive"](args.timeout_seconds) or not args.model_path.is_dir():
        raise ValueError("A positive finite timeout and a local model directory are required")
    settings = {k: str(v.resolve(strict=True)) if isinstance(v, Path) else v
                for k, v in vars(args).items()}
    return {**settings, "inputs": _validate(settings)}


arguments = sources.arguments


def checkout(candidate, settings):
    if settings["inputs"] != _validate(settings):
        raise ValueError("Frozen TTS policy or scorer changed")
    inputs = {n: ROOT / n for n in (*RUNTIME, "task.json", "model-assets.json")}
    return sources.patched_source(candidate, ROOT / "baseline.py", inputs, WRITABLE.__contains__)


def _ready(proc, url, identity, timeout):
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while proc.poll() is None and time.monotonic() < deadline:
        if identity.is_file():
            try:
                with opener.open(url + "/health", timeout=1) as response:
                    if (json.load(response).get("backend") == "standalone-qwen3-tts"
                            and proc.poll() is None):
                        return
            except OSError:
                pass
        time.sleep(0.1)
    raise RuntimeError("Standalone TTS did not become ready")


def _trial(root, trial, settings):
    # The outer trial owns the process group and enforces the whole-evaluation deadline.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    identity = trial.with_suffix(".identity.json")
    timeout = settings["timeout_seconds"]
    command = [sys.executable, "-B", str(root / "baseline.py"), "--port", str(port),
               "--identity-output", str(identity), "--model-path", settings["model_path"],
               "--request-timeout-seconds", str(timeout)]
    with trial.with_suffix(".log").open("xb") as log:
        proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            _ready(proc, url, identity, timeout)
            records = TASK["collect"](
                Path(settings["prepared"]), trial, endpoint=url + "/v1/audio/speech",
                model=READ(ROOT / "task.json")["model"], timeout=timeout,
            )
            if records["status"] != "collected" or proc.poll() is not None:
                raise ValueError("Incomplete standalone TTS trial")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    if proc.returncode != 0:
        raise RuntimeError("Unconfirmed TTS service shutdown")
    return {"pid": proc.pid, "returncode": proc.returncode,
            "identity_sha256": sources.sha(identity)}


def measure(source, output, settings):
    for name, order in SCHEDULE.items():
        pair = output / name
        pair.mkdir()
        launches = []
        for side in order:
            root = ROOT if side == "baseline" else source
            launches.append({"side": side, **_trial(root, pair / side, settings)})
        TASK["write"](pair / "launches.json", launches)
        scorer = Path(settings["scorer"])
        if sources.sha(scorer) != settings["inputs"]["scorer_sha256"]:
            raise ValueError("Frozen quality scorer changed")
        command = [sys.executable, "-I", "-B", str(scorer), "--prepared", settings["prepared"],
                   "--baseline", str(pair / "baseline"), "--candidate", str(pair / "candidate"),
                   "--output", str(pair / "quality.json")]
        subprocess.run(command, cwd=pair, timeout=settings["timeout_seconds"], check=True)


def _identity(root, path):
    identity = READ(path)
    expected = {
        "task_sha256": sources.sha(ROOT / "task.json"),
        "source_sha256": {n: sources.sha(root / n) for n in RUNTIME},
        "model_assets": READ(ROOT / "model-assets.json")["files"],
        "dtype": "bfloat16", "engine_import_guard": "active", "engine_modules_loaded": [],
    }
    if any(identity.get(k) != value for k, value in expected.items()):
        raise ValueError("Standalone TTS source or model identity mismatch")
    keys = ("runtime", "runtime_source_sha256", "device", "attention", "sampling")
    if not all(identity.get(k) for k in keys):
        raise ValueError("Incomplete TTS runtime identity")
    return {key: identity[key] for key in keys}


def grade(source, output, settings, identity):
    """Replay every warmup, sample, waveform, scorer row and gate in both orders."""
    runtime = None
    reports = []
    launches = set()
    for name, order in SCHEDULE.items():
        pair = output / name
        records = READ(pair / "launches.json")
        if [r["side"] for r in records] != list(order):
            raise ValueError("Unexpected TTS arm order")
        for record in records:
            side = record["side"]
            path = pair / (side + ".identity.json")
            if (record["returncode"] != 0 or type(record["pid"]) is not int
                    or record["pid"] <= 0 or record["pid"] in launches
                    or record["identity_sha256"] != sources.sha(path)):
                raise ValueError("Incomplete or duplicate TTS launch")
            launches.add(record["pid"])
            observed = _identity(ROOT if side == "baseline" else source, path)
            if runtime is not None and observed != runtime:
                raise ValueError("TTS runtime or sampling changed between launches")
            runtime = observed
            if READ(pair / side / "result.json")["model"] != READ(ROOT / "task.json")["model"]:
                raise ValueError("Unexpected TTS model")
        result = TASK["assess"](Path(settings["prepared"]), pair / "baseline",
                                pair / "candidate", pair / "quality.json")
        if result["verdict"] == "INCONCLUSIVE":
            raise ValueError("Incomplete TTS quality or measurement evidence")
        reports.append(result)
    quality = all(reason.startswith("RTF gain gate failed")
                  for report in reports for reason in report["reasons"])
    passed = identity["changed"] and all(r["verdict"] == "PASS" for r in reports)
    speedup = math.exp(statistics.mean(math.log(case["observed_speedup"])
                                     for report in reports for case in report["cases"]))
    return {"status": "completed" if quality else "candidate_failure",
            "verdict": "PASS" if passed else "FAIL", "quality_passed": quality,
            "eligible": passed, "target_met": passed, "pairs": reports,
            "score": (speedup if passed else 1.0) if quality else None}


def run(argv, *, measure_fn=None):
    return sources.run(argv, checkout, measure if measure_fn is None else measure_fn)


def assess(directory, settings, execution):
    return sources.assess(directory, settings, execution, checkout, grade)
