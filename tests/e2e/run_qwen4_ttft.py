"""Run the packaged Qwen4 cold-prefill benchmark on an allocated A2 pair."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from optimization_artifacts import metric_prefix

from inferrsi.benchmark import registry
from inferrsi.harness.executor import benchmark_command, runtime_environment

TASK = "qwen4-35b-ttft-npu"
ENTRY = registry.task_resources(TASK).joinpath("benchmark.py")


def command(action, *args):
    return [sys.executable, "-m", "inferrsi", "benchmarks", "run", TASK, action, *map(str, args)]


def measure(prepared, source, model, trial, identity):
    name = json.loads((prepared / "task.json").read_bytes())["hardware_profiles"]["a2"][
        "served_model_name"
    ]
    # Run the same entry directly so SIGTERM reaches the launcher that owns the NPU workers.
    argv = benchmark_command(ENTRY, [
        "serve", "--prepared", str(prepared), "--model-path", str(model),
        "--vllm-ascend-dir", str(source), "--identity-output", str(identity),
        "--port", "8000", "--verify-assets", "full",
    ])
    with subprocess.Popen(argv, env=runtime_environment()) as server:
        try:
            deadline = time.monotonic() + 2400
            while not identity.is_file():
                if server.poll() is not None:
                    raise RuntimeError(f"Qwen4 exited before readiness ({server.returncode})")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for Qwen4 launch identity")
                time.sleep(1)
            subprocess.run(command(
                "collect", "--prepared", prepared, "--service-identity", identity,
                "--endpoint", "http://127.0.0.1:8000/v1/chat/completions",
                "--model", name, "--tokenizer-path", model, "--timeout-seconds", "600",
                "--output-dir", trial,
            ), check=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
                raise
        if server.returncode:
            raise RuntimeError(f"Qwen4 launcher cleanup failed ({server.returncode})")


def run(root, report, env):
    image = env["QWEN4_TTFT_IMAGE"]
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("QWEN4_TTFT_IMAGE must identify an immutable image by digest")
    commit = env["QWEN4_TTFT_COMMIT"]
    baseline = Path(env.get("QWEN4_TTFT_REPO", "/workspace/vllm-ascend")).resolve(strict=True)
    model_dir = env.get("QWEN4_TTFT_MODEL", "/opt/hf-cache/Qwen4-35B-A3B-w4a8")
    model = Path(model_dir).resolve(strict=True)
    head = subprocess.check_output(["git", "-C", baseline, "rev-parse", "HEAD"], text=True)
    if head.strip() != commit:
        raise ValueError("Unexpected vllm-ascend baseline revision")
    if subprocess.check_output(["git", "-C", baseline, "status", "--porcelain"]):
        raise ValueError("A clean vllm-ascend baseline is required")
    sources = {"baseline": baseline}
    if candidate := env.get("QWEN4_TTFT_CANDIDATE"):
        sources["candidate"] = Path(candidate).resolve(strict=True)
        if sources["candidate"] == baseline:
            raise ValueError("Candidate must have a separate checkout")

    prepared = root / "prepared"
    subprocess.run(command(
        "prepare", "--profile", "a2", "--output-dir", prepared,
        "--image-digest", image.split("@")[1], "--baseline-vllm-ascend-commit", commit,
        "--concurrency", "1", "--warmups", "1", "--min-improvement-pct",
        env["QWEN4_TTFT_MIN_GAIN_PCT"], "--max-tpot-regression-pct", "0",
        "--min-needle-recall", "1",
    ), check=True)
    report.update(image_digest=image.split("@")[1], baseline_commit=commit, baselines=[])
    order = ["baseline", "candidate", "candidate", "baseline"] if candidate else ["baseline"]
    inputs = {key: [] for arm in sources for key in (arm, arm + "-identity")}
    for index, arm in enumerate(order):
        trial = root / f"{index}-{arm}"
        identity = root / f"{index}-{arm}.json"
        print(f"Qwen4 TTFT {index + 1}/{len(order)} {arm}", flush=True)
        measure(prepared, sources[arm], model, trial, identity)
        inputs[arm].append(trial)
        inputs[arm + "-identity"].append(identity)
        if arm == "baseline":
            verified = subprocess.run(command(
                "verify-baseline", "--prepared", prepared, "--trial", trial, "--identity", identity,
            ), stdout=subprocess.PIPE, check=False)
            report["baselines"].append(json.loads(verified.stdout))
            verified.check_returncode()
    if candidate:
        args = [arg for key, paths in inputs.items() for arg in [f"--{key}", *paths]]
        result = subprocess.run(command("assess", "--prepared", prepared, *args),
                                stdout=subprocess.PIPE, check=False)
        assessment = json.loads(result.stdout)
        report["assessment"] = assessment
        report["verdict"] = assessment["verdict"]
        result.check_returncode()
    else:
        report["status"] = "baseline_verified"


def main():
    # Keep the launch attestation and timed SSE stream on the local interface.
    bypass = os.environ.get("no_proxy") or os.environ.get("NO_PROXY", "")
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(
        filter(None, (bypass, "localhost", "127.0.0.1"))
    )
    output = Path("buildkite-artifacts")
    output.mkdir(exist_ok=True)
    path = output / f"{metric_prefix(TASK)}metrics.json"
    report = {"task": TASK, "verdict": "INCONCLUSIVE"}
    try:
        with tempfile.TemporaryDirectory() as directory:
            run(Path(directory), report, os.environ)
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, allow_nan=False), flush=True)
        print(path, flush=True)


if __name__ == "__main__":
    main()
