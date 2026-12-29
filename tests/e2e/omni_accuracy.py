"""Run frozen image accuracy tests against the final Omni engine snapshot."""

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from agent_measurement import run_measurement, save_redacted_log

TURBO_CASE = Path("tests/e2e/accuracy/qwen_image_21")


def _accuracy_env(runner):
    env = {k: v for k, v in os.environ.items() if not any(
        word in k.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "POLICY_JSON")
    )}
    env.update(PYTHONPATH=str(runner), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    return env


def validate_ssim(score, threshold):
    for value in (score, threshold):
        if type(value) not in (int, float) or not -1 <= value <= 1:
            raise ValueError("Invalid SSIM")


def _validate_quality(report):
    metrics, bounds = report["metrics"], report["thresholds"]
    ssim, psnr = metrics["ssim"], metrics["psnr_db"]
    validate_ssim(ssim, bounds["ssim"])
    if type(bounds["psnr"]) not in (float, int) or not math.isfinite(bounds["psnr"]):
        raise ValueError("Invalid Turbo metric or threshold")
    # The pinned upstream runner encodes identical images as the string "inf".
    if psnr != "inf" and (type(psnr) not in (float, int) or not math.isfinite(psnr)):
        raise ValueError("Invalid PSNR")
    passed = ssim >= bounds["ssim"] and float(psnr) >= bounds["psnr"]
    if report["accuracy_passed"] is not passed:
        raise ValueError("Turbo verdict contradicts measured quality")


def check_turbo(snapshot, model, work, artifact, timeout, *,
                suite=Path("/opt/inferrsi/turbo-suite")):
    """Keep the measured engine separate from the trusted tests and reference."""
    result = {"case": "t2i", "verdict": "INCONCLUSIVE"}
    deadline = time.monotonic() + timeout
    server_log = None
    try:
        if timeout <= 0:
            raise TimeoutError("No time left for independent Turbo accuracy")
        result["suite_revision"] = (suite / "revision").read_text().strip()
        runner = work / "runner"
        shutil.copytree(suite / "tests", runner / "tests")
        shutil.copytree(snapshot / "vllm_omni", runner / "vllm_omni")
        # The upstream server checks the real path of the engine import. A
        # symlink to the candidate would fail that check. Only the independent
        # reference process needs the older Diffusers version.
        (runner / "sitecustomize.py").write_text(
            "import sys\n"
            "if sys.argv[0].endswith('/qwen_image_21/run_reference.py'):\n"
            "    sys.path.insert(0, '/opt/inferrsi/turbo-reference')\n",
            encoding="utf-8",
        )
        output = work / "results"
        # run_ci.sh requires a fresh path and creates the directory itself.
        if os.path.lexists(output):
            raise FileExistsError("Turbo accuracy output already exists")
        server_log = output / "accuracy/native/server.log"
        proc = run_measurement(
            ["bash", str(TURBO_CASE / "run_ci.sh"), str(model), str(output), "accuracy"],
            cwd=runner, env=_accuracy_env(runner), timeout=deadline - time.monotonic(),
        )
        result["returncode"] = proc.returncode
        report = json.loads((output / "accuracy/accuracy.json").read_bytes())
        if report["case"] != "t2i" or report["model"] != "Qwen/Qwen-Image-2.1-Turbo":
            raise ValueError("Unexpected reference case or model")
        # Upstream owns the quality gates. A skipped or incomplete run cannot pass.
        evidence = {key: report[key] for key in ("metrics", "thresholds")}
        _validate_quality(report)
        json.dumps(evidence, allow_nan=False)
        result.update(evidence)
        if report["accuracy_passed"] is False and proc.returncode == 1:
            result["verdict"] = "FAIL"
        elif report["accuracy_passed"] is True and proc.returncode == 0:
            result["verdict"] = "PASS"
    except (OSError, KeyError, ValueError, TypeError, OverflowError,
            subprocess.TimeoutExpired) as error:
        result["error"] = type(error).__name__
    return record_accuracy(result, artifact, server_log)


def record_accuracy(result, artifact, server_log):
    if result["verdict"] != "PASS" and server_log is not None:
        # The server can exit before the upstream accuracy report exists.
        destination = artifact.with_name(f"{artifact.stem}-server.log")
        try:
            if save_redacted_log(server_log, destination):
                result["server_log"] = destination.name
            else:
                result["server_log_error"] = "unavailable"
        except (OSError, ValueError, RuntimeError) as error:
            result["server_log_error"] = type(error).__name__
    artifact.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Image accuracy", result, flush=True)
    return result["verdict"]
