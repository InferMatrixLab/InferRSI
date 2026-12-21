"""Run frozen image accuracy tests against the final Omni engine snapshot."""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

from agent_measurement import private_log_values, save_redacted_log, stream_measurement_logs

from inferrsi.benchmark.omni_http.upstream_omni import stage_upstream_runner

TURBO_CASE = Path("tests/e2e/accuracy/qwen_image_21")


def _accuracy_env(runner):
    env = {k: v for k, v in os.environ.items() if not any(
        word in k.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "POLICY_JSON")
    )}
    env.update(PYTHONPATH=str(runner), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    return env


def check_turbo(snapshot, model, work, artifact, timeout, *,
                suite=Path("/opt/inferrsi/turbo-suite")):
    """Keep the measured engine separate from the trusted tests and reference."""
    result = {"case": "t2i", "verdict": "INCONCLUSIVE"}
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
        proc = subprocess.run(
            ["bash", str(TURBO_CASE / "run_ci.sh"), str(model), str(output), "accuracy"],
            cwd=runner, env=_accuracy_env(runner), timeout=timeout, check=False,
        )
        result["returncode"] = proc.returncode
        report = json.loads((output / "accuracy/accuracy.json").read_bytes())
        if report["case"] != "t2i" or report["model"] != "Qwen/Qwen-Image-2.1-Turbo":
            raise ValueError("Unexpected reference case or model")
        # Upstream owns the quality gates. A skipped or incomplete run cannot pass.
        evidence = {key: report[key] for key in ("metrics", "thresholds")}
        json.dumps(evidence, allow_nan=False)
        result.update(evidence)
        if report["accuracy_passed"] is False:
            result["verdict"] = "FAIL"
        elif report["accuracy_passed"] is True and proc.returncode == 0:
            result["verdict"] = "PASS"
    except (OSError, KeyError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        result["error"] = type(error).__name__
    return _record_accuracy(result, artifact, server_log)


def check_hunyuan(snapshot, model, work, artifact, timeout, *, suite):
    """Run the upstream non-quantized DiT regression separately from INT8 timing."""
    label = "dit_tp4_it2i_online"
    test = f"test_hunyuan_image3_{label}"
    result = {"case": label, "verdict": "INCONCLUSIVE"}
    log = None
    deadline = time.monotonic() + timeout
    try:
        if timeout <= 0:
            raise TimeoutError("No time left for HunyuanImage accuracy")
        work.mkdir()
        log = work / "pytest.log"
        runner = work / "runner"
        stage_upstream_runner(snapshot, suite, runner)
        shutil.copytree(suite / "benchmarks", runner / "benchmarks")
        output = work / "results"
        output.mkdir()
        junit = work / "pytest.xml"
        env = _accuracy_env(runner)
        env.update(
            HUNYUAN_IMAGE3_MODEL=str(model), HUNYUAN_MODEL_PATH=str(model),
            INFERRSI_OMNI_SOURCE=str(snapshot.resolve()), INFERRSI_OMNI_RECEIPTS=str(output),
            ACC_BENCH_RESULT_DIR=str(output), PYTHONUNBUFFERED="1",
        )
        with (
            stream_measurement_logs(work, ["pytest.log"], private_log_values()),
            log.open("wb") as stream,
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
                 "-sv", f"tests/e2e/accuracy/test_hunyuan_image3.py::{test}",
                 "--run-level", "full_model", "--junitxml", str(junit)],
                cwd=runner, env=env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=deadline - time.monotonic(), check=False,
            )
        result["returncode"] = proc.returncode
        item, = ElementTree.parse(junit).findall(".//testcase")
        if (item.get("name", "").split("[")[0] != test or item.find("skipped") is not None
                or item.find("error") is not None):
            raise ValueError("Missing HunyuanImage candidate execution")
        sources = [json.loads(path.read_bytes())["snapshot"]
                   for path in output.glob("service-source-*.json")]
        if not sources or set(sources) != {str(snapshot.resolve())}:
            raise ValueError("HunyuanImage server did not load the selected snapshot")
        receipt, = output.glob("result_acc_*.json")
        report = json.loads(receipt.read_bytes())
        if (report["model_id"] != "tencent/HunyuanImage-3.0-Instruct-Distil"
                or report["label"] != label or report["dataset"] != "image_similarity"
                or report["quantization"] != "disabled"
                or Path(report["reference"]).name != "hunyuan_image3_dit_distill_it2i_ref_npu.png"):
            raise ValueError("Unexpected HunyuanImage accuracy evidence")
        profile = report["device_profile"]
        metrics = {key: report[key] for key in ("ssim", "psnr")}
        thresholds = {key: report["baseline"][profile][key] for key in metrics}
        numbers = [*thresholds.values(), metrics["ssim"]]
        if metrics["psnr"] != "inf":  # Upstream encodes identical images this way.
            numbers.append(metrics["psnr"])
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            raise ValueError("Invalid HunyuanImage similarity metrics")
        result.update(metrics=metrics, thresholds=thresholds, device_profile=profile)
        if proc.returncode == 0 and item.find("failure") is None:
            result["verdict"] = "PASS"
        elif proc.returncode == 1 and item.find("failure") is not None:
            result["verdict"] = "FAIL"
    except (OSError, KeyError, ValueError, TypeError, ElementTree.ParseError,
            subprocess.TimeoutExpired) as error:
        result["error"] = type(error).__name__
    return _record_accuracy(result, artifact, log)


def _record_accuracy(result, artifact, server_log):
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
