"""Check the selected HunyuanImage snapshot with the frozen upstream NPU reference."""

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

from agent_measurement import run_measurement
from omni_accuracy import _accuracy_env, record_accuracy, validate_ssim

from inferrsi.benchmark.omni_http.upstream_omni import stage_upstream_runner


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
        shutil.copyfile(Path(__file__).with_name("hunyuan_inputs.py"), runner / "hunyuan_inputs.py")
        output = work / "results"
        output.mkdir()
        junit = work / "pytest.xml"
        env = _accuracy_env(runner)
        env.update(
            HUNYUAN_IMAGE3_MODEL=str(model), HUNYUAN_MODEL_PATH=str(model),
            INFERRSI_OMNI_SOURCE=str(snapshot.resolve()), INFERRSI_OMNI_RECEIPTS=str(output),
            ACC_BENCH_RESULT_DIR=str(output), PYTHONUNBUFFERED="1",
        )
        with log.open("xb") as stream:
            proc = run_measurement(
                [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
                 "-p", "hunyuan_inputs", "-sv",
                 f"tests/e2e/accuracy/test_hunyuan_image3.py::{test}",
                 "--run-level", "full_model", "--junitxml", str(junit)],
                cwd=runner, env=env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=deadline - time.monotonic(),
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
        validate_ssim(metrics["ssim"], thresholds["ssim"])
        numbers = [thresholds["psnr"]]
        if metrics["psnr"] != "inf":  # Upstream encodes identical images this way.
            numbers.append(metrics["psnr"])
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            raise ValueError("Invalid HunyuanImage similarity metrics")
        result.update(metrics=metrics, thresholds=thresholds, device_profile=profile)
        passed = (metrics["ssim"] >= thresholds["ssim"]
                  and float(metrics["psnr"]) >= thresholds["psnr"])
        failed_test = item.find("failure") is not None
        if passed and not failed_test and proc.returncode == 0:
            result["verdict"] = "PASS"
        elif not passed and failed_test and proc.returncode == 1:
            result["verdict"] = "FAIL"
        else:
            result["error"] = "InconsistentAccuracyResult"
    except (OSError, KeyError, ValueError, TypeError, OverflowError, ElementTree.ParseError,
            subprocess.TimeoutExpired) as error:
        result["error"] = type(error).__name__
    return record_accuracy(result, artifact, log)
