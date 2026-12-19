"""Frozen arguments and offline replay for the HTTP task. No device imports."""

import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree

SPEC = json.loads(Path(__file__).with_name("task.json").read_bytes())
FILES = SPEC["reference_files"]
CI_FILES = [name for name in FILES if name != "receipt.json"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_patch(path):
    try:
        patch = ast.literal_eval(path.read_text(encoding="utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (SyntaxError, ValueError, RecursionError):
        pass
    raise ValueError("Expected a Git patch encoded as one string literal")


def rejection(candidate, reason):
    return {"status": "candidate_failure", "verdict": "FAIL", "reason": reason,
            "candidate_sha256": sha(candidate), "eligible": False, "score": None}


def parser(*, require_reference=True):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--cpu-offload", action="store_true",
                     help="Use the single-card 910B4 profile for serving and reference generation")
    cli.add_argument("--reference", required=require_reference, type=Path,
                     help="Fresh clean task output including receipt.json")
    return cli


def validate_arguments(arguments):
    args = parser().parse_args(arguments)
    settings = {k: str(v.resolve(strict=True)) for k, v in vars(args).items()
                if isinstance(v, Path)}
    if args.cpu_offload:
        settings["cpu_offload"] = True
    if not (args.model / "model_index.json").is_file():
        raise ValueError("Missing local model")
    baseline = inspect_ci(args.reference, baseline=True, cpu_offload=args.cpu_offload)
    if baseline["assets"]["path"] != settings["model"]:
        raise ValueError("Reference uses another checkpoint")
    settings["reference_files"] = {name: sha(args.reference / name) for name in FILES}
    return settings


def arguments(candidate, output, settings):
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--repo", settings["repo"], "--model", settings["model"],
            "--reference", settings["reference"],
            *(["--cpu-offload"] if settings.get("cpu_offload") else [])]


def inspect_ci(root, *, baseline=False, patch=None, cpu_offload=False):
    def load(name):
        return json.loads((root / name).read_bytes())

    tests = ElementTree.parse(root / "pytest.xml").findall(".//testcase")
    expected = {"test_turbo_http_performance", "test_qwen_image_21_matches_reference"}
    if len(tests) != 2 or {t.get("name") for t in tests} != expected:
        raise ValueError("Missing or repeated CI tests")
    protocol = load("performance/protocol.json")
    sources = [load(name) for name in ("performance/server.json", "accuracy/native/server.json")]
    first = sources[0]
    if cpu_offload:
        prefix = Path(SPEC["entrypoint"]).parent.as_posix()
        expected = [f"M {prefix}/http_server.py", f"M {prefix}/run_reference.py"]
        if [line.strip() for line in first["status"].splitlines()[:2]] != expected:
            raise ValueError("Missing 910B4 harness changes")
        engine_dirty = len(first["status"].splitlines()) > 2
    else:
        engine_dirty = bool(first["status"])
    if baseline:
        patch = b""
    if patch is not None:
        receipt = load("receipt.json")
        if (receipt["patch_sha256"] != hashlib.sha256(patch).hexdigest()
                or not re.fullmatch(r"[0-9a-f]{40}", receipt["tree"])
                or receipt["files"] != {name: sha(root / name) for name in CI_FILES}
                or receipt["checkout"] != first["checkout"] or receipt["status"] != first["status"]
                or bool(patch) != engine_dirty):
            raise ValueError("CI evidence does not match the measured checkout")
    for source in sources:
        if source["checkout"] != first["checkout"] or source["status"] != first["status"]:
            raise ValueError("Different checkouts for timing and accuracy")
        if source["commit"] != SPEC["revision"] or (baseline and engine_dirty):
            raise ValueError("Incorrect engine revision or modified baseline")
        if source["import"] != source["checkout"] + "/vllm_omni/__init__.py":
            raise ValueError("Server imported a different engine")
        cmd = source["command"]
        if (len(cmd) < 10 or cmd[1:9] != ["-m", "vllm_omni.entrypoints.cli.main", "serve",
                                         protocol["assets"]["path"],
                                         "--omni", "--host", "127.0.0.1", "--port"]
                or not cmd[9].isdigit()
                or cmd[10:] != ["--served-model-name", SPEC["model"], "--enforce-eager",
                        "--dtype", SPEC["dtype"], "--num-gpus", "1", "--tensor-parallel-size",
                        "1", "--usp", "1", "--max-num-seqs", "1",
                        *(["--enable-cpu-offload"] if cpu_offload else [])]):
            raise ValueError("Changed serving parameters")
    p = load("performance/summary.json")
    raw = load("performance/prompts.json")
    warm = load("performance/warmup.json")
    manifest = load("performance/manifest.json")
    a = load("accuracy/accuracy.json")
    ref = load("accuracy/reference/reference.json")
    measurement = SPEC["measurement"]
    count = measurement["requests"]
    for row, size in ((p, count), (raw, count), (warm, measurement["warmups"])):
        if row["completed_requests"] != size or row["failed_requests"] != 0:
            raise ValueError("Missing or failed HTTP requests")
    for row in (raw, warm):
        if (row["endpoint"] != "/v1/images/generations" or row["task"] != "t2i"
                or row["model"] != SPEC["model"]):
            raise ValueError("Changed HTTP workload")
    if ref.get("cpu_offload", False) is not cpu_offload:
        raise ValueError("Reference offload profile mismatch")
    if (len(manifest) != count or any(
            row["size"] != [1024, 1024] or row["mode"] != "RGBA" or row["seed"] != 42 + i
            for i, row in enumerate(manifest))):
        raise ValueError("Incorrect performance image set")
    latency = p["latency_median_s"]
    if (type(latency) not in (float, int) or not math.isfinite(latency) or latency <= 0
            or latency != raw["latency_median"] or p["model"] != SPEC["model"]
            or p["png_level"] != 6 or p["output_compression"] != 33
            or protocol["sigmas"] != SPEC["sigmas"] or ref["sigmas"] != SPEC["sigmas"]
            or ref["assets"] != protocol["assets"] or not ref["device"].startswith("Ascend910B")
            or ref["generator_device"] != "cpu" or ref["use_kv_cache"] is not True
            or ref["versions"]["diffusers"] != "0.42.0" or ref["requests"] != [SPEC["case"]]
            or a["model"] != SPEC["model"] or a["case"] != "t2i"):
        raise ValueError("Inconsistent HTTP or reference evidence")
    ssim = a["metrics"]["ssim"]
    psnr = a["metrics"]["psnr_db"]
    if (type(ssim) not in (float, int) or not -1 <= ssim <= 1 or
            (psnr != "inf" and (type(psnr) not in (float, int) or not math.isfinite(psnr)))):
        raise ValueError("Invalid quality metrics")
    quality = (ssim >= SPEC["quality"]["min_ssim"]
               and float(psnr) >= SPEC["quality"]["min_psnr_db"])
    if a["accuracy_passed"] is not quality or (baseline and not quality):
        raise ValueError("Invalid accuracy evidence or baseline")
    for test in tests:
        failure = test.get("name") == "test_qwen_image_21_matches_reference" and not quality
        if (test.find("skipped") is not None or test.find("error") is not None
                or (test.find("failure") is not None) != failure):
            raise ValueError("Skipped, failed or inconsistent CI case")
    return {"latency_median_s": latency, "ssim": ssim, "psnr_db": psnr,
            "quality_passed": quality, "device": ref["device"], "assets": ref["assets"],
            "versions": ref["versions"], "protocol": {k: v for k, v in protocol.items()
                                                     if k != "visible_devices"}}


def _check_inputs(output, candidate, settings):
    for name, digest in settings["reference_files"].items():
        if sha(output / "baseline" / name) != digest:
            raise ValueError("Baseline changed after freeze")
    patch = read_patch(candidate)
    if (output / "engine.patch").read_bytes() != patch:
        raise ValueError("Patch and candidate disagree")
    return patch


def evaluate(output, candidate, settings):
    patch = _check_inputs(output, candidate, settings)
    offload = settings.get("cpu_offload", False)
    before = inspect_ci(output / "baseline", baseline=True, cpu_offload=offload)
    after = inspect_ci(output / "ci", patch=patch, cpu_offload=offload)
    if sha(output / "ci/receipt.json") == settings["reference_files"]["receipt.json"]:
        raise ValueError("The baseline receipt cannot be reused for a retest")
    for key in ("assets", "versions", "protocol", "device"):
        if before[key] != after[key]:
            raise ValueError(f"Changed {key}")
    base, new = before["latency_median_s"], after["latency_median_s"]
    reduction = (base - new) / base * 100
    valid = after["quality_passed"]
    hit = valid and bool(patch) and reduction >= SPEC["measurement"]["min_reduction_pct"]
    return {"revision": SPEC["revision"], "candidate_sha256": sha(candidate),
            "patch_sha256": sha(output / "engine.patch"), "device": after["device"],
            "baseline_s": base, "candidate_s": new, "reduction_pct": reduction,
            "speedup": base / new if patch else 1.0, "raw_speedup": base / new,
            "ssim": after["ssim"], "psnr_db": after["psnr_db"],
            "quality_passed": valid, "target_met": hit,
            "verdict": "PASS" if hit else "FAIL"}


def assess(directory, settings, execution):
    output = directory / "measurement"
    result = output / "result.json"
    if not result.is_file():
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                "reason": "missing_or_failed_ci", "score": None}
    candidate = directory / "candidate.py"
    recorded = json.loads(result.read_bytes())
    if execution["returncode"] == 3 and execution["status"] == "failed":
        log = recorded["log"]
        if (log not in ("ci/performance/server.log", "ci/accuracy/native/server.log")
                or (output / "ci/receipt.json").exists()
                or not _check_inputs(output, candidate, settings)
                or recorded["patch_sha256"] != sha(output / "engine.patch")
                or (output / log).resolve() != (output / log).absolute()
                or recorded["log_sha256"] != sha(output / log)
                or not re.fullmatch(r"\w+Error at vllm_omni/[\w./-]+\.py:\d+",
                                    recorded["diagnostic"])):
            raise ValueError("Invalid candidate failure evidence")
        files = ["result.json", "engine.patch", log, *["baseline/" + name for name in FILES]]
        if "corroborating_log_sha256" in recorded:
            other = "ci/performance/server.log"
            first = output / other
            if (log != "ci/accuracy/native/server.log"
                    or not recorded["diagnostic"].startswith("RuntimeError at ")
                    or not first.is_file() or first.resolve() != first.absolute()
                    or first.samefile(output / log)
                    or sha(first) != recorded["corroborating_log_sha256"]):
                raise ValueError("Invalid candidate failure evidence")
            files.append(other)
        return {**rejection(candidate, "candidate_code_error"),
                "diagnostic": recorded["diagnostic"],
                "evidence_files": {"measurement/" + name: sha(output / name) for name in files}}
    if recorded.get("status") == "candidate_failure":
        # Only accept a rejection that can be reproduced from the exact submission.
        if (recorded != rejection(candidate, "invalid_patch_encoding")
                or execution["status"] != "failed"
                or execution["returncode"] != 2):
            raise ValueError("Invalid patch rejection or process status mismatch")
        try:
            read_patch(candidate)
        except ValueError:
            return {**recorded, "evidence_files": {"measurement/result.json": sha(result)}}
        raise ValueError("Valid patch encoding was rejected")
    data = evaluate(output, candidate, settings)
    if (recorded != data or execution["returncode"] != 0
            or execution["status"] != "completed"):
        raise ValueError("CI result or process status mismatch")
    files = ["result.json", "engine.patch",
             *[f"{side}/{name}" for side in ("baseline", "ci")
                                             for name in FILES]]
    valid = data["quality_passed"]
    changed = (output / "engine.patch").stat().st_size > 0
    return {**data, "status": "completed" if valid else "candidate_failure",
            "reason": ("accuracy_rejected" if not valid else
                       "target_reached" if data["target_met"] else "target_not_reached"),
            "eligible": valid and data["speedup"] > 1 and changed,
            "score": data["speedup"] if valid else None,
            "evidence_files": {"measurement/" + name: sha(output / name) for name in files}}
