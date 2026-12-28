"""Review a clean Qwen-Image HTTP baseline using the checkout's pinned assessor."""

import json
import math
import runpy
import stat
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError

from ...benchmark.registry import task_resources
from ...harness.records.evidence import bounded_record_bytes
from . import case_trace as ct
from .task_profile import project

_TASK = "vllm-omni-qwen-image-npu"


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return fields


def _inspect(directory, protocol):
    # The assessor reads files more than once. Hash and parse the same bounded
    # snapshot, copying only paths named by the trusted task, never by the receipt.
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("Expected a directory without links")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in protocol["FILES"]:
            raw, state = bounded_record_bytes(directory, name, 4 * 1024 * 1024)
            if state != "present":
                raise ValueError("Missing or unsafe HTTP evidence")
            if name.endswith(".json"):
                json.loads(raw, object_pairs_hook=_unique)
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return protocol["inspect_ci"](root, baseline=True), protocol["sha"](root / "receipt.json")


def baseline_case(directory: Path, *, profile=None):
    """Return one checked control. An optional reviewed clock must belong to this run."""
    # Only the registered, stdlib-only assessor runs. No code is loaded from the result.
    protocol = runpy.run_path(str(task_resources(_TASK).joinpath("optimization.py")))
    spec = protocol["SPEC"]
    try:
        result, digest = _inspect(directory, protocol)
    except (AttributeError, KeyError, IndexError, OSError, OverflowError, ParseError,
            RecursionError, TypeError, ValueError):
        raise ValueError("Incomplete or invalid Qwen HTTP baseline evidence") from None

    if profile is not None and (not isinstance(profile, dict)
                                or profile.get("receipt_sha256") != digest
                                or profile.get("task_id") != spec["id"]
                                or profile.get("source") != "measured"):
        raise ValueError("HTTP timing profile must bind to the same receipt and task")
    clock = project(profile) if profile is not None else None
    if clock:
        # An explicitly timed performance client must agree with the measured
        # baseline. A stage-only profile may have no recorded HTTP intervals.
        samples = [s["end_ms"] - s["start_ms"] for s in clock["spans"]
                   if s["kind"] == "request" and s["phase"] == "performance"]
        if samples and (len(samples) != spec["measurement"]["requests"]
                        or not math.isclose(median(samples), result["latency_median_s"] * 1000,
                                            abs_tol=0.001)):
            raise ValueError("HTTP intervals disagree with the measured requests")
    quality = "accuracy/accuracy.json#/metrics/"
    metrics = [
        ct.metric("latency_median", result["latency_median_s"], "s",
                  ref="performance/summary.json#/latency_median_s"),
        ct.metric("ssim", result["ssim"], None, ref=quality + "ssim"),
    ]
    # The protocol permits perfect agreement. JSON numeric metrics must stay finite.
    extra = {}
    if result["psnr_db"] == "inf":
        extra["psnr_db"] = "inf"
    else:
        metrics.append(ct.metric("psnr", result["psnr_db"], "dB", ref=quality + "psnr_db"))
    control = ct.attempt("baseline", phase="control", status="completed", candidate_id="baseline",
                         quality_verdict="PASS", metrics=metrics, ref="receipt.json", **extra)
    measurement = spec["measurement"]
    return ct.make_case(
        "qwen_image_http", "Qwen-Image 2.1 Turbo · HTTP baseline", "diagnostic",
        controls=[control], profile=clock,
        verification="receipt_checked", exclusion_reasons=["baseline_only", "no_split"],
        task_id=spec["id"], revision=spec["revision"], model_revision=spec["model_revision"],
        receipt_sha256=digest, requests=measurement["requests"], warmups=measurement["warmups"],
        min_reduction_pct=measurement["min_reduction_pct"], min_ssim=spec["quality"]["min_ssim"],
        min_psnr_db=spec["quality"]["min_psnr_db"],
    )
