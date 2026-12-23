"""Validate a bound prediction and atomically publish a diagnostic-only campaign."""

import re
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.apps.storage.archive import publish_directory
from inferrsi.contracts.json_v1 import encode

from .prediction import SPEC_DIGEST, VERSION, binding, digest, expected_request, response


def diagnosis(candidate, invocation, capture, raw):
    request = expected_request(candidate, invocation)
    result = response(raw)
    if capture != binding(request, 0, raw, result.get("op_id")):
        raise ValueError("wrong candidate, invocation, version, command, exit code or response")
    if (result.get("schema") != "mindie.result/1" or result.get("outcome") != "succeeded"
            or result.get("is_error") is not False or result.get("error_code", "") is not None
            or type(result.get("exit_code")) is not int or result["exit_code"] != 0
            or result.get("receipt_unconfirmed") is not False
            or result.get("submission") != "not_sent" or result.get("degraded") is not False
            or result.get("spill") is not None or not isinstance(result.get("op_id"), str)
            or not re.fullmatch(r"op_[0-9a-f]{16}", result["op_id"])):
        raise ValueError("invalid or unsuccessful MindIE result")
    step = result.get("payload")
    if (not isinstance(step, dict) or step.get("schema") != "mindie-sim.predict-step/2"
            or step.get("mode") != "step" or step.get("phase") != "decode"
            or not isinstance(step.get("digests"), dict)
            or step["digests"].get("spec_digest") != SPEC_DIGEST
            or step.get("admission_tier") != "structural_probe"
            or step.get("unconsumed_flags") != [] or step.get("degraded_warnings") != []):
        raise ValueError("unsupported step profile")
    ns, ms = step.get("span_ns"), step.get("span_ms")
    bottleneck = step.get("dominant_bottleneck")
    if (type(ns) is not int or not 0 < ns < 2**63 or type(ms) not in (int, Decimal)
            or ms != Decimal(ns).scaleb(-6) or not isinstance(bottleneck, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", bottleneck)):
        raise ValueError("invalid step estimate")
    sample = result.get("inferrsi_sample") is True
    prefix = "Illustrative sample. " if sample else ""
    summary = (
        f"{prefix}Offline simulation only, {VERSION}, qwen3-32b on simulated a3, TP 4, "
        f"batch 32, context 8192. Estimated decode step {ms} ms, dominant bottleneck "
        f"{bottleneck}, admission structural_probe. No device measurements."
    )
    return sample, summary


def artifact(root, folder, data):
    checksum = digest(data)
    name = f"{folder}/{checksum}.json"
    (root / folder).mkdir(exist_ok=True)
    with (root / name).open("xb") as handle:
        handle.write(data)
    return {"path": name, "sha256": checksum}


def publish(campaign, candidate, invocation, capture, raw):
    sample, summary = diagnosis(candidate, invocation, capture, raw)
    campaign = Path(campaign if campaign is not None else f"mindie-{invocation}").absolute()
    with TemporaryDirectory(dir=campaign.parent) as work:
        root = Path(work) / "new"
        root.mkdir()
        sources = [artifact(root, "sources", data) for data in (capture, raw)]
        record = {
            "schema_version": 1, "kind": "external_optimization_record",
            "candidate_id": candidate, "backend": "ascend", "protocol": "mindie-predict-step-v2",
            "state": "completed", "source_refs": sources, "metrics": [],
            "quality": {"verdict": "NOT_RUN"}, "performance_verdict": "INCONCLUSIVE",
            "events": [{"stage": "diagnosis", "summary": summary}],
        }
        ref = artifact(root, "records", encode(record))
        (root / "campaign.json").write_bytes(encode({"campaign_id": invocation}))
        location = root / "candidates" / candidate
        location.mkdir(parents=True)
        (location / "candidate.json").write_bytes(encode({
            "candidate_id": candidate,
            "title": "Sample step prediction" if sample else "Offline step prediction",
            "external_record_ref": ref,
        }))
        publish_directory(root, campaign)
    return {
        "schema_version": 1, "candidate_id": candidate, "invocation_id": invocation,
        "provenance": "sample" if sample else "caller-supplied",
        "campaign": str(campaign), "source_refs": sources, "summary": summary,
        "dashboard": ["inferrsi", "dashboard", "--input", str(campaign)],
    }
