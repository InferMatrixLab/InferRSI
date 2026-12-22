"""Publish one offline MindIE prediction into a fresh diagnostic campaign.

The trusted caller runs the process between begin() and finish(). This module
never launches it. Only the pinned step profile in the example is supported.
"""

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from inferrsi.apps.storage.archive import publish_directory
from inferrsi.contracts.json_v1 import decode, encode

VERSION = "mindie-agent 0.2.0"
REVISION = "63a266c0085edbd0126b95924413f566fcf15371"
SPEC_DIGEST = "b422d54b871c60561eb3ecca2540245c736681c44b1a6536a26a9d67ff3d8d0e"
COMMAND = (
    "mindie sim predict --model qwen3-32b --hardware a3 --tp 4 --step "
    "--phase decode --bs 32 --ctx 8192 --stdout-only --json"
).split()


def digest(data):
    return sha256(data).hexdigest()


def begin(candidate, version, revision, argv):
    """Persist these bytes before running exactly the recorded argv."""
    return encode({"candidate_id": candidate, "invocation_id": uuid4().hex,
                   "version": version, "revision": revision, "argv": argv})


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate response key")
    return result


def invalid_number(value):
    raise ValueError("non-finite result")


def response(raw):
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                           parse_float=Decimal, parse_constant=invalid_number)
    except (RecursionError, InvalidOperation) as exc:
        raise ValueError("invalid response") from exc
    if not isinstance(value, dict):
        raise ValueError("expected MindIE response object")
    return value


def binding(request, returncode, stdout, op_id):
    original = decode(request)
    receipt = {
        "invocation_id": original["invocation_id"], "request_sha256": digest(request),
        "returncode": returncode, "stdout_sha256": digest(stdout),
        "op_id": op_id,
    }
    return encode({"request": original, "receipt": receipt})


def finish(request, returncode, stdout):
    """Call once with the return code and unmodified stdout of that same invocation."""
    return binding(request, returncode, stdout, response(stdout).get("op_id"))


def diagnosis(candidate, invocation, capture, raw):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", candidate):
        raise ValueError("unsafe candidate ID")
    if not re.fullmatch(r"[0-9a-f]{32}", invocation):
        raise ValueError("invalid invocation ID")
    request = encode({"candidate_id": candidate, "invocation_id": invocation,
                      "version": VERSION, "revision": REVISION, "argv": COMMAND})
    # Check every byte against the independent target, pinned request and actual stdout.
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
    return (f"Offline simulation only, {VERSION}, qwen3-32b on simulated a3, TP 4, "
            f"batch 32, context 8192. Estimated decode step {ms} ms, dominant bottleneck "
            f"{bottleneck}, admission structural_probe. No device measurements.")


def artifact(root, folder, data):
    checksum = digest(data)
    name = f"{folder}/{checksum}.json"
    (root / folder).mkdir(exist_ok=True)
    with (root / name).open("xb") as handle:
        handle.write(data)
    return {"path": name, "sha256": checksum}


def publish(campaign, candidate, invocation, capture, raw):
    """Validate everything before writing. A failure cannot update an earlier campaign."""
    summary = diagnosis(candidate, invocation, capture, raw)
    campaign = Path(campaign)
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
            "candidate_id": candidate, "title": "Offline step prediction",
            "external_record_ref": ref,
        }))
        publish_directory(root, campaign)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="new directory in a trusted local parent")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--invocation", required=True)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--stdout", required=True, type=Path)
    args = parser.parse_args()
    try:
        publish(args.campaign, args.candidate, args.invocation,
                args.capture.read_bytes(), args.stdout.read_bytes())
    except (ValueError, OSError):
        parser.error("capture rejected or campaign unavailable, no new diagnosis published")


if __name__ == "__main__":
    main()
