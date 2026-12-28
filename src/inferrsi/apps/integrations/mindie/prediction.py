"""Canonical bytes for the pinned MindIE step prediction. Never run a caller here."""

import json
import re
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from uuid import uuid4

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
    return _request(candidate, uuid4().hex, version, revision, argv)


def _request(candidate, invocation, version, revision, argv):
    return encode({"candidate_id": candidate, "invocation_id": invocation,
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
    try:
        op_id = response(stdout).get("op_id")
    except ValueError:
        if not returncode:
            raise
        op_id = None
    return binding(request, returncode, stdout, op_id if isinstance(op_id, str) else None)


def expected_request(candidate, invocation):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", candidate):
        raise ValueError("unsafe candidate ID")
    if not re.fullmatch(r"[0-9a-f]{32}", invocation):
        raise ValueError("invalid invocation ID")
    return _request(candidate, invocation, VERSION, REVISION, COMMAND)


def new_request(candidate):
    return expected_request(candidate, uuid4().hex)


def bind(candidate, invocation, request, returncode, stdout):
    if request != expected_request(candidate, invocation):
        raise ValueError("unexpected candidate, invocation, version or command")
    return finish(request, returncode, stdout)


def sample():
    """Use the same binding and validation as a caller, including on re-import."""
    request = new_request("sample")
    raw = encode({
        "inferrsi_sample": True, "schema": "mindie.result/1", "outcome": "succeeded",
        "is_error": False, "error_code": None, "exit_code": 0, "receipt_unconfirmed": False,
        "submission": "not_sent", "degraded": False, "op_id": "op_0000000000000000",
        "payload": {
            "schema": "mindie-sim.predict-step/2", "mode": "step", "phase": "decode",
            "digests": {"spec_digest": SPEC_DIGEST}, "admission_tier": "structural_probe",
            "unconsumed_flags": [], "degraded_warnings": [], "span_ns": 1000000,
            "span_ms": 1, "dominant_bottleneck": "illustrative",
        },
    })
    return "sample", decode(request)["invocation_id"], finish(request, 0, raw), raw
