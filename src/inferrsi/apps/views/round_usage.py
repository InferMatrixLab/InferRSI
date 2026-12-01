"""Project caller-exported tokens from retained managed search attempts."""

import json
from hashlib import sha256
from pathlib import Path

from inferrsi.harness.records.evidence import bounded_record_bytes
from inferrsi.harness.records.service_io import JSON_SIZE_LIMIT
from inferrsi.harness.records.usage import normalize_usage


def round_token_usage(
    root: Path, attempt: dict, *, round_number: int, attempt_id: str, require_sha256: bool = True,
) -> dict:
    """Keep usage on its recorded attempt, including failed attempts and retries."""
    result = {"round": round_number, "attempt_id": attempt_id, "tokens": None, "source": None}
    observations = attempt.get("observations") or {}
    source = observations.get("usage_source") or {}
    if source.get("kind") != "caller_export":
        return result

    relative = f"{attempt['path']}/agent-usage.json"
    raw, _ = bounded_record_bytes(root, relative, JSON_SIZE_LIMIT)
    if raw is None:
        return result
    # Ordinary records pin the bytes. Service reuse records the values without a hash.
    if require_sha256 and sha256(raw).hexdigest() != source.get("sha256"):
        return result
    try:
        usage = normalize_usage(json.loads(raw))
    except (ValueError, RecursionError):
        return result
    if not usage or usage != normalize_usage(observations.get("usage")):
        return result

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    cached_input_tokens = usage.get("cached_input_tokens")
    uncached_input_tokens = None
    if input_tokens is not None and cached_input_tokens is not None:
        if cached_input_tokens <= input_tokens:
            uncached_input_tokens = input_tokens - cached_input_tokens
        else:
            cached_input_tokens = None
    if input_tokens is None and output_tokens is None and cached_input_tokens is None:
        return result

    total_tokens = (
        input_tokens + output_tokens if input_tokens is not None and output_tokens is not None
        else None
    )
    return {
        **result,
        "source": relative,
        "tokens": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "uncached_input_tokens": uncached_input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
    }
