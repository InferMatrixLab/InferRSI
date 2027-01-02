"""Pure-stdlib schema constants and sample digest for ``inferrsi-numerical-trace-v1``."""

from __future__ import annotations

import hashlib
import json

TRACE_SCHEMA = "inferrsi-numerical-trace-v1"
MAX_TRACE_BYTES = 16 << 20


def sample_digest(first_values: list, last_values: list) -> str:
    payload = json.dumps(
        [first_values, last_values], separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
