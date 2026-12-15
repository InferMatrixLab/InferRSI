"""Shared retrieval hint code constants for Find CLI rendering and trace views."""

from __future__ import annotations

LOCAL_NO_MATCH_EXTERNAL_HITS = "local_no_match_external_hits"
LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE = "local_no_match_external_unavailable"
LOCAL_NO_MATCH_TRY_REFORMULATE = "local_no_match_try_reformulate"
EXTERNAL_CHANNEL_DEGRADED = "external_channel_degraded"

HINT_CODES = (
    LOCAL_NO_MATCH_EXTERNAL_HITS,
    LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
    LOCAL_NO_MATCH_TRY_REFORMULATE,
    EXTERNAL_CHANNEL_DEGRADED,
)
