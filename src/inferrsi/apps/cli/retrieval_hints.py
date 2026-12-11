"""Read-only CLI presentation hints for non-happy-path Find responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..views.retrieval_hints import (
    EXTERNAL_CHANNEL_DEGRADED,
    HINT_CODES,
    LOCAL_NO_MATCH_EXTERNAL_HITS,
    LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
    LOCAL_NO_MATCH_TRY_REFORMULATE,
)

__all__ = [
    "EXTERNAL_CHANNEL_DEGRADED",
    "HINT_CODES",
    "LOCAL_NO_MATCH_EXTERNAL_HITS",
    "LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE",
    "LOCAL_NO_MATCH_TRY_REFORMULATE",
    "build_retrieval_hints",
    "with_retrieval_hints",
]

_NON_DEGRADED_STATES = frozenset({"ok", "not_enabled", "backend_unknown", "skipped"})


def _channel_names(entries: list[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for entry in entries:
        channel = entry.get("channel")
        if isinstance(channel, str) and channel and channel not in names:
            names.append(channel)
    return names


def _has_external_hits(entry: Mapping[str, Any]) -> bool:
    if entry.get("state") != "ok":
        return False
    if entry.get("items"):
        return True
    count = entry.get("count")
    return type(count) is int and count > 0


def build_retrieval_hints(
    result: Mapping[str, Any],
    *,
    no_external: bool = False,
) -> list[dict[str, Any]]:
    """Build advisory CLI-only retrieval hints on no_match or degraded-external responses."""
    if (
        not isinstance(result, Mapping)
        or not isinstance(result.get("items"), list)
        or type(result.get("matched")) is not int
    ):
        return []
    local_matched = result["matched"]
    raw_external = result.get("external")
    if isinstance(raw_external, Mapping):
        channels: list[Mapping[str, Any]] = [raw_external]
    elif isinstance(raw_external, list):
        channels = [entry for entry in raw_external if isinstance(entry, Mapping)]
    else:
        channels = []

    hit_channels = [entry for entry in channels if _has_external_hits(entry)]
    degraded_channels = (
        []
        if no_external
        else [
            entry
            for entry in channels
            if isinstance(entry.get("state"), str) and entry["state"] not in _NON_DEGRADED_STATES
        ]
    )
    unavailable_channels = (
        []
        if no_external
        else [
            entry
            for entry in channels
            if isinstance(entry.get("state"), str) and entry["state"] != "ok"
        ]
    )

    if local_matched > 0 and not degraded_channels:
        return []

    hints: list[dict[str, Any]] = []
    if degraded_channels:
        hint: dict[str, Any] = {
            "code": EXTERNAL_CHANNEL_DEGRADED,
            "message": (
                "One or more external knowledge channels degraded or timed out; "
                "treat external coverage as incomplete."
            ),
        }
        if names := _channel_names(degraded_channels):
            hint["channels"] = names
        hints.append(hint)

    if local_matched == 0:
        if hit_channels:
            hint = {
                "code": LOCAL_NO_MATCH_EXTERNAL_HITS,
                "message": (
                    "No local corpus match; external hits are not locally verified — "
                    "open selected locators via read_args and cross-check local target source."
                ),
            }
            if names := _channel_names(hit_channels):
                hint["channels"] = names
            hints.append(hint)
        else:
            if unavailable_channels:
                hint = {
                    "code": LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
                    "message": (
                        "No local corpus match and external channels could not be searched; "
                        "declare --backend for an enabled external source or continue locally."
                    ),
                }
                if names := _channel_names(unavailable_channels):
                    hint["channels"] = names
                hints.append(hint)
            hints.append(
                {
                    "code": LOCAL_NO_MATCH_TRY_REFORMULATE,
                    "message": (
                        "No matches found; reformulate with 3-5 discriminative stage, symptom, "
                        "or operator terms, widen --kinds, or run a minimal local check after "
                        "2 misses."
                    ),
                }
            )
    return hints


def with_retrieval_hints(
    result: dict[str, Any],
    *,
    no_external: bool = False,
) -> dict[str, Any]:
    """Overlay retrieval_hints onto a shallow copy only when non-empty."""
    hints = build_retrieval_hints(result, no_external=no_external)
    if not hints:
        return result
    return {**result, "retrieval_hints": hints}
