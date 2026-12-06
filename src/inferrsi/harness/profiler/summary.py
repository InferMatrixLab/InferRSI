"""JSON representation of one single-trace diagnostic observation."""

from collections.abc import Sequence
from typing import TypedDict

from ..records.profile_evidence import DecoderVersion


class ProfileSummary(TypedDict):
    decoder_version: str
    scopes: list[dict]
    operators: list[dict]
    devices: list[dict]
    host_lanes: list[dict]
    counters: dict[str, int]
    coverage: dict


def project(summary: ProfileSummary, scopes: Sequence[str]) -> dict:
    """Project unambiguous named scope totals (microseconds) from one capture."""
    if summary["decoder_version"] not in (DecoderVersion.KINETO_SUMMARY, DecoderVersion.NSYS,
                                          DecoderVersion.TORCH_NPU):
        raise ValueError("projection requires one selected trace")
    if isinstance(scopes, str) or any(not isinstance(name, str) or not name for name in scopes):
        raise ValueError("expected a sequence of scope names")
    if len(set(scopes)) != len(scopes):
        raise ValueError("duplicate requested scope")
    if scopes and not summary["coverage"]["scopes_complete"]:
        raise ValueError("incomplete scope coverage")
    breakdown = {}
    for name in scopes:
        matches = [row for row in summary["scopes"] if row["path"][-1] == name]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous profile scope {name!r}")
        breakdown[name] = matches[0]["total_us"]
    return {"breakdown": breakdown, "counters": dict(summary["counters"])}
