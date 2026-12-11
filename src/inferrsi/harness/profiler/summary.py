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


def select_trace(
    summary: dict,
    *,
    member: str | None = None,
    rank: str | int | None = None,
) -> tuple[str | None, dict]:
    """Select one unambiguous trace summary from a single trace or archive."""
    if isinstance(rank, bool):
        raise ValueError("Diagnostic rank must not be boolean")
    expected_rank = str(rank) if rank is not None else None
    if "traces" in summary:
        if member is not None:
            choices = [t for t in summary["traces"] if t["member"] == member]
        elif expected_rank is not None:
            choices = [
                t
                for t in summary["traces"]
                if t["summary"]["coverage"].get("rank") is not None
                and str(t["summary"]["coverage"]["rank"]) == expected_rank
            ]
        else:
            choices = []
        if len(choices) != 1:
            raise ValueError("Select one unambiguous archive member or trace rank")
        selected_member = choices[0]["member"]
        selected_summary = choices[0]["summary"]
    else:
        if member is not None:
            raise ValueError("Single trace cannot select an archive member")
        selected_member = None
        selected_summary = summary
    trace_rank = selected_summary["coverage"].get("rank")
    if expected_rank is not None and trace_rank is not None and expected_rank != str(trace_rank):
        raise ValueError("Diagnostic rank does not match the trace")
    return selected_member, selected_summary


def project(summary: ProfileSummary, scopes: Sequence[str]) -> dict:
    """Project unambiguous named scope totals (microseconds) from one capture."""
    if summary["decoder_version"] not in (
        DecoderVersion.KINETO_SUMMARY,
        DecoderVersion.NSYS,
        DecoderVersion.TORCH_NPU,
        DecoderVersion.TORCH_NPU_V2,
    ):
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
