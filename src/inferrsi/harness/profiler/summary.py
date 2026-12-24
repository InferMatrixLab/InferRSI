"""JSON representation of single-trace and cross-rank diagnostic observations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import TypedDict

from ..records.profile_evidence import DecoderVersion

_ARCHIVE_DECODER_VERSIONS = frozenset(
    {
        DecoderVersion.KINETO_DIRECTORY.value,
        DecoderVersion.MSPROF.value,
        DecoderVersion.TORCH_NPU_DIRECTORY.value,
        DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
    }
)
_SUPPRESSED_DEVICE_NOTE = "incomplete_device_activity"
MAX_EXPECTED_RANKS = 1024


class ProfileSummary(TypedDict):
    decoder_version: str
    scopes: list[dict]
    operators: list[dict]
    devices: list[dict]
    host_lanes: list[dict]
    counters: dict[str, int]
    coverage: dict


class CrossRankMemberSummary(TypedDict):
    member: str
    rank: int | None
    device_active_us: float | None
    device_activity_status: str
    device_row_count: int


class CrossRankDistribution(TypedDict):
    observed_member_count: int
    min_us: float | None
    median_us: float | None
    max_us: float | None
    imbalance_ratio: float | None


class CrossRankRankSet(TypedDict):
    expected: list[int]
    missing: list[int]
    unexpected: list[int]
    unranked_count: int
    exact_match: bool


class _CrossRankCoverageRequired(TypedDict):
    clock: str
    trace_count: int
    ranks_observed: list[int]
    duplicate_ranks: list[int]
    members_without_device_activity: list[str]
    members_with_suppressed_device_activity: list[str]


class CrossRankCoverage(_CrossRankCoverageRequired, total=False):
    rank_set: CrossRankRankSet


class CrossRankArchiveSummary(TypedDict):
    decoder_version: str
    formal_evidence: bool
    duration_metric: str
    members: list[CrossRankMemberSummary]
    distribution: CrossRankDistribution
    straggler_member: str | None
    straggler_rank: int | None
    coverage: CrossRankCoverage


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


def project(
    summary: ProfileSummary, scopes: Sequence[str], *, scope_domain: str | None = None
) -> dict:
    """Project unambiguous named scope totals (microseconds) from one capture."""
    projected, _ = project_with_paths(summary, scopes, scope_domain=scope_domain)
    return projected


def project_with_paths(
    summary: ProfileSummary, scopes: Sequence[str], *, scope_domain: str | None = None
) -> tuple[dict, dict[str, tuple[str, tuple[str, ...]]]]:
    """Resolve each duration and its clock domain and path from the same unique row."""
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
    if scope_domain is not None:
        if scope_domain not in ("host", "device"):
            raise ValueError("expected scope_domain to be host or device")
        if summary["decoder_version"] != DecoderVersion.KINETO_SUMMARY or not scopes:
            raise ValueError("scope_domain requires named Kineto scopes")
    if scopes and not summary["coverage"]["scopes_complete"]:
        raise ValueError("incomplete scope coverage")
    breakdown = {}
    paths = {}
    for name in scopes:
        matches = [
            row for row in summary["scopes"]
            if row["path"][-1] == name and (scope_domain is None or row["domain"] == scope_domain)
        ]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous profile scope {name!r}")
        row = matches[0]
        breakdown[name] = row["total_us"]
        paths[name] = (row["domain"], tuple(row["path"]))
    return {"breakdown": breakdown, "counters": dict(summary["counters"])}, paths


def _validate_finite_number(value: object, *, allow_negative: bool = False) -> float:
    if type(value) is not int and type(value) is not float:
        raise ValueError("duration must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError("duration must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError("duration must be a finite number")
    if not allow_negative and numeric < 0:
        raise ValueError("duration must be non-negative")
    return 0.0 if numeric == 0.0 else numeric


def _member_device_active_us(devices: list) -> float:
    active_parts: list[float] = []
    for row in devices:
        if not isinstance(row, dict):
            raise ValueError("device activity row must be a dict")
        has_start = "start_us" in row
        has_end = "end_us" in row
        if has_start or has_end:
            if not (has_start and has_end):
                raise ValueError("device activity row must include both start_us and end_us")
            start_us = _validate_finite_number(row["start_us"], allow_negative=True)
            end_us = _validate_finite_number(row["end_us"], allow_negative=True)
            span_us = end_us - start_us
            if not math.isfinite(span_us) or span_us < 0:
                raise ValueError("device activity span must be finite and non-negative")
        category_us = row.get("category_us")
        if not isinstance(category_us, dict):
            raise ValueError("device activity row requires a category_us dict")
        for category, duration in category_us.items():
            if not isinstance(category, str) or not category:
                raise ValueError("device category name must be a non-empty string")
            numeric = _validate_finite_number(duration, allow_negative=False)
            if category != "idle":
                active_parts.append(numeric)
    try:
        total = math.fsum(active_parts)
    except OverflowError as exc:
        raise ValueError("member active device duration must be finite") from exc
    if not math.isfinite(total):
        raise ValueError("member active device duration must be finite")
    return 0.0 if total == 0.0 else total


def _median_non_negative(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    low = ordered[mid - 1]
    high = ordered[mid]
    return low + (high - low) / 2.0


def _validate_expected_ranks(expected_ranks: Sequence[int]) -> list[int]:
    if not isinstance(expected_ranks, Sequence) or isinstance(
        expected_ranks, (str, bytes, bytearray, memoryview)
    ):
        raise ValueError(
            "expected_ranks must be a non-empty sequence of distinct non-negative integers"
        )
    if not expected_ranks:
        raise ValueError(
            "expected_ranks must be a non-empty sequence of distinct non-negative integers"
        )
    if len(expected_ranks) > MAX_EXPECTED_RANKS:
        raise ValueError(f"expected_ranks accepts at most {MAX_EXPECTED_RANKS} entries")
    seen: set[int] = set()
    for rank in expected_ranks:
        if type(rank) is not int or rank < 0:
            raise ValueError("expected_ranks entries must be non-negative integers")
        if rank in seen:
            raise ValueError(f"duplicate expected rank {rank}")
        seen.add(rank)
    return sorted(seen)


def summarize_archive(
    archive_summary: dict,
    *,
    expected_ranks: Sequence[int] | None = None,
) -> CrossRankArchiveSummary:
    """Compute a clock-safe cross-rank duration summary from a decoded archive.

    Each active member's scalar duration is summed strictly from its own
    ``devices`` rows as non-idle active time (including ``overlap``, which
    represents concurrent device categories rather than double-counted time,
    and excluding ``idle``). Timestamps are never subtracted or compared
    across archive members. Members whose device rows were suppressed
    (``incomplete_device_activity`` in ``coverage.notes``) are tracked
    separately and are neither classified as having no device activity nor
    inserted as zero into the duration distribution.

    When ``expected_ranks`` is supplied, it must be a non-empty sequence of up
    to ``MAX_EXPECTED_RANKS`` distinct non-negative integers using the exact
    rank IDs recorded in the traces; no conversion is performed between global
    and subgroup ranks. The resulting ``coverage["rank_set"]`` records only an
    observation against those recorded IDs and never alters ``distribution``,
    ``straggler_*``, or ``formal_evidence``.
    """
    expected_sorted = (
        _validate_expected_ranks(expected_ranks) if expected_ranks is not None else None
    )
    if not isinstance(archive_summary, dict):
        raise ValueError("archive summary must be a dict")
    decoder_version = archive_summary.get("decoder_version")
    if not isinstance(decoder_version, str) or decoder_version not in _ARCHIVE_DECODER_VERSIONS:
        raise ValueError("cross-rank summary requires a registered archive decoder")
    canonical_version = DecoderVersion(decoder_version).value
    traces = archive_summary.get("traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("archive summary requires a non-empty traces list")
    if "coverage" in archive_summary:
        archive_coverage = archive_summary["coverage"]
        if not isinstance(archive_coverage, dict):
            raise ValueError("archive coverage must be a dict")
        if "clock" in archive_coverage and archive_coverage["clock"] != "independent_trace_clocks":
            raise ValueError("archive summary requires independent_trace_clocks")
        if "trace_count" in archive_coverage:
            trace_count = archive_coverage["trace_count"]
            if type(trace_count) is not int or trace_count != len(traces):
                raise ValueError("archive trace_count does not match traces length")

    seen_members: set[str] = set()
    rank_counts: Counter[int] = Counter()
    unranked_count = 0
    members: list[CrossRankMemberSummary] = []
    active_members: list[tuple[str, int | None, float]] = []
    members_without_device_activity: list[str] = []
    members_with_suppressed_device_activity: list[str] = []

    for entry in traces:
        if not isinstance(entry, dict):
            raise ValueError("archive trace entry must be a dict")
        member = entry.get("member")
        if not isinstance(member, str) or not member.strip():
            raise ValueError("archive trace entry requires a non-empty string member")
        if member in seen_members:
            raise ValueError(f"duplicate archive member {member!r}")
        seen_members.add(member)
        trace_summary = entry.get("summary")
        if not isinstance(trace_summary, dict):
            raise ValueError("archive trace entry requires a summary dict")
        coverage = trace_summary.get("coverage")
        if not isinstance(coverage, dict):
            raise ValueError("trace summary requires a coverage dict")
        if "devices" not in trace_summary or not isinstance(trace_summary["devices"], list):
            raise ValueError("trace summary requires a devices list")
        devices = trace_summary["devices"]
        rank = coverage.get("rank")
        if rank is not None:
            if type(rank) is not int or rank < 0:
                raise ValueError("invalid distributed trace rank")
            rank_counts[rank] += 1
        else:
            unranked_count += 1
        if "notes" in coverage:
            notes = coverage["notes"]
            if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
                raise ValueError("trace coverage notes must be a list of strings")
        else:
            notes = []

        device_active_us = _member_device_active_us(devices) if devices else 0.0
        if _SUPPRESSED_DEVICE_NOTE in notes:
            members_with_suppressed_device_activity.append(member)
            members.append(
                {
                    "member": member,
                    "rank": rank,
                    "device_active_us": None,
                    "device_activity_status": "suppressed",
                    "device_row_count": len(devices),
                }
            )
        elif not devices:
            members_without_device_activity.append(member)
            members.append(
                {
                    "member": member,
                    "rank": rank,
                    "device_active_us": None,
                    "device_activity_status": "none",
                    "device_row_count": 0,
                }
            )
        else:
            active_members.append((member, rank, device_active_us))
            members.append(
                {
                    "member": member,
                    "rank": rank,
                    "device_active_us": device_active_us,
                    "device_activity_status": "observed",
                    "device_row_count": len(devices),
                }
            )

    members.sort(key=lambda item: item["member"])
    members_without_device_activity.sort()
    members_with_suppressed_device_activity.sort()
    ranks_observed = sorted(rank_counts)
    duplicate_ranks = sorted(rank for rank, count in rank_counts.items() if count > 1)

    if active_members:
        durations = [duration for _, _, duration in active_members]
        min_us: float | None = min(durations)
        median_us: float | None = _median_non_negative(durations)
        max_us: float | None = max(durations)
        if median_us > 0.0:
            ratio = max_us / median_us
            if not math.isfinite(ratio):
                raise ValueError("imbalance_ratio must be finite")
            imbalance_ratio: float | None = ratio
        else:
            imbalance_ratio = None
        straggler_member, straggler_rank, _ = min(
            active_members,
            key=lambda item: (-item[2], item[0]),
        )
    else:
        min_us = None
        median_us = None
        max_us = None
        imbalance_ratio = None
        straggler_member = None
        straggler_rank = None

    archive_coverage_out: CrossRankCoverage = {
        "clock": "independent_trace_clocks",
        "trace_count": len(traces),
        "ranks_observed": ranks_observed,
        "duplicate_ranks": duplicate_ranks,
        "members_without_device_activity": members_without_device_activity,
        "members_with_suppressed_device_activity": members_with_suppressed_device_activity,
    }
    if expected_sorted is not None:
        expected_set = set(expected_sorted)
        observed_set = set(ranks_observed)
        archive_coverage_out["rank_set"] = {
            "expected": expected_sorted,
            "missing": sorted(expected_set - observed_set),
            "unexpected": sorted(observed_set - expected_set),
            "unranked_count": unranked_count,
            "exact_match": (
                expected_set == observed_set
                and not duplicate_ranks
                and unranked_count == 0
            ),
        }

    return {
        "decoder_version": canonical_version,
        "formal_evidence": False,
        "duration_metric": "device_active_us",
        "members": members,
        "distribution": {
            "observed_member_count": len(active_members),
            "min_us": min_us,
            "median_us": median_us,
            "max_us": max_us,
            "imbalance_ratio": imbalance_ratio,
        },
        "straggler_member": straggler_member,
        "straggler_rank": straggler_rank,
        "coverage": archive_coverage_out,
    }
