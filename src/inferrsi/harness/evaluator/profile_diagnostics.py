"""Compare independently retained diagnostic repetitions outside the formal sample ledger."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..profiler import decode_profile, project
from ..records import load_profile_receipt, read_retained_profile
from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion
from .measurement import profile_evidence


@dataclass(frozen=True)
class DiagnosticCapture:
    """One binding from the diagnostic workload manifest, independent of formal timings."""

    capture_id: str
    repetition: int
    comparison: str
    workload: str
    rank: str
    clock: str
    window: str


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field or attempt ID in diagnostic manifest")
    return fields


def compare_diagnostics(
    root: Path,
    baseline: Sequence[DiagnosticCapture],
    candidate: Sequence[DiagnosticCapture],
    *,
    baseline_revision: str,
    candidate_revision: str,
    repetitions: Sequence[int],
    scopes: Sequence[str],
    manifest: Path | None = None,
    manifest_sha256: str | None = None,
    reference_regions: Sequence[str] = (),
    family_size: int = 1,
) -> dict:
    """Join by planned repetition and compare elapsed quantities on matching trace windows."""
    expected = set(repetitions)
    if (
        not expected
        or len(expected) != len(repetitions)
        or any(type(rep) is not int or rep < 0 for rep in expected)
    ):
        return {"status": "unavailable", "reason": "Invalid planned diagnostic repetitions"}
    if baseline_revision == candidate_revision:
        return {"status": "unavailable", "reason": "Diagnostic revisions must be distinct"}
    if set(reference_regions) - set(scopes):
        return {"status": "unavailable", "reason": "A reference region is outside the projection"}
    contract = scope_identity = None
    seen_captures, seen_attempts = set(), set()
    sides = []
    try:
        if manifest is None or not manifest_sha256:
            raise ValueError("Missing frozen diagnostic manifest or SHA-256")
        limit = 1 << 20
        raw = read_regular(manifest, limit)
        if len(raw) > limit or hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise ValueError("Diagnostic manifest exceeds the size limit or differs from its pin")
        planned = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(planned, dict):
            raise ValueError("Expected a diagnostic manifest keyed by attempt ID")
        for captures, revision in ((baseline, baseline_revision), (candidate, candidate_revision)):
            by_rep = {c.repetition: c for c in captures}
            if (
                set(by_rep) != expected
                or len(captures) != len(expected)
                or any(type(c.repetition) is not int for c in captures)
            ):
                raise ValueError("Missing, duplicate or unexpected diagnostic repetition")
            side = []
            for rep in sorted(expected):
                c = by_rep[rep]
                receipt = load_profile_receipt(root, c.capture_id)
                lineage = receipt.original_attempt_id or receipt.attempt_id
                if receipt.capture_id in seen_captures or lineage in seen_attempts:
                    raise ValueError("Diagnostic repetitions require independent captures")
                seen_captures.add(receipt.capture_id)
                seen_attempts.add(lineage)
                if (
                    receipt.revision != revision
                    or receipt.decoder_version != DecoderVersion.KINETO_SUMMARY
                ):
                    raise ValueError("Unexpected diagnostic revision or decoder")
                identity = (
                    c.comparison,
                    c.workload,
                    c.rank,
                    c.clock,
                    c.window,
                    receipt.metric,
                    receipt.unit,
                )
                if not all(isinstance(field, str) and field.strip() for field in identity):
                    raise ValueError("Diagnostic capture lacks its comparison identity")
                if contract is not None and identity != contract:
                    raise ValueError("Diagnostic workload, rank, clock, window or metric mismatch")
                contract = identity
                summary = decode_profile(read_retained_profile(root, receipt), receipt)
                if c.clock != summary["coverage"]["clock"]:
                    raise ValueError("Diagnostic clock does not match the trace")
                trace_rank = summary["coverage"]["rank"]
                if trace_rank is not None and c.rank != str(trace_rank):
                    raise ValueError("Diagnostic rank does not match the trace")
                binding = planned.get(receipt.attempt_id)
                if (
                    not isinstance(binding, dict)
                    or type(binding.get("repetition")) is not int
                    or binding != {**asdict(c), "revision": receipt.revision}
                ):
                    raise ValueError("Capture does not match its frozen diagnostic binding")
                projected = project(summary, scopes)
                paths = sorted(
                    (row["domain"], tuple(row["path"]))
                    for row in summary["scopes"]
                    if row["path"][-1] in projected["breakdown"]
                )
                if scope_identity is not None and paths != scope_identity:
                    raise ValueError("Diagnostic scope path or clock domain mismatch")
                scope_identity = paths
                side.append(projected)
            sides.append(side)
        return profile_evidence(
            *sides, reference_regions=reference_regions, family_size=family_size
        )
    except (OSError, ValueError, RecursionError) as error:
        return {"status": "unavailable", "reason": str(error)}
