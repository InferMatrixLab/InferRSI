"""Batch drain + stack-once measure + promote / reject (flowchart steps 09–11)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .trees import globs_overlap, stack_onto_head, tree_digest


MeasureFn = Callable[[Path], float]


@dataclass
class BatchMember:
    ticket_id: str
    lane_id: str
    globs: list[str]
    work_tree: Path
    metric: float
    parent_head: str


@dataclass
class BatchOutcome:
    batch_id: str
    members: list[str]
    stacked_tree: Path | None
    stacked_metric: float | None
    stacked_delta_pct: float | None
    conflicts: list[str]
    promoted: bool
    new_head_digest: str | None
    reason: str
    stale_rejected: list[str] | None = None


def select_compatible(members: list[BatchMember]) -> tuple[list[BatchMember], list[BatchMember]]:
    """Greedy non-overlapping subset in arrival order; rest deferred."""
    chosen: list[BatchMember] = []
    deferred: list[BatchMember] = []
    for member in members:
        if any(globs_overlap(member.globs, c.globs) for c in chosen):
            deferred.append(member)
        else:
            chosen.append(member)
    return chosen, deferred


def _delta_pct(metric: float, head_metric: float) -> float:
    if head_metric == 0:
        return 0.0 if metric == 0 else float("-inf")
    return (metric - head_metric) / abs(head_metric) * 100.0


def drain_batch(
    *,
    batch_id: str,
    head_tree: Path,
    head_digest: str,
    head_metric: float,
    members: list[BatchMember],
    work_root: Path,
    measure: MeasureFn,
    improvement_threshold_pct: float,
    max_batch_size: int = 8,
    remasure_stale: bool = True,
) -> tuple[BatchOutcome, list[BatchMember]]:
    """Stack compatible better tickets, measure, promote or reject.

    Flowchart default (M1 shape): drain several non-overlapping PASS tickets,
    stack once, measure once. max_batch_size=1 is the contract M0 slice.

    Stale parents (base_digest != HEAD): when remasure_stale, apply onto
    *current* HEAD and re-measure (mandatory in contract M0). Otherwise reject.

    Returns (outcome, deferred_members_still_pending).
    """
    if not members:
        return (
            BatchOutcome(
                batch_id=batch_id,
                members=[],
                stacked_tree=None,
                stacked_metric=None,
                stacked_delta_pct=None,
                conflicts=[],
                promoted=False,
                new_head_digest=None,
                reason="empty",
                stale_rejected=[],
            ),
            [],
        )

    fresh = [m for m in members if m.parent_head == head_digest]
    stale = [m for m in members if m.parent_head != head_digest]
    chosen, deferred = select_compatible(fresh)

    if max_batch_size <= 1:
        # Contract M0: one ticket; stale must re-measure onto current HEAD.
        if chosen:
            deferred = chosen[1:] + deferred + stale
            chosen = chosen[:1]
            stale = []
        elif stale and remasure_stale:
            chosen = stale[:1]
            deferred = stale[1:] + deferred
            stale = []
        else:
            deferred = deferred + ([m for m in stale] if remasure_stale else [])
            if remasure_stale:
                stale = []
    else:
        # Flowchart M1: batch fresh non-overlapping; never mix stale into stack.
        if len(chosen) > max_batch_size:
            deferred = chosen[max_batch_size:] + deferred
            chosen = chosen[:max_batch_size]
        if not chosen and stale and remasure_stale:
            # Only stale left → close one with mandatory re-measure.
            chosen = stale[:1]
            deferred = stale[1:] + deferred
            stale = []
        elif stale and remasure_stale:
            deferred = deferred + stale
            stale = []
        # else: stale stay in `stale` → rejected below

    stale_ids = [m.ticket_id for m in stale]

    if not chosen:
        return (
            BatchOutcome(
                batch_id=batch_id,
                members=[],
                stacked_tree=None,
                stacked_metric=None,
                stacked_delta_pct=None,
                conflicts=[],
                promoted=False,
                new_head_digest=None,
                reason="stale_or_no_compatible" if stale_ids else "no_compatible_fresh",
                stale_rejected=stale_ids,
            ),
            deferred,
        )

    dest = work_root / f"batch_{batch_id}"
    stack_members = [(m.globs, m.work_tree) for m in chosen]
    stacked, conflicts = stack_onto_head(head_tree, stack_members, dest)
    if conflicts:
        # Kick conflicted paths out: reject whole chosen set; overlap-deferred retry.
        return (
            BatchOutcome(
                batch_id=batch_id,
                members=[m.ticket_id for m in chosen],
                stacked_tree=stacked,
                stacked_metric=None,
                stacked_delta_pct=None,
                conflicts=conflicts,
                promoted=False,
                new_head_digest=None,
                reason=f"conflict:{','.join(conflicts)}",
                stale_rejected=stale_ids,
            ),
            deferred,
        )

    metric = float(measure(stacked))
    delta = _delta_pct(metric, head_metric)
    promoted = delta <= -abs(improvement_threshold_pct)
    new_digest = tree_digest(stacked) if promoted else None
    reason = "promoted" if promoted else "stack_not_better"
    if any(m.parent_head != head_digest for m in chosen):
        reason = ("promoted_stale_remeasure" if promoted else "stale_remeasure_not_better")
    return (
        BatchOutcome(
            batch_id=batch_id,
            members=[m.ticket_id for m in chosen],
            stacked_tree=stacked,
            stacked_metric=metric,
            stacked_delta_pct=delta,
            conflicts=[],
            promoted=promoted,
            new_head_digest=new_digest,
            reason=reason,
            stale_rejected=stale_ids,
        ),
        deferred,
    )
