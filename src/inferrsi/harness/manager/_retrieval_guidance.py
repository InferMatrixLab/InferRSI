"""Derive read-only stagnation retrieval guidance from normalized settled rounds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_STALL_THRESHOLD = 3


@dataclass(frozen=True)
class SettledRound:
    """Normalized projection of one terminal optimization round."""

    round_number: int
    diagnosis_id: str | None = None
    reference_epoch: int | None = None
    comparable: bool = False
    promoted: bool = False
    search_only: bool = False


def _coalesce_rounds(settled_rounds: Sequence[SettledRound]) -> list[SettledRound]:
    """Coalesce entries by (reference_epoch, diagnosis_id, round_number) to at most +1."""
    ordered: list[SettledRound] = []
    positions: dict[tuple[int | None, str | None, int], int] = {}
    for entry in settled_rounds:
        key = (entry.reference_epoch, entry.diagnosis_id, entry.round_number)
        index = positions.get(key)
        if index is None:
            positions[key] = len(ordered)
            ordered.append(
                SettledRound(
                    round_number=entry.round_number,
                    diagnosis_id=entry.diagnosis_id,
                    reference_epoch=entry.reference_epoch,
                    comparable=bool(entry.comparable and not entry.search_only),
                    promoted=bool(entry.promoted),
                    search_only=bool(entry.search_only),
                )
            )
            continue
        prior = ordered[index]
        ordered[index] = SettledRound(
            round_number=prior.round_number,
            diagnosis_id=prior.diagnosis_id,
            reference_epoch=prior.reference_epoch,
            comparable=prior.comparable or bool(entry.comparable and not entry.search_only),
            promoted=prior.promoted or bool(entry.promoted),
            search_only=prior.search_only and bool(entry.search_only),
        )
    return ordered


def count_stalled_rounds(
    settled_rounds: Sequence[SettledRound],
    *,
    active_diagnosis_id: str | None = None,
    reference_epoch: int | None = None,
    diagnosis_required: bool = False,
) -> int:
    """Count consecutive unpromoted comparable rounds under the active diagnosis and epoch."""
    if diagnosis_required and active_diagnosis_id is None:
        return 0
    stalled = 0
    for item in _coalesce_rounds(settled_rounds):
        if item.diagnosis_id != active_diagnosis_id or item.reference_epoch != reference_epoch:
            stalled = 0
            continue
        if item.promoted:
            stalled = 0
        elif item.comparable and not item.search_only:
            stalled += 1
    return stalled


def build_retrieval_guidance(
    settled_rounds: Sequence[SettledRound],
    *,
    knowledge_allowed: bool = True,
    state: str = "active",
    pending: object = None,
    blocked: bool = False,
    diagnosis_required: bool = False,
    active_diagnosis_id: str | None = None,
    reference_epoch: int | None = None,
    has_external_knowledge: bool = False,
    suggest_retrieval: bool = True,
    stall_threshold: int = DEFAULT_STALL_THRESHOLD,
) -> dict[str, Any] | None:
    """Return read-only advisory stagnation guidance when stalled >= stall_threshold."""
    if type(stall_threshold) is not int or stall_threshold < 1:
        raise ValueError("stall_threshold must be a positive integer")
    if knowledge_allowed is False or state != "active" or pending is not None or blocked:
        return None
    stalled = count_stalled_rounds(
        settled_rounds,
        active_diagnosis_id=active_diagnosis_id,
        reference_epoch=reference_epoch,
        diagnosis_required=diagnosis_required,
    )
    if stalled < stall_threshold:
        return None
    suggested_actions = ["revisit_diagnosis_or_escalate_abstraction"]
    if suggest_retrieval:
        suggested_actions.append("search_negative_cases_for_revisit_conditions")
        if has_external_knowledge:
            suggested_actions.append("consult_frozen_external_channel")
    suggested_actions.append("consider_fresh_subsession_for_debiased_exploration")
    guidance: dict[str, Any] = {
        "stalled_rounds_on_diagnosis": stalled,
        "stall_threshold": stall_threshold,
        "stagnation_detected": True,
        "current_diagnosis_id": active_diagnosis_id,
        "suggested_actions": suggested_actions,
    }
    if suggest_retrieval:
        guidance["recommended_find_args"] = ["--kinds", "case", "--no-external"]
    return guidance
