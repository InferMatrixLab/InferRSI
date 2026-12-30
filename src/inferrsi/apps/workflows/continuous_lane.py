"""Compose offline Continuous Lane for callers (not managed session).

Mirrors ``parallel_round`` workflow binding: thin wrappers over Continuous Lane
primitives open / claim / narrow / serve / status / drain.
"""

from __future__ import annotations

from pathlib import Path

from inferrsi.harness.continuous_lane import (
    cancel_continuous_lane_ticket,
    claim_continuous_lane_ticket,
    continuous_lane_ticket_status,
    drain_continuous_lane_merge,
    mark_measure_budget_started,
    narrow_continuous_lane_ticket_globs,
    open_continuous_lane,
    recover_continuous_lane_head,
    serve_continuous_lane_ticket,
)

__all__ = [
    "open_campaign",
    "claim_ticket",
    "serve_ticket",
    "ticket_status",
    "drain_merge",
    "cancel_ticket",
    "mark_budget_started",
    "narrow_ticket",
    "recover_campaign",
]


def open_campaign(spec: dict, seed: Path, campaign_dir: Path) -> dict:
    return open_continuous_lane(spec, seed, campaign_dir)


def claim_ticket(campaign_dir: Path, lane_id: str) -> dict:
    return claim_continuous_lane_ticket(campaign_dir, lane_id)


def narrow_ticket(
    campaign_dir: Path, ticket_id: str, globs: list[str] | None = None
) -> dict:
    return narrow_continuous_lane_ticket_globs(campaign_dir, ticket_id, globs)


def serve_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    return serve_continuous_lane_ticket(campaign_dir, ticket_id)


def ticket_status(campaign_dir: Path, ticket_id: str) -> dict:
    return continuous_lane_ticket_status(campaign_dir, ticket_id)


def drain_merge(campaign_dir: Path, *, max_batch_size: int | None = None) -> dict:
    return drain_continuous_lane_merge(campaign_dir, max_batch_size=max_batch_size)


def cancel_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    return cancel_continuous_lane_ticket(campaign_dir, ticket_id)


def mark_budget_started(campaign_dir: Path, ticket_id: str) -> dict:
    return mark_measure_budget_started(campaign_dir, ticket_id)


def recover_campaign(campaign_dir: Path) -> dict:
    return recover_continuous_lane_head(campaign_dir)
