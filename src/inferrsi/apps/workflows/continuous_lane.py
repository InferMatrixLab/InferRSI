"""Caller-facing Continuous Lane helpers (offline; not managed session)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inferrsi.harness.continuous_lane import (
    CampaignConfig,
    ContinuousLaneCampaign,
    LaneSpec,
    run_smoke,
)

__all__ = [
    "CampaignConfig",
    "ContinuousLaneCampaign",
    "LaneSpec",
    "open_campaign",
    "run_campaign",
    "run_smoke",
]


def open_campaign(config: CampaignConfig) -> ContinuousLaneCampaign:
    """Bootstrap HEAD / ledger; does not start workers until run_campaign."""
    camp = ContinuousLaneCampaign(config)
    camp.bootstrap()
    return camp


def run_campaign(config: CampaignConfig) -> dict[str, Any]:
    """Run a full Continuous Lane campaign to budget stop."""
    return ContinuousLaneCampaign(config).run()
