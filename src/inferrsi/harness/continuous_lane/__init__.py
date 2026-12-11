"""Offline Continuous Lane primitive (sibling of sync parallel_round).

Implements campaign-continuous-lane-flow.html steps 01–12 for #1197:
no round barrier, claim-bound measure, merge drain with stack-once measure.
"""

from .runtime import CampaignConfig, ContinuousLaneCampaign, LaneSpec
from .smoke import run_smoke

__all__ = [
    "CampaignConfig",
    "ContinuousLaneCampaign",
    "LaneSpec",
    "run_smoke",
]
