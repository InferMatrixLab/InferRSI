"""Offline Continuous Lane runtime matching campaign-continuous-lane-flow.html.

Steps 01–12: HEAD → Dispatcher → Ticket → Budget → Fork → Edit → Measure →
Lane result → Drain batch → Stack+once measure → Merge HEAD → Budget stop.

Local reference implementation for InferRSI issue #1197 (sibling of sync
parallel_round; not a managed-session rewrite).
"""

from .runtime import ContinuousLaneCampaign

__all__ = ["ContinuousLaneCampaign"]
