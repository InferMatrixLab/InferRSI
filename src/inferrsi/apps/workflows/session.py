"""Supply application dependencies for managed project and benchmark sessions."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...harness.manager import SessionRequest


def _round_provider(plan: dict):
    from ..integrations.external_channels import round_provider

    return round_provider(plan)


def _aligned_box_search_lease(box_search_profiles, box_search_lease):
    from ...harness.executor.device_lease import (
        BOX_LEASE_DIR_ENV,
        DeviceLease,
        resolve_box_lease_dir,
    )

    if os.environ.get(BOX_LEASE_DIR_ENV) is None:
        return box_search_lease
    if box_search_lease is not None:
        resolve_box_lease_dir(box_search_lease.directory, require_env=True)
        return box_search_lease
    if box_search_profiles:
        return DeviceLease(resolve_box_lease_dir(None, require_env=True))
    return None


def run(
    request: SessionRequest, *, project: bool | None,
    round_receipt: int | None = None, cannbot_platform: str | None = None,
    external_source: str | None = None,
    complete_project=None,
    box_search_profiles=None, box_search_lease=None, cancellation=None,
) -> dict:
    """Run a managed session request with its selected task and knowledge providers."""
    from ...harness.manager import SessionStatus, StartBenchmarkSession, StartProjectSession

    if request.action not in ("start", "status"):
        plan = request.session / "plan.json"
        if plan.is_file() and json.loads(plan.read_bytes()).get("grading_job"):
            raise ValueError("Use the bound comparison job to grade plain submissions")

    if isinstance(request, SessionStatus):
        if round_receipt is not None:
            from ..views.round_citations import read_round_receipt

            return read_round_receipt(request.session.resolve(), round_receipt, project=project)
        if project is None:
            from ...harness.manager import inspect_session_status

            return inspect_session_status(request.session.resolve())

    from ...harness.executor import assess_packaged_task
    from ...harness.manager import run_session
    from ...knowledge.atomic.ranking_policy import managed_ranking_policy

    task_source = None
    shared_resources = ()
    report_metadata = None
    if isinstance(request, StartBenchmarkSession):
        from inferrsi.benchmark.registry import protocol_resources

        from .benchmark_operations import session_task

        shared_resources = protocol_resources(request.task)
        task_source, report_metadata = session_task(request.task, rounds=request.rounds)

    settings = None
    external_project = None
    if external_source or cannbot_platform:
        from ..integrations.cannbot import CHANNEL_NAME
        from ..integrations.external_channels import freeze_project

        source = external_source or CHANNEL_NAME
        if (source == CHANNEL_NAME) != (cannbot_platform is not None):
            raise ValueError(
                "--cannbot-platform is required for CANNBot and only applies to CANNBot"
            )
        settings = {"channel": source, "backend": "ascend", "platform": cannbot_platform}
        start = request.repo if isinstance(request, StartProjectSession) else None
        external_project = freeze_project(start, source=source)
        if external_source and external_project is None:
            raise ValueError(f"Approve {source} for this checkout before starting the session")

    aligned_lease = _aligned_box_search_lease(box_search_profiles, box_search_lease)

    return run_session(
        request, task_source=task_source, shared_resources=shared_resources,
        assess_packaged=assess_packaged_task,
        ranking_policy_for=managed_ranking_policy,
        external_knowledge=settings, external_project=external_project,
        external_provider_for=_round_provider,
        report_metadata=report_metadata, complete_project=complete_project,
        box_search_profiles=box_search_profiles, box_search_lease=aligned_lease,
        cancellation=cancellation,
    )
