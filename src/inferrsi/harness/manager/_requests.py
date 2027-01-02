"""Inputs for one managed campaign or packaged benchmark session operation."""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from ..profiler.search import Mode


@dataclass(frozen=True, kw_only=True)
class _Session:
    session: Path


@dataclass(frozen=True, kw_only=True)
class _StartSession(_Session):
    action: ClassVar[str] = "start"
    rounds: int
    max_minutes: float
    evaluation_timeout_seconds: float
    condition: str
    python: str = sys.executable
    evaluation_prefix: str = ""
    profiling: Mode | None = None
    final_reserve_seconds: float | None = None
    knowledge: Literal["on", "off"] = "on"
    # A registered policy name, or a candidate configuration frozen by full value.
    ranking_policy: str | Mapping = "default"
    analysis_policy: str | Mapping = "default"
    candidate_static_check: bool = False
    static_check_timeout_seconds: float | None = None
    candidate_pre_check: Literal["l0", "l1"] | None = None
    multistage: bool = False
    l1_probe_timeout_seconds: float | None = None
    l1_probe_manifest: Path | None = None


@dataclass(frozen=True, kw_only=True)
class StartBenchmarkSession(_StartSession):
    task: str
    evaluation_args: str
    box: Literal["auto", "on", "off"] | None = None
    box_zygote: Literal["auto", "on", "off"] | None = None
    async_overlap: Literal["on", "off"] | None = None
    round_mode: Literal["exact", "up_to"] = "exact"
    candidate_target_path: str | None = None
    # An opt-in direction-selection policy, frozen by full value (requires up_to rounds).
    direction_policy: Path | None = None
    research_subagents: bool = False
    candidate_subagents: bool = False


@dataclass(frozen=True, kw_only=True)
class StartProjectSession(_StartSession):
    repo: Path
    public_repo: dict | None = None
    include: list[str]
    protocol: Path
    instructions: Path
    round_mode: Literal["exact", "up_to"] = "up_to"
    comparison: Literal["reference_then_candidate", "abba"] | None = None
    evaluation_mode: Literal["abba", "service_reuse"] | None = None
    evaluation_config: Path | None = None
    target_review: Path | None = None
    exploratory_target: bool = False
    device_scope: str | None = None
    reference_guard: Path | dict | None = None
    cumulative_regression_limit: float = 0.0
    allow_final_continuation: bool = False
    measure_command: str | None = None
    quality_command: str | None = None
    metric_key: str | None = None
    metric_unit: str | None = None
    quality_key: str | None = None
    quality_benchmark: str | None = None
    scope: str | None = None
    direction: Literal["minimize", "maximize"] | None = None
    min_improvement_pct: float | None = None
    repetitions: int | None = None
    warmups: int | None = None
    decision: Literal["point", "paired"] = "point"
    require_explanation: bool = False
    quality_order: Literal["before_performance", "after_performance"] = "before_performance"


@dataclass(frozen=True, kw_only=True)
class SessionStatus(_Session):
    action: ClassVar[str] = "status"


@dataclass(frozen=True, kw_only=True)
class DiagnoseSession(_Session):
    action: ClassVar[str] = "diagnose"
    bottleneck: str
    evidence: Path
    step_results: Path | None = None


@dataclass(frozen=True, kw_only=True)
class QuerySessionKnowledge(_Session):
    action: ClassVar[str] = "knowledge"
    query: str
    context_bytes: int
    relevance_method: str | None = None
    scenario: str | None = None
    limit: int = 5


@dataclass(frozen=True, kw_only=True)
class SelectSessionKnowledge(_Session):
    action: ClassVar[str] = "knowledge-select"
    reference: str
    revision: str
    layer: str
    max_bytes: int
    context: Mapping[str, str]
    finding: str | None = None


@dataclass(frozen=True, kw_only=True)
class ReadSessionKnowledge(_Session):
    action: ClassVar[str] = "knowledge-read"
    search_ref: str
    locator: str
    page: int = 1


@dataclass(frozen=True, kw_only=True)
class _Retryable(_Session):
    retry_of: str | None = None
    repair_protocol: Path | None = None
    repair_reason: str | None = None
    cleanup_receipt: Path | None = None


@dataclass(frozen=True, kw_only=True)
class BaselineSession(_Retryable):
    action: ClassVar[str] = "baseline"


@dataclass(frozen=True, kw_only=True)
class EvaluateSessionRound(_Retryable):
    action: ClassVar[str] = "round"
    dispatch_id: str | None = None
    defer_screening: bool = False
    candidate: Path
    hypothesis: str
    strategy: str | None = None
    alternative: list[str] | None = None
    selection_reason: str | None = None
    knowledge_ref: list[str] | None = None
    knowledge_abstain: bool = False
    mechanism_file: Path | None = None
    usage_export: Path | None = None
    continue_after_final: str | None = None
    continuation_reason: str | None = None
    async_round: bool = False
    # Direction declarations of a session that froze a direction policy.
    mechanism_id: str | None = None
    direction_receipt: str | None = None


@dataclass(frozen=True, kw_only=True)
class ExcludeSessionMechanism(_Session):
    """Spend the outstanding direction decision on a mechanism verified infeasible."""

    action: ClassVar[str] = "exclude-mechanism"
    mechanism_id: str
    direction_receipt: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class WaitSession(_Session):
    action: ClassVar[str] = "wait"
    until: Literal["measured", "settled"] = "settled"
    attempt: str | None = None
    timeout: float | None = None
    # Only the CLI presentation path may reuse the same-command runtime check.
    for_guidance: bool = False


@dataclass(frozen=True, kw_only=True)
class ScreenServiceCandidates(_Session):
    """Collect search-only evidence for an ordered set of committed candidates."""

    action: ClassVar[str] = "screen-candidates"
    candidates: tuple[Path, ...]


@dataclass(frozen=True, kw_only=True)
class FinalizeSession(_Retryable):
    dispatch_id: str | None = None
    end_search: bool = False
    action: ClassVar[str] = "final"
    usage_export: Path | None = None
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class RecoverSession(_Session):
    action: ClassVar[str] = "recover"
    confirm_domain_empty: bool = False
    cleanup_receipt: Path | None = None
    cancel_static_check: str | None = None


@dataclass(frozen=True, kw_only=True)
class ProfileSession(_Session):
    action: ClassVar[str] = "profile"
    round: int


@dataclass(frozen=True, kw_only=True)
class RefreshSessionReferences(_Retryable):
    action: ClassVar[str] = "refresh-references"
    conditions: Path | None = None
    target_review: Path | None = None
    next_stage: bool = False
    stage_config: Path | None = None
    drift: bool = False
    reason: str


@dataclass(frozen=True, kw_only=True)
class ResumeSession(_Session):
    action: ClassVar[str] = "resume"
    reason: str
    cleanup_receipt: Path | None = None


SessionRequest = (
    StartProjectSession | StartBenchmarkSession | SessionStatus | DiagnoseSession
    | ReadSessionKnowledge | SelectSessionKnowledge | BaselineSession | EvaluateSessionRound
    | WaitSession
    | FinalizeSession | RecoverSession | ProfileSession | RefreshSessionReferences | ResumeSession
    | ScreenServiceCandidates | ExcludeSessionMechanism
)
