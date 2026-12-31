"""Assemble the shared Harness lifecycle for project and supplied task protocols.

The CLI supplies a task directory only when starting a packaged task. Ordinary
projects and all subsequent operations use Harness and the retained inputs.
"""

import json
import os
import shlex
import sys
import warnings
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from ..records import agent_trace, service_io
from . import _direction_policy as direction_policy
from ._requests import (
    ScreenServiceCandidates,
    SessionRequest,
    StartBenchmarkSession,
    StartProjectSession,
)
from ._static_round import CONFIG, LEVEL_KEY, configuration

_PROJECT_OPTIONS = (
    "metric_key", "metric_unit", "quality_key", "quality_benchmark", "scope", "direction",
    "min_improvement_pct", "repetitions", "warmups", "measure_command", "quality_command",
)


class MissingManagedReferenceGuard(ValueError):
    """A managed launch has not declared its required guard."""


def _frozen_direction_policy(request) -> dict | None:
    """Validate a declared direction policy against the start budget before anything is written."""
    path = getattr(request, "direction_policy", None)
    if path is None:
        return None
    if request.round_mode != "up_to":
        raise ValueError("A direction policy requires --round-mode up_to: its attempt cap ends "
                         "the search before the round budget")
    policy = direction_policy.freeze(direction_policy.read(path))
    needed = policy["plateau"]["window"] + len(policy["mechanisms"])
    if request.rounds < needed or policy["attempt_cap"] > request.rounds:
        raise ValueError(f"Declare at least {needed} rounds for the plateau window and one attempt "
                         f"per mechanism, and an attempt_cap of at most {request.rounds}")
    return policy


def resolve_project_start(request: StartProjectSession) -> tuple[str, str, dict | None]:
    """Resolve project policy and reject incompatible inputs without writing campaign data."""
    from ..evaluator import validate_reference_guard
    from ..evaluator.project import QUALITY_ORDERS

    mode, comparison = request.evaluation_mode, request.comparison
    if mode is not None and comparison is not None:
        raise ValueError("Cannot combine deprecated --evaluation-mode with --comparison")
    if (
        mode not in (None, "abba", "service_reuse")
        or comparison not in (None, "abba", "reference_then_candidate")
        or request.decision not in ("point", "paired")
        or type(request.require_explanation) is not bool
        or type(request.allow_final_continuation) is not bool
    ):
        raise ValueError("Choose valid project evaluation settings")
    comparison = comparison or ("abba" if mode == "abba" else "reference_then_candidate")
    managed = request.evaluation_config is not None
    if request.quality_order not in QUALITY_ORDERS:
        raise ValueError("Choose a supported quality order")
    if managed and request.quality_order != "before_performance":
        raise ValueError("Quality after performance requires a one-shot project")
    if managed and request.device_scope is not None:
        raise ValueError("Declare device scope in the evaluation config conditions")
    if comparison == "abba" and managed:
        if mode == "abba":
            raise ValueError("AB/BA does not accept --evaluation-config")
        raise ValueError(
            "AB/BA with managed service requires verified hot reset (#766 Slice 3) "
            "and is not admitted yet"
        )
    if ((mode == "service_reuse" and not managed)
            or (managed and any(getattr(request, key) is not None for key in _PROJECT_OPTIONS))):
        raise ValueError("A service instance requires --evaluation-config without AB/BA options")
    if not managed and any(getattr(request, key) is None for key in _PROJECT_OPTIONS):
        raise ValueError("One-shot projects require metric, quality, command and sampling options")
    if comparison != "abba" and (request.decision != "point" or request.require_explanation):
        raise ValueError("--decision paired and --require-explanation apply to AB/BA campaigns")
    if request.allow_final_continuation and (
        request.round_mode != "up_to" or (not managed and comparison != "abba")
    ):
        raise ValueError("Final continuation requires an up-to-budget project using AB/BA "
                         "or an evaluation with a per-attempt service instance")
    limit = request.cumulative_regression_limit
    if not service_io.finite_number(limit) or limit < 0:
        raise ValueError("An explicit finite nonnegative cumulative regression limit is required")
    if limit != 0 and (managed or comparison == "abba"):
        raise ValueError("--cumulative-regression-limit applies to one-shot sequential campaigns")
    raw = request.reference_guard
    if raw is not None and (managed or comparison == "abba"):
        raise ValueError("--reference-guard applies to one-shot sequential campaigns")
    if managed:
        settings = service_io.read(request.evaluation_config)
        if "reference_guard" not in settings:
            if mode != "service_reuse":
                raise MissingManagedReferenceGuard(
                    "Managed sequential evaluation requires a config reference_guard"
                )
            return comparison, "attempt", None
        raw = settings["reference_guard"]
    elif comparison == "abba":
        return comparison, "task_protocol", None
    elif isinstance(raw, Path):
        try:
            raw = service_io.read(raw)
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid reference_guard file: {error}") from error
    return (comparison, "attempt" if managed else "task_protocol",
            validate_reference_guard(raw, allow_disabled_without_intake=True))


def delegation_host_available(*, benchmark: bool) -> bool:
    """Check live host prerequisites only. A benchmark also needs its frozen grant."""
    return (os.getenv("INFERRSI_AGENT_TASK_DELEGATION") == "1"
            and os.getenv("INFERRSI_AGENT_ISOLATED") == "1"
            and (not benchmark or agent_trace.enabled()))


def draft_host_available() -> bool:
    return (delegation_host_available(benchmark=True)
            and os.getenv("INFERRSI_AGENT_DRAFT_ISOLATED") == "1")


def require_draft_host() -> None:
    if not draft_host_available():
        raise ValueError("--candidate-subagents requires autonomous guidance, Trace, "
                         "explicit host permission and isolated candidate writes")


def run_session(
    request: SessionRequest, *, ranking_policy_for, assess_packaged,
    task_source: Path | None = None, shared_resources: tuple[Path, ...] = (),
    knowledge_reader=None, assemble_text=None,
    external_knowledge=None, external_provider=None,
    external_project=None, external_provider_for=None, report_metadata=None,
    complete_project=None,
    box_search_profiles=None, box_search_lease=None, cancellation=None,
) -> dict:
    """Run one typed session operation with dependencies supplied by the host."""
    from .. import evaluator, executor
    from ..indexer import ranking as indexer_ranking
    from ..profiler import search as profiling
    from . import _search_profile
    from . import _state as state
    from ._runtime import session_runtime_digest, session_runtime_identity

    if not isinstance(request, SessionRequest):
        raise TypeError("run_session requires a managed session request")
    root = request.session.resolve()
    if isinstance(request, (StartProjectSession, StartBenchmarkSession)):
        project = isinstance(request, StartProjectSession)
        if project and request.evaluation_config is not None and request.profiling is not None:
            raise ValueError("Use the managed service protocol's own profiler settings")
        if not project:
            for field in ("research_subagents", "candidate_subagents"):
                if type(getattr(request, field)) is not bool:
                    raise ValueError(f"Expected a boolean {field} setting")
            if request.research_subagents and not delegation_host_available(benchmark=True):
                raise ValueError("--research-subagents requires autonomous guidance, Trace, "
                                 "explicit host permission and isolation")
            if request.candidate_subagents:
                require_draft_host()
        static_check = configuration(
            request.candidate_static_check,
            request.static_check_timeout_seconds,
            pre_check=request.candidate_pre_check,
            multistage=request.multistage,
            l1_timeout=request.l1_probe_timeout_seconds,
        )
        static_settings = (
            {CONFIG: static_check, LEVEL_KEY: static_check["level"]}
            if static_check else {}
        )
        target_path = getattr(request, "candidate_target_path", None)
        if target_path is not None:
            from inferrsi.harness.executor._snapshot_git import _validate_single_file_name

            target_path = _validate_single_file_name(target_path)
        initialize = state.initialize
        if project and complete_project is not None:
            initialize = partial(complete_project, initialize=state.initialize)
        if request.l1_probe_manifest is not None:
            from . import _l1_manifest

            if static_settings.get(LEVEL_KEY) not in ("l1", "multistage"):
                raise ValueError(
                    "A device probe manifest requires --candidate-pre-check=l1 or --multistage"
                )
            if project:
                public_inputs = (request.repo.resolve(), request.protocol.resolve(),
                                 request.instructions.resolve())
            else:
                public_inputs = (task_source.resolve(),) if task_source else ()
            source_root = request.l1_probe_manifest.parent.resolve()
            manifest_path = source_root / request.l1_probe_manifest.name
            manifest = _l1_manifest.prepare(manifest_path, public_inputs)
            initialize = partial(_l1_manifest.freeze, manifest=manifest, source_root=source_root,
                                 initialize=initialize)
        from inferrsi.harness.executor import prepare_task_protocol
        from inferrsi.harness.executor.candidates import identity, retain, stage_frozen_inputs
        from inferrsi.harness.records.artifact_primitives import sha256

        budgets = (request.max_minutes, request.evaluation_timeout_seconds)
        if (type(request.rounds) is not int or request.rounds < 1
                or any(type(value) not in (int, float) or not 0 < value <= sys.float_info.max
                       for value in budgets)
                or not request.condition.strip() or not request.python.strip()):
            raise ValueError("A positive round/time budget and condition label are required")
        max_seconds = request.max_minutes * 60
        if max_seconds > sys.float_info.max:
            raise ValueError("The session time budget must be finite in seconds")
        if request.round_mode not in ("exact", "up_to") or request.knowledge not in ("on", "off"):
            raise ValueError("Choose a supported round mode and knowledge setting")
        direction = _frozen_direction_policy(request)
        comparison, lifetime, guard = resolve_project_start(request) if project else (
            "task_protocol", "task_protocol", None,
        )
        if project and request.exploratory_target and (
            lifetime != "task_protocol" or comparison != "reference_then_candidate"
            or request.decision != "point" or request.min_improvement_pct != 0
            or request.target_review is not None
        ):
            raise ValueError(
                "--exploratory-target requires sequential one-shot point evaluation, "
                "a zero minimum improvement, and no --target-review"
            )
        if root.exists():
            raise ValueError("Session directory must be new")
        if not isinstance(request.ranking_policy, (str, Mapping)):
            raise ValueError("Choose a ranking policy name or a candidate configuration")
        ranking_policy = ranking_policy_for(request.ranking_policy)
        # A candidate resumes from its frozen configuration rather than the registry.
        ranking_source = (
            {} if isinstance(request.ranking_policy, str)
            else {"ranking_policy_source": "configuration"}
        )
        from ..analyzer.analysis_policy import managed_analysis_policy

        if not isinstance(request.analysis_policy, (str, Mapping)):
            raise ValueError("Choose an analysis policy name or a candidate configuration")
        analysis_policy = managed_analysis_policy(request.analysis_policy)
        analysis_source = (
            {} if isinstance(request.analysis_policy, str)
            else {"analysis_policy_source": "configuration"}
        )
        reserve = (request.final_reserve_seconds if request.final_reserve_seconds is not None
                   else request.evaluation_timeout_seconds)
        if type(reserve) not in (int, float) or not 0 < reserve < max_seconds:
            raise ValueError("Reserve time for final within the total budget")
        evaluation_prefix = shlex.split(request.evaluation_prefix)
        if project and request.public_repo is not None:
            if request.knowledge != "on" or lifetime == "attempt" or external_knowledge:
                raise ValueError("--public-sources requires a one-shot project "
                                 "with --knowledge on "
                                 "and no other external channel")
        if external_knowledge and request.knowledge != "on":
            raise ValueError("External knowledge requires --knowledge on")
        if external_knowledge and lifetime == "attempt":
            raise ValueError("External round knowledge requires a one-shot campaign")
        if project:
            if request.evaluation_mode is not None:
                replacement = ("--comparison abba" if comparison == "abba"
                               else "--evaluation-config with an explicit reference_guard")
                detail = (" The unguarded compatibility path will be removed with this flag."
                          if comparison != "abba" and guard is None else "")
                warnings.warn(
                    f"--evaluation-mode {request.evaluation_mode} is deprecated. "
                    f"Use {replacement}.{detail}", DeprecationWarning, stacklevel=2,
                )
            if lifetime == "attempt":
                from inferrsi.harness.evaluator.project_objectives import review_service_targets
                from inferrsi.harness.executor import prepare_service
                from inferrsi.harness.manager._service_stages import validate_screening

                runtime_identity = session_runtime_digest()
                settings = prepare_service(
                    root, request, require_reference_guard=request.evaluation_mode is None,
                    validate_screening=validate_screening,
                    review_targets=partial(
                        review_service_targets, request.target_review, defer=request.multistage,
                        python=request.python, evaluation_prefix=evaluation_prefix,
                    ),
                )
                if (request.multistage and request.l1_probe_manifest
                        and settings["evaluation_settings"].get("verify_cold_operator")):
                    raise ValueError("Cold operator S2 runs inside commands.precheck")
                plan = {
                    "schema_version": service_io.ATTEMPT_PLAN_SCHEMA,
                    "runtime_identity": runtime_identity,
                    "condition": request.condition,
                    "round_limit": request.rounds,
                    "max_seconds": max_seconds,
                    "round_mode": request.round_mode,
                    "final_reserve_seconds": reserve,
                    "knowledge_allowed": request.knowledge == "on",
                    "ranking_policy": ranking_policy.configuration(),
                    **ranking_source,
                    "analysis_policy": analysis_policy.configuration(),
                    **analysis_source,
                    "evaluation_timeout_seconds": request.evaluation_timeout_seconds,
                    "evaluation_prefix": evaluation_prefix,
                    "python": request.python,
                    **service_io.attempt_execution_policy(
                        settings["evaluation_settings"].get("reference_guard")
                    ),
                    **({"allow_final_continuation": True} if request.allow_final_continuation
                       else {}),
                    **static_settings,
                    **settings,
                }
                result = initialize(root, plan)
                result["target_review"] = plan["target_review"]
                result["instructions"] = (
                    "Run session baseline before candidate search. Record the measured "
                    "bottleneck with session diagnose before knowledge or rounds. "
                    "Use session round for each "
                    + ("candidate snapshot; " if static_check else "committed candidate; ")
                    + "investigate INCONCLUSIVE results before explicit retry. "
                    "Finish with session final; final does not collect a profile."
                )
                return result
            from inferrsi.harness.executor import prepare_project

            repo = request.repo.resolve()
            if not repo.is_dir() or root.is_relative_to(repo):
                raise ValueError("Campaign output must be outside the editable project")
            from ..evaluator.project_objectives import review_one_shot_targets

            baseline = identity(repo, request.include)
            if not request.device_scope or not request.device_scope.strip():
                raise ValueError("--device-scope requires a device and topology description")
            specification = {key: getattr(request, key) for key in (
                "metric_key", "metric_unit", "quality_key", "quality_benchmark",
                "scope", "direction",
                "min_improvement_pct", "repetitions", "warmups", "decision",
                "require_explanation")}
            specification.update(measure_command=shlex.split(request.measure_command),
                                 quality_command=shlex.split(request.quality_command))
            if request.quality_order != "before_performance":
                specification["quality_order"] = request.quality_order
            if guard is not None:
                specification["cumulative_regression_limit"] = request.cumulative_regression_limit
            with stage_frozen_inputs(root) as frozen:
                settings = prepare_project(frozen, request.protocol.resolve(),
                                           request.instructions.resolve(), specification,
                                           reference_guard=guard)
                if request.exploratory_target:
                    settings["target_review"] = {
                        "status": "exploratory", "device_scope": request.device_scope,
                        "baseline_snapshot": baseline,
                    }
                else:
                    settings["target_review"] = review_one_shot_targets(
                        request.target_review, settings, baseline=baseline,
                        device_scope=request.device_scope, comparison=comparison,
                        python=request.python, evaluation_prefix=evaluation_prefix,
                    )
                if retain(repo, frozen / "baseline", request.include) != baseline:
                    raise ValueError("Reviewed baseline changed during campaign freeze")
                from ..evaluator.project_runtime import validate

                preview = {**settings, **static_settings, "comparison": {"protocol": comparison},
                           "round_limit": request.rounds, "round_mode": request.round_mode,
                           "max_seconds": max_seconds, "final_reserve_seconds": reserve,
                           "evaluation_timeout_seconds": request.evaluation_timeout_seconds}
                if guard is not None:
                    preview["comparison"]["reference_guard"] = guard
                validate(preview)
                if "validation_budget" in preview:
                    settings["validation_budget"] = preview["validation_budget"]
                settings["frozen_files"].update({
                    p.relative_to(frozen).as_posix(): sha256(p)
                    for p in (frozen / "baseline").rglob("*") if p.is_file()
                })
            candidate = {"task": "project:" + repo.name, "task_source": "project",
                         "candidate_kind": "directory", "candidate_name": "candidate",
                         "candidate_includes": request.include, "baseline_path": "frozen/baseline",
                         "working_candidate": str(repo),
                         "selection": (
                             # Paired mode ranks by the speedup its decision reads.
                             {"direction": "maximize", "initial_score": 1.0,
                              "metric": "paired_median_speedup"}
                             if request.decision == "paired" else
                             {"direction": request.direction, "initial_score": None,
                              "metric": request.metric_key})}
        else:
            if task_source is None:
                raise ValueError("A resolved task resource directory is required to start")
            settings = prepare_task_protocol(
                task_source, root / "frozen", shlex.split(request.evaluation_args),
                shared_resources=shared_resources,
            )
            manifest = root / "frozen/task.json"
            from ..executor.serving.packaged_runtime import resolve_round_execution

            settings.update(resolve_round_execution(
                json.loads(manifest.read_bytes()) if manifest.is_file() else {},
                box=request.box, async_overlap=request.async_overlap, box_zygote=request.box_zygote,
                settings=settings["evaluation_settings"], local_target=not evaluation_prefix,
            ))
            if (settings.get("round_execution", {}).get("async_overlap")
                    and static_check and static_check["level"] != "multistage"):
                raise ValueError("Use --async-overlap off for L0/L1 candidate pre-checks")
            (root / "work").mkdir()
            (root / "work/candidate.py").write_bytes((root / "frozen/baseline.py").read_bytes())
            candidate = {"task": request.task, "task_source": "benchmark", "candidate_kind": "file",
                         "candidate_name": "candidate.py", "baseline_path": "frozen/baseline.py",
                         "working_candidate": "work/candidate.py",
                         **({"candidate_target_path": target_path} if target_path else {}),
                         "selection": {"direction": "maximize", "initial_score": 1.0,
                                       "metric": "speedup"}}
        plan = {"schema_version": 4 if guard is not None else 2, "condition": request.condition,
                "round_limit": request.rounds, "max_seconds": max_seconds,
                "round_mode": request.round_mode, "final_reserve_seconds": reserve,
                "knowledge_allowed": request.knowledge == "on",
                "ranking_policy": ranking_policy.receipt(), **ranking_source,
                "analysis_policy": analysis_policy.receipt(), **analysis_source,
                "evaluation_timeout_seconds": request.evaluation_timeout_seconds,
                "evaluation_prefix": evaluation_prefix, "python": request.python,
                "runtime_identity": session_runtime_identity(), **candidate, **settings,
                **static_settings}
        plan.update(profiling.freeze(request.profiling))
        plan["comparison"] = {"protocol": comparison}
        if not project and request.research_subagents:
            plan["research_subagents"] = True
        if not project and request.candidate_subagents:
            plan["candidate_subagents"] = True
        if guard is not None:
            plan["comparison"]["reference_guard"] = guard
        elif project:
            plan["comparison"].update(decision=request.decision,
                                      require_explanation=request.require_explanation)
        plan["service_lifetime"] = {"scope": "task_protocol"}
        if project and request.allow_final_continuation:
            plan["allow_final_continuation"] = True
        if project and request.public_repo is not None:
            plan["public_repo"] = request.public_repo
        if direction is not None:
            plan[direction_policy.POLICY_KEY] = direction
        if external_knowledge:
            plan["external_knowledge"] = external_knowledge
            plan["external_knowledge_project"] = external_project
        if report_metadata is not None:
            plan["report_metadata"] = report_metadata
        result = initialize(root, plan)
        if guard is None and profiling.enabled(request.profiling) and result.get("session"):
            # Intake previews do not publish a session. Only the approved destination
            # can run a diagnostic, after the plan and baseline have been frozen.
            published = Path(result["session"])
            with state._locked(published):
                frozen, control = state._load(published)
                _search_profile.request(published, frozen, control, completed=0)
                result.update(state._ordinary_status(published, frozen, control))
        if project:
            result["target_review"] = plan["target_review"]
        result["instructions"] = (
            "Read the frozen TASK.md. Record the measured bottleneck with session "
            "diagnose first. When knowledge is permitted, use find with --session, "
            "then execute a selected hit's read_args to read and retain its body. "
            "Edit the returned working_candidate within its declared input scope. "
            "Before each session round, declare its hypothesis. "
            "Record other options you considered with --alternative and why you chose the "
            "submitted candidate with --selection-reason. "
            "Read the observation, keep failures and use feedback for the next change. "
            "Follow the frozen round policy, then run session final to retest independently. "
            "Report summary.json and its curve. Import actual usage exports when available."
        )
        if reason := plan.get("round_execution", {}).get("ineligible_reason"):
            result["instructions"] += f" Box will use cold evaluation ({reason})."
        if plan.get("round_execution", {}).get("async_overlap"):
            result["instructions"] += (
                " On submitted, use a separate draft for low-CPU work. Do not run additional "
                "device work. Run session wait --attempt ID --until settled in this session "
                "and check the selected parent before the next submission or final."
            )
        if guard is not None:
            result["instructions"] = "Run session baseline once. " + result["instructions"]
        if external_knowledge:
            result["instructions"] += (
                " Use the returned read_args for external hits. Cite the delivered "
                "item or read receipt with --knowledge-ref when submitting a candidate."
            )
        if direction is not None:
            result["instructions"] += (
                " A direction policy is frozen for this session. Rounds proceed as usual "
                "while its phase is armed. Once session status reports the policy active, "
                "each round must cite the current decision with --direction-receipt and "
                "declare the mechanism it implements with --mechanism-id; one decision "
                "admits one attempt. If the selected direction cannot be implemented, record "
                "the evidence with session exclude-mechanism using the same two flags."
            )
        return result

    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    if request.action == "profile" and "search_profiling" in plan:
        with state._locked(root):
            frozen, control = state._load(root)
            if frozen["runtime_identity"] != session_runtime_identity():
                raise ValueError("Use the frozen profiling runtime")
            return _search_profile.request(root, frozen, control, completed=request.round)
    if plan.get("task_source") != "benchmark" and (
            getattr(request, "mechanism_id", None) is not None
            or getattr(request, "direction_receipt", None) is not None):
        raise ValueError("Direction declarations apply to packaged benchmark rounds only")
    if service_io.is_service_record(plan) or service_io.is_service_record(manifest):
        if getattr(request, "confirm_domain_empty", False):
            raise ValueError("Service instance cleanup requires --cleanup-receipt")
        if isinstance(request, ScreenServiceCandidates):
            from ._service_search import screen_candidates

            return screen_candidates(
                root, request.candidates, ranking_policy_for=ranking_policy_for,
                profiles=box_search_profiles, lease=box_search_lease, cancellation=cancellation,
            )
        if request.action == "profile":
            try:
                return state.service_command(
                    root, request, ranking_policy_for=ranking_policy_for,
                )
            except (ValueError, OSError) as exc:
                message = "Campaign lock is busy" if isinstance(exc, BlockingIOError) else str(exc)
                return {
                    "exit_code": 2,
                    "round": request.round,
                    "profiling_error": {
                        "status": "failed", "stage": "campaign", "message": message,
                    },
                }
        if request.action == "knowledge-select":
            raise ValueError("Service instance evaluations require fingerprint-free captures")
        if request.action == "knowledge-read":
            raise ValueError("External round knowledge requires a benchmark or AB/BA campaign")
        if getattr(request, "mechanism_file", None) is not None:
            raise ValueError("Mechanism checks apply to AB/BA project campaign rounds only")
        if getattr(request, "alternative", None) is not None or getattr(
                request, "selection_reason", None) is not None:
            raise ValueError("Round decision declarations require a benchmark or AB/BA campaign")
        if (getattr(request, "knowledge_ref", None) is not None
                and request.action != "round"):
            raise ValueError("Round knowledge references require a benchmark or AB/BA campaign")
        result = state.service_command(root, request, ranking_policy_for=ranking_policy_for)
        if request.action == "round" and request.dispatch_id and request.defer_screening:
            return result
        if request.action in ("round", "recover"):
            return state.continue_static_round(
                root, result, cancel=getattr(request, "cancel_static_check", None),
            )
        return result
    benchmark_async = (plan.get("task_source") == "benchmark"
                       and plan.get("round_execution", {}).get("async_overlap") is True)
    benchmark_cleanup = (request.action == "recover" and plan.get("task_source") == "benchmark"
                         and plan.get("round_execution", {}).get("adapter") == "ascend_ttft"
                         and plan["round_execution"]["box"] != "off")
    if not benchmark_async and plan.get(LEVEL_KEY) == "multistage" and getattr(
        request, "async_round", False
    ):
        raise ValueError("--async requires a Box-enabled service_reuse round")
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        if getattr(request, "mechanism_file", None) is not None:
            raise ValueError("Mechanism checks apply to AB/BA project campaign rounds only")
        if request.action not in ("diagnose", "knowledge-read"):
            result = sequential.run_command(root, request, ranking_policy_for=ranking_policy_for)
            if request.action in ("round", "recover"):
                return state.continue_static_round(
                    root, result, cancel=getattr(request, "cancel_static_check", None),
                )
            return result
        if plan["runtime_identity"] != session_runtime_identity():
            raise ValueError("Optimization runtime changed, use its frozen runtime to resume")
        indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

        resolve_frozen_analysis_policy(plan, service_mode=False)
        if request.action == "diagnose":
            return state.record_diagnosis(
                root, request.bottleneck, request.evidence, request.step_results,
            )
        return state.read_external_context(
            root, external_provider, search_ref=request.search_ref, locator=request.locator,
            page=request.page, external_provider_for=external_provider_for,
        )
    if benchmark_async and request.action == "wait":
        from ._async_round import wait_service_round

        return wait_service_round(
            root, attempt_id=request.attempt, until=request.until, timeout=request.timeout,
        )
    if (
        isinstance(request, ScreenServiceCandidates)
        or request.action in ("baseline", "refresh-references", "resume", "profile", "wait")
        or (getattr(request, "async_round", False) and not benchmark_async)
        or getattr(request, "end_search", False)
        or getattr(request, "retry_of", None)
        or getattr(request, "repair_reason", None)
        or (getattr(request, "cleanup_receipt", None) and not benchmark_cleanup)
        or getattr(request, "repair_protocol", None)
    ):
        raise ValueError(
            "Service lifecycle/retry operations require a per-attempt service instance"
        )
    if plan["runtime_identity"] != session_runtime_identity():
        raise ValueError("Optimization runtime changed, use its frozen runtime to resume")
    indexer_ranking.resolve_frozen_ranking(
        plan, ranking_policy_for, read_only=request.action == "status",
    )
    from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

    resolve_frozen_analysis_policy(plan, service_mode=False)
    if request.action == "status":
        return state.status(root)
    if request.action == "exclude-mechanism":
        return state.exclude_mechanism(
            root, request.mechanism_id, request.direction_receipt, request.reason)
    if request.action == "diagnose":
        return state.record_diagnosis(root, request.bottleneck, request.evidence,
                                      request.step_results)
    if request.action == "knowledge-select":
        if knowledge_reader is None or assemble_text is None:
            raise ValueError("A pinned knowledge reader and text assembler are required")
        return state.capture_selection(
            root, knowledge_reader, assemble_text=assemble_text,
            reference=request.reference, revision=request.revision, layer=request.layer,
            max_bytes=request.max_bytes, context=request.context, finding=request.finding,
        )
    if request.action == "knowledge-read":
        return state.read_external_context(
            root, external_provider, search_ref=request.search_ref, locator=request.locator,
            page=request.page, external_provider_for=external_provider_for,
        )
    assess = partial(evaluator.assess_ordinary, assess_packaged=assess_packaged)
    if request.action == "recover":
        result = state.recover(
            root, assess, confirm_domain_empty=request.confirm_domain_empty,
            cancel_static_check=request.cancel_static_check,
            cleanup_receipt=getattr(request, "cleanup_receipt", None),
        )
        return state.continue_static_round(root, result, assess, cancel=request.cancel_static_check)
    final = request.action == "final"
    mechanism = None
    if not final and getattr(request, "mechanism_file", None) is not None:
        if plan.get("task_source") != "project":
            raise ValueError("Mechanism checks apply to project campaign rounds only")
        from inferrsi.harness.evaluator import CONFIDENCE, min_pairs, validate_mechanism

        mechanism = validate_mechanism(
            json.loads(Path(request.mechanism_file).read_text(encoding="utf-8")))
        settings = plan["evaluation_settings"]
        needed = min_pairs(1 - (1 - CONFIDENCE) / len(mechanism["expect"]))
        if settings.get("require_explanation") and needed > settings["repetitions"]:
            # Reject before execution so an uncheckable declaration spends no round.
            raise ValueError(
                f"{len(mechanism['expect'])} expectations need {needed} repetitions under "
                f"--require-explanation; the campaign froze {settings['repetitions']}. "
                "Declare fewer expectations")
    result = state.evaluate_round(
        root, candidate=None if final else request.candidate,
        hypothesis="Independent final of the selected candidate" if final else request.hypothesis,
        usage=request.usage_export, execute=executor.execute_ordinary, assess=assess, final=final,
        reason=getattr(request, "reason", None),
        strategy=getattr(request, "strategy", None),
        alternatives=getattr(request, "alternative", None),
        selection_reason=getattr(request, "selection_reason", None),
        knowledge_refs=getattr(request, "knowledge_ref", None),
        mechanism=mechanism,
        continue_after_final=getattr(request, "continue_after_final", None),
        continuation_reason=getattr(request, "continuation_reason", None),
        mechanism_id=getattr(request, "mechanism_id", None),
        direction_receipt=getattr(request, "direction_receipt", None),
    )
    return state.continue_static_round(root, result, assess) if not final else result
