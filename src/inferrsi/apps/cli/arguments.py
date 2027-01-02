"""The user configuration surface: argparse flags, plus the read-only YAML task file.

``task validate`` and ``task preview`` read a schema v1 task file (``task_input``).
Preview accepts the mapped plan/run flags as explicit overrides; only flags the caller
supplies reach its namespace, so a parser default never replaces a YAML value.

``plan`` and ``run`` keep their flag defaults and also accept ``--task``. Their value
options record each dest the caller supplied in the namespace tuple ``_supplied``, so
task mode passes only those flags as overrides. ``--baseline-command`` and
``--candidate-command`` are required without ``--task``; ``main`` enforces that, because
a complete task file may supply them instead.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from ... import __version__
from ...contracts import RunSpec
from ...harness.records import agent_trace
from ...knowledge.atomic.read_contract import DECISION_PURPOSES
from ...knowledge.atomic.source_catalog import (
    BACKENDS,
    KNOWLEDGE_REPOS,
    KNOWLEDGE_SCOPES,
    REPO_TYPES,
)
from .plugin import components_enabled
from .task_input import FIELDS as TASK_FIELDS

# Mirror benchmark.indexer_comparison.INDEXER_METRICS here so parser() stays free
# of Benchmark imports during ordinary project-optimization CLI execution.
_INDEXER_METRICS = (
    "delivery_rate",
    "hit_at_1",
    "hit_at_k",
    "mrr_at_k",
    "complete_delivery_rate",
)


DEFAULT_FIND_LIMIT = 5


def _add_find_limit(command, *, default=DEFAULT_FIND_LIMIT):
    command.add_argument("--limit", type=int, default=default,
                         help=f"Maximum number of Find hits (default: {DEFAULT_FIND_LIMIT})")


def _final_score(value: str) -> int | float:
    try:
        return int(value)
    except ValueError:
        score = float(value)
    if score.is_integer() and abs(score) >= 2**53:
        from decimal import Decimal

        # The finite float bounds the expanded integer to at most 309 digits.
        # Recover integral decimal/exponent spellings before they round to a weaker gate.
        exact = Decimal(value)
        if exact != exact.to_integral_value():
            raise argparse.ArgumentTypeError("Fractional final score exceeds float precision")
        return int(exact)
    return score


def _read_sources(parser: argparse.ArgumentParser) -> None:
    library = parser.add_mutually_exclusive_group()
    library.add_argument(
        "--skill-root", type=Path,
        help="Select a skills root; reading checkout skills requires PyYAML (a core dependency)",
    )
    library.add_argument(
        "--installed-library", action="store_true",
        help="Select the library bundled with this InferRSI installation",
    )
    parser.add_argument(
        "--store", type=Path,
        help="Open an existing store read-only; its database must already exist",
    )


def _fixed_attempt_args(
    parser: argparse.ArgumentParser, *, legacy_flag: str | None = None,
) -> None:
    source = parser
    if legacy_flag is not None:
        source = parser.add_mutually_exclusive_group(required=True)
        if legacy_flag == "--input":
            source.add_argument("--input", type=Path, help="Run or campaign directory")
        else:
            source.add_argument(legacy_flag)
    source.add_argument(
        "--record-ref", type=Path,
        help="JSON file containing a RecordRef",
    )
    parser.add_argument("--storage-config", type=Path, help="Trusted storage config JSON")
    parser.add_argument("--assessment-ref", type=Path, help="Optional AssessmentRef JSON")


SUPPLIED = "_supplied"


class _Supplied:
    """Store as usual and record the dest, telling an explicit flag from its default."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        supplied = getattr(namespace, SUPPLIED, ())
        if self.dest not in supplied:
            setattr(namespace, SUPPLIED, (*supplied, self.dest))


class _SuppliedStore(_Supplied, argparse._StoreAction):
    pass


class _SuppliedAppend(_Supplied, argparse._AppendAction):
    pass


def command_parser(root: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser:
    """Return a subcommand's parser, so its errors keep that command's usage line."""
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices[name]
    raise KeyError(name)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", default=".", help="Prepared target Git checkout")
    parser.add_argument("--repo-type", choices=REPO_TYPES, default="vllm_omni")
    parser.add_argument("--backend", choices=BACKENDS, default="cpu")
    parser.add_argument(
        "--device-ids", default="",
        help=(
            "Comma-separated caller-assigned device IDs; "
            "unsupported by MLX unified-memory discovery"
        ),
    )
    parser.add_argument(
        "--device-model",
        help="Expected CUDA device model or Apple Silicon chip (case-insensitive match)",
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Python used for target package inspection"
    )


def _search_arguments(commands) -> None:
    search = commands.add_parser("search", help="Bounded SpecRSI search and role training")
    actions = search.add_subparsers(dest="search_action", required=True)
    run = actions.add_parser("engine", help="Run a supplied packaged Engine protocol")
    run.add_argument("--session", type=Path, required=True)
    run.add_argument("--store", type=Path, required=True, help="Shared resource/holdout RunStore")
    run.add_argument("--campaign", required=True, help="Unique campaign ID in the shared store")
    run.add_argument("--task", required=True)
    run.add_argument(
        "--edit",
        nargs=4,
        action="append",
        required=True,
        metavar=("TOKEN", "FILE", "BEFORE", "AFTER"),
    )
    run.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Initial trainable finite-edit role snapshot with provenance",
    )
    run.add_argument("--domain", required=True, help="Caller-owned exclusive measurement domain")
    run.add_argument("--max-seconds", type=int, required=True)
    run.add_argument("--evaluation-seconds", type=int, required=True)
    run.add_argument("--final-reserve-seconds", type=int, required=True)
    run.add_argument("--search-seconds", type=int, required=True)
    run.add_argument("--preparation-seconds", type=int, required=True)
    run.add_argument("--draft-seconds", type=int, required=True)
    run.add_argument("--training-seconds", type=int, required=True)
    run.add_argument("--candidates", type=int, required=True)
    run.add_argument("--depth", type=int, required=True)
    run.add_argument("--attempts", type=int, required=True)
    run.add_argument("--steps", type=int, required=True)
    run.add_argument("--plans", type=int, required=True)
    run.add_argument("--targets", type=int, required=True)
    run.add_argument("--groups", type=int, required=True, help="Independent searches per round")
    run.add_argument("--rounds", type=int, required=True)
    run.add_argument("--learning-rate", type=float, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--mode", choices=("reset", "carry"), default="reset")
    run.add_argument("--final-scope", required=True)
    run.add_argument("--minimum-final-score", type=_final_score, required=True)
    run.add_argument("--python", default=sys.executable)
    run.add_argument("arguments", nargs="*", help="Task protocol arguments after --")
    for action in ("status", "export"):
        read = actions.add_parser(action)
        read.add_argument("--session", type=Path, required=True)
        if action == "export":
            read.add_argument("--output", type=Path, required=True)


def _profiling(parser):
    from ...harness.profiler.search import MODES

    parser.add_argument("--profiling", choices=MODES,
                        help="Separate retained-source diagnostics before proposals. "
                             "Default auto for --focus inferrsi, opt-in for command projects.")


def _benchmark_execution(parser):
    parser.add_argument("--box", choices=("auto", "on", "off"),
                        help="Search only. Use task defaults unless overridden. "
                             "Require a Box adapter (on), prefer it (auto), or disable it.")
    parser.add_argument("--box-zygote", choices=("auto", "on", "off"),
                        help="Use managed Ascend preloading where supported (auto), "
                             "require it (on), or skip it (off).")
    parser.add_argument("--async-overlap", choices=("on", "off"),
                        help="Return a sealed submission for background assessment. "
                             "Wait for settlement before submitting another candidate.")


def _optimization_start(start, *, project):
    start.set_defaults(session_action="start", project_task=project)
    _profiling(start)
    if project:
        start.add_argument("--comparison", choices=("reference_then_candidate", "abba"),
                           help="Sequential reference then candidate (default), or paired AB/BA")
        start.add_argument("--evaluation-mode", choices=("abba", "service_reuse"),
                           help="[DEPRECATED] Use --comparison abba or --evaluation-config")
        start.add_argument("--evaluation-config", type=Path,
                           help="Evaluation with a per-attempt service instance using a JSON "
                                "protocol for the sequential comparison. A retry in the same "
                                "round starts a new attempt.")
        start.add_argument("--reference-guard", type=Path,
                           help="Reference freshness JSON policy for sequential one-shot "
                                "command evaluation")
        start.add_argument("--cumulative-regression-limit", type=float, default=0.0,
                           help="Maximum cumulative regression percent for sequential commands")
        start.add_argument("--intake", type=Path,
                           help="intake/v1 record; the campaign refuses to start until it is "
                                "complete for the performance task")
        start.add_argument("--prepare-intake", action="store_true",
                           help="Present the executable plan for approval without starting")
        start.add_argument("--ci-policy", type=Path, help="Trusted CI launch policy JSON")
        start.add_argument("--ci-rule", help="Rule ID in the CI launch policy")
        start.add_argument("--ask-box", action="store_true",
                           help="Request a Box choice card during managed intake preparation")
        start.add_argument("--box-profile", type=Path,
                           help="Optional registered profile for formal Box rounds")
        start.add_argument("--repo", type=Path, required=True)
        start.add_argument("--public-sources", action="store_true",
                           help="Allow the assistant to choose one approved public source")
        start.add_argument("--include", action="append", required=True,
                           help="Project-relative input file/directory; repeat for dependencies")
        start.add_argument("--protocol", type=Path, required=True)
        start.add_argument("--instructions", type=Path, required=True)
        start.add_argument("--target-review", type=Path,
                           help="JSON evidence for baseline noise and attainable gains")
        start.add_argument("--exploratory-target", action="store_true",
                           help="One-shot search for a positive gain without a calibrated target")
        for name in ("measure-command", "quality-command", "metric-key", "metric-unit",
                     "quality-key", "scope"):
            start.add_argument("--" + name)
        start.add_argument("--device-scope", help="One-shot calibration device model and topology")
        start.add_argument("--quality-benchmark",
                           help="Dataset identity (including version/split) reported "
                                "by the quality script")
        start.add_argument("--quality-order", choices=("before_performance", "after_performance"),
                           default="before_performance",
                           help="One-shot projects: check quality after sampling each side "
                                "in sequential mode, or only after a performance pass in AB/BA")
        start.add_argument("--direction", choices=("minimize", "maximize"))
        start.add_argument("--min-improvement-pct", type=float)
        start.add_argument("--repetitions", type=int)
        start.add_argument("--warmups", type=int)
        start.add_argument("--decision", choices=("point", "paired"), default="point",
                           help="point: independent medians (default); paired: the paired "
                                "interval must clear the gate (>= 6 repetitions) and "
                                "candidates are ranked by median paired speedup; "
                                "within-noise rounds are INCONCLUSIVE")
        start.add_argument("--require-explanation", action="store_true",
                           help="Adopt a candidate only when its declared mechanism is "
                                "confirmed by measured breakdown/counters")
        start.add_argument("--round-mode", choices=("exact", "up_to"), default="up_to")
        start.add_argument(
            "--allow-final-continuation", action="store_true",
            help="Allow one explicit continuation after a failed up-to-budget project final",
        )
    else:
        start.add_argument("task")
        _benchmark_execution(start)
        start.add_argument("--evaluation-args", required=True)
        start.add_argument(
            "--candidate-target-path",
            help="Logical target relative path for single-file candidate pre-check routing",
        )
        start.add_argument("--round-mode", choices=("exact", "up_to"), default="exact",
                           help="up_to lets final run before the round budget with an explicit "
                                "stop reason; --direction-policy requires it")
        start.add_argument("--direction-policy", type=Path, metavar="JSON",
                           help="Freeze a direction-selection policy for this session: "
                                "declared mechanisms, plateau rule and attempt cap")
    start.add_argument("--session", "--directory", dest="session", type=Path, required=True)
    start.add_argument("--rounds", type=int, required=True)
    start.add_argument("--max-minutes", type=float, required=True)
    start.add_argument("--evaluation-timeout-seconds", type=float, required=True)
    screening = start.add_mutually_exclusive_group()
    screening.add_argument("--multistage", action="store_true",
                           help="Use multistage rounds for this session (S0–S4 for services)")
    screening.add_argument("--candidate-pre-check", choices=("l0", "l1"),
                           help="Choose static or legacy runtime candidate screening")
    start.add_argument("--l1-probe-timeout-seconds", type=float,
                       help="L1 or --multistage S2 probe budget per candidate (default 120s)")
    start.add_argument("--l1-probe-manifest", type=Path, metavar="PATH",
                       help="Freeze a private device probe manifest for l1 or --multistage")
    start.add_argument("--candidate-static-check", action=argparse.BooleanOptionalAction,
                       default=False,
                       help="Check retained candidate snapshots before runtime evaluation")
    start.add_argument("--static-check-timeout-seconds", type=float,
                       help="Static check wall-clock budget per candidate (default 60)")
    start.add_argument("--final-reserve-seconds", type=float)
    start.add_argument("--condition", default="current-agent" if project else None,
                       required=not project)
    start.add_argument("--knowledge", choices=("on", "off"), default="on")
    from ...knowledge.atomic.ranking_policy import MANAGED_RANKING_POLICIES

    ranking = start.add_mutually_exclusive_group()
    ranking.add_argument("--ranking-policy", choices=tuple(MANAGED_RANKING_POLICIES),
                         default="default",
                         help="Freeze a registered Knowledge ranking rule for this session")
    ranking.add_argument("--ranking-policy-file", type=Path,
                         help="Freeze a candidate ranking configuration (JSON id, version, "
                              "weights) for this session")
    analysis = start.add_mutually_exclusive_group()
    analysis.add_argument("--analysis-policy", choices=("default",),
                          default="default",
                          help="Freeze a registered Analyzer ranking rule for this session")
    analysis.add_argument("--analysis-policy-file", type=Path,
                          help="Freeze a candidate Analyzer ranking configuration (JSON id, "
                               "version, weights) for this session")
    from ..integrations.cannbot import CHANNEL_NAME
    from ..integrations.cannbot.project import PLATFORMS

    start.add_argument(
        "--external-source", choices=(CHANNEL_NAME, "mindie-agent"),
        type=lambda name: CHANNEL_NAME if name == "cannbot" else name,
        help="Freeze one approved source for the session (cannbot aliases cannbot-knowledge)",
    )
    start.add_argument("--cannbot-platform", choices=PLATFORMS,
                       help="Opt into CANNBot retrieval on the declared Ascend platform")
    start.add_argument("--evaluation-prefix", default="", help="Quoted allocator argv prefix")
    start.add_argument("--python", default=sys.executable)


def _direction_arguments(add, *, required=False):
    add("--mechanism-id", metavar="ID", required=required,
        help="The mechanism selected by the current direction policy")
    add("--direction-receipt", metavar="ID", required=required,
        help="Cite the current decision from session status")


def _candidate_arguments(add):
    add("--candidate", type=Path, required=True)
    add("--hypothesis", required=True)
    add("--strategy", help="Agent-declared optimization strategy")
    add("--alternative", action="append",
        help="Another option considered for this round (repeatable, "
             "benchmark or AB/BA campaign)")
    add("--selection-reason",
        help="Why this candidate was chosen to try (benchmark or AB/BA)")
    add(
        "--knowledge-ref", action="append", metavar="RECEIPT",
        help="Cite a delivered receipt for this round (repeatable). A one-shot "
             "benchmark or AB/BA round accepts a path, path#item-ref or CANNBot "
             "read receipt. A round with a per-attempt service instance accepts only "
             "a local Read receipt from this session and the current reference epoch")
    add(
        "--no-knowledge-ref", dest="knowledge_abstain", action="store_true",
        help="Declare that no delivered receipt was selected for this round. "
             "Records an explicit abstention; omit both flags to leave selection unknown")
    add("--mechanism-file", type=Path,
        help="JSON mechanism with expected region/counter directions")
    add("--usage-export", type=Path)


def _retry_arguments(add):
    add("--retry-of", help="Explicitly rerun this failed attempt in full")
    add("--repair-protocol", type=Path,
        help="Retain repaired execution scripts for an explicit full retry")
    add("--repair-reason", help="Investigation and repair before a new attempt")


def _cleanup_argument(add):
    add("--cleanup-receipt", type=Path,
        help="Investigation receipt proving interrupted resources were cleaned")


def _optimization_actions(stages, *, project=False, historical=False, typed_start=False):
    start = stages.add_parser("start", help="Freeze explicit task conditions and search budget")
    if typed_start:
        sources = start.add_subparsers(dest="session_source", required=True)
        _optimization_start(sources.add_parser("project"), project=True)
        benchmark = sources.add_parser("benchmark")
        _optimization_start(benchmark, project=False)
        benchmark.add_argument(
            "--research-subagents", action="store_true",
            help="Freeze permission for isolated read-only research in an autonomous benchmark. "
                 "Requires separate host authorization and isolation. No automatic dispatch.",
        )
        benchmark.add_argument(
            "--candidate-subagents", action="store_true",
            help="Allow isolated candidate drafts. Requires host-enforced write isolation "
                 "and owner review. Does not grant research or submit permission.",
        )
    else:
        _optimization_start(start, project=project)
    actions = ("status", "diagnose", "round", "final", "recover")
    if not typed_start:
        actions += ("knowledge-read",)
    if not historical:
        actions += ("exclude-mechanism",)
    if historical:
        actions += ("knowledge",)
    if project:
        actions += (
            "baseline", "refresh-references", "resume", "profile", "screen-candidates", "wait",
        )
    for name in actions:
        if name == "round" and agent_trace.enabled():
            stage = stages.add_parser(name, description=(
                "Before blocking, consider independent work on earlier evidence or an "
                "isolated draft. Keep the submitted files fixed. Observe all task restrictions."
            ))
        else:
            stage = stages.add_parser(name)
        stage.set_defaults(session_action=name)
        stage.add_argument("--session", "--directory", dest="session", type=Path, required=True)
        if name == "status":
            if agent_trace.enabled():
                stage.add_argument("--attempt", help="Bind optional progress hints to this attempt")
            stage.add_argument("--round-receipt", type=int, metavar="N",
                               help="Read the verified submission receipt for completed round N")
        if name == "profile":
            stage.add_argument("--round", type=int, required=True,
                               help="Profile a settled service round or request a retained-source "
                                    "diagnostic after N settled rounds (0 for the baseline)")
        if name == "diagnose":
            stage.add_argument("--bottleneck", required=True)
            stage.add_argument("--evidence", type=Path, required=True,
                               help="UTF-8 profile or measurement summary from this workload")
            stage.add_argument("--step-results", type=Path, metavar="JSON",
                               help="Save seven step results for each round using this diagnosis")
        if name == "screen-candidates":
            stage.add_argument("--candidate", dest="candidates", type=Path, action="append",
                               required=True, help="Committed checkout to screen (repeatable)")
            stage.add_argument(
                "--box-profile", dest="box_profiles", type=Path, action="append",
                help="JSON file describing an enrolled BoxSearchProfile (repeatable)",
            )
            stage.add_argument(
                "--box-lease-dir", type=Path,
                help="Shared host-local Box locks, including every frozen PD device "
                     "(must match INFERRSI_BOX_LEASE_DIR when set)",
            )
        if name in ("round", "exclude-mechanism") and not (historical and project):
            _direction_arguments(stage.add_argument, required=name == "exclude-mechanism")
        if name == "exclude-mechanism":
            stage.add_argument("--reason", required=True,
                               help="Evidence that the direction is infeasible; the policy "
                                    "reselects without spending an attempt")
        if name == "round":
            _candidate_arguments(stage.add_argument)
            if project:
                stage.add_argument("--continue-after-final", metavar="ATTEMPT_ID",
                                   help="Reopen a project campaign after this failed final")
                stage.add_argument("--continuation-reason",
                                   help="Why search should continue after the failed final")
                stage.add_argument(
                    "--async", dest="async_round", action="store_true",
                    help="Submit an async benchmark or formal Box round. Multistage waits for "
                         "S0–S3 before returning an S4 submission receipt.",
                )
        if name == "wait":
            stage.add_argument(
                "--until", choices=("measured", "settled"), default="settled",
                help="Wait target: non-authoritative measured hint or authoritative settled result",
            )
            stage.add_argument(
                "--attempt", metavar="ATTEMPT_ID",
                help="Bind wait to this exact attempt_id (defaults to current pending/latest)",
            )
            stage.add_argument(
                "--timeout", type=float, default=None,
                help="Optional wait timeout in seconds (returns exit code 124 on timeout)",
            )
        if name == "final":
            if project:
                stage.add_argument("--end-search", action="store_true",
                                   help="Close a blocked or unqualified sequential search "
                                        "as INCONCLUSIVE")
                stage.add_argument(
                    "--retry-of", help="Explicitly rerun this failed attempt in full"
                )
                stage.add_argument(
                    "--repair-reason", help="Investigation and repair before a new attempt"
                )
            stage.add_argument("--reason", help="Why the caller stopped an up-to-budget search")
        if name == "recover":
            stage.add_argument("--cancel-static-check", metavar="REASON",
                               help="End a waiting static check and discard that submission")
            stage.add_argument(
                "--confirm-domain-empty", action="store_true",
                help="Attest that the interrupted optimization attempt has no live processes",
            )
        if name == "final":
            stage.add_argument("--usage-export", type=Path)
        if project and name in ("round", "baseline", "refresh-references"):
            _retry_arguments(stage.add_argument)
        if name == "refresh-references":
            target = stage.add_mutually_exclusive_group(required=True)
            target.add_argument("--conditions", type=Path)
            target.add_argument("--next-stage", action="store_true")
            target.add_argument("--stage-config", type=Path)
            target.add_argument("--drift", action="store_true",
                                help="Renew stale references without changing conditions")
            stage.add_argument("--target-review", type=Path,
                               help="Calibration for the new conditions")
            stage.add_argument("--reason", required=True)
        if name == "resume":
            stage.add_argument("--reason", required=True)
        if project and name in ("recover", "resume", "round", "baseline", "refresh-references"):
            _cleanup_argument(stage.add_argument)
        if name == "knowledge-read":
            stage.add_argument("--search-ref", required=True, help="Recorded CANNBot search path")
            stage.add_argument("--locator", required=True)
            stage.add_argument("--page", type=int, default=1)
        if name == "knowledge":
            stage.add_argument("--query", required=True)
            if not project:
                stage.add_argument("--scenario", help="Filter package records by workload scenario")
            stage.add_argument(
                "--relevance-method", metavar="find-lexical-v1",
                help="Find is the default and only ranking method",
            )
            stage.add_argument("--context-bytes", type=int, required=True)
            stage.add_argument("--limit", type=int, default=5)


def _task_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the plan/run flags mapped to task fields, recording only explicit values."""
    types = {"count": int, "minutes": float, "percent": float}
    for field in TASK_FIELDS:
        if field.flag is None:
            continue
        options = {"dest": field.dest, "default": argparse.SUPPRESS,
                   "help": (field.help + "; " if field.help else "") + f"overrides {field.path}"}
        if field.acceptance:
            options["help"] = f"must equal {field.path} in the task file"
        if field.choices:
            options["choices"] = field.choices
        if field.kind in types:
            options["type"] = types[field.kind]
        if field.kind == "keys":
            options.update(action="append", metavar="DOTTED_KEY")
        parser.add_argument(field.flag, **options)


def _historical_model_dimensions(command):
    for dimension in ("framework", "task", "modality", "mechanism"):
        command.add_argument(f"--{dimension}", action="append", default=[],
                             help=f"Additional model research {dimension} (repeatable)")
    command.add_argument("--target-backend", help="Caller-declared research target backend")
    command.add_argument("--target-device", help="Caller-declared research target device")
    command.add_argument("--target-memory-gib", type=float, help="Caller-declared memory in GiB")


def _checkout_argument(command):
    command.add_argument("--checkout", type=Path, metavar="DIR",
                         help="Use local InferRSI source records for a standalone decision")


def _decision_arguments(command, *, catalog=False):
    _checkout_argument(command)
    command.add_argument(
        "--purpose",
        choices=DECISION_PURPOSES,
        help="Request only Record decisions for this intended use",
    )
    command.add_argument("--conditions", type=Path, help="Known/unknown conditions JSON"
                         if catalog else "JSON file of target facts for --purpose")


def _catalog_filters(command):
    command.add_argument("--repo-type", choices=KNOWLEDGE_REPOS)
    command.add_argument("--tier", choices=KNOWLEDGE_SCOPES)
    command.add_argument("--backend", choices=BACKENDS)
    command.add_argument("--scenario")


def _evidence_actions(actions, *, legacy_capture=False):
    create = actions.add_parser("init", help="Create a manual evidence manifest")
    create.add_argument("--directory", type=Path, required=True)
    create.add_argument("--id", required=True)
    create.add_argument("--target-pct", type=float)
    create.add_argument("--profile-first", action="store_true",
                        help="Lead the review with acceptance criteria and profile evidence")
    create.add_argument("--backend", choices=BACKENDS,
                        help="Target backend for campaign knowledge discovery")
    create.add_argument("--noise-pct", type=float)
    create.add_argument("--synthetic", action="store_true")
    profiler = actions.add_parser("attach-profile", help="Attach a reviewed Chrome trace")
    profiler.add_argument("--directory", type=Path, required=True)
    profiler.add_argument("--id", required=True)
    profiler.add_argument("--source", required=True, help="Campaign-relative profiles/*.json[.gz]")
    profiler.add_argument("--review", type=Path, required=True, help="Timing scope and conclusions")
    assemble = actions.add_parser(
        "assemble-trace",
        help="Insert an explicitly reviewed context file into a trace template",
    )
    assemble.add_argument("--directory", type=Path, required=True)
    assemble.add_argument("--template", type=Path, required=True)
    assemble.add_argument("--context-file", type=Path, required=True)
    assemble.add_argument("--output", required=True, help="New JSON filename in the campaign root")
    mindie = actions.add_parser(
        "import-mindie", help="Keep supplied MindIE query/explain evidence for a reviewed trace",
    )
    mindie.add_argument("--directory", type=Path, required=True)
    mindie.add_argument("--id", required=True, help="New local read id; never overwritten")
    for name in ("query-input", "query-result", "explain-input", "explain-result"):
        mindie.add_argument("--" + name, type=Path, required=True)
    mindie.add_argument("--query-exit-code", type=int, required=True)
    mindie.add_argument("--explain-exit-code", type=int, required=True)
    record = actions.add_parser("record", help="Associate a candidate with one run")
    record.add_argument("--directory", type=Path, required=True)
    record.add_argument("--candidate", required=True)
    record.add_argument("--run-id", required=True)
    record.add_argument("--round", type=int, required=True)
    record.add_argument("--title", required=True)
    record.add_argument("--details-json", type=Path,
                        help="JSON file describing the optimization and code locations")
    record.add_argument("--agent-trace", help="Existing campaign-relative JSONL trace")
    record.add_argument("--profile", help="Existing campaign-relative profile artifact")
    record.add_argument("--optimization-trace",
                        help="Caller-reviewed campaign-relative optimization trace JSON")
    if legacy_capture:
        capture = actions.add_parser(
            "capture-context",
            help="Archive explicit IDs or a filtered inventory in a manual campaign",
        )
        capture.add_argument("--directory", type=Path, required=True)
        capture.add_argument("--id", required=True, help="New context id, e.g. r1-diagnosis")
        capture.add_argument(
            "--relevance", help="Select optional attachments within explicit --id-ref",
        )
        capture.add_argument("--relevance-method", metavar="find-lexical-v1",
                             help="Attachment ranking method (default: find-lexical-v1)")
        capture.add_argument("query", nargs="?", default="")
        capture.add_argument("--id-ref", action="append", dest="ids", metavar="ID",
                             help="Exact knowledge identity to include (repeatable)")
        capture.add_argument("--revision", action="append", metavar="ID=REV",
                             help="Require this revision of an explicit --id-ref (repeatable)")
        capture.add_argument("--kind", choices=("skill", "knowledge", "case"))
        capture.add_argument("--repo-type", dest="knowledge_repo", choices=KNOWLEDGE_REPOS)
        capture.add_argument("--tier", choices=KNOWLEDGE_SCOPES)
        capture.add_argument("--backend", choices=BACKENDS)
        capture.add_argument("--scenario")
        capture.add_argument("--limit", type=int, default=5)
        capture.add_argument("--context-bytes", type=int, default=65536)
        _read_sources(capture)
    search = actions.add_parser(
        "import-search", help="Import the observed knowledge searches for one campaign round"
    )
    search.add_argument("--directory", type=Path, required=True)
    search.add_argument("--round", type=int, required=True)
    search.add_argument("--trace", type=Path, help="Caller-selected Codex Desktop rollout JSONL")
    search.add_argument("--lines", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Inclusive, one-based round boundaries in that rollout")
    search.add_argument("--knowledge-root", type=Path, help="Absolute corpus path in the rollout")
    search.add_argument("--context-id", action="append", default=[], help="Capture in this round")
    search.add_argument("--archive-review", type=Path, metavar="FILE",
                        help="Build a round archive from reviewed passage and decision references")
    search.add_argument("--stage", help="Retrieval stage if known, e.g. diagnosis")
    search.add_argument("--used", action="append", nargs=2, metavar=("REF", "DECISION_LINE"),
                        default=[], help="Reviewed material use in a cited assistant message")
    search.add_argument("--rejected", action="append", nargs=2, metavar=("REF", "DECISION_LINE"),
                        default=[], help="Reviewed rejection in a cited assistant message")
    search.add_argument("--complete", action="store_true",
                        help="Caller confirms coverage of all in-scope retrievals in this round")
    log = actions.add_parser(
        "log", help="Record a new version of the campaign optimization log"
    )
    log.add_argument("--directory", type=Path, required=True)
    log.add_argument("--file", type=Path, required=True, help="Optimization log JSON")
    decision = actions.add_parser("decide", help="Record one round decision")
    decision.add_argument("--directory", type=Path, required=True)
    decision.add_argument("--candidate", required=True)
    decision.add_argument("--round", type=int, required=True)
    decision.add_argument("--outcome", required=True,
                          choices=("adopted", "rejected", "rolled_back", "no_gain", "noise"))

_CAMPAIGN_REPLACEMENTS = {
    "start": "session start project",
    "capture-context": (
        "knowledge read --archive DIR --capture-id ID --id REF\n"
        "With installed Knowledge, add --skill-root PATH or --store PATH to capture a local source."
    ),
    "knowledge-read": "read --session DIR --search-ref REF --locator LOCATOR [--page N]",
    "knowledge": "find QUERY --session DIR",
    **{action: f"session {action}" for action in (
        "status", "diagnose", "round", "final", "recover", "baseline",
        "refresh-references", "resume", "profile",
    )},
    **{action: f"evidence {action}" for action in (
        "init", "record", "decide", "attach-profile", "import-mindie", "import-search",
        "assemble-trace", "log",
    )},
}


class _LiveParser(argparse.ArgumentParser):
    """Reject the retired entry before argument validation and invocation."""

    def __init__(self, *, entry_protocol: str | None, **kwargs):
        super().__init__(**kwargs)
        self.entry_protocol = entry_protocol

    def parse_known_args(self, args=None, namespace=None):
        words = sys.argv[1:] if args is None else list(args)
        if words and words[0] == "campaign":
            action = words[1] if len(words) > 1 and not words[1].startswith("-") else ""
            replacement = _CAMPAIGN_REPLACEMENTS.get(
                action, "session --help or inferrsi evidence --help",
            )
            old = f"campaign {action}" if action else "campaign"
            self.error(f"{old} has retired. Use inferrsi {replacement}")
        marker = Path(__file__).parents[2] / "_entry_protocol.txt"
        if marker.is_file() and self.entry_protocol != marker.read_text(encoding="utf-8").strip():
            self.error(
                "DSH plugin/runtime version mismatch. "
                "Reinstall the DSH plugin with its bundled runtime."
            )
        return super().parse_known_args(words, namespace)


class _SelectiveParser(_LiveParser):
    """Build complete root usage only when a selective entry reports an error."""

    def error(self, message):
        complete = parser(entry_protocol=self.entry_protocol)
        complete.prog = self.prog
        complete.error(message)


def _parser_root(*, parser_class=argparse.ArgumentParser, historical=False,
                 entry_protocol: str | None = None, selective=False):
    default_live = not historical and parser_class is argparse.ArgumentParser
    description = "CLI-first reproducible experiments and tuning knowledge"
    if default_live:
        live_parser = _SelectiveParser if selective else _LiveParser
        root = live_parser(
            entry_protocol=entry_protocol,
            description=description,
            epilog=(
                "Browse or search with 'knowledge find'. Open a hit or a Task with "
                "'knowledge read'. Search and single reads also accept 'find' and 'read'."
            ),
        )
    else:
        root = parser_class(description=description)
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True, parser_class=parser_class)
    return root, commands


def _read_parser(*, entry_protocol: str | None = None) -> argparse.ArgumentParser:
    """Build fresh Read arguments while retaining the live entry protocol checks."""
    root, commands = _parser_root(entry_protocol=entry_protocol, selective=True)
    _read_arguments(commands)
    return root


def _session_parser(*, entry_protocol: str | None = None) -> argparse.ArgumentParser:
    """Build fresh Session arguments while retaining the live entry protocol checks."""
    root, commands = _parser_root(entry_protocol=entry_protocol, selective=True)
    _session_arguments(commands)
    return root


def _trace_arguments(commands) -> None:
    trace = commands.add_parser(
        "trace", help="Inspect a RecordRef or trace managed session work",
        description="Record decisions, work and outcomes in an existing managed session. "
                    "Automatic observation requires INFERRSI_AGENT_GUIDANCE=1 and "
                    "INFERRSI_AGENT_TRACE=1. Set "
                    "INFERRSI_TRACE_WORK_ID to link calls to a work item. "
                    "Use --record-ref with --storage-config to inspect a fixed attempt.",
    )
    _fixed_attempt_args(trace)
    actions = trace.add_subparsers(dest="trace_action")
    descriptions = {
        "decision": "Record how to handle a work item and why",
        "span_start": "Start a work, wait or control span with a unique span ID",
        "span_end": "Close a span using its original IDs and recheck an opted-in evaluation",
        "artifact": "Record whether the work item's output was used",
    }
    for event_type, fields in agent_trace.MANUAL_FIELDS.items():
        action = actions.add_parser(
            event_type.replace("_", "-"), help=descriptions[event_type],
            description="Record a single observation. "
                        "Use non-sensitive IDs and reason codes (letter first, then letters, "
                        "digits, '-' or '_', up to 48 characters).",
        )
        action.add_argument("--session", type=Path, required=True)
        action.add_argument("--attempt", help="Optional exact attempt ID for this work")
        for field, choices in fields.items():
            action.add_argument(
                "--" + field.replace("_", "-"), choices=choices, required=field != "kind",
                default="work" if field == "kind" else None,
            )
    report = actions.add_parser("report", help="Summarize recorded session work without writing")
    report.add_argument("--session", type=Path, required=True)


def _trace_parser(*, entry_protocol: str | None = None) -> argparse.ArgumentParser:
    root, commands = _parser_root(entry_protocol=entry_protocol, selective=True)
    _trace_arguments(commands)
    return root


class _CandidateOption(argparse.Action):
    """Keep each group of round options with the candidate that introduced it."""

    def __init__(self, *args, repeat, **kwargs):
        super().__init__(*args, **kwargs)
        self.repeat = repeat

    def __call__(self, parser, namespace, values, option_string=None):
        if self.dest == "candidate":
            if namespace.candidates is None:
                namespace.candidates = []
            namespace.candidates.append({})
        elif not namespace.candidates:
            parser.error(f"{option_string} must follow --candidate")
        current = namespace.candidates[-1]
        if self.repeat:
            current.setdefault(self.dest, []).append(values)
        else:
            current[self.dest] = values


def _pool_search_arguments(command):
    command.add_argument("--slot", nargs=3, action="append", metavar=("NAME", "SESSION", "DEVICES"),
                         help="Bind a session and comma-separated device group at initialization")
    command.add_argument("--lease-dir", type=Path, help="Shared host device lease directory")
    command.add_argument("--calibration-limit", nargs=3, action="append",
                         metavar=("METRIC", "BIAS", "INTERFERENCE"),
                         help="Task limits for each ranking metric (repeatable)")
    command.add_argument("--finish", action="store_true",
                         help="Drain all rounds and run Final on the search winner")
    command.set_defaults(candidates=None)

    def add(flag, *, action=None, **options):
        options.pop("required", None)
        command.add_argument(flag, action=_CandidateOption, repeat=action == "append",
                             default=argparse.SUPPRESS, **options)

    _candidate_arguments(add)
    _direction_arguments(add)
    _retry_arguments(add)
    _cleanup_argument(add)
    add("--operation-id", help="Reuse this candidate's operation ID on replay")


def _stream_pool_parser(
    *, entry_protocol: str | None = None, action: str | None = None
) -> argparse.ArgumentParser:
    """Keep the original fixture grammar separate from named operations."""
    root, commands = _parser_root(entry_protocol=entry_protocol)
    if action in ("collect", "archive", "search", "status"):
        pool = commands.add_parser("stream-pool", allow_abbrev=False)
        actions = pool.add_subparsers(dest="pool_action", required=True)
        if action in ("search", "status"):
            command = actions.add_parser(action, allow_abbrev=False)
            command.add_argument("--pool-root", type=Path, help="Override INFERRSI_POOL_ROOT")
            if action == "search":
                command.description = ("Submit one or more --candidate DIR --hypothesis TEXT "
                                       "groups to a paired search.")
                _pool_search_arguments(command)
            return root
        if action == "archive":
            command = actions.add_parser(
                "archive", allow_abbrev=False,
                description="Index a v1 report or replay synthetic MAP-Elites events offline.",
            )
            inputs = command.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--report", type=Path, help="Historical v1 JSON (index only)")
            inputs.add_argument("--synthetic", type=Path, help="Synthetic Benchmark replay log")
            return root
        command = actions.add_parser(
            "collect", allow_abbrev=False,
            description="Read quiescent single-stage service sessions and print a v1 JSON index.",
        )
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--session", type=Path, action="append", help="Audit root (repeatable)")
        inputs.add_argument("--request", type=Path, help="JSON batch of bound attempt requests")
        return root
    command = commands.add_parser(
        "stream-pool", allow_abbrev=False,
        description="Two-slot CPU replay. Synthetic contract data, not a hardware result.",
        epilog="Slot roots are relative to the fixture. Extend a run by appending events in order. "
               "See also stream-pool {search,status,collect,archive} --help.",
    )
    command.add_argument("--pool-root", type=Path, required=True, help="Owns control/replay.json")
    command.add_argument(
        "--fixture", type=Path, required=True,
        help="JSON with pool_id, two slots (slot_id, slot_generation, root) and ordered events",
    )
    return root


def parser(*, parser_class=argparse.ArgumentParser, historical=False,
           entry_protocol: str | None = None) -> argparse.ArgumentParser:
    """Build the live CLI, or also recognize retired spellings when decoding recorded argv."""
    root, commands = _parser_root(
        parser_class=parser_class, historical=historical, entry_protocol=entry_protocol,
    )
    from ..workflows.video_quality import register as add_video_quality_parser
    from .corsi import add_parser as add_corsi_parser
    from .evaluate import add_parser as add_evaluate_parser
    from .profile import add_parser as add_profile_parser

    add_profile_parser(commands)
    add_corsi_parser(commands)
    add_evaluate_parser(commands)
    add_video_quality_parser(commands)
    _search_arguments(commands)
    mindie = commands.add_parser("mindie", help="Offline predictions and approved MindIE knowledge")
    mindie_actions = mindie.add_subparsers(dest="mindie_action", required=True)
    enable = mindie_actions.add_parser("enable", help="Approve a MindIE domain for this checkout")
    enable.add_argument("--domain", default="operators")
    if not historical:
        enable.add_argument(
            "--reader-backend", choices=("legacy", "unified"), default="legacy",
            help="Use the legacy graded reader or a synced MindIE-Agent snapshot",
        )
    enable.add_argument(
        "--default-find", action="store_true",
        help="Include this MindIE grant in ordinary Find; requires --backend ascend",
    )
    enable.add_argument(
        "--backend", choices=("ascend",),
        help="Declare the checkout's default task backend for --default-find",
    )
    enable.add_argument(
        "--adapter-config", type=Path, default=Path.home() / ".config/mindie-agent/codex.json",
        help="Reader configuration with absolute python and engine_config or kb_root paths",
    )
    mindie_actions.add_parser("disable", help="Revoke the project grant")
    mindie_actions.add_parser("describe", help="Discover read tools for the current project")
    mindie_actions.add_parser("serve", help="Expose the approved read tools over stdio MCP")
    if not historical:
        from .mindie import add_prediction_actions

        add_prediction_actions(mindie_actions)
    for action in (("query", "explain") if historical else ()):
        read = mindie_actions.add_parser(action, help=f"Run a MindIE {action} and keep a receipt")
        read.add_argument("--input", type=Path, required=True, help="JSON tool arguments")
    cannbot = commands.add_parser(
        "cannbot", help="Use a project-approved, external cannbot-knowledge checkout"
    )
    cannbot_actions = cannbot.add_subparsers(dest="cannbot_action", required=True)
    cannbot_enable = cannbot_actions.add_parser(
        "enable", help="Approve one cannbot-knowledge checkout for this project"
    )
    cannbot_enable.add_argument("--checkout", type=Path, required=True)
    cannbot_enable.add_argument(
        "--python", type=Path, required=True,
        help="Interpreter with pyyaml that can run the checkout's knowledge-query scripts",
    )
    cannbot_enable.add_argument("--backend", default="ascend")
    cannbot_enable.add_argument(
        "--platform", action="append", default=[],
        help="Default upstream platform; repeatable. Required for a platform-less search.",
    )
    cannbot_actions.add_parser("disable", help="Revoke the project grant")
    cannbot_actions.add_parser("describe", help="Probe the approved checkout and its index")
    if historical:
        cannbot_search = cannbot_actions.add_parser("search")
        cannbot_search.add_argument("query")
        cannbot_search.add_argument("--platform")
        cannbot_search.add_argument("--limit", type=int, default=100)
        cannbot_read = cannbot_actions.add_parser("read")
        cannbot_read.add_argument("locator")
        cannbot_read.add_argument("--sha256")
        cannbot_read.add_argument("--page", type=int, default=1)
        cannbot_read.add_argument("--revision")
    agents = commands.add_parser("agents", help="Record native host fresh-session handoffs")
    agent_actions = agents.add_subparsers(dest="agent_action", required=True)
    prepare = agent_actions.add_parser("prepare", help="Freeze a task for the current host")
    prepare.add_argument("--job", type=Path, required=True)
    prepare.add_argument("--prompt-file", type=Path, required=True)
    prepare.add_argument("--workspace", type=Path, required=True)
    prepare.add_argument("--title", required=True)
    prepare.add_argument("--max-minutes", type=float, required=True)
    prepare.add_argument("--model", help="Requested model, only if explicitly selected")
    prepare.add_argument("--effort", help="Requested effort, only if explicitly selected")
    prepare.add_argument("--plugin-ref", help="Requested plugin identity; not a loading receipt")
    for name in ("dispatch", "bind", "record", "status"):
        action = agent_actions.add_parser(name)
        action.add_argument("--job", type=Path, required=True)
        if name == "bind":
            action.add_argument("--host", required=True)
            action.add_argument("--session-id", required=True)
            action.add_argument("--host-id")
            action.add_argument("--receipt", type=Path, required=True)
        if name == "record":
            action.add_argument("--observation", type=Path, required=True)
            action.add_argument("--artifact", type=Path, action="append", default=[])
    benchmarks = commands.add_parser("benchmarks", help="Discover packaged engineering tasks")
    actions = benchmarks.add_subparsers(dest="benchmark_action", required=True)
    listing = actions.add_parser("list")
    listing.add_argument(
        "--iterative", action="store_true",
        help="List only tasks with a packaged optimization.py file for iterative sessions",
    )
    compare = actions.add_parser(
        "compare", help="Compare optimization runs (default: knowledge on/off)",
        description=("Apps coordinates paired fresh-Agent optimizations and reports. Knowledge "
                     "defaults to qwen21-denoise-npu and moe-forward-npu, each on/off. "
                     "CLI values override .inferrsi/benchmarks.json, then built-ins. "
                     "Python records handoffs; the initiating Agent calls native host tools "
                     "using returned next_action/handoff data. Complete all declared rounds "
                     "and independent finals, record actual host observations, collect every "
                     "attempt, then report. An explicit retry after collecting an "
                     "unsuccessful attempt opens a fresh one and retains the earlier attempt; "
                     "retries are never automatic. No dedicated skill is required."),
    )
    from ...knowledge.atomic.ranking_policy import MANAGED_RANKING_POLICIES

    compare.add_argument(
        "--focus", choices=("knowledge", "inferrsi", "indexer", "analyzer"),
        default=argparse.SUPPRESS,  # prepare() supplies the default, report uses the frozen focus.
        help=(
            "Comparison focus: knowledge on/off (default), inferrsi vs plain agent "
            "(two rounds per arm by default), indexer candidate vs baseline "
            "policy, or analyzer candidate vs baseline policy. With --focus inferrsi, "
            "--box, --box-zygote and --async-overlap apply only to the InferRSI arm. "
            "The plain host grades synchronously with cold starts."
        ),
    )
    compare.add_argument("--action", choices=("prepare", "status", "dispatch", "bind", "record",
                                             "grade", "grade-status", "profile", "collect", "retry",
                                             "report"),
                         default="prepare",
                         help="Prepare a new experiment; use its --output for later operations")
    compare.add_argument("--case-trace", action="store_true",
                         help="With --action report, also export a private Case Trace JSON "
                         "and offline Dashboard for this comparison")
    compare.add_argument("--step", type=int, help="Next plain submission number for --action grade")
    compare.add_argument("--description", help="Plain agent's change summary for --action grade")
    compare_base = compare.add_mutually_exclusive_group()
    compare_base.add_argument(
        "--baseline-ranking-policy", choices=tuple(MANAGED_RANKING_POLICIES),
        help="Registered baseline H0 ranking policy for --focus indexer (default: default)",
    )
    compare_base.add_argument(
        "--baseline-ranking-policy-file", type=Path,
        help="Baseline H0 ranking configuration JSON for --focus indexer",
    )
    compare_cand = compare.add_mutually_exclusive_group()
    compare_cand.add_argument(
        "--candidate-ranking-policy", choices=tuple(MANAGED_RANKING_POLICIES),
        help="Registered candidate H1 ranking policy for --focus indexer",
    )
    compare_cand.add_argument(
        "--candidate-ranking-policy-file", type=Path,
        help="Candidate H1 ranking configuration JSON for --focus indexer",
    )
    compare_abase = compare.add_mutually_exclusive_group()
    compare_abase.add_argument(
        "--baseline-analysis-policy", choices=("default",),
        help="Registered baseline H0 analysis policy for --focus analyzer (default: default)",
    )
    compare_abase.add_argument(
        "--baseline-analysis-policy-file", type=Path,
        help="Baseline H0 analysis configuration JSON for --focus analyzer",
    )
    compare_acand = compare.add_mutually_exclusive_group()
    compare_acand.add_argument(
        "--candidate-analysis-policy", choices=("default",),
        help="Registered candidate H1 analysis policy for --focus analyzer",
    )
    compare_acand.add_argument(
        "--candidate-analysis-policy-file", type=Path,
        help="Candidate H1 analysis configuration JSON for --focus analyzer",
    )
    compare.add_argument(
        "--evolution-report", type=Path,
        help=(
            "Optional indexer_evolution_report or analyzer_evolution_report JSON to record "
            "Evolver search overhead separately"
        ),
    )
    compare.add_argument("--config", type=Path, help="Non-secret project configuration JSON")
    compare.add_argument("--output", type=Path,
                         help="New comparison directory, or existing to resume")
    _profiling(compare)
    _benchmark_execution(compare)
    compare.add_argument("--task", action="append", help="Override default task set; repeatable")
    for name in ("rounds", "repeats"):
        compare.add_argument("--" + name, type=int)
    for name in ("max-minutes", "evaluation-timeout-seconds", "final-reserve-seconds",
                 "job-max-minutes"):
        compare.add_argument("--" + name, type=float)
    for name in ("model", "effort", "environment-id", "python"):
        compare.add_argument("--" + name)
    compare.add_argument("--evaluation-prefix", help="Allocator argv; task supplies {devices}")
    compare.add_argument("--execution-instructions", help="Prepared target/transfer instructions")
    compare.add_argument("--evaluation-args", action="append", help="Override TASK=ARGUMENTS")
    compare.add_argument("--trial", help="Declared trial ID from status/next_action")
    compare.add_argument("--parallel", action="store_true",
                         help="Allow dispatch while other declared trials are active")
    compare.add_argument("--host")
    compare.add_argument("--host-id")
    compare.add_argument("--session-id")
    compare.add_argument("--receipt", type=Path, help="Original host creation receipt for bind")
    compare.add_argument("--observation", type=Path, help="Native host observation JSON")

    indexer_compare = actions.add_parser(
        "indexer-compare",
        help="Compare two Indexer ranking policies on CPU over a frozen query suite",
        description=(
            "Deterministic CPU retrieval and byte-budgeted delivery comparison between "
            "a baseline and candidate RankingPolicy over a pinned Knowledge corpus and "
            "frozen query suite. Reports descriptive offline retrieval metrics only; "
            "establishes no optimization task gain or service-level PASS."
        ),
    )
    indexer_compare.add_argument(
        "--queries", type=Path, required=True,
        help="Frozen schema v1 query suite JSON file",
    )
    baseline_rule = indexer_compare.add_mutually_exclusive_group()
    baseline_rule.add_argument(
        "--baseline", choices=tuple(MANAGED_RANKING_POLICIES), default="default",
        help="Registered baseline ranking policy (default: default)",
    )
    baseline_rule.add_argument(
        "--baseline-file", type=Path,
        help="Baseline ranking configuration JSON file",
    )
    candidate_rule = indexer_compare.add_mutually_exclusive_group(required=True)
    candidate_rule.add_argument(
        "--candidate", choices=tuple(MANAGED_RANKING_POLICIES),
        help="Registered candidate ranking policy",
    )
    candidate_rule.add_argument(
        "--candidate-file", type=Path,
        help="Candidate ranking configuration JSON file (unregistered id)",
    )
    indexer_compare.add_argument(
        "--space-file", type=Path,
        help="Optional frozen RankingSpace JSON; candidate weights must lie inside it",
    )
    indexer_compare.add_argument(
        "--context-bytes", type=int,
        help="Optional uniform context byte budget override across all cases in both arms",
    )
    indexer_compare.add_argument(
        "--allowed-split", action="append", default=[],
        help="Restrict allowed case split names (e.g. development); repeatable",
    )
    indexer_compare.add_argument(
        "--metric", action="append", choices=_INDEXER_METRICS, default=[],
        help="Select metrics for descriptive conclusion; repeatable",
    )
    indexer_compare.add_argument(
        "--tolerance", type=float, default=0.0,
        help="Finite nonnegative neutral band for descriptive conclusion (default: 0.0)",
    )
    _read_sources(indexer_compare)
    indexer_compare.add_argument(
        "--output", type=Path,
        help="Write the JSON comparison report to a new file path",
    )
    analyzer_compare = actions.add_parser(
        "analyzer-compare",
        help="Compare two Analyzer paired ranking policies on CPU over a frozen profile suite",
        description=(
            "Read-only CPU paired stage-hotspot ranking comparison between a baseline and "
            "candidate AnalysisPolicy over a frozen paired-Profile suite. Reports descriptive "
            "offline top_k_hit_rate and safety invariants only; establishes no optimization "
            "task gain, service PASS, or P0-complete rule slot."
        ),
    )
    analyzer_compare.add_argument(
        "--suite", type=Path, required=True,
        help="Frozen schema v1 paired-Profile Analyzer suite JSON file",
    )
    analyzer_baseline = analyzer_compare.add_mutually_exclusive_group()
    analyzer_baseline.add_argument(
        "--baseline", choices=("default",), default="default",
        help="Registered baseline AnalysisPolicy (default: default)",
    )
    analyzer_baseline.add_argument(
        "--baseline-file", type=Path,
        help="Baseline AnalysisPolicy configuration JSON file",
    )
    analyzer_candidate = analyzer_compare.add_mutually_exclusive_group(required=True)
    analyzer_candidate.add_argument(
        "--candidate", choices=("default",),
        help="Registered candidate AnalysisPolicy",
    )
    analyzer_candidate.add_argument(
        "--candidate-file", type=Path,
        help="Candidate AnalysisPolicy configuration JSON file (unregistered id)",
    )
    analyzer_compare.add_argument(
        "--space-file", type=Path,
        help="Optional frozen AnalysisSpace JSON; candidate weights must lie inside it",
    )
    analyzer_compare.add_argument(
        "--allowed-split", action="append", default=[],
        help="Restrict allowed case split names (e.g. development); repeatable",
    )
    analyzer_compare.add_argument(
        "--tolerance", type=float, default=0.0,
        help="Finite nonnegative neutral band for descriptive conclusion (default: 0.0)",
    )
    analyzer_compare.add_argument(
        "--output", type=Path,
        help="Write the JSON comparison report to a new file path",
    )
    indexer_evolve = actions.add_parser(
        "indexer-evolve",
        help="Run a bounded P1 Indexer evolution loop on CPU (deterministic control or provider)",
        description=(
            "Bounded Indexer RankingPolicy evolution within a frozen RankingSpace, with "
            "verified development-evidence delivery boundaries, agent-session call "
            "accounting/recovery, mandatory rerun, and optional single-use held-out gate. "
            "Establishes offline CPU retrieval/software behavior only, never task or "
            "service-level PASS."
        ),
    )
    indexer_evolve.add_argument(
        "--dev-queries", type=Path, required=True,
        help="Frozen development schema v1 query suite JSON",
    )
    indexer_evolve.add_argument(
        "--dev-session", type=Path, action="append", default=[],
        help="Completed development optimization session directory whose retained trace "
             "(knowledge captures, rounds, optimization_trace, final, timing) enters "
             "the Evolver context; repeatable",
    )
    indexer_evolve.add_argument(
        "--heldout-queries", type=Path,
        help="Optional frozen single-use held-out schema v1 query suite JSON",
    )
    indexer_evolve.add_argument(
        "--space-file", type=Path, required=True,
        help="Frozen RankingSpace JSON defining editable weight bounds and steps",
    )
    evolve_base = indexer_evolve.add_mutually_exclusive_group()
    evolve_base.add_argument(
        "--baseline", choices=tuple(MANAGED_RANKING_POLICIES), default="default",
        help="Registered H0 baseline ranking policy (default: default)",
    )
    evolve_base.add_argument(
        "--baseline-file", type=Path,
        help="Baseline H0 ranking configuration JSON file",
    )
    indexer_evolve.add_argument(
        "--mode", choices=("deterministic", "provider"), default="deterministic",
        help="Evolver mode: deterministic coordinate control or external LLM provider",
    )
    indexer_evolve.add_argument(
        "--max-rounds", type=int, default=4,
        help="Frozen maximum evolution rounds (default: 4)",
    )
    indexer_evolve.add_argument(
        "--budget-units", type=float, default=10.0,
        help="Frozen total Evolver budget units (default: 10.0)",
    )
    indexer_evolve.add_argument(
        "--call-reservation-units", type=float, default=1.0,
        help="Hard upper bound reserved per Evolver call (default: 1.0)",
    )
    indexer_evolve.add_argument(
        "--evolver-context-bytes", type=int, default=65536,
        help="Byte cap on the serialized verified context delivered to each Evolver call",
    )
    indexer_evolve.add_argument("--dev-split", default="development")
    indexer_evolve.add_argument("--heldout-split", default="heldout")
    indexer_evolve.add_argument(
        "--allow-case-regressions", action="store_true",
        help="Allow case-level regressions when aggregate selected metrics improve",
    )
    indexer_evolve.add_argument(
        "--context-bytes", type=int,
        help="Optional uniform context byte budget override for Indexer evaluation",
    )
    indexer_evolve.add_argument(
        "--metric", action="append", choices=_INDEXER_METRICS, default=[],
        help="Select metrics for descriptive comparison; repeatable",
    )
    indexer_evolve.add_argument("--tolerance", type=float, default=0.0)
    indexer_evolve.add_argument(
        "--provider-base-url",
        help=(
            "OpenAI-compatible endpoint URL "
            "(https:// required for remote hosts; plaintext http:// only for loopback endpoints)"
        ),
    )
    indexer_evolve.add_argument("--model", help="Explicit Evolver model ID")
    indexer_evolve.add_argument("--effort", help="Explicit Evolver effort label")
    indexer_evolve.add_argument(
        "--api-key-env", default=None,
        help=(
            "Environment variable name holding the provider API key for https:// endpoints "
            "(defaults to OPENAI_API_KEY on https://; disallowed on plaintext loopback http://; "
            "never persisted)"
        ),
    )
    _read_sources(indexer_evolve)
    indexer_evolve.add_argument(
        "--output", type=Path, required=True,
        help="New directory for frozen plan, agent sessions, deliveries and report",
    )
    analyzer_evolve = actions.add_parser(
        "analyzer-evolve",
        help="Run a bounded P2 Analyzer evolution loop on CPU (deterministic control or provider)",
        description=(
            "Bounded paired Analyzer AnalysisPolicy evolution within a frozen AnalysisSpace, "
            "with verified development-evidence delivery boundaries, agent-session call "
            "accounting/recovery, equal-budget repeated H0 control, mandatory rerun, and "
            "optional single-use held-out gate. Offline CPU paired-Profile feedback only; "
            "never establishes task or service-level PASS."
        ),
    )
    analyzer_evolve.add_argument(
        "--dev-suite", type=Path, required=True,
        help="Frozen development schema v1 paired-Profile suite JSON",
    )
    analyzer_evolve.add_argument(
        "--heldout-suite", type=Path,
        help="Optional frozen single-use held-out schema v1 paired-Profile suite JSON",
    )
    analyzer_evolve.add_argument(
        "--space-file", type=Path, required=True,
        help="Frozen AnalysisSpace JSON defining editable parameter bounds and steps",
    )
    ae_base = analyzer_evolve.add_mutually_exclusive_group()
    ae_base.add_argument(
        "--baseline", choices=("default",), default="default",
        help="Registered H0 baseline AnalysisPolicy (default: default)",
    )
    ae_base.add_argument(
        "--baseline-file", type=Path,
        help="Baseline H0 AnalysisPolicy configuration JSON file",
    )
    analyzer_evolve.add_argument(
        "--mode", choices=("deterministic", "provider"), default="deterministic",
        help="Evolver mode: deterministic coordinate control or external LLM provider",
    )
    analyzer_evolve.add_argument(
        "--max-rounds", type=int, default=4,
        help="Frozen maximum evolution rounds (default: 4)",
    )
    analyzer_evolve.add_argument(
        "--budget-units", type=float, default=10.0,
        help="Frozen total Evolver budget units (default: 10.0)",
    )
    analyzer_evolve.add_argument(
        "--call-reservation-units", type=float, default=1.0,
        help="Hard upper bound reserved per Evolver call (default: 1.0)",
    )
    analyzer_evolve.add_argument(
        "--evolver-context-bytes", type=int, default=65536,
        help="Byte cap on the serialized verified context delivered to each Evolver call",
    )
    analyzer_evolve.add_argument("--dev-split", default="development")
    analyzer_evolve.add_argument("--heldout-split", default="heldout")
    analyzer_evolve.add_argument(
        "--allow-case-regressions", action="store_true",
        help="Allow case-level regressions when aggregate top_k_hit_rate improves",
    )
    analyzer_evolve.add_argument("--tolerance", type=float, default=0.0)
    analyzer_evolve.add_argument(
        "--h0-control-repeats", type=int, default=1,
        help="Number of repeated H0-vs-H0 control comparisons on the dev suite (default: 1)",
    )
    analyzer_evolve.add_argument(
        "--evaluate-holdout", action="store_true",
        help="Consume the single-use held-out gate once if a development candidate is frozen",
    )
    analyzer_evolve.add_argument(
        "--resume", action="store_true",
        help="Resume an existing evolution directory after verifying frozen plan inputs",
    )
    analyzer_evolve.add_argument(
        "--provider-base-url",
        help=(
            "OpenAI-compatible endpoint URL "
            "(https:// required for remote hosts; plaintext http:// only for loopback endpoints)"
        ),
    )
    analyzer_evolve.add_argument("--model", help="Explicit Evolver model ID")
    analyzer_evolve.add_argument("--effort", help="Explicit Evolver effort label")
    analyzer_evolve.add_argument(
        "--api-key-env", default=None,
        help=(
            "Environment variable name holding the provider API key for https:// endpoints "
            "(defaults to OPENAI_API_KEY on https://; disallowed on plaintext loopback http://)"
        ),
    )
    analyzer_evolve.add_argument(
        "--output", type=Path, required=True,
        help="Directory for frozen plan, agent sessions, deliveries and evolution report",
    )
    show = actions.add_parser("show")
    show.add_argument("task", help="Packaged engineering task name")
    run = actions.add_parser("run", help="Run the selected task's benchmark.py")
    run.add_argument("task", help="Packaged engineering task name")
    run.add_argument("arguments", nargs=argparse.REMAINDER, help="Task-specific arguments")
    external = actions.add_parser(
        "external", help="Run a public suite's task and score it with that suite's grader",
        description=("Phi-Bench (default) uses Docker or proot. OpenRSI-AI-Infra-Bench "
                     "uses the official rsi-harness for oracle and agent runs. "
                     "RSIBench-Infra Lite supports list, isolated preview and authorized scoring."),
    )
    external_actions = external.add_subparsers(dest="external_action", required=True)
    for name in ("list", "run", "selfcheck"):
        action = external_actions.add_parser(name)
        action.add_argument("--suite", choices=("phibench", "openrsi", "rsibench-infra"),
                            default="phibench")
        action.add_argument("--root", type=Path, required=True, help="Local clone of the suite")
        if name == "list":
            continue
        action.add_argument("--task", required=True, help="Suite task ID from external list")
        action.add_argument("--output", type=Path, required=True,
                            help="New directory for per-mode results or preview.json")
        rsi = action.add_argument_group("OpenRSI (selfcheck runs the oracle)")
        rsi.add_argument("--gpus", help="One GPU selector for rsi-harness, e.g. 0")
        if name == "run":
            dispatch = action.add_mutually_exclusive_group()
            dispatch.add_argument("--print-config", action="store_true",
                                  help="RSIBench-Infra offline preview only")
            dispatch.add_argument("--live", action="store_true",
                                  help="RSIBench-Infra only. Run one authorized Codex trial "
                                       "on Modal using a separate runner approval (billable)")
            action.add_argument("--agent", help="OpenRSI or RSIBench-Infra agent name")
            action.add_argument("--model", help="OpenRSI or RSIBench-Infra model ID")
            rsi.add_argument("--reasoning-effort", help="Effort accepted by the selected agent")
            rsi.add_argument("--agent-auth", choices=("local",), help="Use the host CLI login")
        action.add_argument("--executor", choices=("rootless", "docker"),
                            help="Defaults to docker for Phi-Bench and OpenRSI")
        action.add_argument("--proot", help="proot binary for the rootless executor")
        action.add_argument("--python", help="Interpreter for the runner or the task venv")
        action.add_argument("--python-env", type=Path,
                            help="Prepared environment with the task's Python dependencies")
        action.add_argument("--runner-arg", action="append",
                            help="Extra argument for the suite runner (docker); repeatable")
        if name == "run":
            action.add_argument("--mode", required=True,
                                choices=("noop", "negative", "oracle", "candidate", "agent"))
            action.add_argument("--candidate-patch", type=Path,
                                help="Working-tree patch to score (mode candidate)")
            action.add_argument("--agent-command",
                                help="Shell command run in the task tree (mode agent)")
            action.add_argument("--agent-env", action="append", metavar="NAME",
                                help="Environment variable forwarded by name into the agent "
                                     "step, e.g. a model-provider key; repeatable")
            action.add_argument("--inferrsi-plugin", type=Path, metavar="DIR",
                                help="Built InferRSI Codex plugin to stage in the agent "
                                     "environment for rootless Phi-Bench or RSIBench-Infra --live")
        else:
            action.add_argument("--oracle-tolerance", type=float,
                                help="Allowed relative deviation of the oracle speedup from "
                                     "the task anchor; without it a performance oracle is "
                                     "INCONCLUSIVE")
    session = actions.add_parser(
        "session", help="Drive iterative optimization in the current Agent"
    )
    stages = session.add_subparsers(dest="session_action", required=True)
    _optimization_actions(stages, historical=historical)
    doctor = commands.add_parser(
        "doctor", help="Inspect a prepared local target without installing dependencies",
        description="Check the environment. Add --repo-type to include its target descriptor."
    )
    _common(doctor)
    doctor.set_defaults(repo_type=None)

    for name in ("plan", "run"):
        child = commands.add_parser(
            name,
            help="Freeze an external-command experiment"
            if name == "plan"
            else "Measure baseline and candidate commands",
        )
        for action in (None, "store"):
            child.register("action", action, _SuppliedStore)
        child.register("action", "append", _SuppliedAppend)
        _common(child)
        child.add_argument(
            "--task", dest="task_file", default=argparse.SUPPRESS, metavar="TASK_YAML",
            help="Complete schema v1 task file; supplied mapped flags override it, "
            "acceptance flags must match it (docs/guides/task-input.md)",
        )
        child.add_argument(
            "--candidate-repo", help="Candidate checkout; defaults to the baseline checkout"
        )
        child.add_argument(
            "--scenario", default="external_benchmark", help="Caller-declared scenario label"
        )
        child.add_argument("--mode", choices=("config", "code", "semantic"), default="config")
        child.add_argument(
            "--agent",
            choices=("manual", "codex", "external"),
            default="manual",
            help="Handoff label only; no Agent is launched",
        )
        child.add_argument(
            "--executor",
            choices=("local",),
            default="local",
            help="Install this CLI on the remote machine for this first release",
        )
        child.add_argument(
            "--baseline-command",
            help="Quoted argv command; {result} is replaced with a fresh output path; "
            "required without --task",
        )
        child.add_argument("--candidate-command", help="Required without --task")
        child.add_argument(
            "--validation-command",
            help="Explicit quality/correctness command; missing evidence is INCONCLUSIVE",
        )
        child.add_argument(
            "--metric-key",
            default="metrics.latency_ms",
            help="Flat or dotted key in benchmark JSON",
        )
        child.add_argument(
            "--require-trial-check", action="append", default=[], metavar="DOTTED_KEY",
            help="Require a literal true qualification field in every benchmark JSON; repeatable",
        )
        child.add_argument("--metric-unit", default="ms")
        child.add_argument("--comparison-scope", default="external_command")
        child.add_argument("--direction", choices=("minimize", "maximize"), default="minimize")
        child.add_argument("--repetitions", type=int, default=3)
        child.add_argument("--min-improvement-pct", type=float, default=0.0)
        child.add_argument(
            "--max-minutes",
            type=float,
            default=120.0,
            help="Experiment deadline, at most seven days",
        )
        child.add_argument("--workload-id", help="Caller-declared fixed workload identity")
        child.add_argument("--model", help="Model identity/path recorded in the experiment")
        child.add_argument("--model-revision")
        child.add_argument("--output-dir", default="runs")
        child.add_argument("--dry-run", action="store_true")

    plugin = commands.add_parser("plugin", help="Discover capabilities or invoke a Knowledge mode")
    plugin_actions = plugin.add_subparsers(dest="plugin_action", required=True)
    capabilities = plugin_actions.add_parser("capabilities", help="Describe supported operations")
    capabilities.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    capabilities.add_argument("--operation-modes", action="store_true",
                              help="Describe local and session-bound Find/Read")
    capabilities.add_argument("--session", type=Path,
                              help="Show session-context modes without opening the session")
    invoke = plugin_actions.add_parser("invoke", help="Negotiate and run one local Find or Read")
    invoke.add_argument("--expect-runtime", nargs=2, metavar=("VERSION", "SHA256"),
                        help="Require this exact installed runtime")
    invoke.add_argument("mode", help="standalone_local or session_bound")
    invoke.add_argument("arguments", nargs=argparse.REMAINDER, help="Find or pinned Read arguments")

    task = commands.add_parser(
        "task", help="Read a YAML task file, or keep an intake record; starts nothing"
    )
    task_actions = task.add_subparsers(dest="task_action", required=True)
    for name, text in (
        ("validate", "Report format and value errors by field"),
        ("preview", "Show effective normalized values, their sources and plan/run blockers"),
    ):
        child = task_actions.add_parser(name, help=text)
        if name == "preview":
            source = child.add_mutually_exclusive_group(required=True)
            source.add_argument("task_file", nargs="?", type=Path,
                                help="Task file (schema v1 YAML)")
            source.add_argument("--stdin", action="store_true", help="Read UTF-8 YAML from stdin")
            child.add_argument("--base-dir", type=Path,
                               help="Absolute path base for stdin; required with --stdin")
        else:
            child.add_argument("task_file", type=Path, help="Task file (schema v1 YAML)")
        child.add_argument("--json", action="store_true", help="Print machine-readable JSON")
        if name == "preview":
            _task_overrides(child)
    task_actions.add_parser("schema", help="Print the packaged task JSON Schema")
    task_actions.add_parser("template", help="Print the packaged task template")
    intake_parser = task_actions.add_parser(
        "intake", help="Evaluate or answer intake/v1 confirmation records before a measured task"
    )
    intake_actions = intake_parser.add_subparsers(dest="intake_action", required=True)
    evaluate = intake_actions.add_parser(
        "evaluate", help="List the questions that unblock the next stage and persist the record"
    )
    evaluate.add_argument("--task", help="Primary task id; required when the record is new")
    evaluate.add_argument("--record", type=Path, required=True, help="intake/v1 record file")
    evaluate.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                          help="Fields the request already states; repeatable")
    evaluate.add_argument("--source", default="prompt",
                          help="Where --set values came from (prompt, issue, task_file, ...)")
    evaluate.add_argument("--frozen", type=Path,
                          help="Compare a gate task file; import its stated values when the user "
                               "selects this file as the acceptance reference")
    evaluate.add_argument("--json", action="store_true")
    answer = intake_actions.add_parser(
        "answer", help="Record one answer to an open question and re-evaluate")
    answer.add_argument("--record", type=Path, required=True)
    answer.add_argument("--question", required=True, help="Question id from evaluate")
    choice = answer.add_mutually_exclusive_group(required=True)
    choice.add_argument("--value", help="Chosen option value or free-form text")
    choice.add_argument("--unknown", action="store_true",
                        help="Record as unknown; dependent stages stay blocked")
    answer.add_argument("--frozen", type=Path)
    answer.add_argument("--json", action="store_true")
    summary = intake_actions.add_parser(
        "summary", help="Readable confirmation summary with sources and next steps")
    summary.add_argument("--record", type=Path, required=True)
    summary.add_argument("--frozen", type=Path)
    summary.add_argument("--json", action="store_true")

    for name in ("status", "report"):
        child = commands.add_parser(
            name,
            help="Read a recorded experiment" if name == "status" else "Regenerate its HTML report",
        )
        _fixed_attempt_args(child, legacy_flag="--run-id")
        if name == "report":
            child.add_argument("--output", type=Path, help="HTML output for a fixed RecordRef")
        child.add_argument("--output-dir", default="runs")

    _trace_arguments(commands)

    delivery = commands.add_parser("export", help="Export retained results without remeasurement")
    delivery.add_argument("--input", type=Path, required=True, help="Campaign, run or record JSON")
    delivery.add_argument("--output", type=Path, required=True, help="New delivery directory")
    delivery.add_argument("--export-id", help="Optional identity for publication reconciliation")
    delivery.add_argument("--agent-job", type=Path,
                          help="Retained native Agent job supplying Benchmark terminal usage")

    upstream = commands.add_parser("upstream", help="Contribute a verified optimization to GitHub")
    upstream_actions = upstream.add_subparsers(dest="upstream_action", required=True)
    review = upstream_actions.add_parser("review", help="Prepare a local contribution preview")
    review.add_argument("--session", type=Path, required=True, help="Retained optimization session")
    review.add_argument("--target", required=True, help="Public upstream GitHub OWNER/REPO")
    review.add_argument("--base", required=True, help="Upstream base branch")
    review.add_argument("--title", required=True, help="Proposed PR title")
    review.add_argument("--body-file", type=Path, required=True, help="Proposed UTF-8 PR body")
    review.add_argument("--repo", type=Path, default=Path("."), help="Git checkout (default: cwd)")
    review.add_argument("--candidate", help="Full optimization commit ID (default: HEAD)")
    review.add_argument("--account", help="GitHub login (default: active gh account)")
    review.add_argument("--fork", help="Personal GitHub OWNER/REPO (default: ACCOUNT/REPO)")

    publish = upstream_actions.add_parser("publish", help="Open a draft PR from an approved review")
    publish.add_argument("--session", type=Path, required=True, help="Retained session")
    publish.add_argument("--approved-review", required=True, help="Approved preview's review_id")

    dashboard = commands.add_parser(
        "dashboard", help="Export an offline dashboard for one run or recorded campaign"
    )
    _fixed_attempt_args(dashboard, legacy_flag="--input")
    dashboard.add_argument(
        "--output", type=Path, help="HTML output (default: input/dashboard.html)"
    )
    dashboard.add_argument(
        "--translations", type=Path, help="Reviewed bilingual text overlay in JSON"
    )
    dashboard.add_argument(
        "--live", action="store_true", help="Serve a live read-only view on loopback"
    )
    dashboard.add_argument("--port", type=int, help="Live loopback port (default: 8765)")

    _session_arguments(commands)

    evidence = commands.add_parser("evidence", help="Manage manual optimization evidence")
    actions = evidence.add_subparsers(dest="evidence_action", required=True)
    _evidence_actions(actions)

    if historical:
        campaign = commands.add_parser("campaign")
        actions = campaign.add_subparsers(dest="campaign_action", required=True)
        _optimization_actions(actions, project=True, historical=True)
        _evidence_actions(actions, legacy_capture=True)

    skills = commands.add_parser(
        "skills", help="Open Task and Skill instructions or resolve their resource paths"
    )
    skills.add_argument(
        "--root",
        type=Path,
        help="Skill library or flat skill directory (default: installed library)",
    )
    actions = skills.add_subparsers(dest="skills_action", required=True)
    listing = actions.add_parser("list", help="List skill metadata without the instruction body")
    listing.add_argument("--json", action="store_true")
    show = actions.add_parser("show", help="Load one skill's instructions and resource names")
    show.add_argument("name")
    resource = actions.add_parser("resource", help="Resolve one resource without executing it")
    resource.add_argument("name")
    resource.add_argument("path")
    reference = actions.add_parser("reference", help="Resolve a declared shared checkout reference")
    reference.add_argument("name")
    reference.add_argument("path")

    from .knowledge_commands import KnowledgeActions, register

    knowledge = commands.add_parser(
        "knowledge", help="Browse installed Knowledge or inspect catalog records",
    )
    actions = knowledge.add_subparsers(
        dest="knowledge_action", required=True, action=KnowledgeActions, historical=historical,
    )
    directory_enabled = not historical and components_enabled()
    actions.add_parser("navigation")
    listing = actions.add_parser("list")
    _catalog_filters(listing)
    _decision_arguments(listing)
    listing.add_argument("--limit", type=int, default=10)
    listing.add_argument("--explain", action="store_true",
                         help="Include inventory scope, returned IDs and exclusion counts as JSON")
    listing.add_argument("--json", action="store_true")
    show = actions.add_parser("show")
    show.add_argument("id", help="Catalog record ID returned by knowledge find --records")
    _decision_arguments(show)
    if historical:
        search = actions.add_parser("search")
        search.add_argument("query", nargs="?", default="")
        _catalog_filters(search)
        search.add_argument("--limit", type=int, default=10)
        search.add_argument("--explain", action="store_true")
        search.add_argument("--json", action="store_true")
        research = actions.add_parser("research")
        research.add_argument("model")
        _historical_model_dimensions(research)
        _catalog_filters(research)
        research.add_argument("--limit", type=int, default=10)

    find = commands.add_parser(
        "find",
        help="Find knowledge for a question and return commands to read the hits",
    )
    find.add_argument("--delegate-indexer", action="store_true",
                      help="Issue a ticket for host-delegated local Find in an ordinary session")
    find.add_argument("query", nargs="?", help="Describe the problem in your own words")
    _decision_arguments(find)
    if historical:
        find.add_argument("--model")
        _historical_model_dimensions(find)
    find.add_argument("--session", type=Path,
                      help="Apply this session's knowledge policy and record the search")
    if historical:
        find.add_argument("--capture-id")
        find.add_argument("--context-bytes", type=int)
    find.add_argument("--repo-type", choices=KNOWLEDGE_REPOS, help="Scope to this package catalog")
    find.add_argument("--tier", choices=KNOWLEDGE_SCOPES, help="Scope to this package tier")
    find.add_argument("--scenario", help="Find records for this workload and applicable guides")
    find.add_argument("--store", type=Path, help="Include an existing local knowledge store")
    find.add_argument("--revision", action="append", dest="revisions", metavar="store:ID=REV",
                      help="Search a retained store revision")
    find.add_argument("--input", type=Path,
                      help="Run a standalone MindIE JSON request under the project grant")
    find.add_argument("--decision-cards", action="store_true",
                      help="Add pinned L1 read commands and their UTF-8 card sizes")
    _add_find_limit(find, default=DEFAULT_FIND_LIMIT if historical else None)
    find.add_argument(
        "--kinds", default="case,skill,record",
        help="Comma-separated subset of case,skill,record; default is all three",
    )
    find.add_argument(
        "--skill-root", type=Path,
        help="Root for case and skill searches, defaulting to the installed library",
    )
    find.add_argument(
        "--searchspace-coordinate", nargs=2, metavar=("RESOURCE", "STAGE"),
        help="Filter ranked local Skills by a matrix pair using an explicit checkout --skill-root",
    )
    find.add_argument(
        "--show-searchspace-coordinates", action="store_true",
        help="Show matrix pairs and coverage on local Skill hits from an explicit checkout",
    )
    find.add_argument(
        "--explain", action="store_true", help="Report each query term's contribution"
    )
    find.add_argument(
        "--backend",
        help="Select matching backend and common material, and route eligible external sources",
    )
    find.add_argument("--platform", help="Override the CANNBot grant’s platform, e.g. a2")
    find.add_argument(
        "--external-source", choices=(("none", "mindie-agent", "cannbot-knowledge") if historical
                                      else ("mindie-agent",)),
        help="Select only MindIE for this Find; requires --backend ascend. Ordinary Find "
        "includes project grants enabled with mindie enable --default-find",
    )
    find.add_argument(
        "--no-external", action="store_true",
        help="Skip every external channel; use in CI and offline runs",
    )
    find.add_argument(
        "--external-limit", type=int,
        help="Override the per-channel result cap (cannbot 100, MindIE 5 by default)",
    )
    find.add_argument(
        "--external-timeout", type=float, default=8.0,
        help="Shared discovery and query deadline in seconds for the external sources",
    )
    find.add_argument("--json", action="store_true")

    catalog_select = commands.add_parser("catalog-select")
    _catalog_arguments(catalog_select)

    collect = commands.add_parser("collect")
    collect.add_argument("--kind", choices=("skill", "knowledge", "case"))
    _catalog_filters(collect)
    _decision_arguments(collect)
    collect.add_argument(
        "--id", action="append", dest="ids", metavar="ID", help="Exact requested identity"
    )
    collect.add_argument(
        "--revision",
        action="append",
        dest="revisions",
        metavar="ID=REV",
        help="Pin a requested ID to its exact revision",
    )
    collect.add_argument("--limit", type=int, default=10)
    collect.add_argument("--max-bytes", type=int)
    collect.add_argument("--material", action="store_true")
    collect.add_argument("--relevance", help="Select optional attachments within explicit --id")
    collect.add_argument("--relevance-method", metavar="find-lexical-v1",
                         help="Attachment ranking method (default: find-lexical-v1)")
    if historical:
        collect.add_argument("query", nargs="?", default="")
    collect.add_argument(
        "--archive", type=Path, help="Retain results in a manual evidence directory",
    )
    collect.add_argument("--capture-id", help="New capture identifier within --archive")
    collect.add_argument(
        "--context-bytes", type=int,
        help="UTF-8 cap for assembled bodies, attachments, and requested L1 cards "
             "(defaults to 65536 with --archive)",
    )
    collect.add_argument(
        "--decision-card", action="append", metavar="REF[=FINDING]",
        help="Add L1 for a qualified --id at its --revision; supply one original Case finding",
    )
    _read_sources(collect)
    collect.add_argument("--json", action="store_true")

    _read_arguments(commands)

    _resource_arguments(commands.add_parser("resource"))
    _context_arguments(commands.add_parser("context"), historical=historical)
    register(commands, knowledge, actions, root, directory=directory_enabled)
    if directory_enabled:
        directory = actions.add_parser(
            "directory", help="Browse a session's authorized local knowledge as read-only files",
        )
        directory.add_argument("--session", type=Path, required=True)
        directory.add_argument("--cite", metavar="ID/FILE",
                               help="Retain a used file for session round --knowledge-ref")
    return root


def _catalog_arguments(catalog_select, *, verb=None):
    catalog_select.add_argument("query")
    if verb == "find":
        catalog_select.set_defaults(selection=None)
    else:
        catalog_select.add_argument("--selection", type=Path, required=verb == "read",
                                    help="Agent JSON with snapshot_id and selections")
    catalog_select.add_argument("--projection", choices=("full", "short"), default="full")
    catalog_select.add_argument("--priority-question", action="append", default=[],
                                help="Blocking question in priority order (repeatable)")
    _decision_arguments(catalog_select, catalog=True)
    catalog_select.add_argument("--token-budget", type=int, default=262144)
    catalog_select.add_argument("--tokenizer", help="Optional tiktoken encoding, e.g. o200k_base")
    catalog_select.add_argument("--reserved-tokens", type=int, default=4096)
    catalog_select.add_argument("--context-bytes", type=int, default=65536)
    catalog_select.add_argument("--expansion-depth", type=int, default=1)
    catalog_select.add_argument("--expansion-items", type=int, default=5)
    catalog_select.add_argument("--expansion-bytes", type=int, default=32768)
    catalog_select.add_argument("--backend", choices=BACKENDS)
    catalog_select.add_argument("--kinds", default="case,skill,record")
    _read_sources(catalog_select)


def _resource_arguments(resource, *, modern=False):
    resource.add_argument("id")
    if modern:
        resource.add_argument("--resource", dest="path", required=True, action=_ReadResource)
    else:
        resource.add_argument("path")
    resource.add_argument(
        "--revision", required=True, help="Exact revision returned by find or read"
    )
    _read_sources(resource)
    resource.add_argument("--output", type=Path, required=True, help="File receiving the raw bytes")


def _context_arguments(context, *, modern=False, historical=False):
    if historical:
        context.add_argument("query", nargs="?", default="")
    if modern:
        context.add_argument("ids", nargs="*", metavar="ID")
        context.add_argument("--format", choices=("markdown",), required=True)
    else:
        context.add_argument("--id", action="append", dest="ids", help="Package record to export")
    _catalog_filters(context)
    _decision_arguments(context)
    context.add_argument("--limit", type=int, help="Maximum filtered inventory size (default 5)")
    context.add_argument("--output", help="Write a Markdown context file instead of stdout")


def _session_arguments(commands) -> None:
    session = commands.add_parser("session", help="Run a managed project or benchmark session")
    stages = session.add_subparsers(dest="session_action", required=True)
    _optimization_actions(stages, project=True, typed_start=True)
    draft = stages.add_parser("draft", help="Review isolated benchmark candidate changes")
    operations = draft.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "review", "accept", "discard"):
        stage = operations.add_parser(name, allow_abbrev=False)
        stage.add_argument("--session", type=Path, required=True)
        stage.add_argument("--work-id", required=True)
        if name == "accept":
            stage.add_argument("--review-sha256", required=True)
        if name != "review":
            stage.add_argument("--reason", required=True, help="Short non-sensitive reason code")

    ticket = stages.add_parser("indexer-ticket", help="Operate on a delegated local Find ticket")
    ticket.add_argument("operation", choices=("prepare", "commit", "cancel"))
    ticket.add_argument("--session", type=Path, required=True)
    ticket.add_argument("--ticket", required=True)

    assist = stages.add_parser("assist", help="Consult a subagent in an active session")
    roles = assist.add_subparsers(dest="assist_role", required=True)
    consult = roles.add_parser(
        "knowledge", help="Search and read local knowledge using the session's frozen policy",
    )
    consult.add_argument("--session", type=Path, required=True)
    consult.add_argument("--question", required=True)
    consult.add_argument("--model", help="Model ID (Codex default: gpt-6.2-sol)")
    consult.add_argument("--effort", help="Reasoning effort supported by the selected model")
    consult.add_argument("--provider-base-url", help="OpenAI-compatible Chat Completions "
                         "base URL (requires --model)")
    consult.add_argument("--api-key-env", help="Credential variable for HTTPS endpoints "
                         "(default: OPENAI_API_KEY)")
    consult.add_argument("--search-public", action="store_true",
                         help="Consult one approved pinned source with a named Chat Completions "
                              "model and --provider-base-url (Find shortlist only)")
    consult.add_argument("--search-mode", choices=("find", "ripgrep"), default="find",
                         help="Rank with Find (default) or refine up to three literal body "
                         "searches with rg (shortlist only)")
    consult.add_argument("--limit", type=int,
                         help="Hits per search (1 to 20, default 20 for Find or 12 for ripgrep)")
    consult.add_argument("--advice", action="store_true",
                         help="Read one source and return a suggestion with a verified quote")


class _ReadResource(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # Python 3.10 strips a literal "--" even in --resource=--. For this
        # single-value option only, it arrives as [] (an empty string stays "").
        setattr(namespace, self.dest, "--" if values == [] else values)


def _read_arguments(commands) -> None:
    """Register the same Read grammar for complete and command-specific parsers."""
    read = commands.add_parser(
        "read",
        help="Read a primary Task, local knowledge, or an external knowledge result",
    )
    read.add_argument("id", nargs="?", help="Knowledge ID for a local read")
    _decision_arguments(read)
    read.add_argument("--decision-binding", help="Recheck the pinned decision returned by Find")
    read.add_argument("--history", action="store_true",
                      help="Request the original Record at an exact --revision and --layer L3")
    read.add_argument(
        "--task", help="Read the full procedure for a primary Task. For optional route cards, "
        "run inferrsi skills show inference-task-router.",
    )
    read.add_argument("--root", type=Path, help="Skill library root for --task in a checkout")
    read.add_argument(
        "--native", choices=("cann", "vllm-ascend"),
        help="Preflight a native operator against local packaged Knowledge",
    )
    read.add_argument("--target-revision", help="Exact Git tag or full commit ID for --native")
    read.add_argument(
        "--target-checkout", type=Path, help="Previously confirmed Git checkout root for --native",
    )
    read.add_argument("--target-context", help="Operator, SoC and toolchain versions for --native")
    read.add_argument("--session", type=Path, help="Read and retain a hit for this session")
    read.add_argument("--search-ref", help="Search receipt returned by find --session")
    read.add_argument("--locator", help="External hit locator returned by find")
    read.add_argument("--input", type=Path, help="JSON input for an external reader")
    read.add_argument("--sha256", help="Expected digest of an external hit")
    read.add_argument("--page", type=int, help="External result page (default: 1)")
    read.add_argument(
        "--layer",
        choices=("L0", "L1", "L2", "L3"),
        help="Read a layer at --revision. Legacy sources support L1.",
    )
    read.add_argument("--compact", action="store_true", help="Read the compact L1 decision card")
    read.add_argument("--finding", help="Select an L1 Case finding")
    read.add_argument("--max-bytes", type=int, help="Body byte limit. Legacy: L1 only.")
    read.add_argument("--revision", help="Exact revision returned by search or a previous read")
    read.add_argument("--material", action="store_true")
    read.add_argument("--byte-range", nargs=2, type=int, metavar=("START", "LENGTH"),
                      help="Read up to LENGTH UTF-8 bytes at START in the pinned material; "
                           "large reads return executable next_read_args for continuation")
    read.add_argument(
        "--omit-resources", action="store_true",
        help="Omit the resource inventory; content reads already omit it. "
             "The revision still covers the full bundle",
    )
    read.add_argument("--resource", action=_ReadResource,
                      help="Read a UTF-8 bundle key or a link relative to the primary body")
    _read_sources(read)


def device_ids(args: argparse.Namespace) -> tuple[str, ...]:
    values = tuple(value.strip() for value in args.device_ids.split(",") if value.strip())
    if len(set(values)) != len(values):
        raise ValueError("device IDs must be unique")
    return values


def make_spec(args: argparse.Namespace) -> RunSpec:
    def command(value: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        # A task file supplies an already-normalized argv list; a flag gives quoted text.
        if isinstance(value, (list, tuple)):
            parsed = tuple(value)
        else:
            parsed = tuple(shlex.split(value, posix=True))
        if not parsed:
            raise ValueError("Commands cannot be empty")
        return parsed

    spec = RunSpec(
        repo=str(Path(args.repo).resolve()),
        revision=getattr(args, "revision", ""),
        candidate_repo=str(Path(args.candidate_repo).resolve()) if args.candidate_repo else None,
        repo_type=args.repo_type,
        backend=args.backend,
        scenario=args.scenario,
        mode=args.mode,
        baseline_command=command(args.baseline_command),
        candidate_command=command(args.candidate_command),
        validation_command=command(args.validation_command),
        metric_key=args.metric_key,
        required_trial_checks=tuple(args.require_trial_check),
        metric_unit=args.metric_unit,
        comparison_scope=args.comparison_scope,
        direction=args.direction,
        repetitions=args.repetitions,
        min_improvement_pct=args.min_improvement_pct,
        max_minutes=args.max_minutes,
        workload_id=args.workload_id,
        model=args.model,
        model_revision=args.model_revision,
        agent=args.agent,
        device_ids=device_ids(args),
        output_dir=str(Path(args.output_dir).resolve()),
    )
    spec.validate()
    return spec
