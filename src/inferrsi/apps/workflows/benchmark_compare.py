"""Compose paired optimization experiments with native host handoffs.

The Agent calls the host tools returned by this application. Python never
creates a conversation, invents host observations, or edits a candidate.
"""

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import uuid
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.apps.workflows.benchmark_operations import validate_rounds
from inferrsi.benchmark.comparison import (
    DEFAULT_POLICY,
    DEFAULT_TASKS,
    STATUSES,
    TOKEN_COVERAGE_RULE,
    allocation_seconds,
    attempt_accounting,
    final_performance,
    summarize,
    validate_policy,
)
from inferrsi.benchmark.registry import has_iterative_protocol, protocol_resources, task_resources
from inferrsi.benchmark.summary import POLICY, supported_policy, token_usage
from inferrsi.benchmark.summary import comparison as metrics_comparison
from inferrsi.harness import manager
from inferrsi.harness.executor import run_task_protocol
from inferrsi.harness.executor.serving.packaged_runtime import resolve_round_execution
from inferrsi.harness.manager import benchmark_grading, session_runtime_identity
from inferrsi.harness.profiler import search as profiling
from inferrsi.harness.records.artifact_primitives import digest, file_lock, sha256
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.harness.records.knowledge_capture import verify_capture
from inferrsi.knowledge.atomic.delivery import assemble_context_text
from inferrsi.knowledge.atomic.generation import RELEASE_INTAKE_PIN
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.source_catalog import SCENARIO_ALIASES

from ..delivery import project
from ..delivery.benchmark_usage import terminal_token_usage, update_metrics
from ..delivery.schema import decode
from ..delivery.schema import number as _finite
from ..storage.archive import _publish_directory
from ..views.comparison_report import write_comparison_report
from .indexer_comparison import MAX_SUITE_BYTES, _read_json_object, _resolve_policy

DEFAULT_CONFIG = {
    "schema_version": 1, "tasks": list(DEFAULT_TASKS), "repeats": 1, "rounds": 8,
    "max_minutes": 60, "evaluation_timeout_seconds": 1200, "final_reserve_seconds": 1200,
    "job_max_minutes": 90, "model": None, "effort": None,
    "box": None, "async_overlap": None, "box_zygote": None,
    "environment_id": None, "evaluation_prefix": "", "execution_instructions": "",
    "python": "python", "policy": DEFAULT_POLICY,
    "task_arguments": {
        "qwen21-denoise-npu": "--pairs 2 --samples 3 --warmups 1",
        "moe-forward-npu": "--pairs 2 --timeout-seconds 900",
    },
}
CONFIG_NAME = Path(".inferrsi/benchmarks.json")
OBSERVED_FIELDS = ("model", "effort", "environment_id", "environment_fingerprint")
SHARED_SESSION = "native_session_bound_to_multiple_attempts"
KNOWLEDGE_CONTEXT_BYTES = 64 * 1024


def _io_path(path):
    """Use Windows extended paths at I/O boundaries without persisting that spelling."""
    path = Path(path).absolute()
    value = str(path)
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def _object(path):
    path = _io_path(path)
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Comparison JSON document exceeds 2 MiB")
    value = decode(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Comparison JSON must contain an object")
    return value


def resolve_config(args):
    """CLI > project JSON > built-ins; retain field-level provenance."""
    config = deepcopy(DEFAULT_CONFIG)
    if getattr(args, "focus", None) == "inferrsi":
        config["rounds"] = 2
        config["profiling"] = profiling.DEFAULT_MODE
    sources = {key: "default" for key in config}
    path = args.config or (CONFIG_NAME if CONFIG_NAME.is_file() else None)
    if path is not None:
        supplied = _object(path)
        if supplied.keys() - config.keys():
            raise ValueError("Unknown comparison configuration fields")
        for key, value in supplied.items():
            if key in ("policy", "task_arguments"):
                if not isinstance(value, dict):
                    raise ValueError(f"{key} must be an object")
                if key == "policy" and isinstance(value.get("tolerances"), dict):
                    value = {**value, "tolerances": {
                        **config[key]["tolerances"], **value["tolerances"]}}
                config[key].update(value)
            else:
                config[key] = value
            sources[key] = "config"
    for key in config:
        value = getattr(args, "task" if key == "tasks" else key, None)
        if value is not None:
            config[key] = value
            sources[key] = "cli"
    for override in args.evaluation_args or []:
        task, sep, arguments = override.partition("=")
        if not sep or task not in config["tasks"]:
            raise ValueError("--evaluation-args requires selected TASK=ARGUMENTS")
        config["task_arguments"][task] = arguments
        sources["task_arguments"] = "cli"
    if getattr(args, "profiling", None) is not None and "profiling" not in config:
        raise ValueError("--profiling requires --focus inferrsi")
    if "profiling" in config and config["profiling"] not in profiling.MODES:
        raise ValueError("Invalid profiling mode")
    _validate_config(config)
    return config, sources


def _validate_config(config):
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported comparison configuration version")
    for key in ("rounds", "repeats"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("max_minutes", "evaluation_timeout_seconds", "final_reserve_seconds",
                "job_max_minutes"):
        if (type(config[key]) not in (int, float) or not math.isfinite(config[key])
                or config[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    if not config["evaluation_timeout_seconds"] <= config["final_reserve_seconds"] < (
        config["max_minutes"] * 60
    ):
        raise ValueError("Reserve at least one evaluation timeout within the campaign budget")
    if config["job_max_minutes"] <= config["max_minutes"]:
        raise ValueError("Agent job budget must exceed campaign budget for handoff and collection")
    tasks = config["tasks"]
    if (not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) for t in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError("tasks must be a nonempty list of unique registered task names")
    for task in tasks:
        if not has_iterative_protocol(task):
            raise ValueError(f"Task has no iterative protocol: {task}")
        resource = task_resources(task).joinpath("task.json")
        if resource.is_file():
            validate_rounds(task, json.loads(resource.read_bytes()), config["rounds"])
        if not isinstance(config["task_arguments"].get(task), str):
            raise ValueError(f"Missing task arguments: {task}")
    for key in ("model", "effort", "environment_id"):
        if config[key] is not None and (not isinstance(config[key], str)
                                       or not config[key].strip()):
            raise ValueError(f"{key} must be nonempty or null")
    for key in ("evaluation_prefix", "execution_instructions", "python"):
        if not isinstance(config[key], str) or len(config[key]) > 16384:
            raise ValueError(f"{key} must be a bounded string")
    if not config["python"].strip():
        raise ValueError("python must name the prepared target interpreter")
    # Only the task-owned device count can be interpolated, never a shell command.
    shlex.split(config["evaluation_prefix"].replace("{devices}", "1"))
    if "{" in config["evaluation_prefix"].replace("{devices}", ""):
        raise ValueError("Only {devices} is supported in evaluation_prefix")
    config["policy"] = validate_policy(config["policy"])


def _manifest(root):
    root = _io_path(root)
    paths = sorted(root.rglob("*"))
    if root.is_symlink() or any(path.is_symlink() for path in paths):
        raise ValueError("Comparison resources cannot contain symbolic links")
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in paths if path.is_file()
            and "__pycache__" not in path.parts and path.suffix != ".pyc"}


_KNOWLEDGE_PATHS = (
    RELEASE_INTAKE_PIN, "_atomic", "knowledge/data", "knowledge/atoms", "knowledge/compositions",
)


def _knowledge_path(relative):
    return any(relative == path or relative.startswith(path + "/") for path in _KNOWLEDGE_PATHS)


def _copy_runtime(source, destination, condition):
    source, destination = _io_path(source), _io_path(destination)
    def ignored(directory, names):
        result = [name for name in names if name == "__pycache__" or name.endswith(".pyc")]
        if condition == "off":
            parent = Path(directory).relative_to(source)
            result.extend(name for name in names if _knowledge_path((parent / name).as_posix()))
        return result
    shutil.copytree(source, destination, ignore=ignored)


def _prefix(config, manifest):
    devices = manifest.get("devices", manifest.get("world_size", 2))
    if type(devices) is not int or devices < 1:
        raise ValueError("Task must declare its positive device count")
    return config["evaluation_prefix"].replace("{devices}", str(devices))


def _view_digest(view):
    # Find and Read evaluate independently. Only the evaluation instant may vary.
    return digest({**view, "as_of": None})


def _freeze_knowledge_delivery(manifest, task, *, bundled_seal=None):
    if "knowledge_delivery" not in manifest:
        return None
    requirement = manifest["knowledge_delivery"]
    fields = {"query", "scenario", "ref"}
    if (not isinstance(requirement, dict)
            or not fields <= requirement.keys() <= fields | {"context_bytes", "decision"}
            or any(not isinstance(requirement[key], str) or not requirement[key].strip()
                   for key in fields)
            or not requirement["ref"].startswith("package:")):
        raise ValueError(f"{task}: knowledge_delivery requires a query, scenario and package ref")
    limit = requirement.get("context_bytes", KNOWLEDGE_CONTEXT_BYTES)
    if type(limit) is not int or limit < 0:
        raise ValueError(f"{task}: knowledge_delivery.context_bytes must be a nonnegative integer")
    scenario = SCENARIO_ALIASES.get(requirement["scenario"], requirement["scenario"])
    library = InstalledKnowledge.for_request(bundled_seal)
    if "decision" in requirement or library is not None:
        ref = requirement["ref"]
        if library is None or "decision" not in requirement:
            raise ValueError(f"{task}: {ref} requires installed Knowledge and a decision target")
        backend = manifest.get("backend")
        reader, decision = library.session_decisions(requirement["decision"], backend=backend)
        found = reader.find(requirement["query"], scenario=scenario, backend=backend,
                            kinds=("record",), decision=decision)
        for hit in found["items"]:
            receipt = hit["decision_receipt"]
            if (receipt["binding"]["ref"] == ref and receipt["delivered"]
                    and not receipt["omitted"]):
                return {**requirement, "scenario": scenario,
                        "revision": receipt["binding"]["revision"], "decision_receipt": receipt,
                        "view_sha256": _view_digest(hit["decision_view"]),
                        "context_bytes": limit, "budget_source": "experiment_plan"}
        raise ValueError(f"{task}: no deliverable decision for {ref}")
    # Historical task inputs may refer to a v1 record from an unsealed source tree.
    card = KnowledgeReader().read(requirement["ref"]).view()
    card_scenario = card.get("scenario")
    if (card["kind"] != "knowledge" or card["entrypoint"] != "record.json"
            or SCENARIO_ALIASES.get(card_scenario, card_scenario) != scenario):
        raise ValueError(f"{task}: expected a package knowledge card for the declared scenario")
    return {**requirement, "scenario": scenario, "revision": card["revision"],
            "body_sha256": card["resources"]["record.json"],
            "context_bytes": limit, "budget_source": "experiment_plan"}


def _arms_for_focus(focus):
    if focus == "inferrsi":
        return ("inferrsi", "plain")
    return ("candidate", "baseline") if focus in ("indexer", "analyzer") else ("on", "off")


def _round_execution(plan, trial):
    """Older comparisons and other focuses freeze one policy for the whole task."""
    settings = plan["task_settings"][trial["task"]]
    if "round_execution_by_arm" in settings:
        return settings["round_execution_by_arm"][trial["condition"]]
    return settings.get("round_execution", {})


def _knowledge_enabled(plan, trial):
    return (plan.get("focus") in ("indexer", "analyzer")
            or trial["condition"] in ("on", "inferrsi"))


def _knowledge_requirement(plan, trial):
    if _knowledge_enabled(plan, trial):
        return plan["task_settings"][trial["task"]].get("knowledge_delivery")
    return None


def _validate_evolution_overhead(
    evo_doc, evo_sha, *, base_meta, cand_meta,
    expected_kind="indexer_evolution_report", policy_label="ranking",
):
    if evo_doc.get("kind") != expected_kind:
        raise ValueError(f"--evolution-report must be an {expected_kind} JSON")
    if type(evo_doc.get("schema_version")) is not int or evo_doc["schema_version"] != 1:
        raise ValueError("--evolution-report requires schema_version == 1")
    selected_rule = evo_doc.get("selected_rule")
    if not isinstance(selected_rule, dict) or selected_rule != cand_meta["receipt"]:
        raise ValueError(
            f"--evolution-report selected_rule receipt does not match the candidate "
            f"{policy_label} policy"
        )
    report_h0 = evo_doc.get("h0_receipt")
    if not isinstance(report_h0, dict) or report_h0 != base_meta["receipt"]:
        raise ValueError(
            f"--evolution-report h0_receipt does not match the baseline {policy_label} policy"
        )
    evolver_mode = evo_doc.get("evolver_mode")
    if not isinstance(evolver_mode, str) or not evolver_mode.strip():
        raise ValueError("--evolution-report evolver_mode must be a non-empty string")
    status = evo_doc.get("status")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("--evolution-report status must be a non-empty string")
    rounds_attempted = evo_doc.get("rounds_attempted")
    if type(rounds_attempted) is not int or rounds_attempted < 0:
        raise ValueError("--evolution-report rounds_attempted must be a nonnegative integer")
    budget = evo_doc.get("budget")
    if not isinstance(budget, dict):
        raise ValueError("--evolution-report budget must be a JSON object")
    for int_field in ("evolver_calls_submitted", "total_input_tokens", "total_output_tokens"):
        val = budget.get(int_field)
        if val is not None and (type(val) is not int or val < 0):
            raise ValueError(
                f"--evolution-report budget.{int_field} must be a nonnegative integer"
            )
    for num_field in ("spent_units", "reserved_units"):
        val = budget.get(num_field)
        if val is not None and (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or val < 0
        ):
            raise ValueError(
                f"--evolution-report budget.{num_field} must be a finite nonnegative number"
            )
    tokens_known = budget.get("usage_tokens_known")
    if tokens_known is not None and type(tokens_known) is not bool:
        raise ValueError("--evolution-report budget.usage_tokens_known must be a boolean")
    validated_budget = {
        "evolver_calls_submitted": budget.get("evolver_calls_submitted"),
        "spent_units": budget.get("spent_units"),
        "reserved_units": budget.get("reserved_units"),
        "usage_tokens_known": budget.get("usage_tokens_known"),
        "total_input_tokens": budget.get("total_input_tokens"),
        "total_output_tokens": budget.get("total_output_tokens"),
    }
    return {
        "report_sha256": evo_sha,
        "evolver_mode": evolver_mode,
        "status": status,
        "rounds_attempted": rounds_attempted,
        "selected_rule": deepcopy(selected_rule),
        "budget": validated_budget,
    }


def _resolve_indexer_inputs(args):
    baseline_file = getattr(args, "baseline_ranking_policy_file", None)
    raw_baseline_name = getattr(args, "baseline_ranking_policy", None)
    if baseline_file is not None and raw_baseline_name is not None:
        raise ValueError(
            "Supply at most one of --baseline-ranking-policy and --baseline-ranking-policy-file"
        )
    baseline_name = None if baseline_file is not None else raw_baseline_name or "default"
    candidate_file = getattr(args, "candidate_ranking_policy_file", None)
    candidate_name = getattr(args, "candidate_ranking_policy", None)
    if candidate_name is None and candidate_file is None:
        raise ValueError(
            "--focus indexer requires --candidate-ranking-policy or "
            "--candidate-ranking-policy-file"
        )
    _, base_meta = _resolve_policy(
        name=baseline_name, config_path=baseline_file, role="baseline",
    )
    _, cand_meta = _resolve_policy(
        name=candidate_name, config_path=candidate_file, role="candidate",
    )
    overhead = None
    evo_path = getattr(args, "evolution_report", None)
    if evo_path is not None:
        evo_doc, evo_sha = _read_json_object(
            evo_path, label="--evolution-report", max_bytes=MAX_SUITE_BYTES,
        )
        overhead = _validate_evolution_overhead(
            evo_doc, evo_sha, base_meta=base_meta, cand_meta=cand_meta,
        )
    return {"baseline": base_meta, "candidate": cand_meta}, overhead


def _resolve_analyzer_policy_meta(*, name, config_path, role):
    from inferrsi.harness.analyzer.analysis_policy import (
        load_analysis_policy_file,
        managed_analysis_policy,
    )

    if config_path is not None:
        policy = load_analysis_policy_file(config_path)
        source = "configuration"
    else:
        policy = managed_analysis_policy(name)
        source = "named"
    return {
        "role": role,
        "source": source,
        "receipt": policy.receipt(),
    }


def _resolve_analyzer_inputs(args):
    baseline_file = getattr(args, "baseline_analysis_policy_file", None)
    raw_baseline_name = getattr(args, "baseline_analysis_policy", None)
    if baseline_file is not None and raw_baseline_name is not None:
        raise ValueError(
            "Supply at most one of --baseline-analysis-policy and "
            "--baseline-analysis-policy-file"
        )
    baseline_name = None if baseline_file is not None else raw_baseline_name or "default"
    candidate_file = getattr(args, "candidate_analysis_policy_file", None)
    candidate_name = getattr(args, "candidate_analysis_policy", None)
    if candidate_file is not None and candidate_name is not None:
        raise ValueError(
            "Supply at most one of --candidate-analysis-policy and "
            "--candidate-analysis-policy-file"
        )
    if candidate_name is None and candidate_file is None:
        raise ValueError(
            "--focus analyzer requires --candidate-analysis-policy or "
            "--candidate-analysis-policy-file"
        )
    base_meta = _resolve_analyzer_policy_meta(
        name=baseline_name, config_path=baseline_file, role="baseline",
    )
    cand_meta = _resolve_analyzer_policy_meta(
        name=candidate_name, config_path=candidate_file, role="candidate",
    )
    overhead = None
    evo_path = getattr(args, "evolution_report", None)
    if evo_path is not None:
        evo_doc, evo_sha = _read_json_object(
            evo_path, label="--evolution-report", max_bytes=MAX_SUITE_BYTES,
        )
        overhead = _validate_evolution_overhead(
            evo_doc, evo_sha, base_meta=base_meta, cand_meta=cand_meta,
            expected_kind="analyzer_evolution_report", policy_label="analysis",
        )
    return {"baseline": base_meta, "candidate": cand_meta}, overhead


def prepare(args, *, bundled_seal=None):
    focus = getattr(args, "focus", "knowledge")
    if focus not in ("knowledge", "inferrsi", "indexer", "analyzer"):
        raise ValueError(f"Unsupported comparison focus: {focus}")
    indexer_flags = (
        "baseline_ranking_policy",
        "baseline_ranking_policy_file",
        "candidate_ranking_policy",
        "candidate_ranking_policy_file",
    )
    analyzer_flags = (
        "baseline_analysis_policy",
        "baseline_analysis_policy_file",
        "candidate_analysis_policy",
        "candidate_analysis_policy_file",
    )
    if focus != "indexer" and any(getattr(args, name, None) is not None for name in indexer_flags):
        raise ValueError("Ranking policy options require --focus indexer")
    if focus != "analyzer" and any(
        getattr(args, name, None) is not None for name in analyzer_flags
    ):
        raise ValueError("Analysis policy options require --focus analyzer")
    if focus in ("knowledge", "inferrsi") and getattr(args, "evolution_report", None) is not None:
        raise ValueError("--evolution-report requires --focus indexer or --focus analyzer")
    ranking_policies = None
    analysis_policies = None
    evolution_overhead = None
    if focus == "indexer":
        ranking_policies, evolution_overhead = _resolve_indexer_inputs(args)
    elif focus == "analyzer":
        analysis_policies, evolution_overhead = _resolve_analyzer_inputs(args)

    config, sources = resolve_config(args)
    if not config["environment_id"]:
        return {"state": "configuration_required", "resolved_config": config,
                "parameter_sources": sources,
                "next_action": {
                    "operation": "select_prepared_execution_environment",
                    "instructions": "Select an existing authorized environment satisfying the "
                    "task manifests. Supply --environment-id, --evaluation-prefix and optional "
                    "--execution-instructions or project .inferrsi/benchmarks.json. Inspect task "
                    "requirements with benchmarks show. Credentials stay outside configuration.",
                }}
    prefix = f"{focus}-"
    root = (args.output or Path("outputs") / (
        prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-" + uuid.uuid4().hex[:8]
    )).resolve()
    if root.exists():
        raise ValueError("Comparison output must be new; use --action status to resume")
    runtime = Path(str(files("inferrsi"))).resolve()
    if root.is_relative_to(runtime) or any(p.is_symlink() for p in runtime.rglob("*")):
        raise ValueError("Runtime must contain regular files and output must be outside it")
    task_settings = {}
    for name in config["tasks"]:
        resource = Path(str(task_resources(name)))
        manifest = _object(resource / "task.json")
        settings = run_task_protocol(resource, sha256(resource / "optimization.py"),
                                      "validate_arguments",
                                      arguments=shlex.split(config["task_arguments"][name]))
        task_files = _manifest(resource)
        for shared in protocol_resources(name, benchmark_root=runtime / "benchmark"):
            if shared.name in task_files:
                raise ValueError(f"Duplicate task resource: {shared.name}")
            task_files[shared.name] = sha256(shared)
        task_settings[name] = {"settings": settings, "files": task_files,
                               "evaluation_prefix": _prefix(config, manifest)}
        execution = resolve_round_execution(
            manifest, box=config["box"], async_overlap=config["async_overlap"],
            box_zygote=config["box_zygote"], settings=settings,
            local_target=not shlex.split(task_settings[name]["evaluation_prefix"]),
        )
        if focus == "inferrsi" and "round_execution" in execution:
            # The host grades plain submissions cold, even with explicit managed overrides.
            plain = resolve_round_execution(manifest, box="off", async_overlap="off",
                                            box_zygote="off")
            task_settings[name]["round_execution_by_arm"] = {
                "inferrsi": execution["round_execution"], "plain": plain["round_execution"],
            }
        else:
            task_settings[name].update(execution)
        task_settings[name].update(profiling.freeze(config.get("profiling")))
        requirement = _freeze_knowledge_delivery(manifest, name, bundled_seal=bundled_seal)
        if requirement is not None:
            task_settings[name]["knowledge_delivery"] = requirement
        elif focus == "indexer":
            raise ValueError(
                f"{name}: --focus indexer requires task manifest knowledge_delivery target"
            )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compare-", dir=_io_path(root.parent)) as temporary:
        staging = Path(temporary) / "experiment"
        staging.mkdir()
        _prepare_at(
            config, sources, runtime, task_settings, staging,
            focus=focus, ranking_policies=ranking_policies,
            analysis_policies=analysis_policies,
            evolution_overhead=evolution_overhead,
        )
        _publish_directory(staging, _io_path(root))
    return status(root)


def _prepare_at(
    config, sources, runtime, task_settings, root,
    *, focus="knowledge", ranking_policies=None, analysis_policies=None,
    evolution_overhead=None,
):
    runtime_files = _manifest(runtime)
    knowledge_files = {key: value for key, value in runtime_files.items()
                       if _knowledge_path(key)}
    treatment, reference = _arms_for_focus(focus)
    trials = []
    for task in config["tasks"]:
        for repeat in range(1, config["repeats"] + 1):
            order = (treatment, reference) if repeat % 2 else (reference, treatment)
            for condition in order:
                trial_id = f"{task}-r{repeat:03d}-{condition}"
                workspace = root / "trials" / f"{len(trials) + 1:04d}"
                workspace.mkdir(parents=True)
                copy_mode = "off" if condition in ("plain", "off") else "on"
                _copy_runtime(runtime, workspace / "runtime/inferrsi", copy_mode)
                entry = {"id": trial_id, "task": task, "repeat": repeat,
                         "condition": condition,
                         "workspace": workspace.relative_to(root).as_posix()}
                requirement = task_settings[task].get("knowledge_delivery", {})
                if copy_mode == "on" and "decision" in requirement:
                    target_path = workspace / "knowledge_conditions.json"
                    atomic_write_json(target_path, requirement["decision"]["target"])
                    entry["knowledge_conditions_file"] = target_path.name
                    entry["knowledge_conditions_file_sha256"] = sha256(target_path)
                if focus == "indexer" and ranking_policies[condition]["source"] == "configuration":
                    policy_path = workspace / "ranking_policy.json"
                    atomic_write_json(policy_path, ranking_policies[condition]["receipt"])
                    entry["ranking_policy_file"] = "ranking_policy.json"
                    entry["ranking_policy_file_sha256"] = sha256(policy_path)
                if (
                    focus == "analyzer"
                    and analysis_policies[condition]["source"] == "configuration"
                ):
                    policy_path = workspace / "analysis_policy.json"
                    atomic_write_json(policy_path, analysis_policies[condition]["receipt"])
                    entry["analysis_policy_file"] = "analysis_policy.json"
                    entry["analysis_policy_file_sha256"] = sha256(policy_path)
                trials.append(entry)
    plan = {"schema_version": 1, "focus": focus, "config": config,
            "campaign_binding": "attempt-v1:" + uuid.uuid4().hex,
            "metrics_policy": POLICY, "token_coverage_rule": TOKEN_COVERAGE_RULE,
            "diagnosis_required": True, "knowledge_command": "find", "session_entry": "session",
            "parameter_sources": sources, "task_settings": task_settings,
            "runtime_files": {key: value for key, value in runtime_files.items()
                              if key not in knowledge_files},
            "session_runtime_identity": session_runtime_identity(),
            "knowledge_files": knowledge_files,
            "trials": trials,
            "knowledge_boundary": "isolated runtime corpus and session gate; native host "
            "filesystem/network access follows identical task instructions, not an OS sandbox"}
    if focus == "inferrsi":
        plan["knowledge_boundary"] = (
            "Only the InferRSI agent receives the optimization runtime. The plain agent receives "
            "task inputs and measurement feedback from a host grader. Workspace and instruction "
            "isolation depend on the native host, without an OS sandbox."
        )
    if focus == "indexer":
        plan["ranking_policies"] = ranking_policies
        if evolution_overhead is not None:
            plan["evolution_overhead"] = evolution_overhead
    elif focus == "analyzer":
        plan["analysis_policies"] = analysis_policies
        if evolution_overhead is not None:
            plan["evolution_overhead"] = evolution_overhead
    atomic_write_json(root / "experiment.json", plan)
    atomic_write_json(root / "state.json", {"schema_version": 1, "plan_digest": digest(plan),
                                            "collections": {}})


def _expected_runtime(plan, trial):
    expected = dict(plan["runtime_files"])
    if _knowledge_enabled(plan, trial):
        expected.update(plan["knowledge_files"])
    else:
        # Older plans counted the sealed generation as shared code. Never retry
        # or dispatch an off arm that still contains that corpus.
        expected = {key: value for key, value in expected.items() if not _knowledge_path(key)}
    return expected


def _attempts(state, trial):
    """Archived (collected, superseded) attempts of one trial, oldest first."""
    return state.get("attempts", {}).get(trial["id"], [])


def _attempt_number(state, trial):
    return len(_attempts(state, trial)) + 1


def _attempt_reference(plan, trial, number):
    return {"comparison": digest(plan), "trial": trial["id"], "attempt": number}


def _campaign_condition(plan, trial, number):
    """Carry dispatch identity through the existing frozen managed-session condition."""
    if "campaign_binding" not in plan or trial["condition"] == "plain":
        return trial["id"]
    return f"{trial['id']}-attempt-{number:03d}-{digest(plan)}"


class _AttemptMismatch(ValueError):
    """The native job was prepared for another comparison attempt."""


def _attempt_host(job, plan, trial, number, *, read_only=False):
    host = manager.agent_session_status(job, read_only=read_only)
    _check_attempt_host(host, plan, trial, number)
    return host


def _check_attempt_host(host, plan, trial, number):
    if "campaign_binding" in plan:
        reference = host["request"].get("task_reference")
        if (not isinstance(reference, dict) or type(reference.get("attempt")) is not int
                or reference != _attempt_reference(plan, trial, number)):
            raise _AttemptMismatch("Native job does not belong to this comparison attempt")


def _attempt_paths(trial, number):
    """Relative job and workspace; attempt 1 keeps the paths of earlier experiments."""
    suffix = "" if number == 1 else f"-attempt-{number:03d}"
    return "jobs/" + trial["id"] + suffix, trial["workspace"] + suffix


def _job(root, trial, number):
    return root / _attempt_paths(trial, number)[0]


def _workspace(root, trial, number):
    return root / _attempt_paths(trial, number)[1]


def _reference_shape(reference, keys):
    """A collection reference names one file directly under this experiment's collections/."""
    path = reference.get("path") if isinstance(reference, dict) else None
    parts = Path(path).parts if isinstance(path, str) else ()
    return (isinstance(reference, dict) and set(reference) in keys and len(parts) == 2
            and parts[0] == "collections" and parts[1] not in ("..", ".")
            and path == "collections/" + parts[1]
            and isinstance(reference["sha256"], str))


def _validate_attempts(plan, state):
    """Check every attempt and collection reference before any collection file is read."""
    trial_ids = {t["id"] for t in plan["trials"]}
    attempts = state.get("attempts", {})
    if not isinstance(attempts, dict) or attempts.keys() - trial_ids:
        raise ValueError("Malformed comparison attempts")
    if state["collections"].keys() - trial_ids:
        raise ValueError("Malformed comparison collections")
    paths = []
    for trial in plan["trials"]:
        archived = attempts.get(trial["id"], [])
        if not isinstance(archived, list) or trial["id"] in attempts and not archived:
            raise ValueError("Malformed comparison attempts")
        for number, entry in enumerate(archived, 1):
            job, workspace = _attempt_paths(trial, number)
            if (not isinstance(entry, dict)
                    or set(entry) != {"attempt", "job", "workspace", "collection"}
                    or entry["attempt"] != number or entry["job"] != job
                    or entry["workspace"] != workspace
                    or not _reference_shape(entry["collection"], ({"path", "sha256"},))):
                raise ValueError("Malformed comparison attempts")
            paths.append(entry["collection"]["path"])
        current = state["collections"].get(trial["id"])
        if current is None:
            continue
        # References written before retries existed carry no attempt number.
        if not _reference_shape(current, ({"path", "sha256"}, {"path", "sha256", "attempt"})):
            raise ValueError("Malformed comparison collections")
        attempt = current.get("attempt", 1)
        if type(attempt) is not int or attempt != len(archived) + 1:
            raise ValueError("Malformed comparison attempts")
        paths.append(current["path"])
    # Each attempt owns its own record; one file cannot stand for two attempts.
    if len(set(paths)) != len(paths):
        raise ValueError("Malformed comparison collections")


def _retained(root, reference, trial_id, attempt):
    """Return one retained collection record, refused unless it is still that attempt's own.

    The reference must name a regular file (not a link) directly under this experiment's
    collections/ directory. At most 2 MiB are read, once, checked against the recorded
    digest and decoded. The record's ``id`` must be the trial that holds the reference
    and its ``attempt`` the attempt the reference stands for, so two valid references
    exchanged between trials or between attempts of one trial are refused, not
    misattributed. Records collected before retries existed carry no ``attempt``; they
    can only be attempt 1.
    """
    if not _reference_shape(reference, ({"path", "sha256"}, {"path", "sha256", "attempt"})):
        raise ValueError("Malformed comparison collections")
    path = _io_path(root / reference["path"])
    limit = 2 * 1024 * 1024
    data = None
    try:
        directory = os.lstat(_io_path(root / "collections"))
        if stat.S_ISDIR(directory.st_mode) and stat.S_ISREG(os.lstat(path).st_mode):
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                 | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(descriptor, "rb") as stream:
                if stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    # Bound the bytes actually read: the file may grow after it was opened.
                    data = stream.read(limit + 1)
                    if len(data) > limit:
                        raise ValueError("Comparison JSON document exceeds 2 MiB")
    except OSError:
        data = None
    if data is None or hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("Retained comparison collection changed")
    record = decode(data)
    if not isinstance(record, dict) or record.get("id") != trial_id:
        raise ValueError("Retained comparison collection belongs to another trial")
    recorded = record.get("attempt", 1)
    if type(recorded) is not int or recorded != attempt:
        raise ValueError("Retained comparison collection belongs to another attempt")
    return record


def _load_records(root):
    """Strictly check the plan, attempt records and every retained collection.

    All collection references (archived and current) are
    shape-checked before any file is read; then a changed, lost, foreign or exchanged
    collection record is refused before any workspace is published or state is written.
    """
    plan, state = _object(root / "experiment.json"), _object(root / "state.json")
    if plan.get("schema_version") != 1 or state.get("plan_digest") != digest(plan):
        raise ValueError("Frozen comparison plan changed")
    if "campaign_binding" in plan:
        binding = plan["campaign_binding"]
        if not isinstance(binding, str) or not re.fullmatch(r"attempt-v1:[0-9a-f]{32}", binding):
            raise ValueError("Unsupported comparison campaign binding")
    if not isinstance(state.get("collections"), dict):
        raise ValueError("Malformed comparison collections")
    _validate_attempts(plan, state)
    for trial in plan["trials"]:
        for entry in _attempts(state, trial):
            _retained(root, entry["collection"], trial["id"], entry["attempt"])
        if trial["id"] in state["collections"]:
            _retained(root, state["collections"][trial["id"]], trial["id"],
                      _attempt_number(state, trial))
    return plan, state


def _load(root):
    plan, state = _load_records(root)
    for trial in plan["trials"]:
        if _runtime_error(root, plan, trial, _attempt_number(state, trial)) is not None:
            raise ValueError(f"Frozen comparison runtime changed: {trial['id']}")
    return plan, state


def _runtime_error(root, plan, trial, number):
    """Why an attempt's runtime copy no longer matches the frozen manifest, or None."""
    workspace = _workspace(root, trial, number)
    runtime = _io_path(workspace / "runtime/inferrsi")
    try:
        if not runtime.is_dir():
            return "missing"
        if _manifest(runtime) != _expected_runtime(plan, trial):
            return "changed"
        for field_key, sha_key, missing_err, changed_err in (
            (
                "knowledge_conditions_file", "knowledge_conditions_file_sha256",
                "missing_knowledge_conditions", "changed_knowledge_conditions",
            ),
            (
                "ranking_policy_file", "ranking_policy_file_sha256",
                "missing_ranking_policy", "changed_ranking_policy",
            ),
            (
                "analysis_policy_file", "analysis_policy_file_sha256",
                "missing_analysis_policy", "changed_analysis_policy",
            ),
        ):
            policy_rel = trial.get(field_key)
            if policy_rel is not None:
                policy_path = _io_path(workspace / policy_rel)
                if policy_path.is_symlink() or not policy_path.is_file():
                    return missing_err
                if sha256(policy_path) != trial.get(sha_key):
                    return changed_err
        return None
    except (OSError, ValueError) as error:
        return type(error).__name__


def _collection_digest(state):
    # Experiments without retries keep their published-report freshness digest.
    if not state.get("attempts"):
        return digest(state["collections"])
    return digest({"collections": state["collections"], "attempts": state["attempts"]})


def _archived_result(root, trial, entry):
    return _retained(root, entry["collection"], trial["id"], entry["attempt"])


def _session_key(native):
    # Optional routing metadata cannot establish that a reused ID is independent.
    return native["host"], native["session_id"]


def _select(plan, trial_id):
    found = [trial for trial in plan["trials"] if trial["id"] == trial_id]
    if len(found) != 1:
        raise ValueError("Select a declared --trial ID from comparison status")
    return found[0]


def _plain_handoff(plan, trial, workspace):
    """Expose public inputs only. The host keeps the evaluator and its ledger outside."""
    source = workspace / "runtime/inferrsi/benchmark/tasks" / trial["task"]
    agent = workspace / "agent"
    agent.mkdir(exist_ok=True)
    if agent.is_symlink() or any(agent.iterdir()):
        raise ValueError("Plain agent workspace must be fresh")
    for name in ("TASK.md", "baseline.py"):
        shutil.copyfile(source / name, agent / name)
    shutil.copyfile(source / "baseline.py", agent / "candidate.py")
    revision = _object(source / "task.json").get("revision")
    target = f"Use target revision {revision}. " if revision else ""
    config = plan["config"]
    wait = "Wait for the host's measurement before drafting or editing the next candidate. "
    if _round_execution(plan, trial).get("async_overlap"):
        wait = (
            "After the host acknowledges submission, you may prepare a separate draft using "
            "only light CPU work. Wait for the host's measurement and check the selected parent "
            "before updating candidate.py or submitting again. "
        )
    prompt = (
        f"Optimize {trial['task']} in this fresh conversation. Read TASK.md and baseline.py. "
        f"{target}Use only this workspace and supplied inputs in {config['environment_id']}. "
        "Do not inspect parent directories, other trials, earlier solutions or conversations. "
        "Do not delegate, use optimizer tools, skills, knowledge stores or web research. "
        "Public target library APIs are available. Report any policy violation.\n"
        f"{config['execution_instructions']}\n"
        f"Submit exactly {config['rounds']} cumulative candidates, one at a time, within "
        f"{config['max_minutes']} minutes including a {config['final_reserve_seconds']} second "
        "final reserve. Write candidate.py and send the host the submission number (from 1) "
        f"and a short description of your change. {wait}"
        "The host independently retests the best valid submission after the last step."
    )
    if profiling.enabled(config.get("profiling")):
        prompt += (
            " The host supplies your own separate diagnostic evidence when available. "
            "Operator durations can overlap and include setup. They are not scores."
        )
        if profiling.allows_request(config["profiling"]):
            prompt += " You may ask the host for a diagnostic before the next submission."
    return agent, prompt


def _start_grading(plan, trial, workspace, job_id):
    campaign = workspace / "campaign"
    if campaign.exists():
        if campaign.is_symlink() or _object(campaign / "plan.json").get("grading_job") != job_id:
            raise ValueError("Plain grading ledger belongs to a different job")
        return  # Repeated binding cannot reset the clock or best candidate.
    task = trial["task"]
    benchmark_grading.start(
        campaign, settings=_campaign_settings(plan, trial, job_id),
        task_source=workspace / "runtime/inferrsi/benchmark/tasks" / task,
        shared_resources=protocol_resources(
            task, benchmark_root=workspace / "runtime/inferrsi/benchmark",
        ),
        arguments=shlex.split(plan["config"]["task_arguments"][task]),
    )


def _grade(root, plan, progress, trial_id, step, description, *, status_only=False,
           profile_only=False):
    trial = _select(plan, trial_id)
    if plan["focus"] != "inferrsi" or trial["condition"] != "plain":
        raise ValueError("Grade requires a running, bound plain trial")
    number = _attempt_number(progress, trial)
    reference = _attempt_reference(plan, trial, number)
    workspace = _workspace(root, trial, number)
    campaign = workspace / "campaign"
    if campaign.is_symlink() or (status_only and not campaign.is_dir()):
        raise ValueError("Plain grading inputs differ from the frozen comparison")
    job = _job(root, trial, number)

    def check_attempt():
        _, current = _load_records(root)
        if (current["plan_digest"] != reference["comparison"]
                or _attempt_number(current, trial) != number or trial_id in current["collections"]):
            raise ValueError("Plain grading attempt changed or was already collected")

    if status_only:
        check_attempt()
        with benchmark_grading.bound_job(job, reference) as job_id:
            result = benchmark_grading.submission_status(
                campaign, step=step,
                settings=_campaign_settings(plan, trial, job_id, number=number),
            )
            check_attempt()
        return {"trial": trial_id, "step": step, **result}

    if profile_only and (type(step) is not int or step < 1):
        raise ValueError("Specify the next submission number with --step")
    if not profile_only and (not description or not description.strip()):
        raise ValueError("Grade requires the agent's --description")
    agent = workspace / "agent"
    if agent.is_symlink() or (agent / "candidate.py").is_symlink():
        raise ValueError("Plain submission must be a regular file in the agent workspace")

    # Take the job lock before releasing the comparison lock. Only this attempt
    # stays reserved across step validation, evaluation and the independent final.
    with ExitStack() as reservation:
        with file_lock(root / ".compare.lock"):
            check_attempt()
            job_id = reservation.enter_context(benchmark_grading.reserve(job, reference))
        if _runtime_error(root, plan, trial, number) is not None:
            raise ValueError(f"Frozen comparison runtime changed: {trial_id}")
        settings = _campaign_settings(plan, trial, job_id, number=number)
        if profile_only:
            reply = benchmark_grading.profile(campaign, settings=settings, step=step)
            check_attempt()
            return {"trial": trial_id, "step": step, **reply}
        state = benchmark_grading.grade(
            campaign, candidate=agent / "candidate.py", description=description,
            settings=settings, step=step,
        )
        check_attempt()
    # Keep the execution and grading ledger on the host.
    def feedback(record):
        return {k: v for k, v in record["assessment"].items()
                if k not in ("box_mode", "box_execution", "evidence_files")}

    return {"trial": trial["id"], "step": step, "state": state["state"],
            "feedback": {**feedback(state["rounds"][-1]), **profiling.feedback(state)},
            "final": feedback(state["final"]) if state["final"] else None}


def _prompt(root, plan, trial, workspace, *, number=1):
    config = plan["config"]
    runtime = _io_path(workspace / "runtime")
    campaign = workspace / "campaign"
    cli = [config["python"], "-B", "-m", "inferrsi"]
    current_entry = plan.get("session_entry") == "session"
    session = ["session"] if current_entry else ["benchmarks", "session"]
    start_action = ["start", "benchmark"] if current_entry else ["start"]
    knowledge_flag = "on" if _knowledge_enabled(plan, trial) else "off"
    start = [*cli, *session, *start_action,
             trial["task"], "--session", str(campaign), "--rounds", str(config["rounds"]),
             "--max-minutes", str(config["max_minutes"]),
             "--evaluation-timeout-seconds", str(config["evaluation_timeout_seconds"]),
             "--final-reserve-seconds", str(config["final_reserve_seconds"]),
             "--condition", _campaign_condition(plan, trial, number), "--knowledge", knowledge_flag]
    if plan.get("focus") == "indexer":
        arm_policy = plan["ranking_policies"][trial["condition"]]
        if arm_policy["source"] == "configuration":
            start.extend(("--ranking-policy-file", str(workspace / trial["ranking_policy_file"])))
        else:
            start.extend(("--ranking-policy", arm_policy["receipt"]["id"]))
    elif plan.get("focus") == "analyzer":
        arm_policy = plan["analysis_policies"][trial["condition"]]
        if arm_policy["source"] == "configuration":
            start.extend(
                ("--analysis-policy-file", str(workspace / trial["analysis_policy_file"]))
            )
        else:
            start.extend(("--analysis-policy", arm_policy["receipt"]["id"]))
    overlap = ""
    for key in ("box", "async_overlap", "box_zygote", "profiling"):
        if config.get(key) is not None:
            start.extend(("--" + key.replace("_", "-"), config[key]))
    if _round_execution(plan, trial).get("async_overlap"):
        overlap = (
            "On submitted, prepare separate lightweight drafts only. Run session wait "
            "--attempt ID --until settled with this session and reconcile the selected "
            "parent before the next submission or final. "
        )
    start.extend([
             "--evaluation-prefix", plan["task_settings"][trial["task"]]["evaluation_prefix"],
             "--evaluation-args", config["task_arguments"][trial["task"]],
             "--python", config["python"]])
    diagnosis = ""
    if plan.get("diagnosis_required"):
        diagnosis = (
            "Before searching, profile the frozen baseline or inspect existing measurements "
            "for the same workload and environment. Record the bottleneck, workload scope and "
            f"observed measurements with {' '.join(session)} diagnose --session <campaign> "
            "--bottleneck <description> --evidence <UTF-8-measurement-summary>. "
        )
    if profiling.enabled(config.get("profiling")):
        diagnosis += (
            "Inspect the profiling receipt on start and after settlement. The separate "
            "replay can include setup and overlapping work. Cite its capture_id when used. "
            "If unavailable use measurements, never infer operator timings. "
        )
        if profiling.allows_request(config["profiling"]):
            diagnosis += (
                "Request a fresh retained-input replay with session profile --session "
                "<campaign> --round N after N settled rounds when needed. "
            )
    retrieval = ""
    requirement = _knowledge_requirement(plan, trial)
    # Dispatch and retry also operate on experiments that froze an older runtime.
    scoped_find = plan.get("knowledge_command") == "find"
    lookup = "find with --session <campaign>" if scoped_find else "benchmarks session knowledge"
    if plan.get("focus") == "inferrsi" and requirement is None:
        retrieval = (
            "Before the first submission, run find with --session <campaign> for a specific "
            "implementation question. Execute a relevant hit's read_args and retain the "
            "nonempty linked read receipt. Report unavailable knowledge honestly.\n"
        )
    if requirement is not None:
        entry = ([*cli, "find", requirement["query"], "--session", str(campaign)]
                 if scoped_find else
                 [*cli, "benchmarks", "session", "knowledge", "--session", str(campaign),
                  "--query", requirement["query"]])
        knowledge = [*entry, "--scenario", requirement["scenario"]]
        if "decision" in requirement:
            knowledge.extend(("--purpose", requirement["decision"]["purpose"],
                              "--conditions", str(workspace / trial["knowledge_conditions_file"]),
                              "--kinds", "record", "--no-external"))
        if requirement.get("budget_source") != "experiment_plan":
            knowledge.extend(("--context-bytes", str(requirement["context_bytes"])))
        retrieval = (
            "After diagnosis, run the frozen knowledge request before the first round. "
            f"Knowledge argv (a JSON array, execute without a shell): {json.dumps(knowledge)}\n"
        )
        if requirement.get("budget_source") == "experiment_plan":
            retrieval += (f"The first-round limit is {requirement['context_bytes']} UTF-8 resource "
                          "bytes from this search, including repeated reads.\n")
        if scoped_find:
            key = "material_ref"
            if "decision" in requirement:
                key = "ref"
                if requirement["decision"]["purpose"] == "mechanism":
                    retrieval += ("The conditions describe the reference implementation being "
                                  "studied. Use its mechanism only. They do not establish the "
                                  "trial environment, applicability or performance.\n")
            retrieval += (f"Select the hit whose {key} equals {requirement['ref']} and "
                          "execute its read_args with the same runtime before the first round. "
                          "Retain the returned read receipt.\n")
    return (
        f"Run complete RSI optimization: {trial['task']}, condition {trial['condition']}.\n"
        f"Work only in {workspace}. Set PYTHONPATH to {runtime}; disable bytecode. "
        "Do not import another installed InferRSI or parent checkout. Use this fresh conversation; "
        "do not inspect other trials, prior solutions, the initiating conversation or reports. "
        "Do not delegate or create another conversation.\n"
        f"Prepared execution environment: {config['environment_id']}.\n"
        f"{config['execution_instructions']}\n"
        "Preflight before search; retain Python implementation/version, device model, framework "
        "and runtime versions, and allocator profile in environment-observation.json. "
        "Preserve shared dependencies. "
        "Record actual model/effort from the host observation when available; "
        "requested settings alone do not establish actual settings.\n"
        f"The permitted optimization knowledge source is this runtime's {lookup} "
        "when enabled. Other skill libraries, stores, external knowledge tools, web research "
        "and prior solutions are excluded in both. Public task/command operating instructions "
        "and target library APIs remain available to both. The off runtime omits the corpus. "
        "Report any observed policy violation; do not claim an OS sandbox.\n"
        f"Start argv (a JSON array, execute without a shell): {json.dumps(start)}\n"
        "For remote execution, copy this exact runtime to the prepared target. Use a private "
        "campaign directory there; return its entire unchanged tree to workspace/campaign above. "
        "Preserve bytes and relative paths. Exclude other trials and runtimes.\n"
        f"Read frozen TASK.md. {diagnosis}{retrieval}{overlap}"
        "Analyze feedback and choose a justified optimization each round. "
        "Submit candidate, --strategy and --hypothesis; cite delivered --knowledge-ref paths when "
        f"used and retain failures. When knowledge is enabled, use {lookup} for a "
        "specific implementation question after diagnosing the bottleneck. Complete frozen "
        "rounds and independently retest the selected candidate "
        "using session final. Never replace final with a search score.\n"
        "Return campaign, selected code, final delivery and environment observation. Report "
        "blocked/failed execution honestly. The initiator collects host receipts and actual usage."
    )


def status(root):
    plan, state = _load_records(root)
    result = _status(root, plan, state)
    issues = {}
    for trial in plan["trials"]:
        error = _runtime_error(root, plan, trial, _attempt_number(state, trial))
        if error is not None:
            issues[trial["id"]] = error
    if issues:
        action = {
            "operation": "restore_frozen_runtime",
            "instructions": "Restore the runtime copies that match the frozen on/off manifest.",
        }
        if "reports" in result["next_action"]:
            action["reports"] = result["next_action"]["reports"]
        result.update(read_only=True, runtime_issues=issues, next_action=action)
    return result


def _status(root, plan, state, *, host_views=None):
    rows, active = [], None
    for trial in plan["trials"]:
        number = _attempt_number(state, trial)
        job = _job(root, trial, number)
        if host_views is None:
            try:
                view = (_attempt_host(job, plan, trial, number, read_only=True)
                        if job.exists() else None)
            except (OSError, ValueError) as error:
                # As in report: unverifiable job evidence blocks only this trial.
                view = {"state": "blocked", "native_session": None,
                        "error": type(error).__name__}
        else:
            view = host_views[trial["id"]]
        collection = state["collections"].get(trial["id"])
        previous = [{"attempt": entry["attempt"], "collection": entry["collection"]["path"],
                     "status": _archived_result(root, trial, entry).get("status")}
                    for entry in _attempts(state, trial)]
        row = {**trial, "workspace": _attempt_paths(trial, number)[1], "attempt": number,
               "previous_attempts": previous, "job": str(job),
               "campaign": str(_workspace(root, trial, number) / "campaign"),
               "state": view["state"] if view else "pending", "collection": collection,
               "host": view}
        if plan["focus"] == "inferrsi" and (policy := _round_execution(plan, trial)):
            row["round_execution"] = policy
        rows.append(row)
        if active is None and collection is None:
            active = row
    action = {"operation": "report", "instructions": "All declared trials were collected; "
              "generate the comparison report, including failures."}
    published = state.get("report")
    if (active is None and published
            and published["collection_digest"] == _collection_digest(state)):
        action = {"operation": "completed", "reports": published["paths"],
                  "instructions": "Read the generated comparison and report its scoped conclusion. "
                  "Use --action report to reverify evidence or regenerate a snapshot."}
    if active is not None:
        if active["host"] is None:
            action = {"operation": "dispatch", "trial": active["id"],
                      "instructions": "Reserve one handoff; call the host's fresh-session tool "
                      "with its exact prompt and workspace. Bind the returned native ID."}
        elif active["state"] == "blocked":
            action = {"operation": "inspect_retained_host_evidence", "trial": active["id"],
                      "instructions": "Verify the original native job receipts before collection."}
        elif active["state"] in manager.AGENT_TERMINAL_STATES:
            action = {"operation": "collect", "trial": active["id"],
                      "instructions": "Retain actual host metadata and campaign tree; collect. "
                      "Host completion is separate from independent final acceptance."}
        else:
            action = {"operation": active["host"]["next_action"], "trial": active["id"],
                      "native_session": active["host"]["native_session"],
                      "instructions": "Observe or resolve this original session before dispatching "
                      "another. Export observations with agents record or compare --action record.",
                      "observation_fields": {
                          "host": "bound host", "host_id": "bound host ID or null",
                          "session_id": "bound session ID", "state": "actual native state",
                          "native_receipt": "original host tool response object",
                          "benchmark_observation": {
                              "model": "actually observed model", "effort": "observed effort",
                              "environment_id": plan["config"]["environment_id"],
                              "environment_fingerprint": "digest of observed Python implementation "
                              "and version, runtime versions, device model and allocator profile",
                              "knowledge_policy_violation": "false only when no violation observed",
                          },
                          "usage": "optional actual cumulative input/output/cached_input tokens",
                          "usage_scope": "session_total when usage is present",
                          "native_session_window": "optional in the terminal observation: "
                          "{session_id, started_at, ended_at} in Unix seconds from the host's "
                          "own record of this session; never campaign or receipt times",
                      }}
    if plan["focus"] == "inferrsi" and "observation_fields" in action:
        action["observation_fields"]["benchmark_observation"]["optimizer"] = (
            "observed optimizer: inferrsi or plain")
        if active["condition"] == "plain" and active["state"] == "running":
            action["grading"] = (
                "For each submission use --action grade --trial " + active["id"]
                + " --step N --description TEXT. Return only feedback to the same agent. "
                "The last submission triggers an independent final before terminal record."
            )
            if profiling.enabled(plan["config"].get("profiling")):
                action["grading"] += " Relay only this job's profiling receipt from bind and grade."
                if profiling.allows_request(plan["config"]["profiling"]):
                    action["grading"] += (
                        " For a requested replay use --action profile --trial " + active["id"]
                        + " --step N before submission N."
                    )
            if active.get("round_execution", {}).get("async_overlap"):
                action["grading"] += (
                    " Keep grade running. During evaluation call --action grade-status --trial "
                    + active["id"] + " --step N and forward only a submitted acknowledgement "
                    "to permit drafting. Await the original grade result before the next step."
                )
    return {"output": str(root), "focus": plan["focus"], "config": plan["config"],
            "parameter_sources": plan["parameter_sources"], "trials": rows,
            "state": "collected" if active is None else "running", "next_action": action}


def dispatch(root, trial_id, *, parallel=False):
    plan, state = _load(root)
    trial = _select(plan, trial_id)
    number = _attempt_number(state, trial)
    job, workspace = _job(root, trial, number), _workspace(root, trial, number)
    if job.exists():
        _attempt_host(job, plan, trial, number, read_only=True)
    else:
        if not parallel:
            current = _status(root, plan, state)["next_action"]
            if current.get("trial") != trial_id or current["operation"] != "dispatch":
                raise ValueError("Dispatch the next declared trial or pass --parallel")
        job.parent.mkdir(exist_ok=True)
        if trial["condition"] == "plain":
            agent, prompt = _plain_handoff(plan, trial, workspace)
        else:
            agent, prompt = workspace, _prompt(root, plan, trial, workspace, number=number)
        manager.prepare_agent_session(
            job, prompt=prompt, workspace=agent,
            title=trial_id if number == 1 else f"{trial_id} attempt {number}",
            max_seconds=plan["config"]["job_max_minutes"] * 60,
            model=plan["config"]["model"], effort=plan["config"]["effort"],
            task_reference=_attempt_reference(plan, trial, number),
            frozen_inputs=(root / "experiment.json",),
        )
    return manager.dispatch_agent_session(job)


def _attempt_evidence(job, plan, trial, number, *, read_only=False):
    if not job.exists():
        return None, None, False
    declarations = set()

    def completed(payload):
        observed = payload.get("benchmark_observation")
        if isinstance(observed, dict):
            flag = observed.get("knowledge_policy_violation")
            if type(flag) is bool:
                declarations.add(flag)

    host, payload = manager.read_agent_session_evidence(
        job, decode=decode, on_completed=completed, read_only=read_only)
    _check_attempt_host(host, plan, trial, number)
    return host, payload, len(declarations) == 2


def _native_window(host, payload):
    """The attempt's own start/end: the bound native session's exported interval.

    Campaign start/end and the time a receipt was recorded are not attempt
    boundaries, so they never substitute for a missing interval.
    """
    native = host.get("native_session")
    if not native:
        return None, "native_session_not_created"
    window = payload.get("native_session_window") if payload is not None else None
    if not isinstance(window, dict):
        return None, "native_session_window_not_exported"
    start, end = _finite(window.get("started_at")), _finite(window.get("ended_at"))
    if (window.get("session_id") != native["session_id"] or start is None or end is None
            or end < start):
        return None, "native_session_window_invalid"
    return {"started_at": start, "ended_at": end,
            "source": "caller_exported_terminal_native_receipt"}, None


def _verified_capture(snapshot, reference, campaign_id):
    path = reference["path"]
    source = snapshot.file(path, "knowledge", reference["sha256"], document=True)
    if snapshot.verified([source]):
        capture, _ = verify_capture(snapshot.documents[path])
        if (capture is not None and capture["campaign_id"] == campaign_id
                and capture["assembled_text"] == assemble_context_text(capture["contexts"])):
            return capture
    return None


def _card_request(request, requirement):
    scenario = request.get("scenario")
    frozen = requirement["scenario"]
    return (request.get("relevance") == requirement["query"]
            and (not request.get("query") or request["query"] == requirement["query"])
            and SCENARIO_ALIASES.get(scenario, scenario) == SCENARIO_ALIASES.get(frozen, frozen))


def _complete_card_pages(pages, body_sha256):
    """Reconstruct bytes from verified intervals; keep the receipts that supplied them."""
    body = bytearray()
    contributors = []
    total = pages[0][0]["total_bytes"]
    for bounds, data, receipt in sorted(pages, key=lambda p: (p[0]["start"], -p[0]["end"])):
        start, end = bounds["start"], bounds["end"]
        if bounds["total_bytes"] != total or start > len(body):
            return []
        overlap = min(end, len(body)) - start
        if body[start:start + overlap] != data[:overlap]:
            return []
        if end > len(body):
            body.extend(data[overlap:])
            contributors.append(receipt)
    if len(body) == total and hashlib.sha256(body).hexdigest() == body_sha256:
        return contributors
    return []


def _same_selection(item, requirement):
    if (item.get("ref"), item.get("revision")) != (requirement["ref"], requirement["revision"]):
        return False
    if "decision" not in requirement:
        return "decision_receipt" not in item
    actual = item.get("decision_receipt")
    expected = requirement["decision_receipt"]
    return (actual is not None and actual["omitted"] == 0
            and all(actual[key] == expected[key] for key in ("binding", "sources", "delivered")))


def _card_delivery(snapshot, campaign_id, references, requirement):
    """Account for all actual resources in each frozen query's verified first-round inputs."""
    limit = requirement["context_bytes"]
    plan_budget = requirement.get("budget_source") == "experiment_plan"
    scoped = "decision" in requirement
    result = {"ref": requirement["ref"], "revision": requirement["revision"], "capture": None,
              "context_bytes": limit, "requests": []}
    if plan_budget:
        result["budget_source"] = "experiment_plan"
    groups = {}
    pages = {}
    card_hits = set()
    evidence_problem = False
    unknown_totals = set()
    for ref in references:
        kind = ref.get("kind")
        if (kind not in ("knowledge_search", "delivered_context")
                and not (scoped and kind == "empty_context")):
            continue
        capture = _verified_capture(snapshot, ref, campaign_id)
        request = capture["request"] if capture else {}
        if capture and _card_request(request, requirement) and scoped:
            if (request.get("decision") != requirement["decision"]
                    or request.get("knowledge_generation")
                    != requirement["decision_receipt"]["binding"]["generation"]):
                evidence_problem = True
        search_ref = ref.get("search_ref") or request.get("search_ref")
        if search_ref:
            group = groups.get(search_ref)
            if group is None:
                if capture and _card_request(request, requirement):
                    # A later valid query cannot account for this read's missing Find.
                    evidence_problem = True
                continue
            if capture is None:
                evidence_problem = True
                unknown_totals.add(search_ref)
                continue
            if (request.get("search_ref") != search_ref or not _card_request(request, requirement)
                    or request.get("context_bytes") != group.get("requested_bytes")):
                evidence_problem = True
        elif capture and _card_request(request, requirement):
            # Older managed commands ranked and delivered in one receipt.
            search_ref = ref["path"]
            group = {"search_ref": search_ref}
            if not plan_budget:
                group["requested_bytes"] = request.get("context_bytes")
            elif kind != "knowledge_search" or "context_bytes" in request:
                evidence_problem = True
            group.update(delivered_bytes=0, body_capture=None, omitted_for_budget=False)
            groups[search_ref] = group
            result["requests"].append(group)
            if kind == "knowledge_search":
                if any(_same_selection(hit, requirement) for hit in capture["items"]):
                    card_hits.add(search_ref)
                continue
            if (capture.get("retrieval") or {}).get("entrypoint") == "read":
                evidence_problem = True
                continue
            card_hits.add(search_ref)
        else:
            continue
        # Historical tools declared their own cap; the current protocol measures
        # delivered resource bytes directly against the frozen experiment plan.
        budget = capture.get("context_budget")
        decision_read = request.get("mode") == "decision_view"
        if plan_budget and ("context_bytes" in request
                            or (budget is not None and not decision_read)):
            evidence_problem = True
        if (not plan_budget and (budget is not None or search_ref == ref["path"])
                and (not isinstance(budget, dict) or type(budget.get("max_bytes")) is not int
                     or budget["max_bytes"] != group["requested_bytes"])):
            evidence_problem = True
        for context in capture["contexts"]:
            if context.get("kind") == "decision_view":
                group["delivered_bytes"] += len(context["content"].encode("utf-8"))
                if (scoped and kind == "delivered_context" and search_ref in card_hits
                        and group["body_capture"] is None
                        and _same_selection(context, requirement)
                        and _view_digest(json.loads(context["content"]))
                        == requirement["view_sha256"]):
                    group["body_capture"] = ref
                continue
            for resource in context["resources"]:
                data = resource["content"].encode("utf-8")
                group["delivered_bytes"] += len(data)
                if (scoped or context["ref"] != requirement["ref"] or search_ref not in card_hits
                        or context["revision"] != requirement["revision"]
                        or resource["path"] != "record.json"):
                    continue
                bounds = resource.get("content_range")
                if bounds is not None:
                    if (not request.get("search_ref")
                            or resource.get("source_sha256") != requirement["body_sha256"]):
                        continue
                    pages.setdefault(search_ref, []).append((bounds, data, ref))
                    if bounds["start"] != 0 or bounds["end"] != bounds["total_bytes"]:
                        continue
                if (resource["sha256"] == requirement["body_sha256"]
                        and group["body_capture"] is None):
                    group["body_capture"] = ref
        if any(o.get("ref") == requirement["ref"] and o.get("reason") == "context_limit"
               for o in capture["context_omissions"]):
            group["omitted_for_budget"] = True

    for search_ref, received in pages.items():
        group = groups[search_ref]
        if group["body_capture"] is None:
            group["body_captures"] = _complete_card_pages(received, requirement["body_sha256"])
    if evidence_problem:
        for search_ref in unknown_totals:
            groups[search_ref]["delivered_bytes"] = None
        return result, "First-round knowledge request or linked delivery could not be verified"
    for group in groups.values():
        used = group["delivered_bytes"]
        if (plan_budget or group["requested_bytes"] == limit) and used > limit:
            return result, (f"Frozen knowledge context budget exceeded before the first round "
                            f"({used} UTF-8 resource bytes delivered, {limit} allowed)")
    if not plan_budget and any(g["delivered_bytes"] and (type(g["requested_bytes"]) is not int
                               or g["requested_bytes"] != limit) for g in groups.values()):
        return result, "First-round knowledge context budget differs from the frozen plan"
    for group in groups.values():
        if not plan_budget and group["requested_bytes"] != limit:
            continue
        if group["body_capture"]:
            result["capture"] = group["body_capture"]
            return result, None
        if group.get("body_captures"):
            result["captures"] = group["body_captures"]
            return result, None
    gap = ("Required knowledge card body was not delivered before the first round: "
           + requirement["ref"])
    if any(g["omitted_for_budget"] for g in groups.values()):
        gap += " (recorded context budget omission)"
    return result, gap


def _campaign_runtime(plan, trial):
    identity = plan["session_runtime_identity"]
    # Historical comparisons used the managed runtime for both ledgers.
    source = benchmark_grading.SOURCE
    if trial["condition"] == "plain" and source in plan["runtime_files"]:
        return {**identity, source: plan["runtime_files"][source]}
    return identity


def _campaign_settings(plan, trial, job_id, *, number=1):
    settings = plan["task_settings"][trial["task"]]
    wanted = {"task": trial["task"], "condition": _campaign_condition(plan, trial, number),
              "knowledge_allowed": _knowledge_enabled(plan, trial),
              "round_limit": plan["config"]["rounds"], "round_mode": "exact",
              "max_seconds": plan["config"]["max_minutes"] * 60,
              "evaluation_timeout_seconds": plan["config"]["evaluation_timeout_seconds"],
              "final_reserve_seconds": plan["config"]["final_reserve_seconds"],
              "evaluation_settings": settings["settings"],
              "evaluation_prefix": shlex.split(settings["evaluation_prefix"]),
              "frozen_files": settings["files"]}
    if execution := _round_execution(plan, trial):
        wanted["round_execution"] = execution
    if "search_profiling" in settings:
        wanted["search_profiling"] = settings["search_profiling"]
    if "metrics_policy" in plan:
        wanted["report_metadata"] = {"benchmark_metrics": plan["metrics_policy"]}
    if plan.get("focus") == "inferrsi":
        plain = trial["condition"] == "plain"
        wanted.update(task_source="benchmark", python=plan["config"]["python"],
                      diagnosis_required=not plain)
        # Grade and collect both arms against the same packaged-task objective.
        objective = POLICY["objective"]
        wanted["selection"] = {"metric": objective["key"], "direction": objective["direction"],
                               "initial_score": 1.0}
        wanted["grading_job"] = job_id if plain else None
        wanted["runtime_identity"] = _campaign_runtime(plan, trial)
    return wanted


def _matches_campaign(plan, trial, campaign_plan, host, *, number=1):
    wanted = _campaign_settings(plan, trial, host["job_id"], number=number)
    return (campaign_plan.get("search_profiling") == wanted.get("search_profiling")
            and all(campaign_plan.get(key) == value for key, value in wanted.items()))


def _linked_read(snapshot, campaign_id, references):
    """Require a verified Find before its nonempty Read in the round's ordered inputs."""
    hits = {}
    for ref in references:
        if ref["kind"] not in ("knowledge_search", "delivered_context"):
            continue
        capture = _verified_capture(snapshot, ref, campaign_id)
        if not capture:
            continue
        if ref["kind"] == "knowledge_search":
            hits[ref["path"]] = {(item["ref"], item["revision"]) for item in capture["items"]}
            continue
        search = ref.get("search_ref")
        if search not in hits or capture["request"].get("search_ref") != search:
            continue
        for context in capture["contexts"]:
            if ((context["ref"], context["revision"]) in hits[search]
                    and (context.get("content")
                         or any(item["content"] for item in context.get("resources", [])))):
                return ref
    return None


def _session_tokens(result, plan, host, payload, control=None):
    counts = host["usage"]
    if counts is None:
        return
    legacy = "token_coverage_rule" not in plan
    if legacy:
        result["attempt_tokens"] = counts["input_tokens"] + counts["output_tokens"]
        if host["state"] == "completed":
            result["metrics"]["tokens"] = result["attempt_tokens"]
            result["usage"]["host_session_tokens"] = {
                "value": counts, "coverage": "complete",
                "source": "caller_exported_terminal_native_receipt"}
    if payload is None:
        return
    supported = legacy or plan["token_coverage_rule"] == TOKEN_COVERAGE_RULE
    usage = terminal_token_usage(
        host, payload, trial_id=result["id"], control=control if supported and control else {},
        source=host["last_observation"]["sha256"])
    if not supported:
        usage["missing_reason"] = "unsupported_token_coverage_rule"
    if result["benchmark_metrics"] is not None and control is not None:
        update_metrics(result["benchmark_metrics"], usage)
    if legacy:
        return
    result["attempt_tokens"] = result["metrics"]["tokens"] = usage["total_tokens"]
    result["attempt_tokens_missing"] = usage["missing_reason"]
    result["usage"]["host_session_tokens"] = {
        "value": counts if usage["observed_tokens"] is not None else None,
        "source": usage["source"], "coverage": usage["coverage"], "scope": usage["scope"],
        "observed_tokens": usage["observed_tokens"]}


def _exclude_session_tokens(result, reason):
    result.update(attempt_tokens=None, attempt_tokens_missing=reason)
    result["metrics"]["tokens"] = None
    result["usage"].pop("host_session_tokens", None)
    if result["benchmark_metrics"] is not None:
        update_metrics(result["benchmark_metrics"], {**token_usage(), "missing_reason": reason})


def _trial_result(root, plan, trial, host, payload, *, number, workspace, host_error=None,
                  policy_conflict=False):
    result = {"id": trial["id"], "task": trial["task"], "repeat": trial["repeat"],
              "condition": trial["condition"], "status": "blocked", "eligible": False,
              "gaps": [], "metrics": {"speedup": None, "wall_seconds": None, "tokens": None},
              "trace": [], "final": None, "usage": {}, "knowledge_deliveries": [],
              "observed_settings": None, "metrics_comparable": False,
              "benchmark_metrics": None, "campaign_window": None, "campaign_ownership": None,
              "attempt_tokens": None,
              "attempt_window": None, "attempt_window_missing": None}
    if plan.get("focus") == "inferrsi" and (policy := _round_execution(plan, trial)):
        result["round_execution"] = policy
    if host_error is not None:
        if isinstance(host_error, _AttemptMismatch):
            result["campaign_ownership"] = "request_mismatch"
            result["gaps"].append(str(host_error))
        else:
            result["gaps"].append(
                f"Native job evidence could not be verified ({type(host_error).__name__})")
        result["attempt_window_missing"] = "native_job_evidence_not_verifiable"
        return result
    campaign = workspace / "campaign"
    if host is None or host["state"] not in manager.AGENT_TERMINAL_STATES:
        result["status"] = "pending" if host is None else "running"
        result["gaps"].append("Native execution has not terminated")
        result["attempt_window_missing"] = "native_execution_not_terminated"
        return result
    # A failure before campaign creation still has its native session interval.
    result["attempt_window"], result["attempt_window_missing"] = _native_window(host, payload)
    result["status"] = "failed" if host["state"] != "completed" else "blocked"
    if payload is not None:
        observed = payload.get("benchmark_observation")
        if isinstance(observed, dict):
            result["observed_settings"] = observed
    observed = result["observed_settings"] or {}
    if any(not isinstance(observed.get(key), str) or not observed[key].strip()
           for key in OBSERVED_FIELDS):
        result["gaps"].append("Actual host model, effort or environment observation is missing")
    if observed.get("environment_id") != plan["config"]["environment_id"]:
        result["gaps"].append("Observed execution environment differs from the frozen profile")
    for key in ("model", "effort"):
        if plan["config"][key] and observed.get(key) != plan["config"][key]:
            result["gaps"].append(f"Observed {key} differs from the requested setting")
    if plan.get("focus") == "inferrsi" and observed.get("optimizer") != trial["condition"]:
        result["gaps"].append("Observed optimizer is missing or differs from the frozen arm")
    if policy_conflict:
        result["gaps"].append("conflicting_knowledge_policy_observations")
    if observed.get("knowledge_policy_violation") is not False:
        result["gaps"].append("Knowledge-policy observation is missing or reports a violation")
    if not campaign.is_dir():
        result["gaps"].append("Campaign evidence was not returned")
        _session_tokens(result, plan, host, payload)
        return result
    host_only = result
    token_control = None
    try:
        snapshot, delivery, _ = project(campaign, export_id="comparison-read")
        campaign_plan, control, _ = manager.read_session_records(campaign)
        plain = trial["condition"] == "plain"
        if "campaign_binding" in plan:
            projected_plan = decode(snapshot.documents["plan.json"])
            if (projected_plan != campaign_plan
                    or campaign_plan.get("condition") != _campaign_condition(plan, trial, number)
                    or (plain and campaign_plan.get("grading_job") != host["job_id"])):
                result["campaign_ownership"] = "campaign_mismatch"
                result["gaps"].append("Returned campaign does not match this comparison attempt")
                _session_tokens(result, plan, host, payload)
                return result
            result = deepcopy(host_only)
            result["campaign_ownership"] = "grading_job" if plain else "attempt"
        elif not plain and campaign_plan.get("condition") == trial["id"]:
            result["campaign_ownership"] = "legacy_trial_only"
        result["campaign_window"] = {"started_at": control.get("started_at"),
                                     "ended_at": control.get("settled_at")}
        window = result["attempt_window"]
        bounds = [_finite(control.get(key)) for key in ("started_at", "settled_at")]
        if window is not None and any(
                value is not None and not window["started_at"] <= value <= window["ended_at"]
                for value in bounds):
            result["attempt_window"] = None
            result["attempt_window_missing"] = "native_session_window_excludes_campaign"
        matched = _matches_campaign(plan, trial, campaign_plan, host, number=number)
        if not matched:
            result["gaps"].append("Campaign task, condition, protocol or budget differs from plan")
        if plan.get("focus") == "indexer":
            arm_policy = plan["ranking_policies"][trial["condition"]]
            expected_source = (
                "configuration" if arm_policy["source"] == "configuration" else None
            )
            if (campaign_plan.get("ranking_policy") != arm_policy["receipt"]
                    or campaign_plan.get("ranking_policy_source") != expected_source):
                result["gaps"].append(
                    "Campaign ranking policy differs from frozen comparison arm"
                )
        elif plan.get("focus") == "analyzer":
            arm_policy = plan["analysis_policies"][trial["condition"]]
            expected_source = (
                "configuration" if arm_policy["source"] == "configuration" else None
            )
            if (campaign_plan.get("analysis_policy") != arm_policy["receipt"]
                    or campaign_plan.get("analysis_policy_source") != expected_source):
                result["gaps"].append(
                    "Campaign analysis policy differs from frozen comparison arm"
                )
        if trial["condition"] == "plain":
            if campaign.is_symlink():
                result["gaps"].append("Plain grading ledger must be inside its own workspace")
            if control.get("diagnoses"):
                result["gaps"].append("Plain grading recorded a managed diagnosis")
        elif plan.get("diagnosis_required") and campaign_plan.get("diagnosis_required") is not True:
            result["gaps"].append("Campaign did not require measured bottleneck evidence")
        if campaign_plan.get("runtime_identity") != _campaign_runtime(plan, trial):
            result["gaps"].append("Campaign runtime identity differs from the frozen runtime")
        result["knowledge_deliveries"] = control["contexts"]
        if not _knowledge_enabled(plan, trial) and control["contexts"]:
            result["gaps"].append("Knowledge retrieval was recorded in the off condition")
        requirement = _knowledge_requirement(plan, trial)
        if requirement is not None or trial["condition"] == "inferrsi":
            # The verified observation pins the inputs snapshotted at round start.
            first_inputs = []
            if (control["rounds"] and delivery["rounds"]
                    and delivery["rounds"][0].get("record_verified")):
                first_inputs = control["rounds"][0]["contexts"]
            if requirement is not None:
                result["knowledge_delivery"], gap = _card_delivery(
                    snapshot, delivery["campaign"]["id"], first_inputs, requirement)
                if gap:
                    result["gaps"].append(gap)
            else:
                read = _linked_read(snapshot, delivery["campaign"]["id"], first_inputs)
                if read:
                    result["knowledge_delivery"] = {"capture": read}
                else:
                    result["gaps"].append("No verified Find and Read before the first submission")
        elif plan.get("focus") == "indexer":
            result["gaps"].append(
                "Indexer comparison requires a frozen knowledge_delivery target and receipt"
            )
        result["usage"].update(delivery["usage"])
        result["benchmark_metrics"] = delivery.get("benchmark_metrics")
        child_metrics_policy = campaign_plan.get("report_metadata", {}).get("benchmark_metrics")
        supported = (supported_policy(plan.get("metrics_policy"))
                     and supported_policy(child_metrics_policy))
        result["metrics_comparable"] = not result["gaps"] and supported
        valid_final = delivery["acceptance"]["delivery_accepted"]
        if plan.get("focus") == "inferrsi":
            # Task targets and measurement validity are separate. Projection verifies
            # the final binding, raw evidence, quality and baseline fallback.
            metrics = result["benchmark_metrics"] or {}
            result["metrics"]["speedup"] = metrics.get("final_speedup")
            valid_final = result["metrics"]["speedup"] is not None
            if metrics.get("assessed_steps") != plan["config"]["rounds"]:
                result["gaps"].append("Missing verified candidate assessments")
        elif valid_final and control["final"]:
            final_assessment = control["final"]["assessment"]
            result["metrics"]["speedup"] = (
                1.0 if control["best"]["kind"] == "baseline"
                else (final_assessment.get("speedup")
                      if final_assessment.get("speedup") is not None
                      else final_assessment.get("score"))
            )
        result["metrics"]["wall_seconds"] = delivery["usage"]["wall_seconds"]["value"]
        result["final"] = {"assessment": control["final"]["assessment"]
                           if control["final"] else None,
                           "speedup": result["metrics"]["speedup"],
                           "binding": (delivery["final"] or {}).get("binding"),
                           "selected_candidate": control["best"],
                           "delivery_accepted": delivery["acceptance"]["delivery_accepted"]}
        if not profiling.verified_schedule(campaign_plan, control):
            result["gaps"].append("Diagnostic receipts differ from the frozen profiling policy")
            result["metrics_comparable"] = False
        profiles = {item["binding"]["before_round"]: item
                    for item in control.get("search_profiles", ())}
        for index, record in enumerate(control["rounds"], 1):
            assessment = record["assessment"]
            execution_policy = campaign_plan.get("round_execution", {})
            box_outcome = assessment.get("box_execution")
            if (box_outcome and box_outcome.get("reason") in {
                    "no_managed_resident_device_lease", "unsupported_source_worker_platform",
            } and box_outcome["reason"] != execution_policy.get("ineligible_reason")):
                result["gaps"].append("Target Box availability differs from the frozen arm")
                result["metrics_comparable"] = False
            result["trace"].append({
                **({"box_execution": box_outcome} if box_outcome else {}),
                **({"profiling": profiles[index]} if index in profiles else {}),
                "round": index, "strategy": record.get("strategy") or record["hypothesis"],
                "diagnosis_id": record.get("diagnosis_id"),
                "hypothesis": record["hypothesis"],
                "knowledge_refs": record.get("knowledge_refs"),
                "available_contexts": record["contexts"],
                "knowledge_selection": (
                    record["knowledge_selection"]
                    if record.get("knowledge_selection") in ("selected", "abstained")
                    else "unknown"),
                "knowledge_attribution": (
                    "agent_declared; delivery is not proof of use"
                    if record.get("knowledge_selection") in ("selected", "abstained")
                    else "unknown; delivery is not proof of use"),
                "speedup": assessment.get("speedup", assessment.get("score")),
                "best_speedup": record["best_after"]["score"],
                "quality": assessment.get("quality_passed", assessment["verdict"]),
                "assessment_status": assessment["status"],
                "adopted": (assessment["status"] != "interrupted" and
                            record["best_after"].get("candidate_id") == record["candidate_id"]),
            })
        if (host["state"] != "completed" or not valid_final
                or delivery["completion"]["status"] != "completed"):
            result["gaps"].append("A completed, verified independent final is required")
        if plan.get("focus") == "inferrsi" and result["gaps"]:
            result["metrics_comparable"] = False
        result["status"] = "completed" if control["state"] == "completed" else "blocked"
        if not snapshot.stable():
            if "campaign_binding" in plan:
                result = host_only
                result["campaign_ownership"] = "campaign_mismatch"
            result["gaps"].append("Campaign changed while collecting")
            result["metrics_comparable"] = False
        elif matched and supported:
            token_control = control
    except (OSError, ValueError, TypeError, KeyError) as error:
        result = host_only
        result["metrics_comparable"] = False
        result["gaps"].append(f"Campaign evidence could not be verified: {type(error).__name__}")
    _session_tokens(result, plan, host, payload, token_control)
    result["eligible"] = not result["gaps"]
    return result


def collect(root, trial_id):
    """Record one terminal attempt once; repeating it returns that first record.

    The first collection is the attempt's recorded classification, which report
    accounting and retry eligibility read. A repeated collect of the same attempt
    writes no new snapshot and keeps the pointer, so later evidence loss can
    neither rewrite that history nor open a retry. Report re-verifies live evidence.
    """
    plan, state = _load(root)
    trial = _select(plan, trial_id)
    reference = state["collections"].get(trial_id)
    number = _attempt_number(state, trial)
    if reference is not None:
        return {"trial": _retained(root, reference, trial_id, number), "already_collected": True,
                "collection": reference, "next": _status(root, plan, state)["next_action"]}
    job = _job(root, trial, number)
    host, payload, conflict = _attempt_evidence(job, plan, trial, number)
    if host is None or host["state"] not in manager.AGENT_TERMINAL_STATES:
        raise ValueError("Collect only after recording a terminal native host observation")
    result = _trial_result(root, plan, trial, host, payload, policy_conflict=conflict,
                           workspace=_workspace(root, trial, number), number=number)
    # The digest-checked record names its own attempt, so it cannot stand for another one.
    result["attempt"] = number
    directory = root / "collections"
    directory.mkdir(exist_ok=True)
    path = directory / (trial_id + "-" + uuid.uuid4().hex + ".json")
    atomic_write_json(path, result)
    state["collections"][trial_id] = {"path": path.relative_to(root).as_posix(),
                                       "sha256": sha256(path), "attempt": number}
    atomic_write_json(root / "state.json", state)
    return {"trial": result, "next": _status(root, plan, state)["next_action"]}


def retry(root, trial_id, *, parallel=False):
    """Open a fresh attempt after a collected, unsuccessful one; never automatic.

    The collected attempt stays retained evidence. The new attempt gets its own
    native job, workspace and start command with the same frozen runtime. An eligible
    completed result cannot be retried, so a verdict cannot be re-rolled.
    """
    plan, state = _load(root)
    trial = _select(plan, trial_id)
    number = _attempt_number(state, trial)
    job = _job(root, trial, number)
    reference = state["collections"].get(trial_id)
    host = _attempt_host(job, plan, trial, number) if job.exists() else None
    if reference is None or host is None or host["state"] not in manager.AGENT_TERMINAL_STATES:
        raise ValueError("Retry only after collecting a terminal attempt of this trial")
    retained = _retained(root, reference, trial_id, number)
    if retained.get("status") == "completed" and retained.get("eligible") is True:
        raise ValueError("An eligible completed attempt is the arm's result; retry is refused")
    if not parallel:
        for other in plan["trials"]:
            if (other["id"] != trial_id and other["id"] not in state["collections"]
                    and _job(root, other, _attempt_number(state, other)).exists()):
                raise ValueError("Collect active trial " + other["id"]
                                 + " before retrying, or pass --parallel")
    expected = _expected_runtime(plan, trial)
    destination = _io_path(_workspace(root, trial, number + 1))
    policy_files = [
        (trial[fk], trial.get(sk), label)
        for fk, sk, label in (
            ("knowledge_conditions_file", "knowledge_conditions_file_sha256",
             "knowledge conditions"),
            ("ranking_policy_file", "ranking_policy_file_sha256", "ranking policy"),
            ("analysis_policy_file", "analysis_policy_file_sha256", "analysis policy"),
        )
        if trial.get(fk) is not None
    ]
    expected_entries = sorted(["runtime", *(rel for rel, _, _ in policy_files)])
    if destination.exists():
        # Only an identical runtime left by an interrupted retry is reused.
        if (sorted(path.name for path in destination.iterdir()) != expected_entries
                or _manifest(destination / "runtime/inferrsi") != expected
                or any(
                    (destination / rel).is_symlink()
                    or not (destination / rel).is_file()
                    or sha256(destination / rel) != expected_sha
                    for rel, expected_sha, _ in policy_files
                )):
            raise ValueError("Retry workspace already exists with other content")
    else:
        with TemporaryDirectory(prefix=".retry-", dir=_io_path(root)) as temporary:
            staging = Path(temporary) / "workspace"
            (staging / "runtime").mkdir(parents=True)
            # Copy the current attempt's runtime: _load verified it; older copies may be gone.
            shutil.copytree(_io_path(_workspace(root, trial, number) / "runtime/inferrsi"),
                            staging / "runtime/inferrsi",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            if _manifest(staging / "runtime/inferrsi") != expected:
                raise ValueError(f"Frozen comparison runtime changed: {trial_id}")
            for rel, expected_sha, label in policy_files:
                policy_src = _io_path(_workspace(root, trial, number) / rel)
                if policy_src.is_symlink() or not policy_src.is_file():
                    raise ValueError(f"Frozen comparison {label} changed: {trial_id}")
                shutil.copy2(policy_src, staging / rel)
                if sha256(staging / rel) != expected_sha:
                    raise ValueError(f"Frozen comparison {label} changed: {trial_id}")
            _publish_directory(staging, destination)
    job_path, workspace = _attempt_paths(trial, number)
    state.setdefault("attempts", {}).setdefault(trial_id, []).append({
        "attempt": number, "job": job_path, "workspace": workspace,
        "collection": {"path": reference["path"], "sha256": reference["sha256"]}})
    del state["collections"][trial_id]
    atomic_write_json(root / "state.json", state)
    return status(root)


def _device_cost(host, payload, trial_id, result):
    """Only the current terminal export can describe this attempt's allocation."""
    window = result["attempt_window"]
    if window is None:
        return None, result["attempt_window_missing"]
    if "benchmark_device_allocations" not in payload:
        return None, "device_allocations_not_exported"
    export = payload["benchmark_device_allocations"]
    native = host["native_session"]
    if (not isinstance(export, dict) or export.get("trial_id") != trial_id
            or export.get("session_id") != native["session_id"]
            or export.get("scope") != "trial_agent_session"
            or payload.get("state") != host["state"]
            or any(payload.get(key) != native.get(key)
                   for key in ("host", "host_id", "session_id"))):
        return None, "device_allocations_unbound"
    campaign = result["campaign_window"]
    if campaign is None and host["state"] == "completed":
        return None, "device_campaign_window_invalid"
    if campaign is not None:
        start, end = (_finite(campaign.get(key)) for key in ("started_at", "ended_at"))
        if (start is None or end is None
                or not window["started_at"] <= start <= end <= window["ended_at"]):
            return None, "device_campaign_window_invalid"
    return allocation_seconds(export, window)


def _reverify(root, plan, trial, number, *, collected=False, archived=False):
    """Rebuild one attempt from its own job and campaign; never trust a stale collection.

    An archived attempt also re-checks its own runtime copy (_load checks only the
    current one). A missing or changed copy is a gap of this re-read: the attempt is
    not re-verified and its cost is unknown; its recorded classification is untouched.
    """
    job = _job(root, trial, number)
    workspace = _workspace(root, trial, number)
    payload = None
    try:
        if collected and not job.is_dir():
            # A collected attempt had a terminal job: losing it is unverifiable, not "not run".
            raise FileNotFoundError("Collected native job is missing")
        host, payload, conflict = _attempt_evidence(job, plan, trial, number, read_only=True)
    except (OSError, ValueError) as error:
        host = {"state": "blocked", "native_session": None}
        result = _trial_result(root, plan, trial, None, None, workspace=workspace,
                               number=number, host_error=error)
    else:
        result = _trial_result(root, plan, trial, host, payload, workspace=workspace, number=number,
                               policy_conflict=conflict)
    runtime_error = _runtime_error(root, plan, trial, number) if archived else None
    if runtime_error is not None:
        result["gaps"].append(f"Frozen runtime copy could not be verified ({runtime_error})")
        if result["attempt_window"] is not None:
            result["attempt_window_missing"] = "frozen_runtime_not_verifiable"
        result.update(eligible=False, metrics_comparable=False,
                      attempt_window=None, campaign_window=None,
                      metrics=dict.fromkeys(result["metrics"]))
        _exclude_session_tokens(result, "frozen_runtime_not_verifiable")
    return host, result, _device_cost(host, payload, trial["id"], result)


def _attempt_row(number, result, host, recorded, device_cost):
    """One attempt for accounting; recorded classification and current re-read stay apart.

    A collected attempt's ``status``, ``eligible`` and ``gaps`` are exactly those of
    its digest-checked collection, so a later re-read can neither turn a recorded
    failure into "not run" nor a recorded success into a failure. The current
    re-read is shown only under ``reverification`` (status, eligibility, added
    gaps); it, not the record, decides the verdict and the successful wall. Costs
    and attempt boundaries come only from evidence that re-reads now, so an
    unreadable attempt has unknown cost rather than a stale one.
    """
    # A later duplicate-session exclusion also invalidates the allocation export.
    seconds, missing = device_cost if result["attempt_window"] is not None else (
        None, result["attempt_window_missing"])
    native = result["usage"].get("host_session_tokens", {})
    total = result["attempt_tokens"]
    row = {"attempt": number, "status": result["status"], "eligible": result["eligible"],
           "gaps": list(result["gaps"]), "wall_seconds": result["metrics"]["wall_seconds"],
           "campaign_window": result.get("campaign_window"),
           "campaign_ownership": result["campaign_ownership"],
           "attempt_window": result.get("attempt_window"),
           "attempt_window_missing": result.get("attempt_window_missing"),
           "tokens": total, "observed_tokens": native.get("observed_tokens", total),
           "token_coverage": "complete" if total is not None else native.get("coverage", "unknown"),
           "tokens_missing": result.get("attempt_tokens_missing"),
           "device_seconds": seconds, "device_seconds_missing": missing,
           "native_session": (host or {}).get("native_session"), "reverification": None}
    if recorded is not None:
        if (recorded.get("status") not in STATUSES or type(recorded.get("eligible")) is not bool
                or not isinstance(recorded.get("gaps"), list)
                or any(not isinstance(gap, str) for gap in recorded["gaps"])):
            raise ValueError("Malformed retained comparison collection")
        added = [gap for gap in result["gaps"] if gap not in recorded["gaps"]]
        row.update(status=recorded["status"], eligible=recorded["eligible"],
                   gaps=list(recorded["gaps"]))
        row["reverification"] = {
            "verified": (result["status"] == recorded["status"] and not added
                         and (result["eligible"] or not recorded["eligible"])),
            "status": result["status"], "eligible": result["eligible"], "added_gaps": added}
    return row


def report(root, *, case_trace=False):
    plan, state = _load(root)
    trials = []
    sessions = {}
    host_views = {}
    attempts = {}
    for trial in plan["trials"]:
        reference = state["collections"].get(trial["id"])
        collected = None
        if reference:
            collected = _retained(root, reference, trial["id"], _attempt_number(state, trial))
        attempts[trial["id"]] = []
        for entry in _attempts(state, trial):
            recorded = _archived_result(root, trial, entry)
            host, attempt, cost = _reverify(
                root, plan, trial, entry["attempt"], collected=True, archived=True)
            attempts[trial["id"]].append((entry["attempt"], attempt, host, recorded, cost))
        # Reverify current evidence; a stale collection cannot hide later evidence loss.
        number = _attempt_number(state, trial)
        host, result, cost = _reverify(root, plan, trial, number, collected=collected is not None)
        host_views[trial["id"]] = host
        trials.append(result)
        attempts[trial["id"]].append((number, result, host, collected, cost))
        for _, attempt, attempt_host, _, _ in attempts[trial["id"]]:
            if attempt_host and attempt_host["native_session"]:
                sessions.setdefault(_session_key(attempt_host["native_session"]), []).append(
                    (trial["id"], attempt))
    duplicated = set()
    for members in sessions.values():
        if len(members) > 1:
            for trial_id, attempt in members:
                duplicated.add(trial_id)
                attempt["eligible"] = False
                attempt["metrics_comparable"] = False
                # A shared session's usage and interval belong to no single attempt.
                attempt.update(attempt_window=None, attempt_window_missing=SHARED_SESSION)
                _exclude_session_tokens(attempt, SHARED_SESSION)
                if "Native session is bound to multiple comparison trials" not in attempt["gaps"]:
                    attempt["gaps"].append("Native session is bound to multiple comparison trials")
    for trial in trials:
        if trial["id"] in duplicated:
            trial["eligible"] = False
            trial["metrics_comparable"] = False
            if "Native session is bound to multiple comparison trials" not in trial["gaps"]:
                trial["gaps"].append("Native session is bound to multiple comparison trials")
    # Rows describe each attempt's own evidence, before pair-level exclusions below.
    rows = {trial_id: [_attempt_row(*item) for item in items]
            for trial_id, items in attempts.items()}
    for task in plan["config"]["tasks"]:
        for repeat in range(1, plan["config"]["repeats"] + 1):
            pair = [t for t in trials if t["task"] == task and t["repeat"] == repeat]
            if len(pair) == 2 and all(t["eligible"] for t in pair):
                # Adaptive schedules can diverge. Compare actual collector availability
                # only at shared diagnostic boundaries.
                for left, right in zip(pair[0]["trace"], pair[1]["trace"]):
                    a, b = left.get("profiling"), right.get("profiling")
                    if a and b and (a["available"], a.get("backend")) != (
                            b["available"], b.get("backend")):
                        for trial in pair:
                            trial.update(eligible=False, metrics_comparable=False)
                            trial["gaps"].append("Paired diagnostic availability differs")
                        break
            if (all(t["eligible"] for t in pair) and len(pair) == 2
                    and any(pair[0]["observed_settings"].get(key)
                            != pair[1]["observed_settings"].get(key) for key in OBSERVED_FIELDS)):
                for trial in pair:
                    trial["eligible"] = False
                    trial["gaps"].append("Paired actual Agent/environment settings differ")
            if (len(pair) == 2 and all(t.get("observed_settings") for t in pair)
                    and any(pair[0]["observed_settings"].get(key)
                            != pair[1]["observed_settings"].get(key) for key in OBSERVED_FIELDS)):
                for trial in pair:
                    trial["metrics_comparable"] = False
    # Accounting is descriptive; the verdict below still reads each arm's selected attempt.
    for result in trials:
        result["attempts"] = rows[result["id"]]
        result["attempt_accounting"] = attempt_accounting(rows[result["id"]])
    focus = plan.get("focus", "knowledge")
    arms = _arms_for_focus(focus)
    result = {"schema_version": 1, "focus": focus, "tasks": plan["config"]["tasks"],
              "repeats": plan["config"]["repeats"], "policy": plan["config"]["policy"],
              "knowledge_boundary": plan["knowledge_boundary"], "plan_digest": digest(plan),
              "trials": trials, "assessment": summarize(
                  trials, plan["config"]["tasks"], plan["config"]["repeats"],
                  plan["config"]["policy"], arms=arms, focus=focus,
              )}
    if focus == "indexer":
        result["ranking_policies"] = plan["ranking_policies"]
        if "evolution_overhead" in plan:
            result["evolution_overhead"] = plan["evolution_overhead"]
    elif focus == "analyzer":
        result["analysis_policies"] = plan["analysis_policies"]
        if "evolution_overhead" in plan:
            result["evolution_overhead"] = plan["evolution_overhead"]
    result["benchmark_metrics"] = metrics_comparison(
        trials, plan["config"]["tasks"], plan["config"]["repeats"],
        plan.get("metrics_policy"), arms=arms,
    )
    result["final_performance"] = final_performance(result["benchmark_metrics"], result["policy"])
    destination = root / "reports" / uuid.uuid4().hex
    paths = write_comparison_report(result, destination, case_trace=case_trace)
    state["report"] = {"collection_digest": _collection_digest(state), "paths": paths}
    atomic_write_json(root / "state.json", state)
    return {"assessment": result["assessment"], "benchmark_metrics": result["benchmark_metrics"],
            "final_performance": result["final_performance"],
            "reports": paths,
            "next_action": _status(root, plan, state, host_views=host_views)["next_action"]}


def compare_command(args, *, bundled_seal=None):
    case_trace = getattr(args, "case_trace", False)
    if case_trace:
        if args.action != "report" or args.output is None:
            raise ValueError("--case-trace requires --action report --output DIR")
        allowed = {"command", "benchmark_action", "action", "output", "case_trace"}
        for key, value in vars(args).items():
            if key not in allowed and value is not None and value is not False:
                raise ValueError(f"--case-trace cannot be combined with --{key.replace('_', '-')}")
    if (args.action != "grade" and (getattr(args, "description", None) is not None
                                    or (getattr(args, "step", None) is not None
                                        and args.action not in ("grade-status", "profile")))):
        raise ValueError("Use --description for grade, --step for grade, grade-status or profile")
    if args.action == "prepare":
        return prepare(args, bundled_seal=bundled_seal)
    if getattr(args, "profiling", None) is not None:
        raise ValueError("Profiling mode is frozen at prepare")
    if args.output is None:
        raise ValueError("Existing comparison operations require --output")
    root = args.output.resolve()
    if args.action == "status":
        return status(root)
    # Reject a changed runtime before opening a lock. Grading reserves its own
    # job and never writes shared comparison state.
    plan, state = _load(root)
    if args.action == "profile":
        return _grade(root, plan, state, args.trial, args.step, None, profile_only=True)
    if args.action == "grade-status":
        return _grade(root, plan, state, args.trial, args.step, None, status_only=True)
    if args.action == "grade":
        return _grade(root, plan, state, args.trial, args.step, args.description)
    with file_lock(root / ".compare.lock"):
        if args.action == "report":
            return report(root, case_trace=case_trace)
        if args.action == "dispatch":
            return dispatch(root, args.trial, parallel=args.parallel)
        if args.action == "collect":
            return collect(root, args.trial)
        if args.action == "retry":
            return retry(root, args.trial, parallel=args.parallel)
        plan, state = _load(root)
        trial = _select(plan, args.trial)
        number = _attempt_number(state, trial)
        job = _job(root, trial, number)
        if "campaign_binding" in plan:
            _attempt_host(job, plan, trial, number, read_only=True)
        if args.action == "bind":
            if not args.host or not args.session_id or args.receipt is None:
                raise ValueError("bind requires --host, --session-id and --receipt")
            # Every attempt, archived or current, needs its own native session.
            for other in plan["trials"]:
                for number in range(1, _attempt_number(state, other) + 1):
                    other_job = _job(root, other, number)
                    if other_job == job or not other_job.exists():
                        continue
                    other_view = manager.agent_session_status(other_job, read_only=True)
                    native = other_view["native_session"]
                    if native and _session_key(native) == (args.host, args.session_id):
                        raise ValueError("Native session is already bound to trial "
                                         f"{other['id']} attempt {number}")
            host = manager.bind_agent_session(job, host=args.host, session_id=args.session_id,
                                              host_id=args.host_id, receipt=args.receipt)
            if trial["condition"] == "plain" and host["state"] == "running":
                workspace = _workspace(root, trial, _attempt_number(state, trial))
                _start_grading(plan, trial, workspace, host["job_id"])
            else:
                return host
        else:
            if args.observation is None:
                raise ValueError("record requires --observation")
            return manager.record_agent_session(job, observation=args.observation)
    # The plain baseline runs under its own native job reservation. Never hold
    # the global comparison lock across an allocation or a diagnostic.
    if profiling.enabled(plan["config"].get("profiling")):
        ledger = _object(workspace / "campaign/state.json")
        if not ledger["rounds"] and not ledger["pending"]:
            reply = _grade(root, plan, state, args.trial, 1, None, profile_only=True)
            host["profiling"] = reply["profiling"]
    return host
