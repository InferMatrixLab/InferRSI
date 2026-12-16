"""Assemble the fixed-target Benchmark recipe with the existing Harness executor."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

OUTPUT_THRESHOLDS = ("min_psnr_db", "min_ssim", "min_sharpness_ratio", "max_style_distance")
MIGRATION = (
    "For the previous full or sequential CLI, use --quality-mode full "
    "--generation-mode per_request, declare generation.device and validation_budget "
    "in the profile, and return inference_device from generate.py."
)


def prepare(args):
    from ...benchmark.artifacts import write_json
    from ...benchmark.validators import (
        vbench,
        vbench_context,
        vbench_device,
        vbench_worker,
        video_rules,
    )
    from ...benchmark.video_quality import probe_context
    from ...harness.evaluator import project_runtime
    from ...harness.executor import quality_jobs
    from ...harness.executor.trials.external import execute_trial

    prepared_at = time.monotonic()
    output = args.output.resolve()
    # Programmatic callers without mode fields retain full, per-request scoring.
    mode = getattr(args, "quality_mode", "full")
    if mode not in ("gates", "full"):
        raise ValueError("Unknown video quality mode")
    review = getattr(args, "review_proxy_defects", False)
    if type(review) is not bool or (review and mode != "gates"):
        raise ValueError("--review-proxy-defects requires --quality-mode gates")
    required = getattr(args, "require_vbench", None)
    if required is not None and (mode != "gates" or required not in ("final", "always")):
        raise ValueError("--require-vbench final|always requires --quality-mode gates")
    loss = getattr(args, "max_loss_pct", None)
    if loss is None:
        raise ValueError("An explicit --max-loss-pct is required")
    gates = None
    if mode == "gates":
        if getattr(args, "risk_pct", None) is not None:
            raise ValueError("Rule gates do not use --risk-pct. " + MIGRATION)
        from dataclasses import asdict

        bounds = {name: getattr(args, name, None) for name in OUTPUT_THRESHOLDS}
        missing = ["--" + name.replace("_", "-") for name, v in bounds.items() if v is None]
        if missing:
            raise ValueError("Gates require explicit " + ", ".join(missing) + ". " + MIGRATION)
        gates = asdict(video_rules.OutputGates(
            **bounds,
            output_dtype=getattr(args, "output_dtype", None),
            black_level=getattr(args, "black_level", 0.0)))
    adapter, upstream = args.adapter.resolve(), args.vbench_root.resolve()
    if output.exists() or any(output.is_relative_to(p) for p in (adapter, upstream)):
        raise ValueError("Use a new output directory outside the input resources")
    if not (adapter / "generate.py").is_file() or not (adapter / "measure.py").is_file():
        raise ValueError("Adapter must supply generate.py and measure.py")
    generation_mode = getattr(args, "generation_mode", "per_request")
    if generation_mode not in ("per_side", "per_request"):
        raise ValueError("Unknown generation lifecycle")
    if generation_mode == "per_side":
        from ...benchmark.video_quality_generation import CONTRACT

        marker = adapter / "generation-session.json"
        if not marker.is_file() or vbench.read(marker) != CONTRACT:
            raise ValueError("per_side requires adapter/generation-session.json "
                             "and generation_main")
        if getattr(args, "risk_pct", None) is not None:
            raise ValueError("Sequential scoring requires explicit --generation-mode per_request")
    profile = vbench.read(args.profile)
    expected = {"generation", "media_contract", "provenance", "worker_timeout_seconds",
                "assets", "scorer_cache"}
    if set(profile) - {"device", "validation_budget"} != expected:
        raise ValueError("Profile requires these fields (device is optional): "
                         + ", ".join(sorted(expected)))
    device = vbench_device.from_profile(profile)
    if (not vbench.finite(profile["worker_timeout_seconds"])
            or profile["worker_timeout_seconds"] <= 0):
        raise ValueError("A positive worker timeout is required")
    budget = project_runtime.quality_budget(
        profile, required=getattr(args, "project_runtime_contract", False))
    constants = upstream / "scripts/constant.py"
    metadata = args.metadata or upstream / "vbench/VBench_full_info.json"
    plan = vbench.make_plan(
        vbench.read(metadata), vbench.normalization(constants.read_text(encoding="utf-8")),
        prompt_count=args.prompt_count, seed_count=args.seed_count, first_seed=args.first_seed,
        selection_seed=args.selection_seed, max_loss_pct=loss,
        generation=profile["generation"], media_contract=profile["media_contract"],
        provenance=profile["provenance"],
        allow_missing_dimensions=mode == "gates",
    )
    if generation_mode == "per_side":
        plan["generation_mode"] = generation_mode
    if gates is not None:
        plan.update(quality_mode=mode, output_gates=gates, assessment_basis=video_rules.VERSION)
        if review:
            plan["review_proxy_defects"] = True
        if required is not None:
            plan["require_vbench"] = required
    if getattr(args, "risk_pct", None) is not None:
        from ...benchmark.validators.vbench_sequential import configure

        configure(plan, upstream, risk_pct=args.risk_pct, batch_size=args.batch_size)
    plan.update(device=device, scoring_device_policy=vbench_device.POLICY,
                worker_timeout_seconds=profile["worker_timeout_seconds"])
    if budget is not None:
        plan["validation_budget"] = budget
        plan["execution_state_dir"] = str(quality_jobs.state_directory())
    scorer_python = shutil.which(str(args.scorer_python))
    if scorer_python is None:
        raise ValueError("Scoring Python executable does not exist")
    plan["scorer_python"] = str(Path(scorer_python).absolute())
    plan["scorer_runtime_roots"] = sorted({str(path.resolve())
                                           for path in args.scorer_runtime_root})
    plan["scorer_cache"] = vbench_context.cache_snapshot(profile["scorer_cache"])
    assets = profile["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("List the model and scorer weight/configuration assets to freeze")
    plan["assets"] = []
    for asset in assets:
        path = Path(asset).resolve()
        if path.is_symlink() or not path.is_file():
            raise ValueError("External model/scorer assets must be regular files")
        plan["assets"].append({"path": str(path), "sha256": vbench.sha256(path)})
    inputs = {"adapter": vbench.executable_files_identity(adapter),
              "scorer": vbench.executable_files_identity(upstream / "vbench")}
    plan["source_files"] = inputs
    if (budget is not None
            and project_runtime.qualification_deadline(plan, prepared_at) <= time.monotonic()):
        raise ValueError("Preflight budget exhausted before creating the protocol")
    output.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(adapter, output / "adapter", ignore=ignore)
    shutil.copytree(upstream / "vbench", output / "scorer/vbench", ignore=ignore)
    shutil.copyfile(vbench_worker.__file__, output / "score.py")
    if gates is not None:
        shutil.copyfile(video_rules.__file__, output / "screen.py")
    shutil.copyfile(constants, output / "normalization-source.py")
    shutil.copyfile(metadata, output / "source-metadata.json")
    (output / "quality.py").write_text(
        "from inferrsi.apps.workflows.video_quality import script_main\n"
        "raise SystemExit(script_main())\n", encoding="utf-8")
    if (vbench.executable_files_identity(adapter) != inputs["adapter"]
            or vbench.executable_files_identity(upstream / "vbench") != inputs["scorer"]
            or vbench.executable_files_identity(output / "adapter") != inputs["adapter"]
            or vbench.executable_files_identity(output / "scorer/vbench") != inputs["scorer"]):
        raise ValueError("Quality resources changed during preparation")
    copied_scoring = (output / "normalization-source.py").read_text(encoding="utf-8")
    if (vbench.digest(vbench.read(output / "source-metadata.json"))
            != plan["source_metadata_sha256"]
            or vbench.normalization(copied_scoring) != plan["scoring"]):
        raise ValueError("Metadata or scoring constants changed during preparation")
    quality_command = ('"{python}" "{protocol}/quality.py" --candidate "{candidate}" '
                       '--baseline "{baseline}" --cache "{session}/quality-cache" '
                       '--phase "{evaluation_phase}" --attempt "{attempt_dir}" '
                       '--side "{side}" --result "{result}"'
                       + (' --risk-ledger "{session}/quality-risk.json"'
                          if "sequential" in plan else ''))
    if budget is not None:
        import shlex

        quality_command += (' --timeout-seconds "{remaining_seconds}"'
                            ' --deadline-utc "{deadline_utc}"')
        (output / "preflight.py").write_text(
            "from inferrsi.apps.workflows.video_quality import preflight_main\n"
            "raise SystemExit(preflight_main())\n", encoding="utf-8")
        write_json(output / "project-runtime.json", {
            "schema_version": 1, "quality_command": shlex.split(quality_command),
            "preflight_command": ["{python}", "{protocol}/preflight.py", "--protocol", "{protocol}",
                                  "--result", "{result}", "--timeout-seconds",
                                  "{remaining_seconds}", "--deadline-utc", "{deadline_utc}"],
            "budget": {name: budget[name] for name in (
                "measurement_seconds", "preflight_seconds", "quality_seconds")}})
    # The managed probe imports the actual scoring dependencies without generating
    # media or loading scoring models. It is also retained in the frozen resources.
    write_json(output / "quality.json", plan)
    plan["scoring_context"] = probe_context(
        plan, output, output / "qualification",
        launch=quality_jobs.launch(execute_trial,
                                   cleanup_seconds=project_runtime.cleanup_window(plan)),
        deadline=project_runtime.qualification_deadline(plan, prepared_at))
    plan["resource_identity"] = vbench.protocol_resources_identity(output)
    write_json(output / "quality.json", plan)
    write_json(output / "resources.json", vbench.executable_files_identity(output))
    return {"protocol": str(output), "target_sha256": vbench.digest(plan),
            "evaluation_scope": plan["evaluation_scope"], "prompt_count": plan["prompt_count"],
            "seed_count": plan["seed_count"], "videos": len(plan["requests"]),
            "max_loss_pct": plan["max_loss_pct"], "threshold_source": plan["threshold_source"],
            "quality_mode": mode, "output_gates": gates, "generation_mode": generation_mode,
            **({"review_proxy_defects": True} if review else {}),
            **({"require_vbench": required} if required is not None else {}),
            "quality_order": "after_performance", "quality_key": "quality_passed",
            "quality_benchmark": "vbench-fixed-target-v1",
            "quality_command": quality_command, "validation_budget": budget,
            "sequential": plan.get("sequential"),
            "statistical_risk": plan["statistical_risk"]}


def _arguments(parser):
    for name in ("candidate", "baseline", "cache", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", choices=("search", "final"), required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--side", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--risk-ledger", type=Path)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--deadline-utc", type=float)
    parser.add_argument("--full-target", action="store_true",
                        help="Force scoring instead of pixel or sequential shortcuts. "
                             "Hard output defects still stop generation.")


def run(args, protocol):
    from ...benchmark.artifacts import write_json
    from ...benchmark.validators import vbench
    from ...benchmark.video_quality import evaluate, identity
    from ...harness.evaluator import project_runtime
    from ...harness.executor import quality_jobs
    from ...harness.executor.trials.external import execute_trial

    started = time.monotonic()
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    plan = vbench.read(protocol / "quality.json")
    # Receipt paths are unique to the enclosing session attempt. Baseline reuse
    # has its own namespace; a search candidate is never looked up in this cache.
    try:
        allocate = None
        if "sequential" in plan and not getattr(args, "full_target", False):
            from ...harness.evaluator.quality_risk import allocate as allocate_quality_risk

            ledger = getattr(args, "risk_ledger", None)
            if ledger is None:
                raise ValueError("Sequential quality requires --risk-ledger shared by the session")

            def allocate(binding, execution_token):
                return allocate_quality_risk(
                    ledger.resolve(), binding, plan["sequential"]["risk_pct"],
                    execution_token=execution_token, read=vbench.read, digest=vbench.digest)

        deadline = project_runtime.operation_deadline(
            plan["worker_timeout_seconds"], started,
            timeout=getattr(args, "timeout_seconds", None),
            deadline_utc=getattr(args, "deadline_utc", None))
        baseline_cache = None
        if "validation_budget" in plan:
            baseline = identity(plan, args.baseline.resolve(), phase="baseline_cache",
                                attempt="immutable_baseline")
            baseline_cache = args.cache / vbench.digest(baseline)
        with quality_jobs.cached_execution(plan, args.result, args.cache, baseline_cache) as job:
            result = evaluate(
                protocol, args.candidate.resolve(), args.baseline.resolve(),
                args.result.parent.resolve(), args.cache.resolve(),
                phase="baseline" if args.side == "baseline" else args.phase,
                attempt=args.attempt, launch=quality_jobs.launch(
                    execute_trial, job, cleanup_seconds=project_runtime.cleanup_window(plan)),
                deadline=project_runtime.work_deadline(plan, deadline),
                python=sys.executable,
                allocate_risk=allocate,
                force_full=getattr(args, "full_target", False),
            )
            write_json(args.result, result)
            return result
    except quality_jobs.QualityJobBusy as error:
        result = {"verdict": "INCONCLUSIVE", "quality_passed": None,
                  "reason": "quality_execution_in_progress", "active_job": error.record,
                  "dataset": "vbench-fixed-target-v1"}
        if not error.record or str(args.result.resolve()) != error.record.get("result"):
            write_json(args.result, result)
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        reason = ("quality_cache_busy" if isinstance(error, quality_jobs.QualityCacheBusy)
                  else "incomplete_or_invalid_quality_evidence")
        result = {"verdict": "INCONCLUSIVE", "quality_passed": None,
                  "reason": reason, "detail": str(error),
                  "dataset": "vbench-fixed-target-v1",
                  "assessment_basis": plan["assessment_basis"],
                  "evaluation_scope": "custom_vbench_target",
                  "target_sha256": vbench.digest(plan),
                  "planned": vbench.planned_coverage(plan),
                  "completed": vbench.coverage(plan, args.result.parent / "candidate-quality"),
                  "statistical_risk": plan["statistical_risk"]}
    write_json(args.result, result)
    return result


def generation_main(factory):
    """Adapter entry: run one model context under the enclosing Harness trial."""
    from ...benchmark.artifacts import write_json
    from ...benchmark.video_quality_generation import run as generate_side
    from ...harness.evaluator.project_runtime import cleanup_window
    from ...harness.executor import quality_jobs
    from ...harness.executor.trials.external import execute_trial

    parser = argparse.ArgumentParser(description=generation_main.__doc__)
    for name in ("candidate", "session", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    from ...benchmark.validators.vbench import read

    session = read(args.session)
    plan = read(Path(session["protocol"]) / "quality.json")
    result = generate_side(args.session.resolve(), args.candidate.resolve(), factory,
                           launch=quality_jobs.launch(execute_trial,
                                                      cleanup_seconds=cleanup_window(plan)))
    write_json(args.result, result)
    return 0


def script_main():
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    args = parser.parse_args()
    result = run(args, Path(sys.argv[0]).resolve().parent)
    busy = result.get("reason") in ("quality_execution_in_progress", "quality_cache_busy")
    return 2 if busy else 0


def register(commands):
    parser = commands.add_parser("video-quality", help="Freeze and run a custom VBench target")
    actions = parser.add_subparsers(dest="video_quality_action", required=True)
    freeze = actions.add_parser("prepare", help="Freeze a selected-target quality protocol")
    for name in ("adapter", "vbench-root", "profile", "output"):
        freeze.add_argument("--" + name, type=Path, required=True)
    freeze.set_defaults(project_runtime_contract=True)
    freeze.add_argument("--metadata", type=Path)
    freeze.add_argument("--scorer-python", type=Path, default=Path(sys.executable))
    freeze.add_argument("--scorer-runtime-root", type=Path, action="append", default=[])
    freeze.add_argument("--prompt-count", type=int, required=True)
    freeze.add_argument("--seed-count", type=int, default=1)
    freeze.add_argument("--first-seed", type=int, default=0)
    freeze.add_argument("--selection-seed", type=int, required=True)
    freeze.add_argument("--quality-mode", choices=("gates", "full"), default="gates")
    freeze.add_argument("--require-vbench", choices=("final", "always"),
                        help="Require full scores for final or all non-rejected candidates "
                             "even when every frame clears the pixel gates.")
    freeze.add_argument("--review-proxy-defects", action="store_true",
                        help="Score blur or appearance alerts on the complete target. "
                             "An aggregate pass still requires review.")
    freeze.add_argument("--generation-mode", choices=("per_side", "per_request"),
                        default="per_side",
                        help="One generator context per source (default); per_request is legacy")
    freeze.add_argument("--max-loss-pct", type=float, required=True,
                        help="Task-specific relative VBench loss budget in percent")
    for name in OUTPUT_THRESHOLDS:
        freeze.add_argument("--" + name.replace("_", "-"), type=float,
                            help="Task-specific threshold required in gates mode")
    freeze.add_argument("--output-dtype", choices=("uint8", "float16", "float32", "float64"))
    freeze.add_argument("--black-level", type=float, default=0,
                        help="Maximum RGB value for whole-black output (default: exact black)")
    freeze.add_argument("--risk-pct", type=float,
                        help="Enable sequential quality with an explicit whole-session error risk")
    freeze.add_argument("--batch-size", type=int, default=16,
                        help="Requests per scoring batch; applies only with --risk-pct")
    execute = actions.add_parser("run", help="Run the frozen quality protocol under Harness")
    execute.add_argument("--protocol", type=Path, required=True)
    _arguments(execute)
    probe = actions.add_parser("preflight", help="Qualify scoring before performance")
    for name in ("protocol", "result"):
        probe.add_argument("--" + name, type=Path, required=True)
    probe.add_argument("--timeout-seconds", type=float)
    probe.add_argument("--deadline-utc", type=float)
    for action in ("status", "recover"):
        state = actions.add_parser(action, help="Inspect/recover the original quality execution")
        state.add_argument("--protocol", type=Path, required=True)
    for action in ("assess", "replay"):
        assess = actions.add_parser(action, help="Read retained quality evidence offline")
        for name in ("protocol", "baseline", "candidate", "baseline-run", "candidate-run"):
            assess.add_argument("--" + name, type=Path, required=True)
        assess.add_argument("--phase", choices=("search", "final"), required=True)
        assess.add_argument("--attempt", required=True)
        if action == "replay":
            assess.add_argument("--repetitions", type=int, required=True)
            assess.add_argument("--order-seed", type=int, required=True)
            assess.add_argument("--alpha", type=float, required=True)


def command(args):
    if args.video_quality_action == "prepare":
        return prepare(args)
    if args.video_quality_action == "preflight":
        return preflight(args)
    if args.video_quality_action in ("status", "recover"):
        from ...benchmark.validators.vbench import digest, read
        from ...harness.executor import quality_jobs

        plan = read(args.protocol / "quality.json")
        return getattr(quality_jobs, args.video_quality_action)(plan, target_sha256=digest(plan))
    if args.video_quality_action in ("assess", "replay"):
        from ...benchmark.validators import vbench
        from ...benchmark.video_quality import identity

        plan = vbench.read(args.protocol / "quality.json")
        baseline = identity(plan, args.baseline, phase="baseline_cache",
                            attempt="immutable_baseline")
        candidate = identity(plan, args.candidate, phase=args.phase, attempt=args.attempt)
        if args.video_quality_action == "replay":
            from ...benchmark.validators.vbench_sequential import replay

            return replay(plan, args.baseline_run, args.candidate_run, baseline, candidate,
                          repetitions=args.repetitions, order_seed=args.order_seed,
                          alpha=args.alpha)
        return vbench.assess(plan, args.baseline_run, args.candidate_run, baseline, candidate)
    # Model outputs and their process descendants remain managed by Harness.
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return run(args, args.protocol.resolve())


def preflight(args):
    """Qualify the frozen scorer under the actual launch environment, without video generation."""
    from ...benchmark.artifacts import sha256, write_json
    from ...benchmark.validators import vbench
    from ...benchmark.video_quality import frozen_plan, probe_context
    from ...harness.evaluator import project_runtime
    from ...harness.executor import quality_jobs
    from ...harness.executor.trials.external import execute_trial

    started = time.monotonic()
    protocol = args.protocol.resolve()
    plan = frozen_plan(protocol)
    directory = args.result.resolve().parent
    directory.mkdir(parents=True, exist_ok=True)
    deadline = project_runtime.operation_deadline(
        plan["validation_budget"]["preflight_seconds"], started,
        timeout=getattr(args, "timeout_seconds", None),
        deadline_utc=getattr(args, "deadline_utc", None))
    try:
        with quality_jobs.claim(plan, args.result, [directory]) as job:
            actual = probe_context(
                plan, protocol, directory / "scorer-probe",
                launch=quality_jobs.launch(
                    execute_trial, job, cleanup_seconds=project_runtime.cleanup_window(plan)),
                deadline=project_runtime.work_deadline(plan, deadline))
            if frozen_plan(protocol) != plan:
                raise ValueError("Frozen quality inputs changed during preflight")
            retained = {"scorer-probe/" + name: checksum for name, checksum
                        in vbench.files_identity(directory / "scorer-probe").items()}
            retained["scorer-probe.launch.json"] = sha256(directory / "scorer-probe.launch.json")
            result = {"qualified": True, "scoring_context_sha256": vbench.digest(actual),
                      "target_sha256": vbench.digest(plan), "retained_evidence": retained}
            write_json(args.result, result)
            return result
    except quality_jobs.QualityJobBusy as error:
        result = {"qualified": False, "reason": "quality_execution_in_progress",
                  "active_job": error.record}
        if not error.record or str(args.result.resolve()) != error.record.get("result"):
            write_json(args.result, result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = {"qualified": False, "reason": "quality_preflight_incomplete",
                  "detail": str(error)}
        write_json(args.result, result)
    return result


def preflight_main():
    parser = argparse.ArgumentParser(description=preflight.__doc__)
    for name in ("protocol", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--deadline-utc", type=float)
    result = preflight(parser.parse_args())
    return 2 if result.get("reason") == "quality_execution_in_progress" else 0
