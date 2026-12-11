"""Assemble the fixed-target Benchmark recipe with the existing Harness executor."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path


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
    from ...harness.executor.trials.external import execute_trial

    output = args.output.resolve()
    # Programmatic callers without the new field retain their legacy protocol.
    mode = getattr(args, "quality_mode", "full")
    if mode not in ("gates", "full"):
        raise ValueError("Unknown video quality mode")
    gates = None
    if mode == "gates":
        if getattr(args, "risk_pct", None) is not None:
            raise ValueError("Rule gates do not use --risk-pct or confidence sequences")
        from dataclasses import asdict

        gates = asdict(video_rules.OutputGates(**{name: getattr(args, name, None) for name in (
            "min_psnr_db", "min_ssim", "min_sharpness_ratio", "max_style_distance",
            "output_dtype")}, black_level=getattr(args, "black_level", 0.0)))
    loss = getattr(args, "max_loss_pct", None)
    threshold_source = "explicit_user"
    if loss is None:
        if mode != "gates":
            raise ValueError("Full mode requires an explicit --max-loss-pct")
        loss, threshold_source = 1, "rule_gates_default"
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
    if set(profile) - {"device"} != expected:
        raise ValueError("Profile requires these fields (device is optional): "
                         + ", ".join(sorted(expected)))
    device = vbench_device.from_profile(profile)
    if (not vbench.finite(profile["worker_timeout_seconds"])
            or profile["worker_timeout_seconds"] <= 0):
        raise ValueError("A positive worker timeout is required")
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
        plan.update(quality_mode=mode, output_gates=gates,
                    assessment_basis=video_rules.VERSION, threshold_source=threshold_source)
    if getattr(args, "risk_pct", None) is not None:
        from ...benchmark.validators.vbench_sequential import configure

        configure(plan, upstream, risk_pct=args.risk_pct, batch_size=args.batch_size)
    plan.update(device=device, scoring_device_policy=vbench_device.POLICY,
                worker_timeout_seconds=profile["worker_timeout_seconds"])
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
    # The managed probe imports the actual scoring dependencies without generating
    # media or loading scoring models. It is also retained in the frozen resources.
    write_json(output / "quality.json", plan)
    plan["scoring_context"] = probe_context(
        plan, output, output / "qualification", launch=execute_trial,
        deadline=time.monotonic() + plan["worker_timeout_seconds"])
    plan["resource_identity"] = vbench.protocol_resources_identity(output)
    write_json(output / "quality.json", plan)
    write_json(output / "resources.json", vbench.executable_files_identity(output))
    return {"protocol": str(output), "target_sha256": vbench.digest(plan),
            "evaluation_scope": plan["evaluation_scope"], "prompt_count": plan["prompt_count"],
            "seed_count": plan["seed_count"], "videos": len(plan["requests"]),
            "max_loss_pct": plan["max_loss_pct"], "threshold_source": plan["threshold_source"],
            "quality_mode": mode, "output_gates": gates, "generation_mode": generation_mode,
            "quality_order": "after_performance", "quality_key": "quality_passed",
            "quality_benchmark": "vbench-fixed-target-v1",
            "quality_command": ('"{python}" "{protocol}/quality.py" --candidate "{candidate}" '
                                '--baseline "{baseline}" --cache "{session}/quality-cache" '
                                '--phase "{evaluation_phase}" --attempt "{attempt_dir}" '
                                '--side "{side}" --result "{result}"'
                                + (' --risk-ledger "{session}/quality-risk.json"'
                                   if "sequential" in plan else '')),
            "sequential": plan.get("sequential"),
            "statistical_risk": plan["statistical_risk"]}


def _arguments(parser):
    for name in ("candidate", "baseline", "cache", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", choices=("search", "final"), required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--side", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--risk-ledger", type=Path)
    parser.add_argument("--full-target", action="store_true",
                        help="Generate complete results for exact assessment and offline replay")


def run(args, protocol):
    from ...benchmark.artifacts import write_json
    from ...benchmark.validators import vbench
    from ...benchmark.video_quality import evaluate
    from ...harness.executor.trials.external import execute_trial
    from ..storage.artifacts import file_lock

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

        with file_lock(args.cache / ".quality.lock"):
            result = evaluate(
                protocol, args.candidate.resolve(), args.baseline.resolve(),
                args.result.parent.resolve(), args.cache.resolve(),
                phase="baseline" if args.side == "baseline" else args.phase,
                attempt=args.attempt, launch=execute_trial,
                deadline=time.monotonic() + plan["worker_timeout_seconds"],
                python=sys.executable,
                allocate_risk=allocate,
                force_full=getattr(args, "full_target", False),
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = {"verdict": "INCONCLUSIVE", "quality_passed": None,
                  "reason": "incomplete_or_invalid_quality_evidence", "detail": str(error),
                  "dataset": "vbench-fixed-target-v1",
                  "assessment_basis": plan["assessment_basis"],
                  "evaluation_scope": "custom_vbench_target",
                  "target_sha256": vbench.digest(plan),
                  "planned": {"videos": len(plan["requests"]), "dimensions": 16},
                  "completed": vbench.coverage(plan, args.result.parent / "candidate-quality"),
                  "statistical_risk": plan["statistical_risk"]}
    write_json(args.result, result)
    return result


def generation_main(factory):
    """Adapter entry: run one model context under the enclosing Harness trial."""
    from ...benchmark.artifacts import write_json
    from ...benchmark.video_quality_generation import run as generate_side
    from ...harness.executor.trials.external import execute_trial

    parser = argparse.ArgumentParser(description=generation_main.__doc__)
    for name in ("candidate", "session", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = generate_side(args.session.resolve(), args.candidate.resolve(), factory,
                           launch=execute_trial)
    write_json(args.result, result)
    return 0


def script_main():
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    args = parser.parse_args()
    run(args, Path(sys.argv[0]).resolve().parent)
    return 0


def register(commands):
    parser = commands.add_parser("video-quality", help="Freeze and run a custom VBench target")
    actions = parser.add_subparsers(dest="video_quality_action", required=True)
    freeze = actions.add_parser("prepare", help="Freeze a selected-target quality protocol")
    for name in ("adapter", "vbench-root", "profile", "output"):
        freeze.add_argument("--" + name, type=Path, required=True)
    freeze.add_argument("--metadata", type=Path)
    freeze.add_argument("--scorer-python", type=Path, default=Path(sys.executable))
    freeze.add_argument("--scorer-runtime-root", type=Path, action="append", default=[])
    freeze.add_argument("--prompt-count", type=int, required=True)
    freeze.add_argument("--seed-count", type=int, default=1)
    freeze.add_argument("--first-seed", type=int, default=0)
    freeze.add_argument("--selection-seed", type=int, required=True)
    freeze.add_argument("--quality-mode", choices=("gates", "full"), default="gates")
    freeze.add_argument("--generation-mode", choices=("per_side", "per_request"),
                        default="per_side",
                        help="One generator context per source (default); per_request is legacy")
    freeze.add_argument("--max-loss-pct", type=float,
                        help="Relative VBench loss budget (gates default: 1 percent)")
    for name in ("min-psnr-db", "min-ssim", "min-sharpness-ratio", "max-style-distance"):
        freeze.add_argument("--" + name, type=float,
                            help="Explicit frozen task threshold, required in gates mode")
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
