"""Managed, single-process full-target scorer; optional VBench dependencies load here."""

import argparse
import shutil
import sys
from pathlib import Path

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench, vbench_color, vbench_context, vbench_device
from inferrsi.benchmark.validators.video import MediaContract, _contract_errors, load_clip


def setup(protocol, plan):
    if plan.get("quality_mode") == "gates":
        if any(shutil.which(name) is None for name in ("ffmpeg", "ffprobe")):
            raise ValueError("Output gates require ffmpeg and ffprobe before preparation")
        import numpy  # noqa: F401
        import skimage.metrics  # noqa: F401
    bindings, artifacts = vbench_context.fixed_bindings(plan, protocol)
    sys.path.insert(0, str(protocol / "scorer"))
    device_context = (vbench_device.qualify(plan)
                      if plan.get("scoring_device_policy") == vbench_device.POLICY else None)
    selected = {name for name in vbench.DIMENSIONS
                if plan.get("missing_dimension_policy") != "baseline_available"
                or vbench.expected_dimension_requests(plan, name)}
    loaded = {}
    if "subject_consistency" in selected:
        from vbench import subject_consistency

        loaded["subject_consistency"] = subject_consistency
    if "background_consistency" in selected:
        from vbench import background_consistency

        loaded["background_consistency"] = background_consistency
    if "temporal_flickering" in selected:
        from vbench import temporal_flickering

        loaded["temporal_flickering"] = temporal_flickering
    if "motion_smoothness" in selected:
        from vbench import motion_smoothness

        loaded["motion_smoothness"] = motion_smoothness
    if "dynamic_degree" in selected:
        from vbench import dynamic_degree

        loaded["dynamic_degree"] = dynamic_degree
    if "aesthetic_quality" in selected:
        from vbench import aesthetic_quality

        loaded["aesthetic_quality"] = aesthetic_quality
    if "imaging_quality" in selected:
        from vbench import imaging_quality

        loaded["imaging_quality"] = imaging_quality
    if "object_class" in selected:
        from vbench import object_class

        loaded["object_class"] = object_class
    if "multiple_objects" in selected:
        from vbench import multiple_objects

        loaded["multiple_objects"] = multiple_objects
    if "human_action" in selected:
        from vbench import human_action

        loaded["human_action"] = human_action
    if "color" in selected:
        from vbench import color

        loaded["color"] = color
    if "spatial_relationship" in selected:
        from vbench import spatial_relationship

        loaded["spatial_relationship"] = spatial_relationship
    if "scene" in selected:
        from vbench import scene

        loaded["scene"] = scene
    if "appearance_style" in selected:
        from vbench import appearance_style

        loaded["appearance_style"] = appearance_style
    if "temporal_style" in selected:
        from vbench import temporal_style

        loaded["temporal_style"] = temporal_style
    if "overall_consistency" in selected:
        from vbench import overall_consistency

        loaded["overall_consistency"] = overall_consistency
    from vbench import utils
    from vbench.distributed import get_world_size

    if (not Path(utils.__file__).resolve().is_relative_to((protocol / "scorer").resolve())
            or Path(utils.CACHE_DIR).resolve() != Path(plan["scorer_cache"]["path"])):
        raise ValueError("Loaded VBench source/cache differs from the frozen scorer")

    if get_world_size() != 1:
        raise ValueError("This fixed-target scorer supports one scoring process only")
    if device_context is not None and device_context["backend"] != "cpu" and "scene" in loaded:
        from vbench.third_party.tag2Text.swin_transformer import PatchEmbed

        device_context["scene_adapter"] = vbench_device.adapt_scene(PatchEmbed)
    modules = tuple(loaded.get(name) for name in vbench.DIMENSIONS)
    context = {"runtime": vbench_context.runtime_identity(
        protocol, Path(plan["scorer_cache"]["path"]),
        extra_roots=plan["scorer_runtime_roots"]), "artifacts": artifacts}
    if device_context is not None:
        context["runtime"]["scoring_device"] = device_context
    expected = plan.get("scoring_context")
    if expected is not None and context != expected:
        raise ValueError("Actual scoring runtime/artifacts differ from the frozen context")
    return modules, bindings, context


def score(protocol, directory, scope_path=None):
    plan = vbench.read(protocol / "quality.json")
    modules, submodules, context = setup(protocol, plan)
    binding = vbench.read(directory / "identity.json")
    contract = MediaContract(**plan["media_contract"])
    scope = vbench.read(scope_path) if scope_path is not None else None
    requests = (plan["requests"] if scope is None else
                [r for r in plan["requests"] if r["id"] in scope["request_ids"]])
    for request in requests:
        clip = load_clip(directory / request["media"], {})
        if _contract_errors(clip, contract):
            raise ValueError("Generated media violates the frozen media contract")
    results, statuses, conditional = {}, {}, {}
    for name, module in zip(vbench.DIMENSIONS, modules):
        if scope is not None and name not in scope["dimensions"]:
            continue
        partial = plan.get("missing_dimension_policy") == "baseline_available"
        if partial and not vbench.expected_dimension_requests(plan, name):
            results[name] = [None, []]
            statuses[name] = "not_in_target"
            continue
        # Each upstream reducer sees the complete selected metadata at once.
        # This retains frame-count weighting and metadata-specific annotations.
        compute = getattr(module, "compute_" + name)
        metadata = directory / "metadata.json" if scope is None else scope_path.with_suffix(
            ".metadata.json")
        if partial and name == "color":
            if not vbench_color.audited(module):
                raise ValueError("Unsupported conditional-color reducer; audit its source first")
            results[name], conditional[name] = vbench_color.score(
                module, metadata, plan["device"], submodules[name])
            statuses[name] = ("no_eligible_videos" if results[name][0] is None else "scored")
        else:
            results[name] = compute(str(metadata), plan["device"], submodules[name])
            statuses[name] = "scored"
    if setup(protocol, plan)[2] != context:
        raise ValueError("Scoring runtime/artifacts changed during execution")
    return {"identity": binding, "media_contract_passed": True, "dimensions": results,
            "scoring_context": context,
            **({"dimension_status": statuses, "conditional_coverage": conditional}
               if plan.get("missing_dimension_policy") else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    vbench_context.block_implicit_downloads()
    if args.probe:
        plan = vbench.read(args.protocol / "quality.json")
        result = setup(args.protocol, plan)[2]
    else:
        if args.run is None:
            parser.error("--run is required for scoring")
        result = score(args.protocol, args.run, args.scope)
    write_json(args.result, result)


if __name__ == "__main__":
    main()
