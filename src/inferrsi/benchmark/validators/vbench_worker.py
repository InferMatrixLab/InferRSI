"""Managed, single-process full-target scorer; optional VBench dependencies load here."""

import argparse
import sys
from pathlib import Path

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench, vbench_context
from inferrsi.benchmark.validators.video import MediaContract, _contract_errors, load_clip


def setup(protocol, plan):
    bindings, artifacts = vbench_context.fixed_bindings(plan, protocol)
    sys.path.insert(0, str(protocol / "scorer"))
    from vbench import (
        aesthetic_quality,
        appearance_style,
        background_consistency,
        color,
        dynamic_degree,
        human_action,
        imaging_quality,
        motion_smoothness,
        multiple_objects,
        object_class,
        overall_consistency,
        scene,
        spatial_relationship,
        subject_consistency,
        temporal_flickering,
        temporal_style,
        utils,
    )
    from vbench.distributed import get_world_size

    if (not Path(utils.__file__).resolve().is_relative_to((protocol / "scorer").resolve())
            or Path(utils.CACHE_DIR).resolve() != Path(plan["scorer_cache"]["path"])):
        raise ValueError("Loaded VBench source/cache differs from the frozen scorer")

    if get_world_size() != 1:
        raise ValueError("This fixed-target scorer supports one scoring process only")
    modules = (subject_consistency, background_consistency, temporal_flickering,
               motion_smoothness, dynamic_degree, aesthetic_quality, imaging_quality,
               object_class, multiple_objects, human_action, color, spatial_relationship,
               scene, appearance_style, temporal_style, overall_consistency)
    context = {"runtime": vbench_context.runtime_identity(
        protocol, Path(plan["scorer_cache"]["path"]),
        extra_roots=plan["scorer_runtime_roots"]), "artifacts": artifacts}
    expected = plan.get("scoring_context")
    if expected is not None and context != expected:
        raise ValueError("Actual scoring runtime/artifacts differ from the frozen context")
    return modules, bindings, context


def score(protocol, directory):
    plan = vbench.read(protocol / "quality.json")
    modules, submodules, context = setup(protocol, plan)
    binding = vbench.read(directory / "identity.json")
    contract = MediaContract(**plan["media_contract"])
    for request in plan["requests"]:
        clip = load_clip(directory / request["media"], {})
        if _contract_errors(clip, contract):
            raise ValueError("Generated media violates the frozen media contract")
    results = {}
    for name, module in zip(vbench.DIMENSIONS, modules):
        compute = getattr(module, "compute_" + name)
        # Each upstream reducer sees the complete selected metadata at once.
        # This retains frame-count weighting and metadata-specific annotations.
        results[name] = compute(str(directory / "metadata.json"), plan["device"],
                                submodules[name])
    if setup(protocol, plan)[2] != context:
        raise ValueError("Scoring runtime/artifacts changed during execution")
    return {"identity": binding, "media_contract_passed": True, "dimensions": results,
            "scoring_context": context}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    vbench_context.block_implicit_downloads()
    if args.probe:
        plan = vbench.read(args.protocol / "quality.json")
        result = setup(args.protocol, plan)[2]
    else:
        if args.run is None:
            parser.error("--run is required for scoring")
        result = score(args.protocol, args.run)
    write_json(args.result, result)


if __name__ == "__main__":
    main()
