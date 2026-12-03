"""Managed, single-process full-target scorer; optional VBench dependencies load here."""

import argparse
import sys
from pathlib import Path

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench
from inferrsi.benchmark.validators.video import MediaContract, _contract_errors, load_clip


def score(protocol, directory):
    plan = vbench.read(protocol / "quality.json")
    binding = vbench.read(directory / "identity.json")
    contract = MediaContract(**plan["media_contract"])
    for request in plan["requests"]:
        clip = load_clip(directory / request["media"], {})
        if _contract_errors(clip, contract):
            raise ValueError("Generated media violates the frozen media contract")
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
    )
    from vbench.distributed import get_world_size
    from vbench.utils import init_submodules

    if get_world_size() != 1:
        raise ValueError("This fixed-target scorer supports one scoring process only")
    modules = (subject_consistency, background_consistency, temporal_flickering,
               motion_smoothness, dynamic_degree, aesthetic_quality, imaging_quality,
               object_class, multiple_objects, human_action, color, spatial_relationship,
               scene, appearance_style, temporal_style, overall_consistency)
    submodules = init_submodules(list(vbench.DIMENSIONS), local=True, read_frame=False)
    results = {}
    for name, module in zip(vbench.DIMENSIONS, modules):
        compute = getattr(module, "compute_" + name)
        # Each upstream reducer sees the complete selected metadata at once.
        # This retains frame-count weighting and metadata-specific annotations.
        results[name] = compute(str(directory / "metadata.json"), plan["device"],
                                submodules[name])
    return {"identity": binding, "media_contract_passed": True, "dimensions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "run", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.result, score(args.protocol, args.run))


if __name__ == "__main__":
    main()
