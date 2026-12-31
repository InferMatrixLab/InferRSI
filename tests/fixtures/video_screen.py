"""Synthetic supervised screen worker; actual array metrics have separate tests."""

import argparse
from dataclasses import asdict
from pathlib import Path

from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, video, video_rules


def main():
    parser = argparse.ArgumentParser()
    for name in ("protocol", "reference", "candidate", "reference-result", "candidate-result",
                 "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plan = vbench.read(args.protocol / "quality.json")
    gates = video_rules.OutputGates(**plan["output_gates"])
    observations = [vbench.read(path)["output_observation"] for path in (
        args.reference_result, args.candidate_result)]
    contract = video.MediaContract(**plan["media_contract"])
    if video_rules.observation_errors(observations[0], contract, gates):
        raise ValueError("Bad fixture baseline")
    defects = video_rules.observation_errors(observations[1], contract, gates)
    config = vbench.read(args.candidate) if args.candidate.is_file() else {}
    similar = config.get("pixel_match", config.get("quality") == 1)
    frames = [{"index": i, "psnr_db": "inf" if similar else 25,
               "ssim": 1 if similar else 0.95, "sharpness_ratio": config.get("sharpness", 1),
               "style_distance": config.get("style", 0),
               "black": config.get("black", False) or i == config.get("black_at")}
              for i in range(contract.frames)]
    write_json(args.result, {"version": video_rules.VERSION, "contract_errors": defects,
                             "frames": [] if defects else frames,
                             "black_video": config.get("black", False),
                             "reference_sha256": sha256(args.reference),
                             "candidate_sha256": (sha256(args.candidate)
                                                  if args.candidate.is_file() else None),
                             "gates": asdict(gates), "output_observations": observations})


if __name__ == "__main__":
    main()
