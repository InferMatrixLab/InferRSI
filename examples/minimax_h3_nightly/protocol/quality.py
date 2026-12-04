"""Frozen quality check: determinism plus fidelity against the retained reference video.

Writes {result} with a strict boolean ``passed`` and the measured scores. The tier comes
from quality-policy.json so a later, looser acceptance does not require editing code.
Exit codes: 0 = completed (passed true or false), 1 = infrastructure.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# The protocol scripts sit beside their helper. -I (isolated mode) does not add the
# script directory to sys.path, so bind it explicitly and keep isolated runs working.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h3bench  # noqa: E402

PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SSIM_RE = re.compile(r"All:([0-9.]+)")


def ffmpeg_metric(reference, candidate, filter_name, pattern):
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(reference), "-i", str(candidate),
         "-lavfi", f"[0:v][1:v]{filter_name}", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600)
    match = pattern.search(proc.stderr)
    if not match:
        raise RuntimeError(f"{filter_name} produced no score: {proc.stderr[-500:]}")
    value = match.group(1)
    return float("inf") if value == "inf" else float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--python", default=os.environ.get("H3_PYTHON", "python3"))
    parser.add_argument("--model-root")
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_PORT", "19701")))
    parser.add_argument("--state-dir", default=os.environ.get("H3_STATE_DIR", ""))
    parser.add_argument("--tier", default=os.environ.get("H3_QUALITY_TIER", "strict"))
    parser.add_argument("--scenario", default=h3bench.scenario_ids()[0],
                        help="workload scenario whose reference video is compared")
    parser.add_argument("--reference", default=None,
                        help="baseline path from the harness; an existing file replaces the "
                             "frozen reference video, a directory keeps the frozen one")
    parser.add_argument("--health-timeout", type=int, default=1800)
    args = parser.parse_args()

    policy = json.loads((h3bench.PROTOCOL / "quality-policy.json").read_text(encoding="utf-8"))
    if args.tier not in policy["tiers"]:
        h3bench.fail(f"unknown quality tier '{args.tier}'; have {sorted(policy['tiers'])}")
    tier = policy["tiers"][args.tier]
    videos = policy["reference_videos"]
    if args.scenario not in videos:
        h3bench.fail(f"quality-policy.json has no reference video for '{args.scenario}'")
    reference_mp4 = h3bench.PROTOCOL / videos[args.scenario]
    if args.reference and Path(args.reference).is_file():
        reference_mp4 = Path(args.reference)
    if not reference_mp4.is_file():
        h3bench.fail(f"missing retained reference video {reference_mp4}")

    root = h3bench.model_root(args.model_root)
    state = Path(args.state_dir or Path(args.result).parent / "state")
    state.mkdir(parents=True, exist_ok=True)

    server = None
    document = {"dataset": policy["dataset"], "tier": args.tier,
                "reference_video": str(reference_mp4)}
    try:
        server, _ = h3bench.start_server(
            args.python, Path(args.project), root, args.port,
            state / "server_quality.log", timeout_s=args.health_timeout)
        runs = []
        for index in (1, 2):
            record = h3bench.run_scenario_once(
                args.python, args.scenario, args.port, state / "mp4", f"quality{index}")
            if record.get("failure") == "client_failed":
                h3bench.fail(f"quality run {index} failed with {record.get('returncode')}")
            if record.get("failure"):
                h3bench.write_result(args.result, {
                    "passed": False, "dataset": policy["dataset"],
                    "reason": record["failure"], "tier": args.tier})
                return 0
            runs.append(record["mp4_run1"])

        determinism = ffmpeg_metric(runs[0], runs[1], "psnr", PSNR_RE)
        psnr = ffmpeg_metric(reference_mp4, runs[0], "psnr", PSNR_RE)
        ssim = ffmpeg_metric(reference_mp4, runs[0], "ssim", SSIM_RE)
        document.update(determinism_psnr_db=determinism, psnr_db=psnr, ssim=ssim,
                        thresholds={"psnr_db": tier["psnr_db"], "ssim": tier["ssim"],
                                    "require_deterministic": tier["require_deterministic"]})
        passed = True
        reasons = []
        if tier["require_deterministic"] and determinism != float("inf"):
            passed = False
            reasons.append("nondeterministic")
        if psnr < tier["psnr_db"]:
            passed = False
            reasons.append("psnr_below_threshold")
        if ssim < tier["ssim"]:
            passed = False
            reasons.append("ssim_below_threshold")
        document["passed"] = passed
        if reasons:
            document["reasons"] = reasons
        h3bench.write_result(args.result, document)
        return 0
    finally:
        h3bench.stop_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
