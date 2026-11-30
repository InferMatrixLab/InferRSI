"""Run an A-to-H video search and its matched seven-round ABBA control."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from run_pilot import (
    FORM,
    SEEDS,
    DeviceContentionError,
    abba_attempts,
    gpu_status,
    run_attempt,
    write_json,
)
from summarize import similarity

QUALITY_FLOOR = 0.98
TRANSPORT = "--video-output-transport"
POSTPROCESS = {"enable_device_postprocess": True}
BORROWED = {**POSTPROCESS, "enable_borrowed_frames": True}
REGISTERED = {**BORROWED, "enable_registered_shm": True}
TILED = [TRANSPORT, json.dumps(REGISTERED, separators=(",", ":")), "--vae-use-tiling"]
PATCHED = [*TILED, "--vae-patch-parallel-size", "2"]

CANDIDATES = {
    "A": [],
    "B": [TRANSPORT, json.dumps(POSTPROCESS, separators=(",", ":"))],
    "C": [TRANSPORT, json.dumps(BORROWED, separators=(",", ":"))],
    "D": [TRANSPORT, json.dumps(REGISTERED, separators=(",", ":"))],
    "E": TILED,
    "F": PATCHED,
    "G": [*PATCHED, "--diffusion-attention-backend", "TORCH_SDPA"],
}


def sequence_job(variant):
    return (f"sequential-{variant.lower()}", variant, [(variant, SEEDS)])


def controls():
    order = [*CANDIDATES, "H"]
    return {
        left + right: abba_attempts(left, right, prefix=f"abba-{(left + right).lower()}")
        for left, right in zip(order, order[1:])
    }


def freeze(path, document):
    document = json.loads(json.dumps(document))
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != document:
            raise ValueError(f"Retained {path.name} disagrees with this run")
    else:
        write_json(path, document)


def execute(args, job, flags, identities):
    name, variant, groups = job
    path = args.output / name / "record.json"
    while not path.exists():
        print(f"Starting {name} with configuration {variant}", flush=True)
        try:
            run_attempt(
                args, name, variant, groups, identities, variant_flags=flags[variant],
                idle_wait_seconds=None,
            )
        except DeviceContentionError:
            failed = json.loads(path.read_text(encoding="utf-8"))
            if not failed["cleanup_verified"]:
                raise
            discarded = args.output / "discarded"
            discarded.mkdir(exist_ok=True)
            ordinal = len(list(discarded.glob(f"{name}-contention-*"))) + 1
            destination = discarded / f"{name}-contention-{ordinal:02}"
            path.parent.rename(destination)
            print(f"Retained {destination.name}; retrying on the same idle pair", flush=True)
    record = json.loads(path.read_text(encoding="utf-8"))
    observed = [(sample["group"], sample["seed"]) for sample in record["samples"]]
    expected = [(group, seed) for group, seeds in groups for seed in seeds]
    if (
        record["status"] != "completed"
        or not record["cleanup_verified"]
        or record["variant"] != variant
        or record["variant_flags"] != flags[variant]
        or observed != expected
    ):
        raise ValueError(f"Attempt {name} disagrees with the frozen job or cleanup proof")
    return record


def report_variants(output, sequential):
    reference = {row["seed"]: row for row in sequential["A"]["samples"]}
    results = {}
    for name, record in sequential.items():
        samples = record["samples"]
        scores = {}
        for sample in samples:
            seed = sample["seed"]
            scores[seed] = (
                1.0 if name == "A" else similarity(
                    output / "sequential-a" / reference[seed]["video"],
                    output / f"sequential-{name.lower()}" / sample["video"],
                )
            )
        results[name] = {
            "request_median_s": statistics.median(row["client_seconds"] for row in samples),
            "same_seed_ssim": scores,
            "quality_eligible": min(scores.values()) >= QUALITY_FLOOR,
        }
    return results


def best_variant(results):
    return min(
        (name for name, result in results.items() if result["quality_eligible"]),
        key=lambda name: results[name]["request_median_s"],
    )


def summarize(sequential, control, metrics, winner):
    sequence_total = sequential["A"]["wall_seconds"]
    abba_total = 0.0
    rows = []
    for edge, records in control.items():
        left, right = edge
        sequence_seconds = sequential[right]["wall_seconds"]
        if left == "A":
            sequence_seconds += sequential["A"]["wall_seconds"]
        sequence_total += sequential[right]["wall_seconds"]
        abba_seconds = sum(record["wall_seconds"] for record in records)
        abba_total += abba_seconds
        rows.append({
            "edge": edge,
            "sequential_attempt_wall_s": sequence_seconds,
            "abba_attempt_wall_s": abba_seconds,
            "sequential_cumulative_wall_s": sequence_total,
            "abba_cumulative_wall_s": abba_total,
            "saved_cumulative_s": abba_total - sequence_total,
            "saved_cumulative_pct": 100 * (abba_total - sequence_total) / abba_total,
            "abba_reference_request_median_s": statistics.median(
                sample["client_seconds"] for record in (records[0], records[2])
                for sample in record["samples"]
            ),
            "abba_candidate_request_median_s": statistics.median(
                sample["client_seconds"] for sample in records[1]["samples"]
            ),
        })
    return {
        "selection": winner,
        "sequential_launches": len(sequential),
        "abba_launches": sum(len(attempts) for attempts in control.values()),
        "sequential_measured_requests": sum(len(row["samples"]) for row in sequential.values()),
        "abba_measured_requests": sum(
            len(row["samples"]) for attempts in control.values() for row in attempts
        ),
        "quality_floor": QUALITY_FLOOR,
        "sequential_variants": metrics,
        "comparisons": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("omni", "model", "dependencies", "output", "model-manifest"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--gpus", required=True, help="Two idle nvidia-smi device indices")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("omni", "model", "dependencies", "output", "model_manifest"):
        setattr(args, name, getattr(args, name).resolve())
    jobs = [sequence_job(name) for name in [*CANDIDATES, "H"]]
    abba = controls()
    plan = {
        "request": FORM,
        "seeds": SEEDS,
        "configurations": CANDIDATES,
        "sequential_jobs": jobs,
        "abba_jobs": abba,
        "independent_final": {
            "variant": "H", "minimum_same_seed_ssim_against_A": QUALITY_FLOOR,
            "selection_metric": "lowest_client_median_seconds_among_eligible_A_through_G",
        },
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    devices = gpu_status(args.gpus)
    identities = [device["uuid"] for device in devices]
    if len(set(identities)) != 2 or any("B300" not in device["name"] for device in devices):
        raise ValueError("Expected two distinct B300 GPUs")
    args.output.mkdir(parents=True, exist_ok=True)
    plan.update(
        engine_revision=subprocess.check_output(
            ["git", "-C", str(args.omni), "rev-parse", "HEAD"], text=True,
        ).strip(),
        device_ids=identities,
        device_names=[device["name"] for device in devices],
        runtimes={name: version(name) for name in ("vllm", "torch", "diffusers")},
        python=sys.version.split()[0],
        model_manifest_sha256=hashlib.sha256(args.model_manifest.read_bytes()).hexdigest(),
    )
    freeze(args.output / "plan.json", plan)

    sequential = {}
    for job in jobs[:-1]:
        sequential[job[1]] = execute(args, job, CANDIDATES, identities)
    winner = best_variant(report_variants(args.output, sequential))
    flags = {**CANDIDATES, "H": CANDIDATES[winner]}
    freeze(args.output / "selection.json", {"selected": winner, "H_flags": flags["H"]})
    sequential["H"] = execute(args, jobs[-1], flags, identities)

    completed = {}
    for edge, attempts in abba.items():
        completed[edge] = [execute(args, job, flags, identities) for job in attempts]
    metrics = report_variants(args.output, sequential)
    write_json(args.output / "summary.json", summarize(sequential, completed, metrics, winner))
    print("All seven matched comparisons completed", flush=True)


if __name__ == "__main__":
    main()
