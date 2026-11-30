"""Compare six Wan DiT changes in both AB and BA order on two GPUs."""

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from importlib import metadata
from itertools import groupby, pairwise
from pathlib import Path

if __package__:
    from . import benchmark as pilot
    from .variants import LADDER, VARIANTS, candidate_digest
else:
    import benchmark as pilot
    from variants import LADDER, VARIANTS, candidate_digest

SEEDS = (42, 1729)
METRICS = ("dit_s", "inference_s", "e2e_s")


@dataclass(frozen=True)
class SampleBlock:
    number: int
    pair: str
    order: str
    version: str

    def file_name(self, mode):
        return f"{mode}-{self.number:02d}-{self.version}"


def _blocks():
    blocks = []
    for left, right in pairwise(LADDER):
        for order, sequence in (("AB", (left, right)), ("BA", (right, left))):
            for version in sequence:
                blocks.append(SampleBlock(len(blocks) + 1, left + right, order, version))
    return blocks


def _groups():
    blocks = _blocks()
    return {"hot": blocks} | {
        f"fresh-{index:02d}": list(group)
        for index, (_, group) in enumerate(groupby(blocks, key=lambda block: block.version), 1)
    }


def _validate_warm(rows, implementation):
    expected = VARIANTS[implementation].operations() if implementation != "base" else ()
    for row in rows:
        graph = row["graph"]
        if not row["graph_enabled"] or graph["graphs"] < 1:
            raise RuntimeError(f"Rank {row['rank']} did not capture a graph for the workload")
        if expected and (
            not row["block_forwards"]
            or any(row["operator_calls"].get(op) != row["block_forwards"] for op in expected)
        ):
            raise RuntimeError(f"Rank {row['rank']} missed at least one replacement operator")


def _validate_replay(before, after):
    for old, new in zip(before, after, strict=True):
        graph, prior = new["graph"], old["graph"]
        if (
            not new["graph_enabled"]
            or graph["replays"] - prior["replays"] != new["dit_calls"]
            or new["dit_calls"] <= 0
            or graph["captures"] != prior["captures"]
            or graph["eager_calls"] != prior["eager_calls"]
            or new["block_forwards"] != old["block_forwards"]
            or new["dit_s"] <= 0
        ):
            raise RuntimeError(f"Rank {new['rank']} did not time only replays of the active graph")


async def _run_group(args):
    blocks = _groups()[args.child]
    mode = "hot" if args.child == "hot" else "fresh"
    engine = pilot._make_engine(args.model)
    started_engine_s = time.perf_counter() - args.submitted_at
    try:
        boot = pilot._probe(engine)
        engine.collective_rpc("pilot_enable_dit_timing", timeout=30)
        version = activation = None
        for block in blocks:
            started = args.submitted_at if block is blocks[0] else time.perf_counter()
            implementation = LADDER[block.version][0]
            digest = candidate_digest(implementation)
            apply_s = None
            if block.version != version:
                next_activation = uuid.uuid4().hex
                apply_start = time.perf_counter()
                engine.collective_rpc(
                    "pilot_activate",
                    timeout=60,
                    args=(implementation, digest, next_activation, activation),
                )
                activated = pilot._probe(engine)
                pilot._validate_binding(activated, boot, next_activation, digest)
                if any(not row["graph_enabled"] or row["graph"]["graphs"] for row in activated):
                    raise RuntimeError("Activation did not provide an empty, enabled graph runner")
                version, activation = block.version, next_activation
                apply_s = time.perf_counter() - apply_start

            label = block.file_name(mode)
            warmup = await pilot._generate(engine, args.output / f"{label}-warmup.mp4")
            before = pilot._probe(engine, report_dit=True)
            pilot._validate_binding(before, boot, activation, digest)
            _validate_warm(before, implementation)
            setup_s = time.perf_counter() - started
            samples = []
            prior = before
            for seed in SEEDS:
                sample = await pilot._generate(
                    engine, args.output / f"{label}-{seed}.mp4", seed=seed
                )
                elapsed = time.perf_counter() - started
                after = pilot._probe(engine, report_dit=True)
                pilot._validate_binding(after, boot, activation, digest)
                _validate_replay(prior, after)
                samples.append(
                    sample
                    | {
                        "seed": seed,
                        "elapsed_to_result_s": elapsed,
                        "dit_s": max(row["dit_s"] for row in after),
                        "workers": after,
                    }
                )
                prior = after
            pilot._record(
                args.output,
                label,
                {
                    "block": asdict(block),
                    "activation_id": activation,
                    "artifact_sha256": digest,
                    "startup_s": started_engine_s if block is blocks[0] else None,
                    "apply_s": apply_s,
                    "setup_s": setup_s,
                    "block_s": time.perf_counter() - started,
                    "warmup": warmup,
                    "warm_workers": before,
                    "samples": samples,
                },
            )
    finally:
        engine.close()


def _read(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def _latency_change(earlier, candidate):
    changes = {}
    for metric in METRICS:
        baseline = statistics.median(sample[metric] for sample in earlier["samples"])
        current = statistics.median(sample[metric] for sample in candidate["samples"])
        changes[metric] = {
            "baseline": baseline,
            "candidate": current,
            "saved_s": baseline - current,
            "saved_pct": 100 * (baseline - current) / baseline,
        }
    return changes


def _summarize(directory, artifacts):
    blocks = _blocks()
    observations = {
        mode: [_read(directory, block.file_name(mode)) for block in blocks]
        for mode in ("hot", "fresh")
    }
    for rows in observations.values():
        previous = None
        for row, block in zip(rows, blocks, strict=True):
            if (
                row["block"] != asdict(block)
                or row["artifact_sha256"] != artifacts[block.version]
                or tuple(sample["seed"] for sample in row["samples"]) != SEEDS
            ):
                raise ValueError(f"Unexpected evidence for sample block {block.number}")
            if previous is not None:
                same_version = previous["block"]["version"] == block.version
                same_activation = previous["activation_id"] == row["activation_id"]
                if same_version != same_activation:
                    raise ValueError(f"Incorrect activation reuse in sample block {block.number}")
            previous = row

    reference = {
        sample["seed"]: sample["frames_sha256"] for sample in observations["hot"][0]["samples"]
    }
    pairs = {}
    for offset in range(0, len(blocks), 4):
        arm_results = {}
        exact_pixels = True
        for mode, rows in observations.items():
            first_a, first_b, second_b, second_a = rows[offset : offset + 4]
            exact_pixels &= all(
                sample["frames_sha256"] == reference[sample["seed"]]
                for row in (first_a, first_b, second_b, second_a)
                for sample in row["samples"]
            )
            arm_results[mode] = {
                "AB": _latency_change(first_a, first_b),
                "BA": _latency_change(second_a, second_b),
                "window_s": sum(row["block_s"] for row in (first_a, first_b, second_b, second_a)),
            }
        pairs[blocks[offset].pair] = {
            **arm_results,
            "exact_rgb8": exact_pixels,
            "window_saved_s": arm_results["fresh"]["window_s"] - arm_results["hot"]["window_s"],
        }

    def changes(pair, metric):
        return [
            pair[mode][order][metric]["saved_pct"]
            for mode in ("hot", "fresh")
            for order in ("AB", "BA")
        ]

    control = {metric: max(map(abs, changes(pairs["GH"], metric))) for metric in METRICS}
    for name, pair in pairs.items():
        if name != "GH":
            pair["improvement_exceeds_control_in_both_orders_and_modes"] = {
                metric: pair["exact_rgb8"]
                and pairs["GH"]["exact_rgb8"]
                and min(changes(pair, metric)) > control[metric]
                for metric in METRICS
            }

    launches = {name: _read(directory, f"{name}-completed") for name in _groups()}
    hot_s = launches["hot"]["elapsed_s"]
    fresh_s = sum(row["elapsed_s"] for name, row in launches.items() if name != "hot")
    return {
        "hot_s": hot_s,
        "fresh_s": fresh_s,
        "saved_s": fresh_s - hot_s,
        "saved_pct": 100 * (fresh_s - hot_s) / fresh_s,
        "gpu_idle_wait_s": sum(row["idle_wait_s"] for row in launches.values()),
        "exact_rgb8": all(pair["exact_rgb8"] for pair in pairs.values()),
        "same_artifact_max_abs_change_pct": control,
        "pairs": pairs,
    }


def _run_parent(args):
    revision = pilot._validate_inputs(args)
    artifacts = {version: candidate_digest(spec[0]) for version, spec in LADDER.items()}
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            args.devices,
            "--query-gpu=index,name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()
    plan = {
        "omni_revision": revision,
        "checkpoint_id": args.checkpoint_id,
        "devices": devices,
        "packages": {
            package: metadata.version(package)
            for package in ("vllm", "torch", "diffusers", "transformers", "triton")
        },
        "versions": {
            version: {"description": spec[1], "sha256": artifacts[version]}
            for version, spec in LADDER.items()
        },
        "compiler": "Dynamo disabled, native CUDA graph enabled",
        "ulysses_degree": 2,
        "workload": pilot.WORKLOAD,
        "prompt": pilot.PROMPT,
        "fps": pilot.FPS,
        "seeds": list(SEEDS),
        "warmups_per_block": 1,
        "schedule": [asdict(block) for block in _blocks()],
    }
    if args.resume:
        if plan != _read(args.output, "plan"):
            raise ValueError("The current environment and artifacts differ from the recorded plan")
    else:
        args.output.mkdir(parents=True)
        pilot._record(args.output, "plan", plan)
    logs = args.output / "logs"
    logs.mkdir(exist_ok=True)
    env = pilot._child_env(args)
    env.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="2")
    for name, blocks in _groups().items():
        if (args.output / f"{name}-completed.json").is_file():
            continue
        log = logs / f"{name}.log"
        if log.exists():
            raise RuntimeError(
                f"{name} previously started without finishing. Preserve and inspect {log}"
            )
        idle_started = time.perf_counter()
        pilot._idle_gpus(args.devices)
        idle_wait_s = time.perf_counter() - idle_started
        mode = "hot" if name == "hot" else "fresh"
        env["TRITON_CACHE_DIR"] = str(args.output.resolve() / "triton-cache" / mode)
        started = time.perf_counter()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--child",
            name,
            "--submitted-at",
            str(started),
        ]
        print(
            f"Starting {name} on sample blocks {blocks[0].number}–{blocks[-1].number}", flush=True
        )
        with log.open("x", encoding="utf-8") as output:
            process = subprocess.Popen(
                cmd, env=env, start_new_session=True, stdout=output, stderr=subprocess.STDOUT
            )
            try:
                if process.wait(timeout=900):
                    raise RuntimeError(f"{name} exited with status {process.returncode}. See {log}")
            finally:
                pilot._stop_process_group(process)
        pilot._record(
            args.output,
            f"{name}-completed",
            {"elapsed_s": time.perf_counter() - started, "idle_wait_s": idle_wait_s},
        )
    if not (args.output / "summary.json").is_file():
        pilot._record(args.output, "summary", _summarize(args.output, artifacts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pilot._add_common_args(parser)
    parser.add_argument(
        "--checkpoint-id", required=True, help="Frozen checkpoint revision or weight digest"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue between completed engine launches"
    )
    parser.add_argument("--child", choices=_groups(), help=argparse.SUPPRESS)
    parser.add_argument("--submitted-at", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        asyncio.run(_run_group(args))
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()
