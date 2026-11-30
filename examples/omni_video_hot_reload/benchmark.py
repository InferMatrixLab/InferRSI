"""Run a six-attempt, two-GPU hot-update experiment against one Omni checkout."""

import argparse
import asyncio
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import uuid
from importlib import metadata
from pathlib import Path

CANDIDATES = ("B", "C", "D")
WORKLOAD = {
    "width": 832,
    "height": 480,
    "num_frames": 33,
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
    "seed": 42,
}
PROMPT = "A red fox walks across fresh snow as pine branches sway gently in the wind."
FPS = 16
REPEATS = 3


def _record(directory, name, value):
    path = directory / f"{name}.json"
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, allow_nan=False, indent=2)
        out.write("\n")
    print(name, json.dumps(value, allow_nan=False), flush=True)


def _probe(engine, *, report_dit=False):
    (rows,) = engine.collective_rpc("pilot_probe", timeout=30, args=(report_dit,))
    if len(rows) != 2 or {row["rank"] for row in rows} != {0, 1}:
        raise RuntimeError(f"Expected a receipt from each of the two workers, got {rows!r}")
    return sorted(rows, key=lambda row: row["rank"])


def _validate_binding(rows, original, activation_id, digest):
    for row, boot in zip(rows, original, strict=True):
        if (row["rank"], row["instance"], row["weights"]) != (
            boot["rank"],
            boot["instance"],
            boot["weights"],
        ):
            raise RuntimeError("Worker or weight layout changed during the trial")
        if row["activation_id"] != activation_id or row["artifact_sha256"] != digest:
            raise RuntimeError("Worker reported a stale activation or different artifact")


async def _generate(engine, output, *, seed=WORKLOAD["seed"]):
    import numpy as np
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    request = OmniDiffusionRequest(
        prompt={"prompt": PROMPT, "negative_prompt": ""},
        sampling_params=OmniDiffusionSamplingParams(
            **(WORKLOAD | {"seed": seed}),
            fps=FPS,
            output_type="np",
            extra_args={"sample_solver": "unipc"},
        ),
        request_id=uuid.uuid4().hex,
    )
    start = time.perf_counter()
    final = None
    async for batch in engine.step_streaming(request):
        if len(batch) == 1 and batch[0].finished:
            final = batch[0]
    inference_s = time.perf_counter() - start
    if final is None or not final.images:
        raise RuntimeError("The video request did not return frames")
    frames = np.asarray(final.images[0]) if len(final.images) == 1 else np.stack(final.images)
    if frames.ndim == 5 and frames.shape[0] == 1:
        frames = frames[0]
    expected_shape = (WORKLOAD["num_frames"], WORKLOAD["height"], WORKLOAD["width"], 3)
    if frames.shape != expected_shape:
        raise ValueError(f"Expected {expected_shape} video frames, received {frames.shape}")
    if frames.dtype != np.uint8:
        if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
            raise ValueError("Video frames are outside the expected finite [0, 1] range")
        frames = np.rint(frames * 255).astype(np.uint8)
    data = frames.tobytes()
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WORKLOAD['width']}x{WORKLOAD['height']}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-threads",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        input=data,
        check=True,
    )
    result = {
        "inference_s": inference_s,
        "e2e_s": time.perf_counter() - start,
        "frames_sha256": hashlib.sha256(data).hexdigest(),
    }
    stage_times = getattr(final, "stage_durations", None)
    if isinstance(stage_times, dict):
        result["stage_durations"] = stage_times
    return result


def _make_engine(model, *, eager=False):
    import torch
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    config = OmniDiffusionConfig(
        model=str(model),
        model_class_name="WanDMDPipeline",
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
        dtype=torch.bfloat16,
        worker_extension_cls="worker.WanHotReload",
        enforce_eager=eager,
        diffusion_use_graph=not eager,
    )
    return DiffusionEngine.make_engine(config)


async def _run_child(args):
    from variants import candidate_digest

    started = time.perf_counter()
    engine = _make_engine(args.model, eager=args.eager)
    startup_s = time.perf_counter() - args.submitted_at
    runtime = {
        "engine_start_s": time.perf_counter() - started,
        "startup_s": startup_s,
        "packages": {
            package: metadata.version(package)
            for package in ("vllm", "torch", "diffusers", "transformers", "triton")
        },
    }
    _record(args.output, f"{args.mode}-startup", runtime)
    try:
        boot = _probe(engine)
        previous = None
        variants = ("A", *CANDIDATES[: args.pairs]) if args.mode == "hot" else (args.mode,)
        for variant in variants:
            mode = "baseline" if variant == "A" else ("hot" if args.mode == "hot" else "fresh")
            label = f"{mode}-{variant}"
            trial_start = time.perf_counter() if mode == "hot" else args.submitted_at
            activation_id, digest, apply_s = None, None, 0.0
            if variant != "A":
                activation_id = uuid.uuid4().hex
                digest = candidate_digest(variant)
                _record(args.output, f"{label}-admission", {"activation_id": activation_id})
                apply_start = time.perf_counter()
                engine.collective_rpc(
                    "pilot_activate", timeout=60, args=(variant, digest, activation_id, previous)
                )
                activated = _probe(engine)
                apply_s = time.perf_counter() - apply_start
                if len(activated) != 2:
                    raise RuntimeError("Missing activation acknowledgement")
                _validate_binding(
                    sorted(activated, key=lambda row: row["rank"]), boot, activation_id, digest
                )
                if any(row["graph"] and row["graph"]["graphs"] for row in activated):
                    raise RuntimeError("An old graph survived activation")
                previous = activation_id

            warmup = await _generate(engine, args.output / f"{label}-warmup.mp4")
            setup_s = time.perf_counter() - trial_start
            before = _probe(engine)
            _validate_binding(before, boot, activation_id, digest)
            if variant != "A" and any(row["launches"] <= 0 for row in before):
                raise RuntimeError("At least one rank missed the replacement kernel")
            if not args.eager and any(
                not row["graph_enabled"] or row["graph"]["graphs"] <= 0 for row in before
            ):
                raise RuntimeError("The warmup did not produce live graphs on both ranks")
            samples = []
            for sample_id in range(REPEATS):
                sample = await _generate(engine, args.output / f"{label}-{sample_id + 1}.mp4")
                sample["elapsed_since_submit_s"] = time.perf_counter() - trial_start
                samples.append(sample)
            after = _probe(engine)
            _validate_binding(after, boot, activation_id, digest)
            if not args.eager and any(
                a["graph"]["replays"] <= b["graph"]["replays"]
                or a["graph"]["eager_calls"] != b["graph"]["eager_calls"]
                for a, b in zip(after, before, strict=True)
            ):
                raise RuntimeError("The measured requests did not replay the expected graphs")
            _record(
                args.output,
                label,
                {
                    "variant": variant,
                    "mode": mode,
                    "activation_id": activation_id,
                    "artifact_sha256": digest,
                    "startup_s": startup_s if mode != "hot" else 0.0,
                    "apply_s": apply_s,
                    "warmup": warmup,
                    "setup_s": setup_s,
                    "samples": samples,
                    "workers_before": before,
                    "workers_after": after,
                },
            )
    finally:
        engine.close()


def _idle_gpus(devices):
    end = time.monotonic() + 30
    while True:
        usage = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                devices,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        if len(usage.splitlines()) == 2 and all(int(row) <= 64 for row in usage.splitlines()):
            return
        if time.monotonic() >= end:
            raise RuntimeError("The selected GPUs did not become idle")
        time.sleep(1)


def _stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def _summarize(directory, candidates=CANDIDATES):
    def read(label):
        return json.loads((directory / f"{label}.json").read_text(encoding="utf-8"))

    def median(rows):
        return statistics.median(sample["e2e_s"] for sample in rows["samples"])

    baseline = read("baseline-A")
    baseline_sha = {sample["frames_sha256"] for sample in baseline["samples"]}
    pairs = []
    for variant in candidates:
        hot, fresh = read(f"hot-{variant}"), read(f"fresh-{variant}")
        if hot["artifact_sha256"] != fresh["artifact_sha256"]:
            raise ValueError("Comparison mixed different candidate artifacts")
        same_pixels = {sample["frames_sha256"] for row in (hot, fresh) for sample in row["samples"]}
        pairs.append(
            {
                "variant": variant,
                "hot_setup_s": hot["setup_s"],
                "fresh_setup_s": fresh["setup_s"],
                "setup_saved_s": fresh["setup_s"] - hot["setup_s"],
                "hot_first_result_s": hot["samples"][0]["elapsed_since_submit_s"],
                "fresh_first_result_s": fresh["samples"][0]["elapsed_since_submit_s"],
                "hot_e2e_median_s": median(hot),
                "fresh_e2e_median_s": median(fresh),
                "exact_candidate_parity": len(same_pixels) == 1,
                "exact_baseline_parity": len(same_pixels) == 1 and same_pixels == baseline_sha,
            }
        )
    return {
        "baseline_e2e_median_s": median(baseline),
        "baseline_startup_s": baseline["startup_s"],
        "median_setup_saved_s": statistics.median(row["setup_saved_s"] for row in pairs),
        "pairs": pairs,
    }


def _validate_inputs(args):
    if not args.model.is_dir():
        raise ValueError("Prepare a local FastWan2.2 TI2V 5B checkpoint before running")
    actual = subprocess.check_output(
        ["git", "-C", args.omni_repo, "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", args.omni_repo, "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if actual != args.revision or dirty:
        raise ValueError("Use a clean checkout at the frozen vLLM-Omni revision")
    devices = args.devices.split(",")
    if (
        len(devices) != 2
        or len(set(devices)) != 2
        or not all(device.isdigit() for device in devices)
    ):
        raise ValueError("--devices must name two distinct nvidia-smi indices")
    return actual


def _child_env(args):
    env = os.environ.copy()
    path = [str(args.omni_repo.resolve()), str(Path(__file__).resolve().parent)]
    env["PYTHONPATH"] = os.pathsep.join([*path, *filter(None, [env.get("PYTHONPATH")])])
    env.update(
        CUDA_VISIBLE_DEVICES=args.devices,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TORCH_COMPILE_DISABLE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return env


def _add_common_args(parser):
    parser.add_argument("--omni-repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _add_common_args(parser)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--pairs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--mode", choices=("hot", *CANDIDATES), help=argparse.SUPPRESS)
    parser.add_argument("--submitted-at", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode is not None:
        asyncio.run(_run_child(args))
        return

    actual = _validate_inputs(args)
    args.output.mkdir(parents=True)
    _record(
        args.output,
        "plan",
        {
            "omni_revision": actual,
            "model": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
            "compiler": "Dynamo disabled",
            "diffusion_graph": not args.eager,
            "ulysses_degree": 2,
            "fps": FPS,
            "prompt": PROMPT,
            "workload": WORKLOAD,
            "warmup_requests": 1,
            "measured_requests": REPEATS,
            "candidate_limit": 2 * args.pairs,
            "parity": "Exact SHA-256 equality of raw RGB8 frames",
        },
    )
    env = _child_env(args)
    candidates = CANDIDATES[: args.pairs]
    for mode in ("hot", *candidates):
        _idle_gpus(args.devices)
        cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--mode", mode]
        cmd += ["--submitted-at", str(time.perf_counter())]
        process = subprocess.Popen(cmd, env=env, start_new_session=True)
        try:
            if process.wait(timeout=900):
                raise RuntimeError(f"{mode} process exited with status {process.returncode}")
        finally:
            _stop_process_group(process)
    _idle_gpus(args.devices)
    _record(args.output, "summary", _summarize(args.output, candidates))


if __name__ == "__main__":
    main()
