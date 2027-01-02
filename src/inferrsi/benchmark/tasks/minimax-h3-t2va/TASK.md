# MiniMax-H3 T2VA HTTP generation on four devices

Optimize vLLM-Omni text-to-video-with-audio serving for both scenarios in
`task.json`. Use at most six candidate rounds. Keep the same host, runtime and
ordered four physical devices: Ascend (910B1 preferred) or CUDA, never mixed.
Use the local model root containing `FL2VA/`. The evaluator checks all 81 model
assets against `model-assets.json` and applies your patch to a fresh checkout of
the pinned vLLM-Omni v0.34.0 revision.

Live service startup requires Linux procfs so the evaluator can attribute the
loopback listener to the launched process group. Offline assessment of retained
results does not require a service.

## Measurement

Every Ascend launch sets `HCCL_DETERMINISTIC=true` for stable reduction order
and `MINDIE_SD_FA_TYPE=ascend_laser_attention` for attention selection. The
import probe and server receive these values even when the caller supplies
empty or conflicting values. The caller and CUDA launches retain their
original settings. The reference records both settings in `serve_env` and
the workload fingerprint. These describe launch policy. Actual kernel
dispatch also depends on input metadata.

Generate a fresh v2 reference in a new directory when upgrading to this
Ascend task. An incompatible reference stops evaluation before any workload
and leaves the candidate unscored. Keep earlier sessions with their original
runtime, frozen task files and reference. Do not infer or backfill a missing
selector or rescore past runs. Existing CUDA v2 references remain compatible.

The evaluator times `POST /v1/videos/sync` through complete MP4 delivery.
Use one warmup and three timed requests per scenario at 1344×768, seed 1101:

- 8 steps: 8.7 seconds, 209 frames, 24 fps.
- 50 steps: 5 seconds, lossless; omit frame count and fps for server alignment.

Neither median may exceed its **initial** reference. `gate_ratio` is the
worst candidate/reference ratio and only guards against regressions. After
both timing and quality pass, v2 scores nonempty patches by the geometric
mean of the two speedups: `sqrt((ref8 / time8) * (ref50 / time50))`.
Only a patch beating the current best can advance. An empty patch cannot
advance or earn a speedup from noise. Report both medians and quality.

If the operator supplied `--target-speedup` in the frozen evaluation arguments,
a smaller valid improvement may still advance even when `target_met` is false.
Only the independent `session final` establishes whether the selected patch
met the target. Never rescore an older frozen session under v2.

## Quality

All outputs must decode completely and match the reference stream layout and
decoded PCM audio. After the timing gate, a fresh server repeats each scenario
twice. Require deterministic repeats (PSNR = inf) and video fidelity to the
reference: strict (default) PSNR ≥ 40 dB, SSIM ≥ 0.99; parity ≥ 30 dB, ≥ 0.90.
Keep the MP4 files for every request, including warmups and repeats. Offline
assessment uses FFmpeg and ffprobe to verify their digests, layout, decoded
PCM and video metrics against the frozen reference. Missing or inconsistent
evidence is INCONCLUSIVE, not a scored candidate failure.

On invalid output, inspect `request_failures` in the affected timing or quality
scenario. Each entry names the stage (`warmup`, `run` or `quality`), one-based
index, HTTP code and reasons. Complete but nonqualifying timings are diagnostic
only (`raw_samples_s`, `raw_median_s`). `violations` lists latency regressions
only for scenarios with valid outputs, even if another scenario failed.

## Submission

Edit only `vllm_omni/` and optionally `.h3-serve.json` at the repository root
(keys under `serve_overridable` only). Encode the cumulative Git diff from the
pinned commit as one Python string literal in `candidate.py`. See the packaging
commands in `docs/benchmarks/minimax-h3-t2va-benchmark.md`.

Preserve BF16, dense computation, parallel topology, prompts, steps, seeds,
request fields, audio and video. No lower-precision accumulation, quantization,
symlinks, submodules or compiled artifacts. Do not modify the evaluator or
reference, special-case inputs, replay outputs or move work outside the timer.
Keep diagnostic requests separate and report only measured results.
