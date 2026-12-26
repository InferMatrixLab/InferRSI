# MiniMax-H3 T2VA HTTP generation on four devices

Optimize vLLM-Omni text-to-video-with-audio serving for both scenarios in
`task.json`. Use at most six candidate rounds. Keep the same host, runtime and
ordered four physical devices: Ascend (910B1 preferred) or CUDA, never mixed.
Use the local model root containing `FL2VA/`. The evaluator checks all 81 model
assets against `model-assets.json` and applies your patch to a fresh checkout of
the pinned engine revision.

## Measurement

On Ascend, the task sets `HCCL_DETERMINISTIC=true` for every server, including
quality repeats and independent retests. The reference records this setting in
`serve_env` and the workload fingerprint. Regenerate older Ascend references;
changing the reduction order can change both video and audio for the same seed.
Replay existing sessions with their original frozen task.

The evaluator times `POST /v1/videos/sync` through complete MP4 delivery.
Use one warmup and three timed requests per scenario at 1344×768, seed 1101:

- 8 steps: 8.7 seconds, 209 frames, 24 fps.
- 50 steps: 5 seconds, lossless; omit frame count and fps for server alignment.

Neither median may exceed its **initial** reference. The score is the smaller
of the two reference-to-candidate speedups. Only a nonempty patch beating the
current best can advance. Report both medians and the quality decision. Use
`session final` to independently retest the selected change.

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
