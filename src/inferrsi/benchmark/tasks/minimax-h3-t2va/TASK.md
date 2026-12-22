# MiniMax-H3 T2VA end-to-end serving optimization on vLLM-Omni

Optimize vLLM-Omni on MiniMax-H3 text-to-video-with-audio (T2VA) against a fixed
initial reference. Both scenarios must not regress and the audio/video quality
gate must pass; only a measured improvement advances.

## Fixed inputs and devices

- Engine: upstream vLLM-Omni commit `ddb644a2d157af48fbddad33ca4e112cd8918763`.
  The evaluator clones this commit and applies your cumulative patch.
- Model: `MiniMaxAI/MiniMax-H3` revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`.
  Pass the model root that contains `FL2VA/` (the FL2VA weights). `task.json`
  pins the revision and `model-assets.json` pins all 81 FL2VA files.
- Devices: exactly four devices on one host in one recorded order: four Ascend
  NPUs (910B1 preferred) or four CUDA GPUs. Do not mix backends or change the
  ordered physical devices between runs. The reference binds host, runtime,
  device identities and order, workload, model revision and baseline commit;
  changing them requires a new reference.
- Tools: `git`, `curl`, `python3`, `ffprobe`, and `ffmpeg` built with the
  `psnr` and `ssim` filters and the `pcm_f64le` output encoder. A slim ffmpeg
  that can read files but lacks these filters or encoders cannot verify quality.

## Measured workload

Everything is measured by the frozen scripts in this task directory. Do not replace,
edit, or time the workload yourself. The request and scenarios are in `task.json`.

| Scenario | Request | Timed runs |
| --- | --- | --- |
| `8step` | `steps=8`, `duration=8.7`, `num_frames=209`, `fps=24`, 1344×768, 16:9, seed 1101, `flow_shift=12`, `audio_flow_shift=3` | 1 warmup + 3 |
| `50step` | `steps=50`, `duration=5.0`, `quality=lossless`, 1344×768, same prompt and seed; omit `num_frames` and `fps` so the server aligns frames to `17n+5` | 1 warmup + 3 |

Timing is client-side, from request submission to a complete MP4 on disk, using
`POST /v1/videos/sync`. The gating metric is

```
gate_ratio = max_i(e2e_i / reference_i / cap_i)      cap_i = 1.0
speedup = 1 / gate_ratio
```

Each scenario is compared with the fixed initial reference and must not regress;
a scenario over its cap rejects the candidate with no score. The score is the
smaller speedup across the two scenarios. A measured improvement (`speedup > 1.0`)
is necessary but not sufficient: a nonempty patch must beat the current best.
Report both scenario medians and the quality decision for each round.

## Quality

The gate runs each scenario twice and compares it with the retained reference
video and decoded audio. `strict` is the default tier: PSNR ≥ 40 dB, SSIM ≥ 0.99,
repeat determinism, and decoded PCM equality with the reference audio. `parity`
uses PSNR ≥ 30 dB and SSIM ≥ 0.90; determinism and decoded PCM equality still
apply. Any failed check rejects the candidate regardless of speed.

## What you may change

- vLLM-Omni MiniMax-H3 code and kernels under `vllm_omni/`.
- The deployment recipe only through the repository-root `.h3-serve.json`,
  with keys listed in `serve_overridable` of `task.json`. Card topology keys
  are not overridable and are rejected.
- A submission is a cumulative Git patch relative to the pinned baseline commit,
  stored as one Python string literal in `candidate.py`. The evaluator applies it
  to a clean checkout of that commit; only `vllm_omni/` files and the optional
  `.h3-serve.json` (added, changed or deleted) may appear. No symlinks, submodules
  or compiled binaries.

## What you must not do

- No sparsity, step reduction, quantization, lower-precision accumulation, or
  dropped audio/video streams.
- No change to the measurement scripts, the request payload, or the reference
  numbers; do not special-case inputs, replay outputs, or move work outside the
  timing boundary.
- Do not report a number you did not produce in this session, and do not average
  across machines or device sets.

You may borrow mechanisms from other multimodal serving stacks; record the source
and revision, and treat an unmeasured idea as a hypothesis.

## Key entry points

The documented session uses `session=/work/result/session` and
`engine=/work/engine`; set both for another layout. `candidate.py` starts as the
empty baseline patch.

```bash
ir=(python3 -B -m inferrsi)
session=/work/result/session
engine=/work/engine

# Package the cumulative change, including a deleted .h3-serve.json.
git -C "$engine" add -A -- vllm_omni
if [ -e "$engine/.h3-serve.json" ] || \
   git -C "$engine" ls-files --error-unmatch -- .h3-serve.json >/dev/null 2>&1; then
    git -C "$engine" add -A -- .h3-serve.json
fi
git -C "$engine" diff --cached --no-renames HEAD -- vllm_omni .h3-serve.json \
    > "$session/engine.patch"
python3 -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' \
    < "$session/engine.patch" > "$session/work/candidate.py"

hypothesis='describe the mechanism this round tests'
strategy='describe the change'
"${ir[@]}" session round --session "$session" \
    --candidate "$session/work/candidate.py" \
    --hypothesis "$hypothesis" --strategy "$strategy"
"${ir[@]}" session final --session "$session"
```

`benchmark.py` exits 0 for a completed candidate, 2 for a rejected candidate
(failed gate, quality or patch), and 1 for infrastructure or reference failures.
The full baseline, read-only reference, `--shell`, diagnosis and standalone
retest walkthrough is in `docs/benchmarks/minimax-h3-t2va-benchmark.md`; the
rules and entry points here are the frozen task contract.
