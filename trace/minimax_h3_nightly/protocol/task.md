# MiniMax-H3 T2VA — nightly end-to-end optimization

You are optimizing **vLLM-Omni** on MiniMax-H3 text-to-video-with-audio (T2VA), four GPUs,
against a frozen baseline built from `vllm-omni` main. Your changes must make the measured
latency lower without breaking output fidelity.

## Measured workload

Everything is measured by the frozen scripts in this protocol directory. Do not replace them,
edit them, or time the workload yourself.

| Scenario | Request | Timed runs |
| --- | --- | --- |
| `8step` | `steps=8`, `duration=8.7`, `num_frames=209`, `fps=24`, 1344×768, 16:9, seed 1101, `flow_shift=12`, `audio_flow_shift=3` | 1 warmup + 3 |
| `50step` | `steps=50`, `duration=5.0`, `quality=lossless`, 1344×768, same prompt and seed | 1 warmup + 3 |

Timing is client-side, from request submission to a complete MP4 on disk, using
`POST /v1/videos/sync`. The gating metric is

```
gate_ratio = max_i(e2e_i / reference_i / cap_i)
```

so a gain that only helps one scenario does not count. A scenario that crosses its cap is a
rejection with no score: the result says `candidate_failure` and names the crossing
scenarios, and the harness records a FAIL. Do not trade a gain in one scenario for a
regression in another; no joint improvement can offset it. Both raw numbers appear in the
result JSON; quote them in every round summary.

## What you may change

- vLLM-Omni MiniMax-H3 code and kernels: attention, normalization, copy/communication,
  GEMM selection, VAE decode, cache policy.
- The deployment recipe, but only through the widest allowed surface: a `.h3-serve.json`
  file at the candidate root may override only the keys listed under `serve_overridable`
  in `workload.json`. Anything else is rejected by the measurement script.
- Changes must stay scoped to MiniMax-H3. A shared helper may change only if every
  consumer keeps its contract; say which consumers you checked.

## What you must not do

- No sparsity, step reduction, quantization, lower-precision accumulation, or dropped
  audio/video streams.
- No change to the measurement scripts, the request payload, or the reference numbers.
- Do not report a number you did not produce in this session, and do not average across
  machines or GPU sets.

## Fidelity

`quality.py` runs every scenario in `workload.json` twice and compares each against its
retained reference video. The active tier is declared in `quality-policy.json`:

| Tier | PSNR | SSIM | Determinism |
| --- | --- | --- | --- |
| `strict` | ≥ 40 dB | ≥ 0.99 | required (PSNR = inf between repeats) |
| `parity` | ≥ 30 dB | ≥ 0.90 | required |

A failed quality check in any scenario rejects the candidate regardless of speed. A layout
change alone is expected to land near 31 dB, which passes `parity` and fails `strict` —
that is signal about the tier, not about your change being wrong.

## Target

- Night one: at least **5 %** below the frozen baseline.
- Every following night: the operator passes a threshold relative to the incumbent. The
  goal is continuous growth, so a candidate that merely matches the incumbent is not enough.
- A regression is a failed candidate, not a free retry.

## Borrowing from other frameworks

You may read other multimodal serving stacks (for example SGLang-Omni, Diffusers, or their
media pipelines) for mechanisms. Record what you borrowed, from which revision, and why it
transplants; an idea from another framework is a hypothesis until it is measured here.

## Evidence per round

State: what you changed, the mechanism you expect to matter, the measured `gate_ratio`, both
scenario timings, the quality result, and what you would check next. Preserve failed and
regressed attempts; they are evidence that a direction is exhausted.
