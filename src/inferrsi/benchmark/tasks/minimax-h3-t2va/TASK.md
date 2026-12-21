# MiniMax-H3 T2VA end-to-end serving optimization on vLLM-Omni

Optimize **vLLM-Omni** on MiniMax-H3 text-to-video-with-audio (T2VA) against a frozen
baseline reference. Your changes must lower the measured end-to-end latency without
breaking output fidelity.

The task hardware is not fixed: run it on the vLLM-Omni environment (CUDA GPU or Ascend
NPU) supplied with `--repo` and `--model`. The reference records the host, device
identities, model revision and baseline commit it was measured on, and a candidate is
refused when any of those differ.

## Measured workload

Everything is measured by the frozen scripts in this task directory. Do not replace them,
edit them, or time the workload yourself. The request and scenario list are in `task.json`.

| Scenario | Request | Timed runs |
| --- | --- | --- |
| `8step` | `steps=8`, `duration=8.7`, `num_frames=209`, `fps=24`, 1344×768, 16:9, seed 1101, `flow_shift=12`, `audio_flow_shift=3` | 1 warmup + 3 |
| `50step` | `steps=50`, `duration=5.0`, `quality=lossless`, 1344×768, same prompt and seed | 1 warmup + 3 |

Timing is client-side, from request submission to a complete MP4 on disk, using
`POST /v1/videos/sync`. The gating metric is

```
gate_ratio = max_i(e2e_i / reference_i / cap_i)      minimize
```

with the frozen cap `cap_i = 1.0`: the reference itself is the weakest allowed limit.
So any scenario slower than the reference is rejected with no score (`candidate_failure`,
`reason: cap_exceeded_...`), and the score is `speedup = 1 / gate_ratio`. Both raw numbers
appear in the result JSON; quote them in every round summary.

## What you may change

- vLLM-Omni MiniMax-H3 code and kernels under `vllm_omni/`: attention, normalization,
  copy/communication, GEMM selection, VAE decode, cache policy.
- The deployment recipe, but only through the allowed surface: a `.h3-serve.json` file at
  the repository root may override only the keys listed under `serve_overridable` in
  `task.json`. Anything else is rejected.

A submission is a cumulative Git patch relative to the pinned baseline revision recorded
in the reference, stored as one Python string literal in `candidate.py`. The evaluator
reads it as data and applies it to a clean checkout of that revision; only `vllm_omni/`
files and the optional `.h3-serve.json` may appear in the patch. No symlinks, submodules
or compiled binaries.

## What you must not do

- No sparsity, step reduction, quantization, lower-precision accumulation, or dropped
  audio/video streams.
- No change to the measurement scripts, the request payload, or the reference numbers.
- Do not report a number you did not produce in this session, and do not average across
  machines or device sets.

## Fidelity

The quality gate runs every scenario twice and compares the first run against its
retained reference video. The active tier is declared in `task.json` (`strict` by default):

| Tier | PSNR | SSIM | Determinism |
| --- | --- | --- | --- |
| `strict` | ≥ 40 dB | ≥ 0.99 | required (PSNR = inf between repeats) |
| `parity` | ≥ 30 dB | ≥ 0.90 | required |

A failed quality check in any scenario rejects the candidate regardless of speed. A layout
change alone is expected to land near 31 dB, which passes `parity` and fails `strict` —
that is signal about the tier, not about your change being wrong.

## Run

For a complete optimization benchmark in the current Agent conversation, start a session
with the prepared reference directory (see below):

```bash
inferrsi session start benchmark minimax-h3-t2va \
  --session <session-dir> \
  --rounds 6 --max-minutes 180 --evaluation-timeout-seconds 1200 \
  --condition current-agent-with-rsi \
  --evaluation-args '--repo <vllm-omni-checkout> --model <MiniMax-H3-dir> --reference <reference-dir>'
```

The command returns the frozen task, an editable `work/candidate.py` that starts as the
empty baseline patch, and the remaining budget. Each round submits a cumulative patch:

```bash
git -C <writable-vllm-omni> add -A -- vllm_omni
[ -f <writable-vllm-omni>/.h3-serve.json ] && git -C <writable-vllm-omni> add -A -- .h3-serve.json
git -C <writable-vllm-omni> diff --cached --no-renames HEAD > engine.patch
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' < engine.patch \
    > <session-dir>/work/candidate.py
inferrsi session round --session <session-dir> --candidate <session-dir>/work/candidate.py \
  --hypothesis "<hypothesis>" --strategy "<strategy>"
```

`benchmark.py` exit codes are 0 for a completed candidate, 2 for a rejected candidate
(failed gate or invalid patch) and 1 for infrastructure or reference failures.

## Reference directory

The reference is produced on the target machine from a clean vLLM-Omni checkout at the
baseline commit, with the model snapshot and ffmpeg/ffprobe available:

```bash
inferrsi benchmarks run minimax-h3-t2va \
  --repo <clean-vllm-omni-checkout> --model <MiniMax-H3-dir> \
  --output-dir <new-reference-dir>
```

That writes `reference.json` (scenario timings, provenance, pinned baseline commit and
retained video paths) and `reference/<scenario>_run1.mp4` into the new directory. Pass
that directory as `--reference`. Measuring it requires real devices; a reference must be
produced on the same host, device lease and model revision as the candidate measurements.

## Borrowing from other frameworks

You may read other multimodal serving stacks (for example SGLang-Omni, Diffusers, or their
media pipelines) for mechanisms. Record what you borrowed, from which revision, and why it
transplants; an idea from another framework is a hypothesis until it is measured here.

## Evidence per round

State: what you changed, the mechanism you expect to matter, the measured `gate_ratio`,
both scenario timings, the quality result, and what you would check next. Preserve failed
and regressed attempts; they are evidence that a direction is exhausted.
