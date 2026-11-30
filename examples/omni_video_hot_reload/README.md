# Omni video hot-update pilot

This example exercises the resident-worker experiment described in
[InferRSI #651](https://github.com/InferMatrixLab/InferRSI/issues/651) and uses the
candidate order proposed in [#772](https://github.com/InferMatrixLab/InferRSI/issues/772).

Use a clean vLLM-Omni checkout and its matching CUDA environment on two
exclusive GPUs. The workload uses a locally materialized
[FastWan2.2 TI2V 5B FullAttn checkpoint](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers)
and the native Wan DMD registry entry. Record the checkpoint revision or local
weight digests alongside the run. `ffmpeg` with `libx264` must be on `PATH`.

## Adjacent AB/BA comparisons

Run the six Wan DiT changes against a frozen Omni `main` commit. A is the
native implementation. B fuses the self-attention gated residual, C also
fuses the FFN gated residual, D increases the Triton tile size, E changes
the launch grid, F reuses the cross-attention residual buffer, and G
reuses the first FFN projection buffer for GELU. H reactivates the same
G artifact under a new activation ID to measure timing variation between
identical implementations.

```bash
python examples/omni_video_hot_reload/adjacent.py \
  --omni-repo "$OMNI_WORKTREE" \
  --revision "$OMNI_REVISION" \
  --model "$LOCAL_FASTWAN_CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_REVISION" \
  --output "$ADJACENT_OUTPUT" \
  --devices 0,1
```

The sequence is `ABBA, BCCB, CDDC, DEED, EFFE, FGGF, GHHG` in each arm.
Each block has one warmup and two measured seeds. The repeated middle
version keeps its active worker and runs a second sampling block. The hot
arm runs on one engine. The fresh arm makes 21 independent engine starts
and applies the matched artifact on each before workload warmup. Each arm
has its own Triton cache and reuses it across its blocks.

The summary includes run time from process launch through cleanup and
separate time spent waiting for idle devices. For each pair it reports
aggregate sample-window savings as well as DiT, inference and MP4 E2E
latency for AB and BA in each arm. DiT time uses CUDA events around
`predict_noise` and takes the slower rank for each video. Each rank must
exercise every expected replacement operator during graph warmup and
capture. Each measured request must replay that activation's graph on
both ranks. Both seeds must have exact RGB8 parity with A.

The identical-artifact G/H comparison gives an empirical noise reference
for this run. A change must improve both directions in both arms and pass
pixel parity to exceed that reference. The summary retains every observed
delta. `--resume` can continue between completed engine launches when the
plan still matches. If a process exits mid-launch, its logs and any finished
blocks remain available for inspection.

## Original tile-size pilot

Run from the InferRSI checkout with the vLLM-Omni Python environment active.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2 \
python examples/omni_video_hot_reload/benchmark.py \
  --omni-repo "$OMNI_WORKTREE" \
  --revision "$OMNI_REVISION" \
  --model "$LOCAL_FASTWAN_CHECKPOINT" \
  --output "$PILOT_OUTPUT" \
  --devices 0,1
```

Choose device indices before launch and reserve them for the entire run. The
driver checks for idle cards between processes and closes its own engine
process groups. It runs offline at concurrency one. Each process disables
Dynamo so the scope of invalidation is the native Wan denoise graph. The
`--eager` control uses eager execution for the whole run. Use `--pairs 2` to
compare just B and C when the remaining attempt budget fits two pairs. Keep the
Triton cache policy fixed and record whether one arm can reuse another arm's
JIT artifacts.

## Comparison and evidence

First the driver measures A on a clean engine. B, C and D are three tile sizes
for the same fused gated residual, with the same rounding as the upstream
expressions. The driver replaces the two residual expressions in the existing
Wan blocks through an extension RPC. It binds only those blocks, checks both
workers' activation and weight-layout receipts, and replaces the graph runner.
The worker extension checks the original callable under the disabled Dynamo
wrapper and refuses blocks with a registered forward hook.
A warmup with the frozen workload records the replacement kernels. Measured
requests must replay the resulting graphs on both ranks.

The hot sequence applies B, C and D to one resident engine. Each fresh
counterpart starts an independent engine, loads the same local checkpoint, and
applies the same candidate artifact before its workload warmup. Both modes use
the same prompt, seed, shape, denoise steps, encoder, decoder and MP4 encoding.
Each trial has one warmup and three measured requests.

- `setup_s` runs from candidate submission through the complete warmup. Fresh
  setup includes worker startup, weight loading, and native engine startup
  warmup. `apply_s` measures the extension RPC.
- `e2e_s` covers admission, text encoding, denoising, video decoding, output
  transfer and MP4 encoding. The receipt also records pipeline time before
  MP4 encoding.
- `elapsed_since_submit_s` measures the time to the measured video. The summary
  compares the first measured video and the median of the three E2E samples.
- Frame identity uses SHA-256 over raw RGB8 output. Candidate parity compares
  hot with fresh. Baseline parity compares the candidate with A on the same
  frozen input. The summary records both checks.

The output directory contains the frozen plan, one receipt per mode and
candidate, and the paired summary. Keep videos and raw host logs outside the
repository. The paired timing is an offline pilot observation for this one
workload. The example uses a local worker RPC, one active candidate and a
single caller. A future Harness integration needs its own session supervisor,
durable activation and sample bindings, and recovery and cold confirmation
under the campaign's frozen policy.
