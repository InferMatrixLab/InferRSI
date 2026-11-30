# B300 pilot for reusing project references

This experiment supplies a reproducible two-GPU video workload for the
[project comparison RFC](https://github.com/InferMatrixLab/InferRSI/issues/772).
It measures request latency and the time spent on the comparison schedule.

## Frozen workload

| Input | Value |
| --- | --- |
| vLLM-Omni source | [`c3207dbe6`](https://github.com/vllm-project/vllm-omni/commit/c3207dbe6eb0661ace748393c407a5692f9ffd7f) |
| InferRSI comparison schedule | [`5798ec4`](https://github.com/InferMatrixLab/InferRSI/commit/5798ec47650442c3303f16f423d64328bcd1b08d) |
| Accelerator | 2 × NVIDIA B300 SXM6, one service instance at a time |
| Checkpoint | [FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/tree/3e187042a324f6f5fb68fd22110a78725253de8f), BF16 |
| Request | Synchronous Videos API, 832×480, 49 frames, 16 FPS, three distilled steps, concurrency 1 |
| Runtime | Python 3.12, vLLM 0.34.0, PyTorch 2.14.0+cu130, diffusers 0.42.0 |

The checkpoint was staged to local storage before measurement. The source
proposal used the third-party MAGI-2 NVFP4 checkpoint, whose layout needs a
different loader. The pinned native MAGI-2 pipeline requires the official
checkpoint layout and rejects diffusion quantization.

## Six service launches

| Schedule | Launches | Measurement groups |
| --- | --- | --- |
| Sequential | A, B, C | All three seeds once per configuration |
| ABBA | A, B, A | A seed 1, B seeds 1–2, B seed 3, A seeds 2–3 |

A uses dense eager execution with Ulysses degree 2. B enables VAE patch
parallelism on both GPUs with tiling. C enables device-side video postprocessing
with A's other settings. Each launch executes one separate warmup. The ABBA
control uses the order from InferRSI's project step planner and reuses the
service for adjacent B groups. The pilot driver owns the service process groups
and executes both schedules through the same video endpoint.

## Reproduce

Use a prepared vLLM 0.34 CUDA environment with the pinned vLLM-Omni
requirements, `ffmpeg` and `ffprobe`. Stage the checkpoint on local storage
and verify the model files against [model.sha256](model.sha256). Use a new
results directory and select two idle B300 GPU indices.

```bash
export PYTHONPATH="$INFERRSI_CHECKOUT/src"
MODEL_MANIFEST="$INFERRSI_CHECKOUT/evidence/harness-sequential-video-b300-pilot/model.sha256"
(cd "$LOCAL_CHECKPOINT" && sha256sum --check "$MODEL_MANIFEST")
python evidence/harness-sequential-video-b300-pilot/run_pilot.py \
  --omni "$VLLM_OMNI_CHECKOUT" --model "$LOCAL_CHECKPOINT" \
  --model-manifest "$MODEL_MANIFEST" \
  --dependencies "$PYTHON_SITE_PACKAGES" \
  --output "$OUTPUT_DIR" --gpus "$GPU_PAIR"
python evidence/harness-sequential-video-b300-pilot/summarize.py "$OUTPUT_DIR"
```

The runner writes the measured plan, process startup and cleanup times, video
metadata, and results for each seed. It refuses a busy pair and verifies that
its service group exits and both GPUs release memory before moving on.
`--dry-run` prints the schedule without starting a service. Summarization
checks decoded-frame SSIM for corresponding seeds.

Compare the sum of the A and B launch intervals in the sequential schedule with
the three ABBA launch intervals. Both sides generate six measured clips. Report
the preparation time separately and keep the C probe outside that matched
comparison. Request latency is client wall time from POST to complete MP4 body.
Each launch interval also includes readiness, warmup, stream validation and
cleanup. Interpret the result as a pilot for the pinned workload and host.

## Extended comparison

Use `run_chain.py` with the same options as the initial driver and the
engine revision in the extended plan. A is the dense eager two-GPU baseline.
B enables device-side video postprocessing, C enables borrowed frames, D
enables registered shared-memory transport, E enables VAE tiling, F enables
two-GPU VAE patch parallelism, and G selects Torch SDPA. H independently
restarts the configuration with the lowest request median among A through G
whose three matched clips each reach SSIM 0.98 against A.

The sequential schedule retains samples across each adjacent edge. Its first
edge includes both A and B. Every later edge incurs only the new attempt.
The matched ABBA control starts the reference twice and the candidate once
on every edge, keeping adjacent candidate groups on one service. Each side
has three matching measured seeds. Compare A through G separately from the
complete A through H schedule.

The per-launch intervals include readiness, warmup and verified cleanup.
Preparation, device waiting and separate SSIM analysis are outside those
intervals. [Plans](plan/), the [trial index](results/trials.jsonl) and
[summary](results/summary.json) contain the measured inputs and receipts.

## Completed pilot

The six scheduled launches completed on the same device pair and released
both GPU allocations. The original baseline's repeated requests produced
identical decoded frames for the matched seeds. The sequential A/B comparison
spent less time in the service lifecycle with the same measured request count.
The device-side postprocessing configuration completed at all three seeds. An
independent restart of that configuration is a separate qualification step.

The targeted InferRSI comparison, project, service, and staged-evaluation tests
passed. The full-suite run stopped at the existing snapshot test that requires
Git 2.45 or later. This pilot uses the issue's proposed comparison work as its
scope. The RFC owns the default strategy decision.
