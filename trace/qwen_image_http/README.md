# Qwen-Image 2.1 Turbo · Ascend HTTP baseline

Open this case in the [Case Trace Dashboard](../README.md). Its [recorded snapshot](case_trace.json)
is a filtered timing example from one 910B2. It has one control, no candidate,
no optimization verdict and no learning eligibility. The [offline three-round
journey](../qwen_image/case.json) has a different input, engine revision and evaluator.

## Inspect the included snapshot

From the checkout root, export to an unused directory and open `index.html`.

```bash
python -m tools.evidence.trace_view --output runs/qwen-http-example
```

Select **Qwen-Image 2.1 Turbo · HTTP baseline**. Task Profile shows the full CLI
invocation. In Request details choose the performance phase to exclude warmups
and the independent accuracy call. Review shows the control and its metrics.

![Single-device Task Profile from the measured baseline](../../docs/assets/qwen-image-http-910b2.png)

## What ran

The [built-in task](../../src/inferrsi/benchmark/tasks/vllm-omni-qwen-image-npu/task.json)
ran at InferRSI revision `ed4e1753ed4d23c2971449e57b3bd51027f006ea` with the
[pinned engine](https://github.com/Bounty-hunter/vllm-omni/tree/7b509700456d6e58bd5bebd61dd150de287458ba/tests/e2e/accuracy/qwen_image_21).
The CLI verified all 14 model assets. A fresh checkout served BF16, eager, 1024 × 1024,
eight native steps and concurrency one. The accuracy test started a separate
server and compared its seed-42 RGBA output to a fresh Diffusers reference.
The checkpoint ran in a private Python 3.12 environment on CANN 9.1.0. The
[documented container](../../tests/e2e/qwen_http/Dockerfile) was unavailable.
The source tarball and four dependency wheels matched its pinned checksums.
Other runtime versions are in `extensions.versions`.

| Observation | One recorded invocation |
|---|---|
| CLI wall time | 448.149 s, including 66.981 s of checkpoint verification |
| Performance CI | 201.457 s, including 76.077 s waiting for readiness, 85.471 s in the warmup client and 34.207 s in the measured client |
| HTTP requests | Two warmups and six measured requests completed. Median 5.415 s, mean 5.419 s |
| Accuracy CI | 174.757 s, including 76.065 s waiting for readiness and 55.542 s in the Diffusers reference |
| Image comparison | SSIM 0.997652 and PSNR 49.461 dB. The frozen minima are 0.99 and 40 dB |

These intervals are nested. The HTTP clock includes receiving and parsing the JSON response.
The first warmup took 78.317 s and is outside the reported median. The benchmark
uses the mean of the two middle samples. Request details use nearest-rank P50. A local CPython
`sys.monitoring` observer recorded client start times and durations from the original
request return values and measured parent calls on the same host monotonic clock.
This diagnostic can add overhead. Both server logs contained a multiprocessing
connection error after application shutdown. The CLI returned zero, the two pytest
cases passed and the original assessor replayed the receipt and ten bound files.
The four earlier setup failures are separate from the successful invocation in
`extensions.prior_setup_runs`. Raw receipts, logs, images and machine paths stay private.
The published snapshot cannot independently certify the run.

## Import another baseline

Follow the [engineering benchmark guide](../../docs/benchmarks/engineering-benchmarks.md)
to prepare a pinned engine, checkpoint and a single allocated device. Use fresh
output directories.

```bash
python -B -m inferrsi benchmarks run vllm-omni-qwen-image-npu \
  --repo "$QWEN_REPO" --model "$QWEN_MODEL" --output-dir "$PRIVATE_RUN/ci"
python -m tools.evidence.trace_view --qwen-http "$PRIVATE_RUN/ci" \
  --output "$PRIVATE_RUN/review"
```

This replaces the included example in the exported catalog only. The importer
replays the built-in baseline assessor. A bare baseline does not record a full
clock. To include one, add `--qwen-http-profile "$PRIVATE_RUN/profile.json"`
to the export. Supply a [measured profile](../README.md#inspect-task-time) with
`task_id` equal to `vllm-omni-qwen-image-npu-v1` and `receipt_sha256` equal to
the digest of that run's `ci/receipt.json`. Only use reviewed labels.
Caller-supplied timing remains diagnostic. A digest binds the chosen receipt
and does not authenticate the clock or establish an optimization benefit.
