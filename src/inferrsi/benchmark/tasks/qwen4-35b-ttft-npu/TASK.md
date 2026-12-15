# Qwen4-35B-A3B 128K Cold-Prefill TTFT on Ascend NPU (vLLM-Ascend)

Optimize single-request (C1) 128K cold-prefill Time-To-First-Token (TTFT) for the real
**Qwen4-35B-A3B W4A8** checkpoint served by **vLLM-Ascend** on Ascend NPU.

The optimization target is an editable **`vllm-ascend` source directory**
(`candidate_kind: "directory"`). Model weights, tokenizer, quantization, hardware profile,
prompt length (~131,072 tokens), and the OpenAI `/v1/chat/completions` SSE contract stay
fixed.

## Model and hardware profiles

Qwen4-35B-A3B is a hybrid 40-layer Mixture-of-Experts architecture combining 30 Gated
DeltaNet (GDN) linear-attention layers, 10 Qwen Sparse Attention (QSA / GBSA) layers,
Position Learning Enhancement (PLE / Engram n-gram table with CPU offload), gated residual
connections, and a 3-token native Multi-Token Prediction (MTP) head.

`task.json` defines structured `hardware_profiles`:

- **`a2` (default):** Ascend A2 series, TP2 x DP1 with expert parallelism (`2` allocated
  NPUs), `Eco-Tech/Qwen4-35B-A3B-w4a8` (Apache-2.0 weights quantized from
  `Qwen/Qwen4-35B-A3B` via Ascend `msModelSlim 26.1.0` commit
  `7889bce00c5f84750a51a21c90756db6b128d716`; pinned ModelScope revision
  `2b3c63170839dd188025a5aaf96d73336fde2e49`, asset manifest in `model-assets.json`),
  upstream reference container tags `quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0`
  and `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` (campaigns should pin an immutable image
  digest and baseline `vllm-ascend` commit SHA in their acceptance issue), and official A2
  environment variables and `vllm serve` parameters (card-memory note below).
- **`a3` (reserved, unverified; fails closed):** Ascend A3 series, TP2 x PP1 x DP1 with
  expert parallelism (`2` dies), `Eco-Tech/Qwen4-35B-A3B-w4a8`,
  `VLLM_USE_V2_MODEL_RUNNER=1`, `--block-size 1024`. Both `prepare` and `serve` refuse
  `reserved_unverified` profiles unless `--allow-unverified-profile` is passed.
- **`a5` (reserved, unverified; fails closed):** Ascend 950DT / A5 series, TP1 x DP1
  (`1` device), `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`, `--tokenizer-mode qwen4`,
  `--mamba-ssm-cache-dtype bfloat16`, `--max-model-len 131072`. Refused by default unless
  `--allow-unverified-profile` is passed.

The package `LICENSE` covers task code in this directory only; model weights are governed
by their upstream Apache-2.0 checkpoint license (see `sources.json`). Never commit private
hostnames, IP addresses, personal filesystem paths, credentials, or default numeric speedup
thresholds into the repository.

## Allowed and prohibited changes

Copy the baseline `vllm-ascend` checkout into an independent editable candidate directory.
Allowed optimizations include QSA / GBSA sparse-attention dispatch, Lightning Indexer and
top-k selection, GDN linear-attention prefill kernels, PLE/Engram CPU-offload overlap,
Triton kernels under `vllm_ascend/ops/`, chunked prefill scheduling, shared-expert overlap,
memory layout, and host-device synchronization reduction.

Prohibited shortcuts:

- Changing model weights, quantization format, tokenizer, or dropping/skipping model layers.
- Truncating or shortening prompts below the calibrated `131072 +/- tolerance` token bound.
- Inducing prefix-cache false hits across warmup or measured requests, or memoizing
  prompts/answers.
- Altering sampling (`temperature=0.0`), disabling required Needle recall, returning
  truncated outputs (`finish_reason != "stop"`), omitting `prompt_tokens_details` cache
  accounting, or severely regressing decode TPOT.

## Execute and measure (`prepare / serve / collect / assess`)

The task CLI mirrors `qwen3-tts-npu` and imports no device libraries at discovery or
`--help` time:

1. **Freeze the task and explicit campaign gates before candidate search:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu prepare \
     --output-dir <new-prepared-dir> \
     --profile a2 \
     --concurrency 1 \
     --warmups 1 \
     --target-prompt-tokens 131072 \
     --prompt-token-tolerance 512 \
     --max-cached-prefix-tokens 64 \
     --min-improvement-pct <gain-gate> \
     --max-tpot-regression-pct <decode-tpot-gate> \
     --min-needle-recall 1.0
   ```

2. **Launch baseline or candidate `vllm-ascend` in a fresh process on the same allocated NPUs:**

   ```bash
   ASCEND_RT_VISIBLE_DEVICES=0,1 \
   inferrsi benchmarks run qwen4-35b-ttft-npu serve \
     --prepared <prepared-dir> \
     --model-path <local-qwen4-w4a8-dir> \
     --vllm-ascend-dir <baseline-or-candidate-vllm-ascend-dir> \
     --port <port> \
     --identity-output <new-identity.json>
   ```

   `serve` binds loopback (`127.0.0.1`) by default, verifies `model-assets.json`, hashes the
   `vllm-ascend` source tree into `<new-identity.json>`, prepends `--vllm-ascend-dir` to
   `PYTHONPATH`, and execs the frozen hardware profile's `vllm serve` command. Start each
   arm in an independent fresh process; compare arms sequentially on the same allocated NPUs
   with paired AB/BA repeats.

   **32 GiB vs 64 GiB A2 HBM note:** The official `a2` profile defaults to
   `--max-model-len 1048576` (~12.16 GiB KV cache per card), which fits 64 GiB A2 devices.
   On 32 GiB A2 (`Ascend 910B4`) cards with TP2, W4A8 weights use ~13.45 GiB/card (PLE
   n-gram embeddings offload ~9.54 GiB/rank to pinned host RAM), leaving ~10.36 GiB/card
   for KV cache (~889,344 max tokens). Pass `--max-model-len 524288` (or `262144`)
   identically on both baseline and candidate arms on 32 GiB cards; arbitrary extra flags
   use `--extra-serve-arg=<flag>` (e.g. `--extra-serve-arg=--language-model-only`).

3. **Collect C1 cold-prefill 128K SSE timing and Needle recall:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu collect \
     --prepared <prepared-dir> \
     --endpoint http://127.0.0.1:<port>/v1/chat/completions \
     --model qwen4-35B \
     --tokenizer-path <local-qwen4-w4a8-dir> \
     --timeout-seconds 600 \
     --output-dir <new-trial-dir>
   ```

   `collect` calibrates each of the six `workload.jsonl` cases (English and Chinese; early,
   middle, and late Needle depths) to ~131,072 tokens using the real `Qwen4Tokenizer`,
   prepends a unique high-entropy `PREFIX_NONCE` at token position 0 of every warmup and
   measured request so prefix caching cannot false-hit across requests, measures TTFT with
   `time.perf_counter_ns()` from HTTP dispatch to the first non-empty SSE token delta, and
   requires `usage.prompt_tokens` and `usage.prompt_tokens_details.cached_tokens` (enabled
   by `--enable-prompt-tokens-details` in every profile's `serve_args`), along with gated
   decode TPOT (`tpot_median_ms`), informational MTP SSE chunk ITL (`chunk_itl_median_ms`),
   `finish_reason == "stop"`, and exact Needle recall.

4. **Assess retained baseline and candidate trials offline:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu assess \
     --prepared <prepared-dir> \
     --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
     --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
     --baseline-identity <baseline-identity.json> \
     --candidate-identity <candidate-identity.json>
   ```

   `assess` runs offline on CPU (no subprocess, network, or device calls). Both
   `--baseline-identity` and `--candidate-identity` are **required**: `assess` verifies
   every frozen hash (including `baseline.py`), requires matching `serve_args`, `devices`,
   `allow_unverified_profile`, and `env_overrides` (excluding `PYTHONPATH` and caller
   device-index formatting `ASCEND_RT_VISIBLE_DEVICES`), checks prompt token bounds, unique
   prefix nonces, mandatory non-null `cached_tokens <= max_cached_prefix_tokens`,
   `finish_reason == "stop"`, recomputes Needle recall, TTFT speedup, and decode TPOT
   regression (`--max-tpot-regression-pct`; `chunk_itl_median_ms` is retained as an
   informational secondary metric under MTP-3), and exits `0` (`PASS`), `1` (`FAIL`), or
   `2` (`INCONCLUSIVE`).

## Multi-round RSI integration (`session start project`)

Because the editable candidate is a directory (`vllm-ascend` checkout), multi-round RSI
campaigns plug directly into `inferrsi session start project --repo <vllm-ascend-checkout>
--include vllm_ascend --comparison abba` (which natively supports `candidate_kind:
"directory"`). The project protocol wrapper launches fresh baseline and candidate servers
with `serve --vllm-ascend-dir <candidate>`, polls `/v1/models`, runs `collect`, and reads
the offline `assess` verdict and median 128K TTFT metric.
