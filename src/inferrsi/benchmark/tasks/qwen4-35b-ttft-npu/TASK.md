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

All hardware profiles in `task.json` explicitly disable prefix caching with
`--no-enable-prefix-caching` for both baseline and candidate. The launcher rejects
attempts to re-enable it through `--extra-serve-arg`. Keep `--enable-prompt-tokens-details`
to verify the cache count on every request. The default limit is zero.

- **`a2` (default; context ceiling `--max-model-len 524288`):** Ascend A2 series, TP2 x DP1
  with expert parallelism (`2` allocated NPUs), `Eco-Tech/Qwen4-35B-A3B-w4a8` (Apache-2.0
  weights quantized from `Qwen/Qwen4-35B-A3B` via Ascend `msModelSlim 26.1.0` commit
  `7889bce00c5f84750a51a21c90756db6b128d716`; pinned ModelScope revision
  `2b3c63170839dd188025a5aaf96d73336fde2e49`, asset manifest in `model-assets.json`),
  upstream reference container tags `quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0`
  and `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`, and `--max-model-len 524288` (sized for
  2x 32 GiB `Ascend 910B4` HBM; `--max-model-len 524288` is the server context ceiling
  while the benchmark measures C1 128K prompts). Native `1048576` context on 64 GiB A2
  remains unverified and **fails closed** on the final resolved `serve_args` (including
  `--extra-serve-arg` overrides) unless `--allow-unverified-profile` is passed.
- **`a2-box`** uses the A2 model and device layout with non-eager
  `FULL_DECODE_ONLY`, compilation mode `NONE`, MTP-3 and the Ascend extended graph,
  static kernel and super-kernel options disabled. Prepare a **new** reference with
  `--profile a2-box` before a Box search. Keep the profile identical through Final
  and report separately from any earlier `a2` measurements.
  This profile includes vLLM's `--profiler-config` at deployment. The worker
  profiler stays idle during scoring. When search profiling is due, Box calls
  `/start_profile` and `/stop_profile` around one calibrated C1 request with
  `max_tokens=1`. This request may finish with `length`. It never supplies a
  Needle, TPOT or trial score. The controller drains the worker traces for
  offline CANN export before the next capture.
  Box binds `{trace_dir}` to the resident's private trace directory. Standalone
  launches use `<identity-output>.traces`. The frozen arguments retain the template
  for baseline and candidate parity. Rebuild references prepared without this flag.
- **`a3` (reserved, unverified; fails closed):** Ascend A3 series, TP2 x PP1 x DP1 with
  expert parallelism (`2` dies), `Eco-Tech/Qwen4-35B-A3B-w4a8`,
  `VLLM_USE_V2_MODEL_RUNNER=1`, `--block-size 1024`. Both `prepare` and `serve` refuse
  `reserved_unverified` profiles unless `--allow-unverified-profile` is passed, and
  `assess` returns `INCONCLUSIVE` for any unverified opt-in.
- **`a5` (reserved, unverified; fails closed):** Ascend 950DT / A5 series, TP1 x DP1
  (`1` device), `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`, `--tokenizer-mode qwen4`,
  `--mamba-ssm-cache-dtype bfloat16`, `--max-model-len 131072`. Refused by default unless
  `--allow-unverified-profile` is passed, and `assess` returns `INCONCLUSIVE` for any
  unverified opt-in.

The task package does not hardcode one global `vllm-ascend` commit; instead, every formal
A/B campaign pins an immutable container `--image-digest` (`sha256:<64-hex>`) and a clean
40-hex `--baseline-vllm-ascend-commit` in `prepare`, which `serve`, `collect`, and `assess`
record and verify on every trial. The package `LICENSE` covers task code in this directory
only; model weights are governed by their upstream Apache-2.0 checkpoint license (see
`sources.json`). Never commit private hostnames, IP addresses, personal filesystem paths,
credentials, or default numeric speedup thresholds into the repository.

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

For a managed baseline, use `prepare-baseline` with the same options as
`prepare`, plus `--repo` and `--model-path`. Choose a new output directory.
The command checks the clean checkout, freezes the workload, launches and
stops the service, and writes `verified.json` after verification. Pass
`prepared/`, `baseline/`, and `baseline-identity.json` from that directory
to the iterative evaluator. The manual steps below remain available.

The task CLI mirrors `qwen3-tts-npu` and imports no device libraries at discovery or
`--help` time:

1. **Freeze the task and explicit campaign gates before candidate search:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu prepare \
     --output-dir <new-prepared-dir> \
     --profile a2 \
     --image-digest sha256:<64-hex-image-digest> \
     --baseline-vllm-ascend-commit <40-hex-baseline-commit> \
     --concurrency 1 \
     --warmups 1 \
     --target-prompt-tokens 131072 \
     --prompt-token-tolerance 512 \
     --max-cached-prefix-tokens 0 \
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

   `serve` binds loopback (`127.0.0.1`) by default, verifies every file in
   `model-assets.json` by reading actual bytes and comparing SHA-256 digests
   (`--verify-assets full` by default, which reads ~48.9 GB across 37 files and takes
   ~1–2 min on NVMe; `--verify-assets metadata` / `none` remain available only for local
   bring-up and fail closed as `INCONCLUSIVE` in `assess`), hashes the `vllm-ascend`
   source tree, prepends `--vllm-ascend-dir` to `PYTHONPATH`, spawns `vllm serve` in its
   own POSIX process session (`start_new_session=True`), and polls `/v1/models` until the
   launched process is live and serving `served_model_name`.
   Only after the running child passes readiness does `serve` start an ephemeral loopback
   session-attestation listener bound to that child process and write `<new-identity.json>`
   with `launch_mode="live"`, a unique `launch_session_id`, `session_attestation_url`,
   `launch_pid`, `launch_started_utc`, `ready_at_utc`, and the `/v1/models` `readiness`
   record (if the child exits or times out before ready, no live receipt is written; when
   the child exits or `serve` stops on `SIGTERM`/`SIGINT`, `serve` reaps the entire POSIX
   process group including `vllm` worker grandchildren with `SIGKILL` escalation and closes
   the attestation listener immediately so a restarted server cannot reuse the old receipt; note that `session_continuity`
   enforces process liveness and accidental-restart detection for honest launches within the
   same operator trust boundary as the identity file and does not provide cryptographic
   protection against a malicious operator forging both receipt and endpoint, and wildcard
   `--host` binds rely on port, model, `reported_max_model_len`, and session binding). `--dry-run` emits a
   plan artifact marked `launch_mode="dry_run"` (no `launch_session_id`, `launch_pid`, or
   `readiness`), which both `collect` and `assess` reject. Start each arm in an independent
   fresh process; compare arms sequentially on the same allocated NPUs with paired AB/BA
   repeats.

   **32 GiB vs 64 GiB A2 HBM note:** The default `a2` profile uses `--max-model-len 524288`
   (matching 2x 32 GiB `Ascend 910B4` where W4A8 weights use ~13.45 GiB/card, host-pinned
   PLE uses ~9.54 GiB/rank, and ~10.36 GiB/card remains for KV cache, ~889,344 max tokens).
   Passing a final resolved `--max-model-len > 524288` (such as 64 GiB A2 `1048576`, whether
   via `--max-model-len` or `--extra-serve-arg`) fails closed unless
   `--allow-unverified-profile` is passed. Arbitrary extra flags use
   `--extra-serve-arg=<flag>` (e.g. `--extra-serve-arg=--language-model-only`).

3. **Collect C1 cold-prefill 128K SSE timing and Needle recall:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu collect \
     --prepared <prepared-dir> \
     --service-identity <launch-identity.json> \
     --endpoint http://127.0.0.1:<port>/v1/chat/completions \
     --model qwen4-35B \
     --tokenizer-path <local-qwen4-w4a8-dir> \
     --timeout-seconds 600 \
     --output-dir <new-trial-dir>
   ```

   `collect` validates `--service-identity` against the frozen policy (requiring
   `launch_mode="live"`, `launch_session_id`, `session_attestation_url`, positive
   `launch_pid`, and launch `/v1/models` `readiness`, so `--dry-run` plans are rejected),
   verifies that `--endpoint` matches the identity's `bind_host` and `bind_port`, runs
   challenge-response session attestation against the live launcher both before and after
   collection (refusing old receipts after any service exit or restart), live-probes
   `/v1/models` on the target endpoint to confirm `served_model_id` and `max_model_len`,
   and records `service_identity_sha256`, `endpoint_readiness`, and `session_continuity`
   inside `result.json`. It calibrates each of the six `workload.jsonl` cases (English
   and Chinese; early, middle, and late Needle depths) to ~131,072 tokens using the real
   `Qwen4Tokenizer`, prepends a unique high-entropy `PREFIX_NONCE` at token position 0 of
   every warmup and measured request to keep inputs distinct,
   measures TTFT with `time.perf_counter_ns()` from HTTP dispatch to the first non-empty
   SSE token delta, and requires `usage.prompt_tokens` and
   `usage.prompt_tokens_details.cached_tokens` (enabled by `--enable-prompt-tokens-details`
   in every profile's `serve_args`), along with gated decode TPOT (`tpot_median_ms`),
   informational MTP SSE chunk ITL (`chunk_itl_median_ms`), `finish_reason == "stop"`, and
   exact Needle recall.

4. **Assess retained baseline and candidate trials offline:**

   ```bash
   inferrsi benchmarks run qwen4-35b-ttft-npu assess \
     --prepared <prepared-dir> \
     --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
     --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
     --baseline-identity <baseline-identity-1.json> [<baseline-identity-2.json> ...] \
     --candidate-identity <candidate-identity-1.json> [<candidate-identity-2.json> ...]
   ```

   `assess` runs offline on CPU (no subprocess, network, or device calls). One live launch
   identity file per baseline and candidate trial is **required**: `assess` verifies every
   frozen hash (including `baseline.py`), requires `launch_mode="live"` with unique
   per-trial `launch_session_id`, positive `launch_pid`, and `/v1/models` `readiness`
   (rejecting `--dry-run` plans and reused launch sessions as `INCONCLUSIVE`), confirms
   each trial's `service_identity_sha256`, `endpoint_readiness`, and `session_continuity`
   before/after attestations match its submitted launch identity, requires
   `model_source == "local_directory"` and
   full SHA-256 byte verification (`model_assets.mode == "full"`, all pinned manifest files
   hashed and matching across arms), verifies clean pinned
   `baseline_vllm_ascend_commit`, matching `image_digest`, consistent `source_tree_sha256`
   within each arm, and matching `serve_args`, `devices`, `allow_unverified_profile`, and
   `env_overrides` (excluding `PYTHONPATH` and caller device-index formatting
   `ASCEND_RT_VISIBLE_DEVICES`) across all launches. It recomputes both TTFT and decode
   TPOT directly from retained nanosecond timestamps and `completion_tokens`, checks prompt
   token bounds, unique prefix nonces, mandatory non-null
   `cached_tokens <= max_cached_prefix_tokens`, `finish_reason == "stop"`, Needle recall,
   TTFT speedup, and decode TPOT regression (`--max-tpot-regression-pct`;
   `chunk_itl_median_ms` is retained as an informational secondary metric under MTP-3). Any
   `--allow-unverified-profile` opt-in returns `INCONCLUSIVE`. Exit codes are `0` (`PASS`),
   `1` (`FAIL`), or `2` (`INCONCLUSIVE`).

   Needle codes are case-sensitive. An adjacent ASCII letter, digit, underscore
   or hyphen makes the code part of a longer identifier. Punctuation and Chinese
   text can touch the code. Warmup flags are verified but do not count toward recall.

   The prepared plan pins the grader by hash. Running a new grader on an old
   plan returns `INCONCLUSIVE` with `Prepared grader or baseline launcher changed`
   before any answers are scored. Prepare and collect fresh trials after a
   grader change. To reproduce an old verdict, run the archived evaluator with
   its original plan, trials and identities:

   ```bash
   python "$OLD_PREPARED/benchmark.py" assess --prepared "$OLD_PREPARED" \
     --baseline "$BASE" --candidate "$CAND" \
     --baseline-identity "$BASE_ID" --candidate-identity "$CAND_ID"
   ```

## Native iterative optimization (`session start benchmark`)

This task ships `optimization.py` (`has_iterative_protocol == true`) and appears in
`inferrsi benchmarks list --iterative`. After running `prepare` and one clean baseline
`serve` + `collect` pass to obtain `<prepared-dir>`, `<baseline-dir>`, and
`<baseline-identity.json>`, start a managed multi-round session:

```bash
inferrsi session start benchmark qwen4-35b-ttft-npu \
  --session <session-dir> \
  --condition current-agent-with-rsi \
  --rounds <N> --max-minutes <M> --evaluation-timeout-seconds <T> \
  --evaluation-args '--prepared <prepared-dir> --repo <vllm-ascend-repo> --model-path <local-qwen4-w4a8-dir> --reference-trial <baseline-dir> --reference-identity <baseline-identity.json>'
```

New sessions for this task default to `--box auto --async-overlap on`. One-shot
commands retain their original lifecycle. A prepared directory is bound to the
grader, protocol and launch files used to create it. Replay a previous campaign
with its frozen runtime. Regenerate the prepared directory and clean reference
after changing any of those files.

For resident search, keep the same exclusive TP group and filesystem throughout
the session. On the evaluation host set `INFERRSI_BOX_LEASE_DIR` to the shared
absolute device lease directory. The launcher needs a verified physical mapping
for both ranks. Auto uses the original cold protocol on an incompatible profile
or a host without a managed lease. Inspect the frozen `round_execution` and each
attempt's `box-execution.json`. Use `--box on` to require the adapter or
`--box off` to run cold. The independent `--box-zygote auto|on|off` switch
controls whether the Ascend adapter can use a preloaded Python parent.
Use `--async-overlap off` to block until settlement.

Record the measured bottleneck with `session diagnose` before the first submission
when required by the session. Each candidate submission in `work/candidate.py` is a cumulative Git patch relative to
the pinned `baseline_vllm_ascend_commit`, modifying files under `vllm_ascend/` only
(no symlinks, submodules, or compiled binaries), encoded as one Python string literal
(`repr(patch_text)`). The evaluator reads `candidate.py` as data via `ast.literal_eval`
and never executes it as Python:

```bash
git -C <writable-vllm-ascend> add -A -- vllm_ascend
git -C <writable-vllm-ascend> diff --cached --no-renames HEAD -- vllm_ascend > engine.patch
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' < engine.patch \
  > <session-dir>/work/candidate.py
inferrsi session round --session <session-dir> --candidate <session-dir>/work/candidate.py \
  --hypothesis "<hypothesis>" --strategy "<strategy>"
```

On `submitted`, keep the attempt ID and write any next idea to a separate draft.
Use only host-side work and keep the measured devices free of other workloads.
Wait for the authoritative selection before rebasing your draft or finalizing.

```bash
inferrsi session wait --session <session-dir> --attempt <attempt-id> --until settled
# After all planned search rounds have settled
inferrsi session final --session <session-dir>
```

On each `session round` and independent `session final`, `benchmark.py evaluate` clones
`--repo` at `baseline_vllm_ascend_commit` into a clean temporary checkout (`git clone --shared`;
do not run `git gc --prune` on `--repo` during active evaluations),
applies the `vllm_ascend/`-only patch, stages any gitignored prebuilt artifacts under
`vllm_ascend/` as regular files (materializing in-scope symlinks, rejecting out-of-scope or
dangling symlinks, adding anchored exclude entries for the staged paths in the temporary
clone, and binding the verified destination manifest digest as `staged_artifacts_sha256` in
`checkout-receipt.json`), and verifies source and staged files after measurement.

The managed search service is bound to a separately verified clean parent.
Each eligible cumulative edit needs graph recapture, visible target hits on all
ranks, disabled witness hooks during sampling, a matching request window and
verified rollback before reuse. A version-two checkout receipt binds the scored
requests to the managed launch, transactions and handoff. If installation is
safely rejected before measurement, retire the service and try one fresh launch
through Zygote. Changes to preloaded files may require a cold start. A restarted
candidate is never retained as the next patch parent. An uncertain transaction
or incomplete cleanup blocks reuse. A measured failure is never retried on
another route. The scoring policy and zero cached-token requirement stay fixed.

The cold path and independent Final use version-one checkout receipts. Final
requires verified retirement of any outstanding resident and Zygote. The
evaluator launches `prepared/baseline.py` in a fresh process, collects
the 128K trial, confirms orderly launcher exit (`0`) plus empty launcher and serving POSIX
process groups, verifies neither git tree nor staged prebuilt artifacts changed during
measurement, and runs offline `assess`. Dynamic port selection (`--port 0`) probes an
ephemeral socket before launch and fails closed via `baseline.py`'s pre-launch listener
check if another process claims the port in between; pass an explicit `--port` on shared
hosts if needed. If orderly cleanup cannot be confirmed (exit `86`, abrupt launcher exit
such as `-9` after collection, or any surviving launcher/serving process group),
`benchmark.py evaluate` exits with `86` (`CLEANUP_FAILURE_EXIT_CODE`) without writing a
promotable result, and `optimization.py:assess` rejects exit `86` or any cold receipt missing
`cleanup_confirmed == true` and `launcher_exit_code == 0` as non-promotable `INCONCLUSIVE`
(`launcher_cleanup_failed`). `optimization.py:assess` re-verifies all frozen `prepared`,
baseline, and `staged_artifacts_sha256` digests, reproduces patch application and tree
identity, replays offline `benchmark.py assess`, maximizes `speedup` (`base_ttft / cand_ttft`)
across valid rounds, and keeps partial valid improvements (`speedup > 1.0`) eligible while
rejecting quality/TPOT regressions as `candidate_failure`.

For candidate startup or request failures, the grader also checks the failed phase of
the server log for a GDN sequence-length or `useExp2` rejection, or an unsupported
union-attention `maskType` and `softmaxPrecision` combination. It matches the worker
traceback to an edited call or argument in the reapplied patch. After confirmed cleanup
and verified replay, a candidate failure spends one search round without a score.
The same session continues with its history, incumbent and remaining budget. Unattributed
failures, infrastructure errors and unconfirmed cleanup block the session. Independent
Final evaluation retains its own completion requirements.

Operators running a custom external protocol can still plug directly into
`inferrsi session start project --repo <vllm-ascend-checkout> --include vllm_ascend --comparison abba`
using `prepare / serve / collect / assess`.
