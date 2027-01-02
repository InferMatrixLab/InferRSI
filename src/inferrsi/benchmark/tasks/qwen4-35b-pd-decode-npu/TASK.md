# Qwen4-35B-A3B 1P1D Disaggregated Decode Throughput on Ascend NPU (vLLM-Ascend)

Optimize high-concurrency **1P1D Prefill/Decode disaggregated Decode output throughput**
(`tokens/s`) for the real **Qwen4-35B-A3B W4A8** checkpoint served by **vLLM-Ascend** with
**MooncakeConnectorV2** KV transfer on Ascend NPU.

The optimization target is an editable **`vllm-ascend` source directory**
(`candidate_kind: "directory"`). Model weights, tokenizer, quantization, 1P1D role topology,
prompt/output token lengths, and the OpenAI `/v1/chat/completions` SSE contract stay fixed.

## Model and hardware profiles

Qwen4-35B-A3B is a hybrid 40-layer Mixture-of-Experts architecture combining 30 Gated
DeltaNet (GDN) linear-attention layers, 10 Qwen Sparse Attention (QSA / GBSA) layers,
Position Learning Enhancement (PLE / Engram n-gram table with CPU offload), gated residual
connections, and a 3-token native Multi-Token Prediction (MTP) head. Under 1P1D separation,
Prefill computes the prompt and transfers hybrid GDN + QSA cache blocks to Decode over
`MooncakeConnectorV2`, while Decode runs `FULL_DECODE_ONLY` graph capture with MTP-3.

`task.json` defines structured `hardware_profiles`:

- **`a2` (default; configured context ceiling `--max-model-len 524288`):** Ascend A2 series
  1P1D on `4` allocated NPUs — Prefill (`2` NPUs, TP2 x PP1 x DP1 + EP, `kv_producer`,
  `--enforce-eager`, `--enable-chunked-prefill`, `--enable-prefix-caching`) + Decode (`2`
  NPUs, TP2 x PP1 x DP1 + EP, `kv_consumer`, `FULL_DECODE_ONLY`) + PD Proxy
  (`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`), using
  `Eco-Tech/Qwen4-35B-A3B-w4a8` (Apache-2.0 weights quantized from `Qwen/Qwen4-35B-A3B` via
  Ascend `msModelSlim 26.1.0` commit `7889bce00c5f84750a51a21c90756db6b128d716`; pinned
  ModelScope revision `2b3c63170839dd188025a5aaf96d73336fde2e49`, 37-file SHA-256 manifest in
  `model-assets.json`). `--max-model-len 524288` is sized for 32 GiB `Ascend 910B4` HBM; any
  final resolved `--max-model-len > 524288` on either Prefill or Decode fails closed unless
  `--allow-unverified-profile` is passed. Decode `serve_args` includes a dormant vLLM
  `--profiler-config` (`torch_profiler_dir: "{trace_dir}"`) that stays idle during scored
  runs and activates via `/start_profile` and `/stop_profile` only during unscored search
  diagnostics. `baseline.py` binds `{trace_dir}` on live launch (`--decode-trace-dir` or
  `<identity-output>.traces`) while keeping `{trace_dir}` in `decode_serve_args` for exact
  cross-arm parity, and rejects `--decode-extra-serve-arg` overrides of `--profiler-config`.
  Rebuild references prepared without this flag.
- **`a2-box` (Box-eligible 1P1D profile; configured context ceiling `--max-model-len 524288`):**
  Same 4-NPU 1P1D topology as `a2`, frozen for managed resident Box hot-patching and
  `async_overlap` (`round_execution: {"adapter": "ascend_pd_decode", "box": "auto", "async_overlap": true}`):
  Prefill remains eager with `--enable-prefix-caching`, Decode runs non-eager
  `FULL_DECODE_ONLY` with `"mode": 0`, `"cudagraph_mm_encoder": false`,
  `--no-enable-prefix-caching`, `"enable_npugraph_ex": false`, and
  `VLLM_WORKER_MULTIPROC_METHOD=spawn` on both roles, with explicit Mooncake pull transfer
  settings (`kv_lease_duration=60`, `pull_transfer_mode="request"`,
  `kv_load_failure_policy="fail"`). Pure Python/Triton edits under `vllm_ascend/` (outside
  `vllm_ascend/distributed/kv_transfer/`) hot-patch the resident 1P1D service with Decode
  target+MTP graph recapture and read-only per-side `/v1/models` + `/metrics` observers, then
  restore the clean parent; edits touching `csrc/`, `CMakeLists.txt`, `cmake/`, or
  non-hot-patchable modules safely retire the resident Box and fall back to isolated native
  rebuild / cold 3-process launch under the 4-NPU `DeviceLease` (`box: auto`), while
  `session final` always retires the resident Box before an independent cold measurement.
  Because Box serves requests through the in-process `PDProxy` (`proxy_mode="box_pd_proxy"`,
  `proxy_workers=null`, with recorded `proxy_implementation`, `box_proxy_sha256`, and
  `proxy_concurrency_model`) rather than the external proxy script (`proxy_mode="external_script"`),
  `assess` rejects any cross-proxy comparison as `INCONCLUSIVE`. Eligible Box sessions supply
  both the cold external-script reference (`--reference-trial` / `--reference-identity`, used for
  cold fallbacks and `session final`) and a matching same-proxy Box reference
  (`--box-reference-trial` / `--box-reference-identity`, collected via
  `python -m inferrsi.harness.executor.serving.packaged_ascend measure-pd-box-baseline`); omitting
  `--box-reference-*` marks Box ineligible (`missing_box_proxy_baseline`) so `box: auto` stays on
  same-proxy cold rounds. For older `vllm-ascend` builds lacking native Mooncake quiescence
  methods, Box-launched Prefill and Decode processes set `INFERRSI_BOX_PD_PULL_SHIM=1` and prepend
  a private `0700` `bootstrap/sitecustomize.py` onto `PYTHONPATH`; that bootstrap chains to and
  `exec`s the first other `sitecustomize.py` on `sys.path` before installing the opt-in shim
  (and performs zero patching when native `MooncakePullConnector.get_kv_transfer_quiescence` is
  present).
- **`a3` (reserved, unverified; fails closed):** Ascend A3 series 1P1D on `4` dies — Prefill
  TP1 x PP2 x DP1 (`2` dies) + Decode TP1 x PP1 x DP2 (`2` dies) + PD Proxy,
  `Eco-Tech/Qwen4-35B-A3B-w4a8` (configured with A3 runtime guardrails: `GBSA_PAGE_SIZE=128`,
  `HCCL_BUFFSIZE=1024`, `VLLM_ASCEND_QWEN4_ALLOW_EXPERIMENTAL_TP1=1`, `--no-enable-prefix-caching`,
  and `kv_lease_duration=120`). Refused by default unless `--allow-unverified-profile` is
  passed, and `assess` returns `INCONCLUSIVE` for any unverified opt-in.
- **`a5` (reserved, unverified; fails closed):** Ascend 950DT / A5 series 1P1D on `2`
  devices — Prefill TP1 (`1` device) + Decode TP1 (`1` device) + PD Proxy,
  `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`. Refused by default unless `--allow-unverified-profile`
  is passed, and `assess` returns `INCONCLUSIVE` for any unverified opt-in.

The task package does not hardcode a global `vllm-ascend` commit; every formal A/B campaign
pins an immutable container `--image-digest` (`sha256:<64-hex>`) and a clean 40-hex
`--baseline-vllm-ascend-commit` in `prepare`, recorded and verified across `serve`, `collect`,
and `assess`. The package `LICENSE` covers InferRSI task code only.

## Allowed and prohibited changes

- **Allowed:** Edits inside the candidate `vllm-ascend` source directory under `vllm_ascend/`,
  `csrc/`, `CMakeLists.txt`, and `cmake/` (including underlying AscendC C++ kernels, custom
  ACLNN operators, pybind/torch adapters, Decode attention / GDN / QSA kernels, MoE / EP
  dispatch, MTP verification, MooncakeConnectorV2 KV transfer, graph capture, and scheduler /
  host overhead) preserving output correctness, the PD proxy script hash, and OpenAI SSE
  compatibility.
- **Prohibited:** Editing frozen `prepare` files, the PD proxy script under `examples/`, or
  `setup.py`, submitting prebuilt binaries (`.so`, `.o`, `.a`, `.run`, `.pyc`, `.pyo`,
  `.egg-info`), build output directories (`csrc/build/`, `csrc/output/`, `csrc/build_out/`,
  `csrc/build_cache/`, `csrc/third_party/`), symlinks, or submodules, changing
  weights/quantization/tokenizer, bypassing 1P1D disaggregation onto a single node, disabling
  Needle/repetition quality checks, truncating fixed-length throughput outputs, or relying on
  prefix-cache hits to skip Prefill and Mooncake KV transfer.

## Measurement boundaries and 1P1D anti-bypass semantics

- **`decode_span_seconds` and `decode_output_tok_per_s` (primary metric):**
  `decode_span_seconds = (max(last_token_ns) - min(first_token_ns)) / 1e9` across all measured
  requests in a concurrency cohort using client-side monotonic SSE timestamps — it starts when
  the earliest cohort request emits its first non-empty token delta (excluding initial Prefill
  and P->D KV transfer wait) and ends when the last cohort request emits its final non-empty
  token delta. `decode_output_tok_per_s = sum(completion_tokens) / decode_span_seconds`.
- **`wall_output_tok_per_s`, 6-metric cluster/power telemetry, and `ttft_ms`:** `wall_seconds`
  spans from just before cohort dispatch until all cohort requests receive `[DONE]` (including
  Prefill, Mooncake KV transfer, and queueing). Each cohort reports combined-cluster (Prefill +
  Decode) per-device throughput (`input_tok_per_s_per_npu`, `output_tok_per_s_per_npu`,
  `total_tok_per_s_per_npu`), interactivity tail latency (`tpot_p90_ms`,
  `p90_interactivity_tok_per_s`, `chunk_itl_p99_ms`, `e2e_p95_ms`), and — when
  `--sample-npu-power` (with optional `--power-npu-ids`) is passed to `collect` — real
  `npu-smi info` board power (`avg_power_w`, `peak_power_w`, `j_per_tok`, `tok_per_mw`, plus
  `input_tok_per_mw`, `output_tok_per_mw`, `total_tok_per_mw`).
  Per-request `ttft_ms = (first_token_ns - dispatch_ns) / 1e6` and
  `tpot_ms = (last_token_ns - first_token_ns) / 1e6 / (completion_tokens - 1)`.
- **Cohort aggregation and gate scope:** `--concurrency` is an explicit required `prepare`
  input (e.g. `--concurrency 16 --concurrency 32`). `--min-improvement-pct` is enforced on
  every configured concurrency cohort individually (`gain_pct > 0` and
  `gain_pct >= min_improvement_pct`), and top-level `speedup` is the geometric mean of
  per-concurrency `candidate / baseline` Decode throughput ratios once all gates pass.
- **Unique `PREFIX_NONCE` vs `vllm:external_prefix_cache_hits_total`:** Every warmup, quality,
  and throughput request carries a unique leading `PREFIX_NONCE` and must report integer
  `usage.prompt_tokens_details.cached_tokens <= max_cached_prefix_tokens` (a workload-hygiene
  constant defaulting to `64`, frozen in `prepare`). Under vLLM V1/V2 `MooncakeConnectorV2`,
  Decode loads the KV blocks transferred from Prefill for that same request through vLLM's
  external KV cache connector lookup, incrementing `vllm:external_prefix_cache_hits_total` on
  Decode by `prompt_tokens - 1` even when local cross-request prefix reuse is `0`.
  `--min-external-kv-hit-ratio` is a required `prepare` input with no hardcoded default; any
  missing or renamed required `/metrics` counter fails closed as `INCONCLUSIVE`.
- **`finish_reason` separation:** Quality probe requests (`ignore_eos=false`, `temperature=0`)
  require `finish_reason == "stop"` and exact Needle recall. A hit requires at least one
  case-sensitive occurrence of the code with no ASCII letter, digit, underscore or
  hyphen immediately before or after it. For example, `确认码为PDORBIT-4821-ALPHA。`
  is a hit, while `PDORBIT-4821-ALPHAX` is a miss. Fixed-length throughput and
  warmup requests (`ignore_eos=true`) require `finish_reason == "length"` and
  `abs(completion_tokens - target_output_tokens) <= output_token_tolerance`.
- **Output repetition** uses the repeated 5-gram fraction for quality and throughput
  responses with at least ten units. With fewer units, collection and replay score
  zero unless the raw text spans at least 96 characters and more than two copies
  of its shortest period. A partial final copy counts. For example, `"123" * 32`
  scores `93 / 96`. Both paths use the same frozen `--max-repetition-ratio`.

## Execute and measure (`prepare / serve / collect / assess`)

1. **Freeze task bundle, immutable container digest, baseline commit, and explicit gates:**

   ```bash
   inferrsi benchmarks run qwen4-35b-pd-decode-npu prepare \
     --output-dir <new-prepared-dir> \
     --profile a2 \
     --image-digest sha256:<64-hex-image-digest> \
     --baseline-vllm-ascend-commit <40-hex-baseline-commit> \
     --concurrency 16 --concurrency 32 \
     --warmup-requests 4 --warmup-output-tokens 128 \
     --target-prompt-tokens 4096 --prompt-token-tolerance 256 \
     --target-output-tokens 1024 --output-token-tolerance 16 \
     --max-cached-prefix-tokens 64 --min-external-kv-hit-ratio 0.90 \
     --min-improvement-pct <throughput-gain-gate> \
     --max-tpot-regression-pct <decode-tpot-gate> \
     --max-ttft-regression-pct <ttft-p95-gate> \
     --min-needle-recall 1.0 \
     --max-repetition-ratio 0.35
   ```

2. **Launch a fresh 3-process 1P1D stack (Prefill + Decode + Proxy) on 4 allocated NPUs:**

   ```bash
   ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
   inferrsi benchmarks run qwen4-35b-pd-decode-npu serve \
     --prepared <prepared-dir> \
     --model-path <local-qwen4-w4a8-dir> \
     --vllm-ascend-dir <baseline-or-candidate-vllm-ascend-dir> \
     --local-ip <host-service-ip> \
     --nic-name <service-network-interface> \
     --proxy-port 18510 --prefill-port 18511 --decode-port 18513 \
     --prefill-kv-port 33610 --decode-kv-port 33630 \
     --identity-output <new-identity.json>
   ```

   `serve` verifies all 37 files in `model-assets.json` via byte-level SHA-256
   (`--verify-assets full` default), hashes both the `vllm-ascend` source tree and the PD
   proxy script, refuses to attach if any target API or KV port already has a listener,
   launches Prefill (`0,1`) and Decode (`2,3`), waits for both `/v1/models` endpoints,
   launches the PD Proxy, waits for Proxy `/v1/models` and `/healthcheck` (`status == "ok"`,
   `prefill_instances >= 1`, `decode_instances >= 1`), and only then starts an ephemeral
   loopback session-attestation listener bound to **all three** child processes and atomically
   writes `<new-identity.json>` with `launch_mode="live"`, `launch_session_id`, `launch_pids`,
   and per-role `readiness`. On POSIX, each child (`prefill`, `decode`, `proxy`) runs in its
   own process session (`start_new_session=True`), and any startup failure, child crash,
   signal, or post-ready exception runs bounded process-group `_terminate_and_reap` across all
   spawned children and their `vllm` worker grandchildren, then closes the attestation listener
   (leaving no live receipt or lingering NPU worker). `--dry-run` writes only a
   `launch_mode="dry_run"` plan rejected by `collect` and `assess`. Note that
   `session_continuity` enforces 3-process liveness and accidental-restart detection within
   the operator trust boundary of the identity file (not cryptographic defense against a
   malicious operator fabricating both receipt and endpoints), and wildcard `--host` binds
   rely on port, model, `reported_max_model_len`, and session binding.

3. **Collect 1P1D Decode throughput, deterministic quality probe, and P/D `/metrics`:**

   ```bash
   inferrsi benchmarks run qwen4-35b-pd-decode-npu collect \
     --prepared <prepared-dir> \
     --service-identity <launch-identity.json> \
     --endpoint http://127.0.0.1:18510/v1/chat/completions \
     --model Qwen4-35B-A3B \
     --tokenizer-path <local-qwen4-w4a8-dir> \
     --timeout-seconds 600 \
     --output-dir <new-trial-dir>
   ```

   `collect` verifies the live 3-process identity, performs challenge-response session
   attestation before and after collection, live-probes `/v1/models` on Proxy, Prefill, and
   Decode plus Proxy `/healthcheck`, runs warmups, executes the 6-case EN/ZH deterministic `temperature=0` Needle
   quality probe (`ignore_eos=false`, `finish_reason == "stop"`), and then runs each
   configured throughput concurrency cohort (`4096 -> 1024`, `ignore_eos=true`) with unique
   per-request `PREFIX_NONCE` headers, mandatory integer `cached_tokens`, and before/after
   Prefill and Decode `/metrics` scrapes confirming genuine 1P1D execution.

4. **Assess retained baseline and candidate trials offline:**

   ```bash
   inferrsi benchmarks run qwen4-35b-pd-decode-npu assess \
     --prepared <prepared-dir> \
     --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
     --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
     --baseline-identity <baseline-identity-1.json> [<baseline-identity-2.json> ...] \
     --candidate-identity <candidate-identity-1.json> [<candidate-identity-2.json> ...]
   ```

   `assess` runs strictly offline on CPU, requiring one live 1P1D identity per baseline and
   candidate trial with unique cross-trial `launch_session_id`s, verifying before/after
   3-process `session_continuity`, recomputing per-request TTFT, TPOT, repetition ratio,
   Needle recall, cohort `decode_output_tok_per_s`, and P/D `/metrics` anti-bypass deltas
   (`external_kv_hit_ratio >= min_external_kv_hit_ratio`, Prefill prompt tokens, bounded
   Prefill generation tokens, Decode generation tokens), and checking full SHA-256
   `model_assets`, clean `baseline_vllm_ascend_commit`, frozen `proxy_script_sha256` across
   arms, and cross-arm P-to-P / D-to-D flag and env parity.
   Each trial starts a fresh counter history after warmup. Both scrapes must match the
   launched role and its readiness endpoint. The collector uses HTTP and the exact
   probe host (case-insensitive), including `127.0.0.1` for wildcard binds. Loopback
   aliases cannot replace that address. From quality through each cohort in order,
   required prompt and generation counters on both roles and external hits on Decode
   may advance between windows but cannot decrease. Each retained `pd_summary` must
   match the deltas recomputed for its own window. A contradiction on either arm
   yields `INCONCLUSIVE` with no speedup. Raw scrapes are not retained, so this check
   cannot detect a consistent rewrite of the whole history. A role total can also
   hide a reset of one worker when another worker advances. These checks apply when
   replaying older bundles with the current evaluator. Contradictory evidence can
   change a previous verdict without changing any saved files.

   The running evaluator recomputes Needle matches. An archived substring hit for
   a longer identifier can now yield `INCONCLUSIVE` if the stored flag disagrees.
   Flags that still agree pass this check. To reproduce the original verdict,
   run the archived evaluator explicitly with the original trials and identities.
   Passing `--prepared` alone checks the plan but does not select the running script.

   ```bash
   python "$OLD_PREPARED/benchmark.py" assess \
     --prepared "$OLD_PREPARED" \
     --baseline "$BASELINE" --baseline-identity "$BASELINE_IDENTITY" \
     --candidate "$CANDIDATE" --candidate-identity "$CANDIDATE_IDENTITY"
   ```

   Preparing again with a changed evaluator produces a different policy hash and
   requires fresh trials.

   `pd_summary.decode_mtp_accepted_per_draft` is diagnostic. Each quality or throughput
   window uses the change in accepted tokens divided by the change in drafts. Both
   Decode scrapes must report both counters for a measurement. A missing reading
   or no new drafts yields an explicit `null`. A measured `0.0` means there were new
   drafts and no tokens were accepted. A decrease between two observed readings
   still invalidates the window, even if the other counter is unavailable.

   `assess` and `verify-baseline` recompute availability from `present_metrics`. They
   reject an omitted field or an older numeric value where `null` is expected.
   Fully measured windows replay unchanged.

   `pd_summary.decode_external_kv_queries` and `pd_summary.decode_preemptions` follow
   the same diagnostic presence and replay rules independently per counter in each
   quality or throughput window. Both Decode scrapes must report the counter for a
   numeric delta; a missing reading at either end yields an explicit `null`, while a
   measured zero remains `0.0` and an observed decrease still invalidates the window,
   even if another optional counter is unavailable. `assess` and `verify-baseline`
   recompute availability from `present_metrics` and reject an omitted key or an
   older numeric value where `null` is expected.

   Exit codes are `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).

## Native iterative optimization (`session start benchmark`)

This task ships `optimization.py` (`has_iterative_protocol == true`) and appears in
`inferrsi benchmarks list --iterative`. After running `prepare` and one clean 1P1D
baseline `serve` + `collect` pass to obtain `<prepared-dir>`, `<baseline-dir>`, and
`<baseline-identity.json>`, start a managed multi-round session:

```bash
inferrsi session start benchmark qwen4-35b-pd-decode-npu \
  --session <session-dir> \
  --condition current-agent-with-rsi \
  --rounds <N> --max-minutes <M> --evaluation-timeout-seconds <T> \
  --evaluation-args '--prepared <prepared-dir> --repo <vllm-ascend-repo> --model-path <local-qwen4-w4a8-dir> --reference-trial <baseline-dir> --reference-identity <baseline-identity.json> --local-ip <host-service-ip> --nic-name <service-network-interface>'
```

Each candidate submission in `work/candidate.py` is a cumulative Git patch relative to
the pinned `baseline_vllm_ascend_commit`, modifying files under `vllm_ascend/`, `csrc/`,
`CMakeLists.txt`, or `cmake/` only (the PD proxy script under `examples/`, `setup.py`,
build output directories, symlinks, submodules, and compiled binaries are rejected),
encoded as one Python string literal (`repr(patch_text)`). The evaluator parses `candidate.py`
as data via `ast.literal_eval` and never executes `candidate.py` as Python on load; once the
patch is applied inside the isolated temporary checkout, candidate Python/Triton code runs
inside the isolated vLLM server processes and candidate native edits (`csrc/`, `CMakeLists.txt`,
`cmake/`) execute `COMPILE_CUSTOM_KERNELS=1 python setup.py build_ext --inplace` at build time
within that temporary clone (`GIT_CONFIG_GLOBAL=/dev/null`, POSIX process-group reaping,
sanitized `build.log`, and post-build tree/artifact verification).

```bash
git -C <writable-vllm-ascend> add -A -- vllm_ascend csrc CMakeLists.txt cmake
git -C <writable-vllm-ascend> diff --cached --no-renames HEAD -- vllm_ascend csrc CMakeLists.txt cmake > engine.patch
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' < engine.patch \
  > <session-dir>/work/candidate.py
inferrsi session round --session <session-dir> --candidate <session-dir>/work/candidate.py \
  --hypothesis "<hypothesis>" --strategy "<strategy>"
```

On each `session round` and independent `session final`, `benchmark.py evaluate` clones
`--repo` at `baseline_vllm_ascend_commit` into a clean temporary checkout (`git clone --shared`;
do not run `git gc --prune` on `--repo` during active evaluations),
applies the cumulative patch, stages any gitignored prebuilt artifacts under
`vllm_ascend/` as regular files (materializing in-scope symlinks, rejecting out-of-scope or
dangling symlinks, adding anchored exclude entries for the staged paths in the temporary
clone, and binding the verified `--repo` digest as `staged_artifacts_sha256` in
`checkout-receipt.json`). Pure Python/Triton edits under `vllm_ascend/` skip compilation.
When a patch edits native AscendC C++ or CMake sources (`csrc/`, `CMakeLists.txt`, `cmake/`),
`evaluate` starts from a clean temporary checkout with no pre-staged `.so` artifacts (staging
only optional `csrc/third_party/` from `--repo`, whose file manifest — including absence — is
frozen at session start as `third_party_sha256` and verified before compilation and on both
scored and exit-3 replay), runs an isolated
`COMPILE_CUSTOM_KERNELS=1 python setup.py build_ext --inplace` inside the temporary clone
(streaming output through a bounded 256 KiB head+tail capture with truncation marker into
sanitized `build.log` on both normal and timeout paths, bounded by `--build-timeout-seconds`),
removes transient build directories, verifies tracked Git state is unchanged, requires freshly
compiled extensions under `vllm_ascend/`, and binds both the per-file `built_artifacts`
manifest and its recomputable digest `built_artifacts_sha256` (`native_rebuild: true`).
Exit codes are `0` (completed), `1` (infrastructure failure), `2` (static patch failure),
`3` (either `NATIVE_BUILD_FAILED_EXIT_CODE` for compilation/CMake/linker errors positively
attributed to candidate native sources and free of infrastructure/toolchain errors — verified
offline from frozen bounded `build.log`, `build_returncode`, `build_log_sha256`, and patch
replay with no `server.log` as non-aborting `candidate_failure` `native_build_failed` — or
`CANDIDATE_CODE_ERROR_EXIT_CODE` for 1P1D startup or serving `request_failure` crashes
positively attributed to edited `vllm_ascend/` code after confirmed process-group or Box
cleanup and free of infrastructure faults such as OOM/HCCL/ACL_ERROR/driver/timeout/connection
errors — verified offline from frozen `candidate_errors.py`, `server.log`, `log_offset`, and
patch replay as non-aborting `candidate_failure` `candidate_code_error`; missing compilers,
unattributed crashes, infrastructure faults, and unconfirmed cleanup remain exit `1` or `86`),
and `86` (`CLEANUP_FAILURE_EXIT_CODE`).
`evaluate` then launches the fresh 3-process 1P1D stack (`prepared/baseline.py`
on dynamic free or explicit ports, stripping ambient `VLLM_TORCH_PROFILER_DIR` and locking
`--profiler-config` against overrides on both Prefill and Decode), verifies the dormant
Decode profiler directory stays empty during scored runs, collects the quality probe,
throughput cohorts, and P/D `/metrics`, confirms orderly launcher exit (`0`) plus empty
launcher and all three serving POSIX process groups, verifies neither git tree nor active
build artifacts changed during measurement, and runs offline `assess`. For `--focus inferrsi`
comparisons and standalone `--profiling auto|each|first` sessions on the `a2` profile, the
Harness search profiler invokes `evaluate --diagnostic-profile --profile-trace-dir <dir>` to
bracket one short, unscored concurrent Decode cohort (after 1 warmup) with `/start_profile`
and `/stop_profile` on Decode, aligns client monotonic SSE timestamps to epoch nanoseconds
via paired `time.time_ns()` / `time.perf_counter_ns()` brackets before and after the cohort
(rejecting wall-clock step drift `> 10 ms` or `offset_range_ns > 20 ms`), writes
`candidate/profile.json` without a scored `result.json` (scored `assess` rejects diagnostic
receipts and any `candidate/profile.json`), exports per-device CANN CSVs via `msprof`, and
clips operators to `[decode_start_ns, decode_end_ns)` (`torch-npu-decode-op-summary-v1`,
details in `decode-operators.json`).
For E2E campaign acceptance defaults (such as the +50% throughput target, required at every
configured concurrency level), see `tests/e2e/qwen4_pd_decode/acceptance.json`;
`prepare --min-improvement-pct` remains an explicit required parameter with no repo-wide
CI default. Dynamic port selection (`--*-port 0`)
probes ephemeral sockets before launch and fails closed via `baseline.py`'s pre-launch
listener check if another process claims a port in between; pass explicit ports on shared
hosts if needed. If orderly cleanup cannot be confirmed (exit `86`, abrupt launcher exit
such as `-9` after collection, or any surviving launcher/serving process group),
`benchmark.py evaluate` exits with `86` (`CLEANUP_FAILURE_EXIT_CODE`) without writing a
promotable result, and `optimization.py:assess` rejects exit `86` or any receipt missing
`cleanup_confirmed == true` and `launcher_exit_code == 0` as non-promotable `INCONCLUSIVE`
(`launcher_cleanup_failed`). `optimization.py:assess` re-verifies frozen `prepared`,
baseline, and `staged_artifacts_sha256` digests, reproduces patch application and tree
identity, replays offline `benchmark.py assess` (including P/D counter continuity),
maximizes geometric-mean Decode throughput `speedup` across valid rounds, and keeps partial
valid improvements (`speedup > 1.0`) eligible while rejecting quality, repetition, TPOT, or
TTFT regressions as `candidate_failure`.

Operators running a custom external protocol can still use `prepare / serve / collect / assess`
directly under `inferrsi session start project --repo <vllm-ascend-checkout> --include vllm_ascend --comparison abba`.
