# MLA KV-cache formats and DeepSeek Sparse Attention (DSA) contracts

All items below are **source-derived inspected facts** unless explicitly
labeled as upstream author-reported measurements or proposed checks.
`empirical_validation` is **not_run**. Throughout this document, **DSA** means
**DeepSeek Sparse Attention (token-level top-k sparse MLA)** and is strictly
distinct from 3-branch Native Sparse Attention (NSA) training kernels.

## 1. Breaking FlashMLA lineage and KV-cache format generations

On `2026.09.30` (`FlashMLA@98cea922` `README.md#L3,L25`), FlashMLA removed
support for Hopper (SM90) and earlier models (DeepSeek V3 / V3.2 / V4.0) and
changed the FP8 / FP4 KV-cache byte layout. Callers running Hopper or legacy
V3/V3.2/V4.0 KV caches must use legacy commit
`ba89a3466e9470ad08ab39738d4e7bb66989e1e7`.

Do **not** attribute the `656 B/token` format to current
`FlashMLA@98cea922` `csrc/cuda_kernels/kv_cache_format.h`: that header encodes
only DeepSeek-V4.1 SM100 `528 B` FP8 and `288 B` FP4 formats.

| Format | Bytes / token | Absorbed dims | Exact byte layout per token | RoPE quantized? | Valid role & authoritative source |
| --- | --- | --- | --- | --- | --- |
| Legacy Hopper V3.2 `fp8_ds_mla` | **656 B** | `d_qk=576` (`512` NoPE + `64` RoPE), `d_v=512` | `512 × 1 B` `fp8_e4m3` + `4 × 4 B` `fp32` scales (`1×128` tile) + `64 × 2 B` `bf16` RoPE (`512 + 16 + 128 = 656`) | No (`bf16` tail kept unquantized) | Legacy FlashMLA commit `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`, retained `docs/20250929-hopper-fp8-sparse-deep-dive.md#L9`, and active runtime guard in `flashinfer/mla/_sparse_mla_sm90.py#L5-L6,L54-L59` |
| DeepSeek-V4.1 SM100 FP8 (`ModelType::V41`) | **528 B** | `d_qk=512` (`448` NoPE + `64` RoPE), `d_v=512` | `512 × 1 B` `fp8_e4m3` + `16 × 1 B` `ue8m0` scales (`1×32` tile) | Yes (all 512 dims quantized; no `bf16` tail) | Primary `k_cache` or `extra_k_cache`; `FlashMLA@98cea922` `csrc/cuda_kernels/kv_cache_format.h#L5-L20`, `flash_mla_interface.py#L114-L116` |
| DeepSeek-V4.1 SM100 FP4 (`ModelType::V41_FP4`) | **288 B** | `d_qk=512`, `d_v=512` | `256 B` packed `e2m1` (2 values/byte, even index in low nibble) + `32 × 1 B` `fp8_e4m3` scales (`1×16` tile) | Yes | **`extra_k_cache` only**, paired with `528 B` `V41` primary `k_cache`; `kv_cache_format.h#L6,L10-L20,L47-L49`, `sparse_decode.cpp#L293-L294`, `flash_mla_interface.py#L117` |
| FlashInfer SM90 packed FP8 decode | **576 B** | `ckv=512` + `kpe=64` | `576 × 1 B` `fp8_e4m3fn` packed (or zero-copy adjacent split) with scalar per-tensor float Q/KV descales | Yes (per-tensor scalar descale) | FlashInfer `flashinfer/mla/_batch_mla/_decode_fp8_sm90.py#L31-L35` (all-FP8 dense paged decode) |

### Asymmetric 2-CTA scale loading (`KVCachePart`) and CUDA 13.2 conversion

- **`KVCachePart<F, NUM_CTAS, CTA>` (`kv_cache_format.h#L24-L35`):** Splits
  `D_QK` (`512`) and `QUANT_BYTES` evenly across `NUM_CTAS` (`1` or `2`). Under
  `NUM_CTAS == 2`, `CTA0` sets `SEPARATE_SCALES = true`
  (`RAW_TOKEN_DATA_BYTES = QUANT_BYTES`) and loads its scales separately from
  `SCALE_TOKEN_OFFSET = F::QUANT_BYTES`; `CTA1` sets `SEPARATE_SCALES = false`
  so its single contiguous TMA view includes the trailing scales
  (`QUANT_BYTES + F::NUM_SCALES_EACH_TOKEN`).
- **CUDA toolkit version effect (`README.md#L86`):** FlashMLA SM100/SM103
  supports CUDA 13.1+, recommending CUDA 13.2+ because CUDA 13.2 adds native
  `cvt.rn.bf16x2` conversions used by quantized decoding kernels; CUDA 13.1
  falls back to slower widening through FP32.

### Legacy Hopper V3.2 dequantization bottleneck and 2-CTA DSM crossover

In `FlashMLA/docs/20250929-hopper-fp8-sparse-deep-dive.md#L15-L45` (historical
write-up for legacy V3.2 `656 B/token` Hopper kernels, commit `ba89a346`):

- With 128 query heads in absorbed MQA (`h_kv = 1`, `d_qk = 576`, `d_v = 512`),
  one CTA handling 64 query heads needs `64 * (576 + 512) * 2 / 4096 ≈ 34`
  cycles of BF16 MMA per K/V token on H800 SXM5 (analytical model: `989 TFlops
  / 1830 MHz / 132 SMs = 4096` MMA FLOPs/cycle/SM).
- Because Hopper lacks a direct `fp8_e4m3 -> bf16` cast, CUDA-core
  dequantization walks `e4m3 -> half -> fp32 -> bf16` plus `fp32` scale
  multiply, requiring `(1/64 + 1/64 + 1/16 + 1/256) * 512 ≈ 50` cycles per
  token — leaving the kernel **dequantization-bound** rather than MMA-bound.
- **2-CTA cluster crossover:** Two CTAs in a cluster process 64 query heads
  each for the same query token, each loads half the quantized KV via 128-bit
  `__ldg`, dequantizes its half on CUDA cores, stores into local SMEM, and
  writes into the peer CTA's Distributed Shared Memory (DSM) via `st.async`
  synchronized by a cluster transaction barrier. Upstream reports a
  compute-bound gain from 250 to 410 TFLOPS on H800 SXM5 (`b=128, h=128,
  s_q=2, topk=2048`) — **upstream author-reported only, not locally verified**.

## 2. FlashMLA DSA decode contracts (`sparse_decode_fwd`)

Verified from `flash_mla/flash_mla_interface.py#L8-L183` and
`csrc/api/sparse_decode.cpp#L55-L454` (CUDA target):

- **Architecture & dimension hard guards:**
  - `arch.is_sm100f()` (`sparse_decode.cpp#L196`).
  - `b > 0`, `s_q > 0`, `h_q > 0` (`64` or `128`), `h_kv == 1` (MQA-only),
    `d_qk == 512`, `d_v == 512`, `topk > 0` (`L233-L239`, `L312-L315`).
  - Python wrapper asserts `num_splits is None`, `indices is not None`,
    `causal is False`, `is_fp8_kvcache is True` (`flash_mla_interface.py#L127-L131`).
- **Two-level FP4 `extra_k_cache` enforcement:**
  1. Bidirectional optional-arg coupling (`sparse_decode.cpp#L241-L246`):
     providing `extra_kv` requires `extra_indices_in_kvcache`; omitting
     `extra_kv` forbids both `extra_indices_in_kvcache` and `extra_topk_length`.
  2. Format-pair checks (`L291-L294`, `kv_cache_format.h#L47-L49`): primary
     `model_type != ModelType::V41_FP4` ("only supported as extra_kv"), and
     `is_valid_kv_format_pair(kv, extra_kv)` allows only `extra_kv == kv` or
     `(V41, V41_FP4)`.
- **Contiguity & memory validity:**
  - `kv.stride(1) == kv_cache_bytes_per_token(model_type)` (and identical check
    for `extra_kv`; `sparse_decode.cpp#L297-L300`).
  - The KV cache must be **contiguously valid** memory from first byte to last
    byte on SM100 (slices of a larger array are valid; disjoint memory blocks
    can trigger IMA; `flash_mla_interface.py#L84`).
- **Pre-encoded `indices` & ignored positional arguments:**
  - `block_table` and `cache_seqlens` are **ignored** on decode (retained only
    for legacy signature compatibility; `flash_mla_interface.py#L85-L86,L93`).
  - Callers must pre-encode `indices[i, j, k] = page_block_idx * page_block_size
    + offset`. **Only `-1` is treated as invalid**; the decode kernel performs
    **no upper-bound check**, so any positive out-of-range index generates an
    out-of-bounds TMA address (`L99-L104`).
- **Lazy `FlashMLASchedMeta` & silent stale-value reuse hazard:**
  - `get_mla_metadata(*args, **kwargs)` returns an uninitialized placeholder
    `(FlashMLASchedMeta(), None)` (`L39-L52`); real metadata is computed on the
    first `flash_mla_with_kvcache` call (`L139-L157`).
  - Subsequent reuse asserts matching `b`, `s_q`, `h_q`, `page_block_size`,
    `h_k`, `causal`, `is_fp8_kvcache`, `enable_batch_invariant`, `topk`,
    `extra_page_block_size`, and `extra_topk` (`L162-L172`), **but does NOT
    check the values inside `topk_length` or `extra_topk_length`** (`L88-L93`).
    Mutating those tensor values while reusing `FlashMLASchedMeta` silently
    replays stale split-KV partitions.
- **Transposed `softmax_lse` return shape:**
  - C++ allocates `out` as `{b, s_q, h_q, d_v}` (`sparse_decode.cpp#L308`) and
    `lse` as `{b, s_q, h_q}` FP32 (`L309`), then executes
    `torch::stable::transpose(lse, 1, 2)` (`L446`), returning `softmax_lse`
    with shape **`(batch_size, num_heads_q, seq_len_q)`**.
- **Head-64 vs Head-128 SM100 decode dispatch (`L62-L120`):**
  - `SparseDecode_Sm100_Head64_Impl`: `num_sm_parts = max(num_sms / s_q, 1)`,
    `fixed_overhead_num_blocks = 5`, `block_size_topk = 64`.
  - `SparseDecode_Sm100_Head128_Impl`: `num_sm_parts = max(num_sms / s_q / 2, 1)`,
    `fixed_overhead_num_blocks = 3`, `block_size_topk = 64`. When `s_q == 1 &&
    b > 1`, sets `hotfixed_params.stride_q_s_q = hotfixed_params.stride_q_b`
    (`L111-L114`) so `stride_q_b % stride_q_s_q == 0` holds during tensormap
    batch+`s_q` squeezing.

## 3. FlashMLA DSA prefill, dense registration, fused kernel, and build gates

- **Batchless DSA prefill (`csrc/api/sparse_prefill.cpp#L84-L160`,
  `flash_mla_interface.py#L185-L205`):**
  - Takes 3D BF16 `q [s_q, h_q, d_qk]`, `kv [s_kv, h_kv, d_qk]`, and `int32`
    `indices [s_q, h_kv, topk]` on `arch.is_sm100f()`.
  - Enforces `d_qk == 512`, `d_v == 512`, and **`topk % 64 == 0`** (`L112-L115`)
    because kernels walk `topk` in `B_TOPK`-sized blocks and skip bound checks
    on `indices`. Invalid prefill entries should be `-1` or `>= s_kv` (`L200`).
  - `attn_sink [h_q]` FP32 scales `out` by `exp(lse) / (exp(lse) + exp(attn_sink))`
    without modifying returned `lse` or `max_logits` (`+inf` zeroes `out`;
    `-inf` is a no-op; `L105,L203-L205`). Queries with zero valid KV indices
    produce `max_logits = -inf`, `lse = +inf`, and zero `out`.
- **Dense SM100 prefill (`csrc/api/dense_fwd.cpp#L7-L11`):** Registers
  `dense_prefill_fwd` -> `FMHACutlassSM100FwdRun` under CUDA builds only.
- **Fused norm+RoPE+attn+O-RoPE(conjugate)+FP8-cast (`README.md#L29,L45`):**
  Q-norm is V4-only (unused in V4.1). On CUDA, callers must permute `q_b_proj`
  and `wv_proj` weights ahead of time (CUDA-only requirement).
- **Build & post-build register-spill gate (`README.md#L96-L113`):**
  - CUDA wheels use PyTorch Stable C++ ABI + CPython `abi3` (Python 3.10+,
    PyTorch 2.10+). Build requires `pip install --no-build-isolation`; platform
    auto-detects `/dev/davinci_manager` unless overridden by
    `FLASH_MLA_BUILD_TARGET_PLATFORM=CUDA|ASCEND`.
  - A post-build register-spill check scans the produced CUDA `.so` and fails
    the build if any repository-defined kernel spills registers (CUTLASS FMHA
    exempt). Override: `FLASH_MLA_SKIP_REG_SPILL_CHECK=1` (diagnostic only; do
    not treat skipped checks as spill-free).

## 4. FlashInfer SM90 specialized MLA contracts (`e50e8b05`)

- **SM90 token-level top-k DSA (`flashinfer/mla/_sparse_mla_sm90.py#L28-L75`):**
  - Active implementation of the legacy V3.2 **`656 B/token` `fp8_ds_mla`**
    Page64 contract with compiled guard constants: `_NUM_HEADS = 8`,
    `_CKV_DIM = 512`, `_KPE_DIM = 64`, `_PAGE_SIZE = 64`,
    `_BYTES_PER_TOKEN = 656`, `_TOPK = 2048`, `_MAX_NQ = 64`. Changing these
    requires a different compiled kernel, not a runtime flag.
  - Backends `("auto", "specialized", "reference")`: `"auto"` routes via
    `sparse_mla_sm90_dispatch.json` allowlist and falls back to exact-math
    PyTorch `"reference"`; explicit `"specialized"` never silently falls back
    and raises with the refusal reason. Call-time kill switch:
    `FLASHINFER_SPECIALIZED_KERNEL_DISABLE` (deprecated alias
    `FLASHINFER_DISABLE_SPARSE_MLA_SM90`).
- **SM90 all-FP8 dense paged decode
  (`flashinfer/mla/_batch_mla/_decode_fp8_sm90.py#L21-L70`):**
  - Stock SM90 MLA backends lack native FP8-Q × FP8-KV MMA, so `plan()` builds
    the stock backend for exact BF16-dequantized Q and attaches this kernel when
    the entire contract holds (failing closed to BF16-dequant Q + stock path
    otherwise, or when `FLASHINFER_DISABLE_MLA_DECODE_FP8_PAGED_SM90=1`).
  - Contract: `8` q-heads, `512 + 64` packed `576 B` rows (or zero-copy
    adjacent split), `page_size == 64`, causal, **uniform** `q_len <= 6`,
    `bf16` out, per-tensor float Q/KV descales, `batch <= 128`,
    `kv_len <= 262144`, and `kv_len >= q_len` (shorter context leaves empty
    causal windows whose zero-output semantics stay on stock).
  - **Precision & CUDA-graph replan contract:** Computes deterministic,
    atomics-free **all-FP8** (`fp8 Q × fp8 KV`), distinct from stock BF16-Q
    arithmetic. Under `use_cuda_graph=True`, metadata lives in wrapper-owned
    buffers at fixed addresses: same-geometry replans overwrite buffer contents
    in place (even for caller-provided dense `block_tables`); geometry changes
    or exiting the fast path **invalidate** prior captures (replays execute old
    values, never a torn mix); a **failed** (rejected) replan restores prior
    buffer contents so existing captures stay valid. Scalar Q/KV descales are
    baked at capture time.
