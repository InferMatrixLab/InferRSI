---
name: reason-mla-kernels
description: "Reason about CUDA Multi-Head Latent Attention (MLA), FlashMLA, DeepSeek Sparse Attention (DSA, token-level top-k sparse MLA), and FlashInfer planned Batch-MLA kernels on Hopper SM90 and Blackwell SM100/SM103: absorbed-KV FP8/FP4 format generations (legacy Hopper 656 B/token vs V4.1 SM100 528 B/288 B), DSA prefill/decode API guards and transposed LSE, split-KV scheduling and partial-LSE reduction, FlashInfer 9-backend auto policy and declarative MLAPlanCapabilities rejection guards (including combined skip_softmax with LSE), SM90 all-FP8 decode, and mla_kv_pack. Source-derived candidate guidance with empirical_validation not_run."
metadata:
  inferrsi: |
    {
      "profile": "local-skill-v1",
      "schema_version": 1,
      "kind": "skill",
      "origin": [
        "external"
      ],
      "status": "candidate",
      "empirical_validation": "not_run",
      "tags": [
        "cuda",
        "MLA",
        "FlashMLA",
        "DSA",
        "DeepSeek-Sparse-Attention",
        "sparse-mla",
        "Batch-MLA",
        "FlashInfer",
        "CUTLASS",
        "split-KV",
        "paged-decode",
        "LSE",
        "MLAPlanCapabilities",
        "fp8_ds_mla",
        "kv-cache-format",
        "mla_kv_pack",
        "SM90",
        "SM100",
        "SM103"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/deepseek-ai/FlashMLA",
          "commit": "98cea9223f942d0dac14e19a7151da860207d169",
          "paths": [
            "LICENSE",
            "README.md",
            "flash_mla/flash_mla_interface.py",
            "csrc/api/dense_fwd.cpp",
            "csrc/api/sparse_decode.cpp",
            "csrc/api/sparse_prefill.cpp",
            "csrc/cuda_kernels/kv_cache_format.h",
            "csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu",
            "csrc/cuda_kernels/smxx/decode/combine/combine.cu",
            "docs/20250929-hopper-fp8-sparse-deep-dive.md"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "MIT",
          "scope": "Bounded CUDA-only readset of FlashMLA DeepSeek-V4.1 SM100/SM103 token-level top-k DeepSeek Sparse Attention (DSA) APIs, KV-cache formats, split-KV metadata/combine kernels, and retained historical Hopper V3.2 deep-dive; csrc/ascend_kernels/ exists upstream at this commit and is excluded as a readset boundary. No build or GPU run."
        },
        {
          "type": "git",
          "url": "https://github.com/flashinfer-ai/flashinfer",
          "commit": "e50e8b05f39ba231a03d93dbf38dd8b60a53d591",
          "paths": [
            "LICENSE",
            "flashinfer/mla/_batch_mla/_auto_policy.py",
            "flashinfer/mla/_batch_mla/_planning.py",
            "flashinfer/mla/_batch_mla/_contracts.py",
            "flashinfer/mla/_batch_mla/_backends/_capabilities.py",
            "flashinfer/mla/_batch_mla/_decode_fp8_sm90.py",
            "flashinfer/mla/_sparse_mla_sm90.py",
            "flashinfer/mla_kv_pack.py"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "Apache-2.0",
          "scope": "Bounded inspection of FlashInfer planned Batch-MLA 9-backend auto policy, CSR validation, declarative MLAPlanCapabilities guards, SM90 specialized all-FP8 decode, SM90 sparse-MLA (656 B/token fp8_ds_mla), and SM100/SM103 mla_kv_pack FP8 packing. No runtime or GPU run."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/cutlass",
          "commit": "fec108a57c92430cf2802ca970302ba12fe01e5d",
          "paths": [
            "LICENSE.txt",
            "examples/77_blackwell_fmha/77_blackwell_mla.cu",
            "examples/77_blackwell_fmha/kernel/sm100_mla_tile_scheduler.hpp",
            "examples/77_blackwell_fmha/kernel/sm100_fmha_mla_reduction.hpp"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "BSD-3-Clause",
          "scope": "Selected Blackwell SM100 MLA sample options, individual and persistent tile schedulers, and split-KV reduction kernel header directly inspected. No compilation or GPU run."
        }
      ],
      "applicability": {
        "scope": "CUDA-only Multi-Head Latent Attention (MLA), FlashMLA, DeepSeek Sparse Attention (DSA, token-level top-k sparse MLA), and FlashInfer planned Batch-MLA kernel reasoning on SM90/SM90a and SM100/SM100a/SM103/SM103a: absorbed-KV FP8/FP4 format generations, DSA API guard contracts, split-KV scheduling and partial-LSE reduction, Batch-MLA 9-backend auto dispatch and MLAPlanCapabilities guards (including skip_softmax with LSE), SM90 specialized FP8 decode, and mla_kv_pack. Excludes csrc/ascend_kernels/ as a readset boundary and excludes 3-branch Native Sparse Attention (NSA) training kernels.",
        "architectures": [
          "sm90",
          "sm90a",
          "sm100",
          "sm100a",
          "sm103",
          "sm103a"
        ],
        "excluded_mechanisms": [
          "AscendC/TileIR",
          "FlashMLA csrc/ascend_kernels (Ascend 950 / CANN readset exclusion)",
          "ROCm/HIP attention",
          "3-branch Native Sparse Attention (NSA) training kernels",
          "multi-kernel PDL/GDC overlap internals"
        ],
        "prerequisites": "Confirm the GPU compute capability and CUDA toolkit version (13.1 vs 13.2+ for native cvt.rn.bf16x2), library revision (pre- vs post-2026.09.30 FlashMLA), execution phase (prefill vs decode vs CUDA-graph decode), MLA head/KV format (656 B legacy V3.2 fp8_ds_mla vs 528 B V4.1 FP8 vs 288 B V4.1 FP4 extra_k_cache vs 576 B packed FP8), top-k sparsity regime, LSE/sink capability flags, and frozen numerical and timing boundaries.",
        "input_contract": "GPU architecture and CUDA version, pinned FlashMLA/FlashInfer/CUTLASS revision, batch/s_q/kv_len or topk/extra_topk lengths, head counts (h_q, h_kv), absorbed latent + RoPE dimensions, KV-cache bytes_per_token and stride(1), page_size and metadata layout (pre-encoded indices vs CSR/block_tables), query/KV packing (packed vs independent-split), lse_mode/skip_softmax/attn_sink/enable_pdl flags, CUDA-graph mode, correctness oracle and end-to-end measurement boundary.",
        "produced_artifact": "A source-qualified, reviewable hypothesis naming one bounded MLA KV-format, DSA guard, split-KV schedule, Batch-MLA backend/capability, or KV-packing change, its memory/dequant/launch/accuracy trade-off, an explicit counter-signal, a stop condition, and the next correctness-first verification step.",
        "failure_modes": [
          "Conflating legacy Hopper V3.2 656 B/token fp8_ds_mla KV rows (512 e4m3 + 4 fp32 + 64 bf16 RoPE; FlashMLA commit ba89a346 and FlashInfer _sparse_mla_sm90.py) with current FlashMLA@98cea922 V4.1 SM100 528 B/token FP8 or 288 B/token FP4 rows, or passing V41_FP4 as primary k_cache instead of extra_k_cache",
          "Reusing FlashMLASchedMeta after topk_length or extra_topk_length tensor values change (not checked at runtime, silently replaying stale split-KV partitions), passing out-of-range positive decode indices (only -1 is treated as invalid, causing OOB TMA reads), or assuming block_table/cache_seqlens are read by FlashMLA decode",
          "Ignoring transposed FlashMLA decode softmax_lse [b, h_q, s_q] vs out [b, s_q, h_q, d_v], non-multiple-of-64 topk in batchless sparse_prefill_fwd, or the CUDA-only ahead-of-time q_b_proj/wv_proj weight permutation required by the fused norm+RoPE+attn+O-RoPE+cast kernel",
          "Assuming combined skip_softmax and non-none lse_mode work across all FlashInfer Batch-MLA backends without checking declarative MLAPlanCapabilities.supports_skip_softmax_with_lse (_capabilities.py#L96-L122), or letting a CUDA-graph replan switch backend family or silently invalidate captured metadata buffers",
          "Assuming __ldg loads are safe in PDL-chained split-KV combine kernels (combine.cu#L97 avoids __ldg for PDL compatibility), or overlooking odd cluster-divisor sm_count fallbacks in CUTLASS Sm100MlaPersistentTileScheduler"
        ],
        "refusal_point": "Declines to propose an MLA kernel or dispatch rewrite until the exact FlashMLA/FlashInfer revision, GPU architecture, KV-cache byte layout, sparsity/index encoding, and Batch-MLA capability flags (lse_mode, skip_softmax, sinks, packed vs independent-split) are established; refuses to conflate token-level top-k DeepSeek Sparse Attention (DSA) with 3-branch NSA training kernels, claim Ascend support from this CUDA readset, or present upstream author TFLOPS as local validation."
      },
      "recommendations": [
        "Verify the exact MLA KV-cache format and library lineage first: legacy Hopper V3.2 656 B/token fp8_ds_mla (legacy FlashMLA ba89a346 / FlashInfer _sparse_mla_sm90.py) is incompatible with post-2026.09.30 FlashMLA V4.1 SM100 528 B/token FP8 and 288 B/token FP4 extra_k_cache formats.",
        "Audit DeepSeek Sparse Attention (DSA, token-level top-k) API invariants before timing: pre-encoded indices (-1 only for invalid in decode), non-mutated topk_length when reusing FlashMLASchedMeta, h_kv==1, d_qk==512, d_v==512, topk % 64 == 0 in prefill, transposed [b, h_q, s_q] LSE, two-level extra_k_cache validation, and attn_sink scaling semantics.",
        "Separate split-KV work gating and declarative Batch-MLA capability rejection (especially MLAPlanCapabilities in _capabilities.py#L96-L122 for combined skip_softmax + lse_mode, packed vs independent-split views, sinks, and CUDA-graph backend pinning) from kernel-body throughput tuning."
      ],
      "validation_plan": [
        "Verify boundary shapes and guards against a frozen FP32 reference before benchmarking: zero-valid-index queries (-inf max_logits, +inf lse, zero out), -1 sentinel indices without OOB positive entries, topk + extra_topk across the 640 split-KV threshold, enable_batch_invariant=True vs False, topk_length mutations with fresh FlashMLASchedMeta, V41 + V41_FP4 extra_k_cache pairing, attn_sink (+inf/-inf/finite), and FlashInfer capability rejection paths.",
        "Profile the full MLA boundary (KV packing/quantization, metadata planning, core attention, split-KV combine, and any Q dequantization fallback) with nsys/ncu on target SM90/SM100/SM103 hardware, checking CUDA 13.1 vs 13.2+ conversion PTX and post-build register-spill reports before claiming any gain."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no GPU compilation, numerical parity, ncu/nsys profiling, Skill Eval, performance, or service benchmark was executed.",
        "FlashMLA csrc/ascend_kernels/ exists upstream at 98cea922 (Ascend 950 / CANN 9.2.0+) and is explicitly excluded as a readset boundary; CUDA categorization establishes no Ascend/NPU support.",
        "DeepSeek Sparse Attention (DSA) here refers strictly to token-level top-k sparse MLA; 3-branch Native Sparse Attention (NSA) training kernels (compressed + selected + sliding window) are absent from this readset and out of scope.",
        "Historical dependency cards listed in references/sources.md remain untouched; the three pinned upstream snapshots (FlashMLA, FlashInfer, CUTLASS) are independently verified source anchors, not a certified combined runtime stack."
      ],
      "provenance_readsets": [
        "references/mla-kv-formats-and-dsa-contracts.md",
        "references/split-kv-scheduling-and-dispatch.md",
        "references/sources.md",
        "references/source-inventory.json"
      ],
      "references": [
        "../diagnose-attention-bottlenecks/SKILL.md",
        "../reason-hopper-kernels/SKILL.md",
        "../reason-blackwell-kernels/SKILL.md",
        "../reason-moe-kernels/SKILL.md",
        "../../../../playbooks/optimization/kernel-writing-guide/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# Reason about CUDA MLA, FlashMLA, and sparse-MLA (DSA) kernels

Use this procedure to diagnose a CUDA Multi-Head Latent Attention (MLA),
FlashMLA, **DeepSeek Sparse Attention (DSA — token-level top-k sparse MLA)**,
or FlashInfer planned Batch-MLA bottleneck on Hopper (SM90/SM90a) or Blackwell
(SM100/SM100a/SM103/SM103a) and produce one bounded, correctness-first change
proposal. All operational steps are **proposed**; `empirical_validation` is
**not_run**.

This skill covers the **CUDA MLA / FlashMLA / token-level top-k DSA / Batch-MLA
delta** only. Terminology and sibling boundaries:

- **DSA vs NSA:** Every reference to **DSA** here means **DeepSeek Sparse
  Attention (token-level top-k sparse MLA)**. Three-branch Native Sparse
  Attention (NSA) training kernels are absent from this readset and out of
  scope.
- **Readset boundary:** `FlashMLA/csrc/ascend_kernels/` exists upstream at
  `98cea922` (Ascend 950 / CANN 9.2.0+) and is intentionally excluded; CUDA
  categorization carries no Ascend/NPU coverage.
- For foundational attention paper bottlenecks and forward/backward principles,
  consult [diagnose-attention-bottlenecks](../diagnose-attention-bottlenecks/SKILL.md).
- For SM90 TMA/mbarrier/MMA mechanics, consult
  [reason-hopper-kernels](../reason-hopper-kernels/SKILL.md); for SM100
  instruction/TMEM/cluster mechanics, consult
  [reason-blackwell-kernels](../reason-blackwell-kernels/SKILL.md); for CUDA
  MoE kernel contracts, consult
  [reason-moe-kernels](../reason-moe-kernels/SKILL.md); for custom-kernel
  write-or-decline discipline, consult
  [kernel-writing-guide](../../../../playbooks/optimization/kernel-writing-guide/SKILL.md).

Inspect [source qualification and readset boundaries](references/sources.md)
and the [hash-verified source inventory](references/source-inventory.json)
before citing upstream mechanisms.

## Establish the actual MLA contract

Before proposing a kernel, format, or dispatch change, record:

1. **Architecture, toolkit, and library lineage:** SM90/SM90a vs
   SM100/SM100a/SM103/SM103a; CUDA 13.1 (FP32 widening fallback) vs 13.2+
   (native `cvt.rn.bf16x2` for FlashMLA quantized decode); FlashMLA revision
   (legacy `ba89a346` vs post-`2026.09.30` `98cea922` which dropped Hopper and
   V3/V3.2/V4.0 support); FlashInfer and CUTLASS revisions.
2. **Absorbed-KV format and geometry:** `h_q`, `h_kv` (`1` for absorbed MQA),
   latent + RoPE dims (`512 + 64` vs `512` unified quantized, `448 NoPE + 64 RoPE`), `d_v`,
   `bytes_per_token` (`656 B` legacy Hopper V3.2 `fp8_ds_mla`, `528 B` V4.1
   FP8, `288 B` V4.1 FP4 `extra_k_cache`, or `576 B` packed FP8), `page_size`,
   and `stride(1)` contiguity.
3. **Sparsity and index encoding:** Non-sparse Batch-MLA (CSR or contiguous
   `block_tables`) vs token-level top-k DeepSeek Sparse Attention (DSA) with
   pre-encoded `indices` (`page_block_idx * page_block_size + offset`, `-1`
   invalid), `topk`, `extra_topk`, and variable `topk_length`/`extra_topk_length`.
4. **Execution and capability flags:** Prefill vs decode vs CUDA-graph replay,
   packed vs `independent-split` query/KV views, `lse_mode`, `skip_softmax`,
   `attn_sink`, `enable_batch_invariant`, `enable_pdl`, and active kill switches
   (`FLASHINFER_SPECIALIZED_KERNEL_DISABLE`,
   `FLASHINFER_DISABLE_MLA_DECODE_FP8_PAGED_SM90`,
   `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS`).
5. **Full MLA pipeline boundary:** Separate core attention from KV packing /
   FP8 quantization (`mla_kv_pack`), Q dequantization fallback, metadata
   planning (`get_mla_metadata_kernel` or Batch-MLA `plan`), split-KV combine,
   and offline weight permutation (`q_b_proj`/`wv_proj` for fused FlashMLA).

## Choose the next discriminating check

| Observed signal | Inspect and reason about | Small candidate and counter-signal |
| --- | --- | --- |
| Format mismatch, IMA/corrupt logits, or low Hopper FP8 decode throughput | [MLA KV formats and DSA contracts](references/mla-kv-formats-and-dsa-contracts.md): legacy V3.2 `656 B/token` (`ba89a346` + FlashInfer `_sparse_mla_sm90.py`) vs V4.1 SM100 `528 B` FP8 / `288 B` FP4 `extra_k_cache` (`kv_cache_format.h`), `KVCachePart` asymmetric CTA0/CTA1 scales, CUDA 13.2 `cvt.rn.bf16x2`, and Hopper 2-CTA DSM crossover (`~50` cyc dequant vs `~34` cyc MMA) | Align KV-cache producer, `bytes_per_token`, and library lineage (pin `ba89a346` for Hopper/V3.2; never pass `V41_FP4` as primary `k_cache`). Counter-signal: upgrading CUDA from 13.1 to 13.2+ or enabling 2-CTA crossover changes cluster/SM occupancy and requires parity checks against the quantized scale format. |
| Silent wrong output, OOB TMA fault, or shape rejection in DSA prefill/decode | Same reference: `FlashMLASchedMeta` unchecked `topk_length`/`extra_topk_length` value reuse, `-1`-only invalid index check in decode (no upper bound), ignored `block_table`/`cache_seqlens`, C++ `transpose(lse, 1, 2)` returning `[b, h_q, s_q]`, `topk % 64 == 0` in batchless prefill, two-level `extra_k_cache` checks, `attn_sink` scaling, and `q_b_proj`/`wv_proj` permutation | Reallocate/re-init `FlashMLASchedMeta` whenever `topk_length` values change, sanitize invalid decode indices strictly to `-1`, pad prefill `topk` to a multiple of 64, and check `lse` axis order. Counter-signal: re-planning metadata every step adds a single-warp kernel launch; verify register-spill checks rather than blindly setting `FLASH_MLA_SKIP_REG_SPILL_CHECK=1`. |
| Under-utilized SMs on long sparse decode, non-determinism across batching, or combine hazard | [Split-KV scheduling and dispatch](references/split-kv-scheduling-and-dispatch.md): `enable_split_kv = !enable_batch_invariant && !(topk + extra_topk <= 640)` (`sparse_decode.cpp#L229`), single-warp `get_mla_metadata_kernel` (`cur_s_k==0 -> 1`, `fixed_overhead_num_blocks` 5 vs 3), `combine.cu` non-`__ldg` PDL guard, and CUTLASS `Sm100MlaPersistentTileScheduler` `sm_count % cluster_x` fallback | Distinguish intentionally disabled split-KV (`topk + extra_topk <= 640` or `enable_batch_invariant=True`) from scheduler imbalance, and verify `sm_count` divisibility by `size<0>(cluster_shape)`. Counter-signal: forcing split-KV below threshold adds FP32 `lse_accum`/`o_accum` traffic and combine overhead, and changes floating-point reduction order. |
| FlashInfer Batch-MLA rejects `skip_softmax` + `lse`, falls back to `fa2`, or breaks under CUDA Graph | Same reference: declarative `MLAPlanCapabilities` guards in `_capabilities.py#L96-L122` (notably `skip_softmax and lse_mode != "none" and not supports_skip_softmax_with_lse`), packed vs `independent-split` view rejections, 9-backend auto policy, SM100 eager work crossovers favoring `fa2`, experimental opt-in flag, and `_previous_backend_name` CUDA-graph lock | Inspect the exact typed `_BackendPlanUnsupportedError` reason and plan metadata (`lse_mode`, `skip_softmax`, view packing, eager vs graph mode) before switching backends. Counter-signal: disabling LSE or packing split views adds caller/copy obligations; enabling experimental backends via `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1` removes default qualification gating. |
| SM90 FP8-Q decode falls back to BF16-Q stock path, or SM100 KV packing stalls | Both references: `_decode_fp8_sm90.py` fail-closed envelope (`8` q-heads, `512+64`, Page64, uniform `q_len <= 6`, `batch <= 128`, `kv_len <= 262144`, `kv_len >= q_len`, CUDA-graph replan invalidation rules, all-FP8 deterministic arithmetic vs stock BF16-Q) and `mla_kv_pack.py` (`specialized` at 12 local heads vs `cake` on `sm_100a`/`sm_103a`) | Check which single envelope guard or kill switch routed to fallback, and verify local head count + exact `sm_100a`/`sm_103a` target for `mla_kv_pack`. Counter-signal: SM90 all-FP8 decode changes numerical arithmetic class relative to stock BF16-Q-over-dequant-KV, and a geometry-changing CUDA-graph replan invalidates prior captures. |

## Return a reviewable hypothesis

Every MLA optimization or bug-fix proposal must state:

1. Exact GPU architecture, CUDA toolkit version, pinned library revision(s),
   and evidence class (`inspected-source fact`, `upstream author-reported`, or
   `proposed`).
2. Active KV-cache byte layout (`656 B`, `528 B`, `288 B`, or `576 B`),
   sparsity regime (non-sparse Batch-MLA vs token-level top-k DeepSeek Sparse
   Attention), and observed profiler or typed-rejection signal across the full
   `pack/quant -> plan -> attend -> combine` boundary.
3. One bounded candidate change and its memory-traffic, dequantization,
   launch-overhead, occupancy, or numerical-arithmetic trade-off.
4. Explicit counter-signal and stop condition.
5. Next correctness-first verification step covering invalid `-1` indices,
   zero-valid-index rows, `topk + extra_topk` around `640`, fresh vs reused
   `FlashMLASchedMeta`, transposed `lse` shape, `attn_sink` extremes, capability
   rejection behavior (`skip_softmax` + `lse_mode`), and CUDA-graph replan
   semantics before benchmarking on target hardware.
