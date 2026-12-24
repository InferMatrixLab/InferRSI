# Serving MoE dispatch, alignment padding, and DeepEP SM-budget / skew boundaries

Status: candidate (`empirical_validation: not_run`). Every mechanism below is
an **inspected-source fact** from pinned `vllm-project/vllm`
(`537a79f0fc5ba564d2bef43d54915b2f80f9f77d`, Apache-2.0) and
`deepseek-ai/DeepEP` (`091d508330867de3e77c00c2c1afda14bb6e1219`, MIT);
operational steps are **proposed**.

> **Coverage boundary:** The DeepEP V2.6 material in §3–§4 is strictly
> **Accelerator / MoE-pipeline SM-budget and hot-expert-skew guidance**. It
> carries **zero Network coverage credit** and does not qualify RDMA, NVLink,
> or multi-node transport behavior.

## 1. Modular Fused MoE pipeline boundary (vLLM)

In `vllm/model_executor/layers/fused_moe/modular_kernel.py`, serving-side MoE
execution is decomposed into explicit interface stages:

`[Router] -> [Quantize-Dispatch (prepare)] -> [Permute-Experts-Unpermute] -> [Combine (finalize)]`

implemented by `FusedMoEPrepareAndFinalizeModular`, `FusedMoEExpertsModular`,
and `TopKWeightAndReduce`. Two incompatible activation contracts cross this
boundary:

- **`Standard` format:** 2D `[num_tokens, hidden]` activations; requires
  explicit sorting/padding/scatter-permute before contiguous grouped GEMM and
  unpermute + top-k weighted reduction after.
- **`BatchedExperts` format:** 3D `[num_experts, max_tokens_per_expert,
  hidden]` activations + per-expert token count vector; matches masked grouped
  GEMM (`MGroupedMasked`) and low-latency EP decode buffers without an extra
  token scatter pass, at the cost of `max_tokens_per_expert` padding.

**Discriminating check (proposed):** Do not tune grouped GEMM tiles in
isolation before confirming whether the serving layer is paying redundant
quantization, format conversion (`Standard` <-> `BatchedExperts`), or
unfused permute/unpermute passes across the modular boundary.

## 2. Alignment padding, EP `-1` masking, shrinkage, and locked scratch

Directly inspecting `moe_align_block_size.py`, `deep_gemm_utils.py`, and
`moe_permute_unpermute.py` surfaces four recurring correctness and performance
hazards:

1. **Worst-case `moe_align_block_size` padding inflation:**
   In `moe_align_block_size.py`, the worst-case aligned token capacity is
   `topk_ids.numel() + num_experts * (block_size - 1)` (capped at
   `topk_ids.numel() * block_size` when `topk_ids.numel() < num_experts`). At
   small decode batch sizes (`topk_ids.numel() << num_experts * block_size`),
   block-aligned contiguous layouts can inflate padded rows by an order of
   magnitude relative to actual routed tokens.
2. **EP rank `-1` masking (`expert_map` / `ignore_invalid_experts`):**
   Under Expert Parallelism, global expert IDs owned by remote ranks map to
   `-1` via `expert_map[expert_ids]`. Both `moe_align_block_size` and
   `batched_moe_align_block_size` must honor `-1` masking (`ignore_invalid_experts`)
   so remote-rank tokens are excluded from local expert histograms and output
   reductions rather than indexing out of bounds or polluting expert 0.
3. **SM100/SM120 dynamic alignment shrinkage (`deep_gemm_utils.py`):**
   In `compute_aligned_M_and_alignment`:
   - When `expert_num_tokens_cpu` is absent, active experts are capped at
     `min(M * num_topk, local_num_experts)`.
   - On SM100/SM120, `alignment_used` may be shrunk below the nominal block
     alignment via `get_theoretical_mk_alignment_for_contiguous_layout(expected_m=M*num_topk, num_groups=local_num_experts)`.
   - Callers that omit `num_groups` or slice workspace/SF buffers with the
     unshrunk nominal `alignment` misalign expert buffers silently.
   - In `_fwd_kernel_ep_scatter_1`, `USE_PSUM_LAYOUT=True` writes logical end
     offsets (`cur_expert_start + cur_expert_token_num`) for PSUM grouped GEMM,
     whereas `USE_PSUM_LAYOUT=False` writes `-1` sentinel slots into padding
     blocks for `MGroupedContiguous`.
4. **Locked `MoEPermuteScratch` capacity (`moe_permute_unpermute.py`):**
   `MoEPermuteScratch.reserve(expanded_rows)` grows persistent sort/permute
   metadata buffers during warmup, then enforces a hard `AssertionError` if a
   subsequent call requests `expanded_rows = num_tokens * topk > max_expanded_rows`
   after `current_workspace_manager().is_locked()` (e.g., after CUDA Graph
   capture / engine warmup lock).

## 3. DeepEP V2.6 SM-budget contention and sync/safety contracts

From `deepseek-ai/DeepEP` (`091d5083`, `README.md`, `deep_ep/buffers/ep.py`,
`deep_ep/include/deep_ep/layout/ep/token.cuh`):

- **Architecture shift (V2.6):** DeepEP V2.6 consolidates dispatch/combine into
  a unified `EPBuffer` built on **NCCL Gin + DeepJIT** (removing V1 NVSHMEM;
  README notes CUDA 13.1+ and NCCL 2.32.3+ prerequisites).
- **Non-zero SM requirement competing with grouped GEMM (`ep.py:463–573`):**
  Zero-SM RDMA EP is unsupported; EP dispatch/combine consumes GPU SMs
  concurrently with overlapped MoE compute. `get_theoretical_num_sms` computes
  an analytical SM count, multiplies by `1.3`, aligns to a multiple of `4`
  (minimum `4`), floors at `max(num_sms, 64)` when
  `prefer_overlap_with_compute=False`, and caps at `num_device_sms // 2 * 2`.
  - **Balanced-gate restriction:** `get_theoretical_num_sms` asserts
    `num_scaleout_topk == 0` and explicitly warns **not** to use its formula
    for DeepSeek-V3.0 group-limited gates or heavily skewed routing.
  - **Cross-check with SM100 2-CTA grouped GEMM:** Because DeepGEMM SM100
    M-grouped requires `desc.num_sms % 2 == 0` to enable 2-CTA clusters
    (`cluster_n = 2`), subtracting an odd number of SMs for communication/other
    streams degrades grouped GEMM to 1-CTA (DeepEP's multiple-of-4 alignment
    preserves evenness when device SM count is even, but custom overrides can
    break it).
- **Prefill vs CUDA-graph decode sync contract (`ep.py:47–56, 649–656`):**
  - `do_cpu_sync=True` is intended for prefill/training where host-visible
    token counts size subsequent allocations.
  - `do_cpu_sync=False` supports CUDA-graph decode with zero host sync by
    returning GPU-side `psum_num_recv_tokens_per_expert`, where `psum[i]`
    equals the aligned cumulative count of experts `0..i-1` plus the actual
    unaligned token count of expert `i` — matching DeepGEMM's
    `MGroupedContiguousWithPsumLayout` directly when `expert_alignment` matches
    DeepGEMM's M-block alignment.
  - `defer_epilogue=True` requires `async_with_compute_stream=True`.
- **Silent `topk_idx` mutation hazard under `torch.inference_mode` (`ep.py:39–42, 104–111`):**
  `topk_idx` must remain immutable while its `EPHandle` is live. Although
  `EPHandle` records `_topk_idx_version` to catch in-place mutation, tensors
  created inside `torch.inference_mode()` have `_topk_idx_version = None`,
  silently bypassing the PyTorch version-counter guard.
- **Token-buffer alignment (`token.cuh`):** `TokenLayout` enforces
  `num_hidden_bytes % kNumTMAAlignmentBytes == 0`, aligns hidden, SF, and
  metadata sections individually to `kNumTMAAlignmentBytes`, and aligns total
  token payload bytes to `kNumRDMAAlignmentBytes` before an optional trailing
  `ptx::mbarrier`.

## 4. EPLB hot-expert skew mitigation (SM-budgeted weight prefetch)

From `deep_ep/buffers/ep.py` (lines 882–968) and
`deep_ep/include/deep_ep/layout/ep/eplb.cuh`:

- **Aligned load-balance planning:** `lb_get_redundancy_mapping(token_alignment=128)`
  computes a `[main, redundant]` physical-slot mapping across an NVLink domain
  using `token_alignment`-aligned token counts (matching grouped GEMM block
  granularity so balancing minimizes wasted aligned blocks, not just raw
  tokens).
- **SM-budgeted NVLink weight prefetch:** `lb_prefetch_weights` transfers up to
  `kNumMaxWeightEntries = 16` weight tensors (`EPWeightList`) using
  `lb_get_theoretical_num_sms()` SMs
  (`align(ceil(max(nvlink_gbs / sm_read_gbs, nvlink_gbs / sm_write_gbs)), 2)`),
  with `num_bytes_per_expert` aligned to `get_num_tma_alignment()`.
- **Bounded task/metadata limits (`eplb.cuh`):** `EPLBSharedMemoryLayout`
  occupies 32 KiB (`kNumBytes = 32 * 1024`), and `LBPrepareSignals` bounds
  routes and experts (`kNumMaxPrepareRoutes = 262144`, `kNumMaxExperts = 2048`)
  with double-buffered `num_tokens_per_rank_expert[2][...]` alternating across
  calls so a faster rank cannot overwrite a peer still executing `lb_aggregate`.

**Counter-signal (proposed):** Enabling EPLB weight prefetch consumes extra
device SMs and redundant-expert HBM capacity; verify that hot-expert tail-wave
skew actually dominates step latency before dedicating SMs and memory to
redundant expert replicas.
