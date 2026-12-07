---
name: reason-moe-kernels
description: "Reason about CUDA Fused MoE and grouped GEMM inference kernels on Hopper SM90 and Blackwell SM100: MoE grouped layout variants (MGroupedContiguous, PSUM layout with swap_ab, zero-host-sync MGroupedMasked, KGroupedContiguous), mixed TMA+CPASYNC decode loading, MoE-grouped scaling-factor layouts, modular prepare/experts/finalize padding and EP -1 masking, and DeepEP V2.6 SM-budget contention and EPLB skew. Source-derived candidate guidance with empirical_validation not_run and zero Network coverage credit."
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
        "MoE",
        "fused-moe",
        "grouped-gemm",
        "DeepGEMM",
        "DeepEP",
        "CUTLASS",
        "vLLM",
        "MGroupedContiguous",
        "MGroupedMasked",
        "KGroupedContiguous",
        "psum-layout",
        "moe-sf-layout",
        "moe-align-block-size",
        "EPLB",
        "SM90",
        "SM100",
        "kernel"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/deepseek-ai/DeepGEMM",
          "commit": "09e7d8e7edfb12b84042526bff814844b2c1dbbf",
          "paths": [
            "LICENSE",
            "docs/scaling-factor-format.md",
            "csrc/apis/gemm.hpp",
            "csrc/apis/mega_moe_inference.hpp",
            "deep_gemm/include/deep_gemm/scheduler/gemm.cuh",
            "deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh",
            "csrc/jit_kernels/heuristics/sm90.hpp",
            "csrc/jit_kernels/heuristics/sm100.hpp"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "MIT",
          "scope": "Selected MoE grouped GEMM schedulers, SM90/SM100 grouped heuristics, grouped/PSUM/K-grouped scaling-factor contracts, and SM100 Mega-MoE ring-buffer/SF APIs directly inspected; no compilation or GPU execution."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/cutlass",
          "commit": "fec108a57c92430cf2802ca970302ba12fe01e5d",
          "paths": [
            "LICENSE.txt",
            "examples/68_hopper_fp8_warp_specialized_grouped_gemm_with_blockwise_scaling/68_hopper_fp8_warp_specialized_grouped_gemm_with_blockwise_scaling.cu",
            "examples/75_blackwell_grouped_gemm/75_blackwell_grouped_gemm.cu",
            "examples/92_blackwell_moe_gemm/92_blackwell_moe_gemm_fp4_grouped.cu"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "BSD-3-Clause",
          "scope": "Selected Hopper/Blackwell grouped GEMM examples and Blackwell MoE decode mixed TMA (weight A) + CPASYNC (activation B) FP4 grouped example directly inspected; no compilation or GPU execution."
        },
        {
          "type": "git",
          "url": "https://github.com/vllm-project/vllm",
          "commit": "537a79f0fc5ba564d2bef43d54915b2f80f9f77d",
          "paths": [
            "LICENSE",
            "vllm/model_executor/layers/fused_moe/modular_kernel.py",
            "vllm/model_executor/layers/fused_moe/moe_align_block_size.py",
            "vllm/model_executor/layers/fused_moe/deep_gemm_utils.py",
            "vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "Apache-2.0",
          "scope": "Selected modular FusedMoE prepare/experts/finalize boundaries, block-alignment padding and EP -1 masking, DeepGEMM alignment shrinkage/scatter helpers, and locked permute scratch directly inspected; no runtime execution."
        },
        {
          "type": "git",
          "url": "https://github.com/deepseek-ai/DeepEP",
          "commit": "091d508330867de3e77c00c2c1afda14bb6e1219",
          "paths": [
            "LICENSE",
            "README.md",
            "deep_ep/buffers/ep.py",
            "csrc/kernels/ep/api.hpp",
            "deep_ep/include/deep_ep/layout/ep/eplb.cuh",
            "deep_ep/include/deep_ep/layout/ep/token.cuh"
          ],
          "readset": "references/sources.md",
          "identity": "references/source-inventory.json",
          "license": "MIT",
          "scope": "Bounded Accelerator/MoE-pipeline SM-budget contention, do_cpu_sync prefill/decode split, inference_mode topk_idx guard gap, and EPLB skew/prefetch contracts directly inspected; zero Network coverage credit and no RDMA/NVLink transport qualification."
        }
      ],
      "applicability": {
        "scope": "MoE-specific CUDA kernel and serving-pipeline reasoning on SM90/SM90a and SM100/SM100a: MoE grouped GEMM layout variants, mixed TMA+CPASYNC decode loading, MoE-grouped scaling-factor (SF) layouts, modular prepare/experts/finalize padding and EP -1 masking, and DeepEP V2.6 SM-budget/EPLB skew boundaries (Accelerator / MoE-pipeline guidance only, zero Network coverage credit). Non-MoE GEMM scheduling stays with reason-hopper-kernels and non-MoE SM100 MMA/quantization stays with reason-blackwell-kernels.",
        "architectures": [
          "sm90",
          "sm90a",
          "sm100",
          "sm100a"
        ],
        "excluded_mechanisms": [
          "AscendC/TileIR",
          "ROCm/HIP MoE",
          "non-MoE Hopper kernels owned by reason-hopper-kernels",
          "non-MoE SM100 kernels owned by reason-blackwell-kernels",
          "multi-node RDMA/NVLink network transport qualification"
        ],
        "prerequisites": "Confirm the target GPU compute capability (SM90/SM90a vs SM100/SM100a), execution phase (prefill/chunked-prefill vs CUDA-graph decode vs backward wgrad), active-expert count and routing skew distribution, grouped layout mode, operand/scale dtypes, EP shard topology, and frozen numerical and timing boundaries.",
        "input_contract": "GPU architecture and compiler/JIT target, MoE dimensions (num_tokens, topk, num_experts, local_num_experts, hidden, intermediate_hidden), grouped layout mode (contiguous, PSUM, masked, K-grouped, Mega-MoE), activation format (Standard vs BatchedExperts), per-expert token histogram, operand/scale dtypes and layout strides, EP rank/SM-budget split, correctness oracle and end-to-end measurement boundary.",
        "produced_artifact": "A source-qualified, reviewable hypothesis naming one bounded MoE layout, scaling, alignment, modular-dispatch or SM-budget/EPLB change, its padding/SMEM/SM-contention/accuracy trade-off, an explicit counter-signal, a stop condition, and the next correctness-first verification step.",
        "failure_modes": [
          "Assuming MGroupedContiguous, PSUM layout, MGroupedMasked, and KGroupedContiguous share the same padding, zero-fill, or output-accumulation contract, causing silent out-of-bounds reads or wrong reductions",
          "Using per-expert TMA descriptor updates on tiny-batch Blackwell MoE decode instead of mixed TMA (weight) + CPASYNC (activation) or masked/PSUM decode layouts, exposing descriptor-modification latency",
          "Passing untransformed float32 or unaligned per-group SFs to grouped FP8/FP4 GEMMs, silently triggering per-call layout-transform kernels or violating stride(-3), psum_layout, or SM100 Mega-MoE K-major vs M-major ring-buffer SF contracts",
          "Ignoring moe_align_block_size worst-case padding (topk_ids.numel() + num_experts * (block_size - 1)), SM100/SM120 alignment shrinkage in compute_aligned_M_and_alignment, EP -1 rank masking, or locked MoEPermuteScratch capacity limits",
          "Using DeepEP get_theoretical_num_sms under skewed/group-limited gates or neglecting EP SM reservation against grouped GEMM SM counts, or mutating topk_idx under torch.inference_mode where PyTorch version checks are bypassed"
        ],
        "refusal_point": "Declines to propose a grouped MoE rewrite until the actual execution phase, grouped layout mode, per-expert token distribution, SF layout, and prepare/experts/finalize boundary are established; refuses to override sibling SM90/SM100 owners, claim Network transport qualification from DeepEP SM-budget guidance, or report source facts as GPU-validated speedups."
      },
      "recommendations": [
        "Match the MoE grouped GEMM layout and decode loader to the actual phase and token distribution (MGroupedContiguous or PSUM for prefill/dispatch, MGroupedMasked or mixed TMA+CPASYNC for CUDA-graph tiny-batch decode, KGroupedContiguous with in-place c is d for wgrad) before tuning tile heuristics.",
        "Audit MoE-grouped scaling-factor outer strides, PSUM gap-skipping, K-grouped cumsum offsets, and alignment shrinkage (including SM100/SM120 dynamic alignment and Mega-MoE K-major vs M-major ring-buffer SF layouts) against the full prepare-experts-finalize boundary before timing.",
        "Budget DeepEP communication SMs jointly with grouped GEMM SMs (checking balanced-gate assumptions and do_cpu_sync/inference_mode contracts) and address hot-expert skew via aligned EPLB redundancy rather than over-tuning single-matrix tile sizes."
      ],
      "validation_plan": [
        "Verify zero-token experts, single-token experts, non-divisible tails, EP -1 masked tokens, worst-case moe_align_block_size padding, PSUM gap-skipping SFs, and locked MoEPermuteScratch peak-token capacities against a frozen reference before benchmarking.",
        "Profile the full MoE boundary (quantize, dispatch/all-to-all, align/permute, grouped GEMM 1+2, unpermute/reduce, combine) with nsys/ncu on target SM90/SM100 hardware, recording active SM split and effective aligned-vs-raw token waste before claiming any gain."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no GPU compilation, numerical parity, ncu/nsys profiling, multi-node EP run, performance or service benchmark was executed.",
        "DeepEP V2.6 material is strictly scoped to Accelerator / MoE-pipeline SM-budget contention and hot-expert skew guidance, carrying zero Network coverage credit and no RDMA/NVLink transport qualification.",
        "General Hopper grouped scheduling concepts remain owned by reason-hopper-kernels and single-matrix SM100 quantization contracts remain owned by reason-blackwell-kernels; this skill covers only the MoE-specific delta.",
        "The four pinned upstream snapshots (DeepGEMM, CUTLASS, vLLM, DeepEP) are independently verified source anchors and do not certify a compatible combined runtime stack."
      ],
      "provenance_readsets": [
        "references/grouped-gemm-layouts-and-scaling.md",
        "references/moe-dispatch-and-ep-overlap.md",
        "references/sources.md",
        "references/source-inventory.json"
      ],
      "references": [
        "../reason-hopper-kernels/SKILL.md",
        "../reason-blackwell-kernels/SKILL.md",
        "../reason-mla-kernels/SKILL.md",
        "../../../../playbooks/optimization/kernel-writing-guide/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# Reason about CUDA Fused MoE and grouped GEMM kernels

Use this procedure to diagnose a CUDA Fused MoE or grouped GEMM inference
bottleneck on Hopper (SM90/SM90a) or Blackwell (SM100/SM100a) and produce one
bounded, correctness-first change proposal. All operational steps are
**proposed**; `empirical_validation` is **not_run**.

This skill covers the **MoE-specific delta** only. Do not restate sibling
architecture owners here:

- For SM90/SM90a TMA/mbarrier/WGMMA mechanics and general grouped scheduling
  concepts, cross-reference
  [reason-hopper-kernels](../reason-hopper-kernels/SKILL.md).
- For SM100/SM100a UMMA, TMEM budgets, 1-CTA vs 2-CTA cluster MMA, CLC
  scheduling, and single-matrix SM100 FP8/FP4 quantization contracts,
  cross-reference
  [reason-blackwell-kernels](../reason-blackwell-kernels/SKILL.md).
- For CUDA MLA, FlashMLA, token-level top-k DeepSeek Sparse Attention (DSA),
  and FlashInfer Batch-MLA contracts, cross-reference
  [reason-mla-kernels](../reason-mla-kernels/SKILL.md).
- For general custom-kernel write-or-decline rules and verification discipline,
  use [kernel-writing-guide](../../../../playbooks/optimization/kernel-writing-guide/SKILL.md).

Inspect [source qualification and readset boundaries](references/sources.md)
and the [hash-verified source inventory](references/source-inventory.json)
before citing upstream mechanisms.

## Establish the actual MoE contract

Before proposing a kernel or dispatch edit, record:

1. **Architecture and phase:** SM90/SM90a vs SM100/SM100a, JIT/CUTLASS/vLLM/DeepEP
   revisions, and phase (prefill/chunked-prefill with larger per-expert token
   counts, CUDA-graph decode with 0–16 tokens/expert, or backward K-grouped
   wgrad).
2. **MoE geometry and skew:** `num_tokens`, `topk`, `num_experts`,
   `local_num_experts` (under EP), `hidden`, `intermediate_hidden`, and the
   actual per-expert token histogram (active experts, zero-token experts, and
   hottest-expert tail).
3. **Grouped layout and activation format:** DeepGEMM grouped mode
   (`MGroupedContiguous`, `MGroupedContiguousWithPsumLayout`, `MGroupedMasked`,
   `KGroupedContiguous*`, or SM100 Mega-MoE), CUTLASS grouped pointer-array vs
   mixed TMA+CPASYNC decode, and serving activation format (`Standard`
   `[num_tokens, hidden]` vs `BatchedExperts`
   `[num_experts, max_tokens_per_expert, hidden]`).
4. **MoE-grouped SF contract:** operand/scale dtypes, per-group outer stride
   (`stride(-3)`), PSUM gap-skipping vs contiguous SF transform, K-grouped
   `current_sf_k_cumsum`, and (for SM100 Mega-MoE) K-major input SF vs M-major
   ring-buffer SF.
5. **Full pipeline boundary:** separate grouped GEMM time from routing,
   activation quantization, `moe_align_block_size` / scatter-permute,
   unpermute + weighted top-k reduction, EP dispatch/combine SM reservation,
   and EPLB weight prefetch.

## Choose the next discriminating check

| Observed signal | Inspect and reason about | Small candidate and counter-signal |
| --- | --- | --- |
| Decode MoE stalls on tiny per-expert token counts, host-device syncs, or TMA descriptor churn | [Grouped GEMM layouts and scaling](references/grouped-gemm-layouts-and-scaling.md): `MGroupedMasked` (zero host sync), `MGroupedContiguousWithPsumLayout` (`swap_ab` + `UMMA_STEP_N=16`), and CUTLASS Blackwell mixed TMA (weight A) + CPASYNC (activation B) | Match the grouped mode to decode sparsity rather than forcing prefill contiguous layouts or per-expert TMA descriptor updates on 1–4 token experts. Counter-signal: `MGroupedMasked` pads every expert to `max_tokens_per_expert` and wastes memory/compute if one hot expert inflates the max. |
| Unexpected kernel launches, alignment errors, or numeric corruption on grouped FP8/FP4 MoE | Same reference: `stride(-3)` per-group SF contract, `psum_layout` gap-skipping, `c is d` in-place K-grouped accumulation, silent float32-to-packed-UE8M0 transform overhead, and SM100 Mega-MoE K-major vs M-major SF / ring-buffer capacity | Pre-transform grouped SFs into the exact layout expected by the selected grouped mode and verify SM100/SM120 alignment-shrinkage parity (`compute_aligned_M_and_alignment`). Counter-signal: reusing single-matrix SF helpers on PSUM or K-grouped tensors corrupts group boundaries silently. |
| High latency or wasted FLOPs outside GEMM (permute, padding inflation, or post-warmup crash) | [MoE dispatch and EP overlap](references/moe-dispatch-and-ep-overlap.md): vLLM modular `prepare/experts/finalize` boundary, `moe_align_block_size` worst-case padding `topk_ids.numel() + num_experts * (block_size - 1)`, EP `-1` masking, and locked `MoEPermuteScratch` | Audit padded-vs-effective token ratio, check whether `expert_num_tokens_cpu` or `num_groups` shrinkage is passed consistently, and right-size warmup before locking workspace scratch. Counter-signal: shrinking block alignment reduces padding waste but can violate SM90/SM100 MMA/multicast alignment or lower GEMM utilization. |
| Grouped GEMM slows down when overlapped with EP dispatch/combine, or skewed experts stall the tail wave | Same reference (Accelerator / MoE-pipeline scope only; zero Network coverage credit): DeepEP V2.6 non-zero SM requirement (`get_theoretical_num_sms` balanced-gate assumption), `do_cpu_sync` prefill/decode split, `inference_mode` `topk_idx` guard gap, and EPLB aligned redundancy + NVLink weight prefetch | Co-budget EP SMs and grouped GEMM SMs explicitly (checking even SM counts for SM100 2-CTA clusters) and evaluate aligned EPLB redundancy for persistent hot experts. Counter-signal: allocating more SMs to DeepEP or EPLB prefetch steals SMs from grouped GEMM, and `get_theoretical_num_sms` is invalid for skewed/group-limited gates. |

## Return a reviewable hypothesis

Every MoE optimization proposal must state:

1. Exact target architecture (`sm_90a` or `sm_100a`), pinned kernel/framework
   revisions, and evidence class (`inspected-source fact` vs `proposed`).
2. Observed profiler signal across the full `prepare -> experts -> finalize`
   boundary, plus any missing observations (e.g., per-expert histogram or SM
   partition).
3. One bounded candidate change (layout mode, decode loader, grouped SF
   contract, padding/scratch sizing, or SM-budget/EPLB split) and its padding,
   SMEM, SM-contention, or accuracy trade-off.
4. Explicit counter-signal and stop condition.
5. Next correctness-first verification step: check zero-token experts,
   single-token experts, non-divisible tails, EP `-1` masked rows, worst-case
   padding, PSUM/K-grouped SF boundaries, and locked scratch capacities against
   the frozen reference before benchmarking on target SM90/SM100 hardware.
