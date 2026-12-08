---
name: reason-blackwell-kernels
description: Reason about Blackwell SM100/SM100a CUDA inference kernels using tcgen05 (UMMA) asynchronous execution, Tensor Memory (TMEM) lifetimes and column budgets, 1-CTA vs 2-CTA cluster MMA, Cluster Launch Control (CLC) scheduling, native dense block scaling (FP8/NVFP4/MXFP4 MMA), and Hopper-to-Blackwell migration pitfalls. Use for a B200/GB200-family kernel diagnosis or an SM90-to-SM100 portability check; candidate guidance with no local GPU validation.
metadata:
  inferrsi: |
    {
      "profile": "local-skill-v1",
      "schema_version": 1,
      "kind": "skill",
      "origin": [
        "original"
      ],
      "status": "candidate",
      "empirical_validation": "not_run",
      "tags": [
        "cuda",
        "Blackwell",
        "SM100",
        "SM100a",
        "B200",
        "GB200",
        "tcgen05",
        "UMMA",
        "TMEM",
        "CLC",
        "TMA",
        "mbarrier",
        "2-CTA",
        "NVFP4",
        "MXFP4",
        "MXFP8",
        "block-scaled-mma",
        "dense-block-scaling",
        "CUTLASS",
        "CuTeDSL",
        "kernel"
      ],
      "sources": [
        {
          "type": "document",
          "url": "https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html",
          "version": "CUDA 12.8.0 / PTX ISA 8.7 (tcgen05, TMEM, clusterlaunchcontrol)",
          "readset": "references/tcgen05-and-tmem.md",
          "scope": "Architecture/ISA contracts for tcgen05.mma (A in SMEM/TMEM, B via SMEM b-desc), TMEM allocation/load/store, 1-CTA/2-CTA cluster semantics, clusterlaunchcontrol, block-scaled mxf4nvf4/mxf8f6f4 instructions, and sm_90a-only wgmma target bounds; reference guidance only, no HTML packaged."
        },
        {
          "type": "document",
          "url": "https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html",
          "version": "CUDA Blackwell Tuning Guide",
          "readset": "references/clc-and-scheduling.md",
          "scope": "Blackwell SM100 execution model, TMEM/SMEM/HBM3e hierarchy and scheduling guidance; vendor documentation reference only, not a measured device envelope."
        }
      ],
      "applicability": {
        "scope": "Blackwell SM100/SM100a CUDA kernel reasoning for tcgen05/UMMA, TMEM budgets and lifetimes, 1-CTA and 2-CTA cluster MMA, CLC dynamic tile scheduling, native hardware dense block scaling (FP8/FP4 MMA), and Hopper SM90-to-SM100 migration diagnosis. CUDA categorization does not certify other GPU architectures, installed libraries, or a combined runtime stack.",
        "architectures": [
          "sm100",
          "sm100a"
        ],
        "excluded_mechanisms": [
          "wgmma",
          "sm90a-only register accumulator pipelines",
          "AscendC/TileIR"
        ],
        "prerequisites": "Confirm the target GPU compute capability (SM100/SM100a), CUDA toolkit and compiler target flags (such as arch=sm_100a), selected kernel/library revision, operand/scale/output dtypes, and frozen correctness and measurement boundaries.",
        "input_contract": "Device and compute capability, compiler target flags, kernel/library revisions, problem shapes/strides/alignment, operand and scale dtypes/layouts, cluster shape (1-CTA vs 2-CTA), epilogue semantics, correctness criterion and profiler boundary.",
        "produced_artifact": "A reviewable, bounded hypothesis naming one SM100 mechanism change, its TMEM/SMEM/register/accuracy trade-off, a counter-signal, a stop condition, and the next correctness-first verification step.",
        "failure_modes": [
          "Compiling only for generic sm_100 without architecture-accelerated sm_100a drops tcgen05/block-scaled instructions or silently falls back to slower kernels",
          "Porting Hopper SM90 register-accumulator tiling/epilogue designs onto SM100 instead of TMEM-backed tcgen05 wastes register capacity and underutilizes SM100 Tensor Cores (sm_90a WGMMA itself cannot run on SM100)",
          "Unmatched tcgen05.alloc/tcgen05.dealloc scopes or missing tcgen05.commit/mbarrier phases cause silent TMEM corruption or deadlock",
          "Selecting 2-CTA cluster MMA on odd or tiny problem grids lowers wave occupancy or adds inter-CTA synchronization overhead",
          "Using NVFP4/MXFP4 block-scaled MMA without matching the hardware scale-factor swizzle layout or end-to-end quantization boundary causes silent numerical corruption or illusory kernel-only speedups"
        ],
        "refusal_point": "Declines to recommend a Blackwell kernel rewrite until the actual SM100a compilation/dispatch path, operand/scale layout contract and profiler bottleneck are established; refuses to project SM100 mechanisms onto Hopper SM90 or treat documentation ceilings as measured gains."
      },
      "recommendations": [
        "Verify that the built and dispatched binary actually targets sm_100a with tcgen05 instructions before diagnosing throughput gaps; never port Hopper register-accumulator tile recipes verbatim to Blackwell (sm_90a WGMMA is not executable on SM100).",
        "Budget TMEM columns, shared-memory input/scale stages, epilogue staging and register counts jointly; prove tcgen05.alloc/commit/ld/dealloc ownership before increasing pipeline depth.",
        "Evaluate 1-CTA versus 2-CTA MMA, CLC dynamic scheduling, and NVFP4/MXFP4 block-scaled paths against the full quantization, layout-conversion, epilogue and tail-wave boundary rather than steady-state MMA alone."
      ],
      "validation_plan": [
        "Verify non-divisible M/N/K tails, short-K loops, stage wraparound, grouped GEMM offsets, odd cluster grids and scale-factor swizzle layouts against a frozen reference before timing.",
        "Inspect generated PTX/SASS and ncu metrics (tcgen05 pipe utilization, TMEM load/store stalls, mbarrier waits, register spills and cluster launch efficiency) on target SM100 hardware before claiming a gain."
      ],
      "limitations": [
        "Candidate guidance with empirical_validation=not_run; no local SM100/B200/GB200 compilation, numerical parity, ncu profiling, performance or service benchmark was executed.",
        "PTX ISA and tuning-guide contracts do not certify specific CUTLASS, CuTe DSL, FlashInfer, Triton, vLLM or SGLang library versions; verify exact mnemonics against the installed CUDA toolkit documentation.",
        "Architecture-specific guidance is restricted to SM100/SM100a; forward compatibility to other compute capabilities is not implied."
      ],
      "provenance_readsets": [
        "references/tcgen05-and-tmem.md",
        "references/clc-and-scheduling.md",
        "references/block-scaled-fp4-fp8.md"
      ],
      "references": [
        "../reason-hopper-kernels/SKILL.md",
        "../reason-moe-kernels/SKILL.md",
        "../reason-mla-kernels/SKILL.md",
        "../diagnose-attention-bottlenecks/SKILL.md",
        "../../../../playbooks/optimization/kernel-writing-guide/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# Reason about Blackwell (SM100) kernels

Use this procedure to turn an observed Blackwell SM100/SM100a inference kernel
bottleneck into one bounded, verifiable change proposal. It does not vendor a
kernel or certify installed library support. All operational tuning steps are
**proposed**; `empirical_validation` is **not_run**.

For Hopper SM90/SM90a kernels (`wgmma`, warpgroup register accumulators, SM90
software persistent scheduling), use
[reason-hopper-kernels](../reason-hopper-kernels/SKILL.md) instead. For CUDA
MLA, FlashMLA V4.1, and token-level top-k DeepSeek Sparse Attention (DSA)
contracts, use [reason-mla-kernels](../reason-mla-kernels/SKILL.md). General
kernel lifecycle and verification discipline remain in
[kernel-writing-guide](../../../../playbooks/optimization/kernel-writing-guide/SKILL.md).

## Establish the actual contract

Before proposing a kernel edit, record:

1. **Architecture and build target:** exact device SKU (e.g., B200/GB200),
   compute capability (`sm_100a` vs generic `sm_100`), CUDA toolkit/PTX ISA
   version, and library/compiler revisions (CUTLASS/CuTe DSL, Triton, FlashInfer).
2. **Executed instruction path:** confirm whether the dispatched kernel actually
   emits `tcgen05.mma` (UMMA) and TMEM operations, or silently fell back to a
   generic forward-compatible MMA path (such as SM80 / `mma.sync`; note that
   `sm_90a` WGMMA is not executable on SM100). A package import or device-name
   check does not prove SM100a codegen.
3. **Problem and precision contract:** exact M/N/K or grouped dimensions,
   strides, alignment, operand/scale/accumulator/output dtypes (BF16/FP16,
   FP8/MXFP8, NVFP4/MXFP4), scale granularity and swizzle layout, cluster shape
   (1-CTA vs 2-CTA), epilogue fusion, and the frozen numerical tolerance.
4. **Measurement boundary:** separate steady-state kernel time from activation
   quantization, scale-factor packing/swizzling, TMA descriptor updates, JIT
   compilation, CUDA Graph capture and host launch latency.

Do **not** map SM100 mechanisms (`tcgen05.mma`, TMEM, 2-CTA MMA, CLC, native
block-scaled NVFP4/MXFP4 MMA) back onto Hopper SM90, and do **not** assume
Hopper register-accumulator tile schedules carry over to SM100 (`sm_90a` WGMMA
is not executable on SM100).

## Choose the next discriminating check

| Observed signal | Inspect and reason about | Small candidate and counter-signal |
| --- | --- | --- |
| Low Tensor Core throughput after porting an SM90 kernel, or unexpected register spills | [tcgen05 and TMEM](references/tcgen05-and-tmem.md): single-thread UMMA issue, TMEM accumulator allocation (`tcgen05.alloc`/`dealloc`), epilogue `tcgen05.ld` staging, and SMEM/TMEM budgets | Move GEMM accumulation from Hopper-style warpgroup registers to TMEM-backed `tcgen05.mma` and rebalance epilogue warps. Counter-signal: oversized accumulator tiles can exhaust TMEM columns or stall epilogue `tcgen05.ld` -> SMEM -> TMA store. |
| TMA/MMA pipeline stalls, deadlocks, or 2-CTA cluster corruption | Same reference: `tcgen05.commit` mbarrier arrival, full/empty stage parity, 1-CTA (`cta_group::1`) vs 2-CTA (`cta_group::2`) peer synchronization and TMA multicast masks | Fix stage ownership and `tcgen05.commit` completion visibility before adding stages. Counter-signal: a long barrier wait can reflect a genuine compute/memory bottleneck or mismatched 2-CTA peer arrival, not insufficient stage depth. |
| Wave quantization, thin/grouped MoE imbalance, or idle SMs on tail tiles | [CLC and scheduling](references/clc-and-scheduling.md): Cluster Launch Control (`clusterlaunchcontrol.try_cancel`/`query_cancel`), 1-CTA vs 2-CTA grid granularity, and SM90-to-SM100 fusion boundary shifts | Compare CLC dynamic work stealing against static persistent scheduling, or switch small-M / thin grids from 2-CTA back to 1-CTA. Counter-signal: CLC adds cancel/query synchronization latency and cannot create parallelism when total tiles are fewer than resident SMs. |
| FP8/MXFP8/NVFP4 numerical drift, or speedup vanishes end to end | [Block-scaled FP4/FP8](references/block-scaled-fp4-fp8.md): hardware block-scaled `tcgen05.mma` scale granularity (16-elem UE4M3 for NVFP4 vs 32-elem UE8M0 for MXFP4/MXFP8), TMEM scale-factor swizzle layout, and online quantization cost | Audit scale-factor layout and block boundaries first; fuse activation quantization + scale packing with the preceding norm/activation op when preprocessing dominates. Counter-signal: narrower FP4 groups raise scale bandwidth and quantization overhead and can fail outlier-heavy layers. |
| Memory-bound or launch-bound small-batch decode on HBM3e | Same reference + [performance-ceiling-analysis](../../../../playbooks/measurement/performance-ceiling-analysis/SKILL.md): check arithmetic intensity vs SM100 ridge point before touching MMA tiles | Reduce DRAM bytes (weight format/NVFP4, fused norm/RoPE/quant, CUDA Graph capture) rather than tuning MMA instruction scheduling. Counter-signal: tuning MMA tiles on a bandwidth- or launch-bound decode op yields zero E2E gain. |

For attention-specific online softmax, mask, KV-cache and quality contracts,
start with
[diagnose-attention-bottlenecks](../diagnose-attention-bottlenecks/SKILL.md);
for Fused MoE grouped GEMM layout variants, mixed TMA+CPASYNC decode loading,
MoE-grouped SF layouts, modular dispatch/padding, and DeepEP SM-budget/skew
boundaries, route to [reason-moe-kernels](../reason-moe-kernels/SKILL.md). Use
this owner's references for dense SM100 execution and dense block scaling
primitives.

## Return a reviewable hypothesis

Every optimization proposal must state:

1. Exact target architecture (`sm_100a`), kernel/library revision and evidence
   class (documentation fact, source fact, or proposed hypothesis).
2. Observed profiler signal and any missing observations.
3. One bounded candidate change and its resource/accuracy trade-off (TMEM
   columns, SMEM bytes, register count, cluster size, scale overhead).
4. Explicit counter-signal and stop condition.
5. Next correctness-first verification step: check non-divisible tails, short K,
   stage wraparound, odd cluster grids, grouped GEMM offsets and scale-factor
   layouts against the frozen reference; inspect PTX/SASS and `ncu` counters on
   SM100 hardware; then measure the full boundary including quantization,
   conversion and epilogue costs.
