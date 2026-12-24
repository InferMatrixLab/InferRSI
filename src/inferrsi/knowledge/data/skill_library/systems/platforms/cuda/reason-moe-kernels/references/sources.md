# Source qualification, readset, and scope boundary

Inspected `2026-12-06`. This skill is a manual, bounded primary-source
distillation across four pinned upstream repositories. It imports no runnable
CUDA/Triton/CUTLASS/DeepEP kernels, benchmark numbers, or GPU qualifications.
All operational recommendations are **proposed**; `empirical_validation` is
**not_run**.

## Source identities

| ID | Repository and immutable commit pin | License (verified file) | Direct inspection scope |
| --- | --- | --- | --- |
| DG | [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf) @ `09e7d8e7edfb12b84042526bff814844b2c1dbbf` | MIT (`LICENSE`) | Grouped GEMM scheduler (`scheduler/gemm.cuh`), SM90/SM100 grouped heuristics (`heuristics/sm90.hpp`, `sm100.hpp`), grouped & Mega-MoE APIs (`apis/gemm.hpp`, `apis/mega_moe_inference.hpp`), Mega-MoE scheduler (`scheduler/mega_moe/inference.cuh`), and scaling-factor layout spec (`docs/scaling-factor-format.md`). |
| CUTLASS | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass/tree/fec108a57c92430cf2802ca970302ba12fe01e5d) @ `fec108a57c92430cf2802ca970302ba12fe01e5d` | BSD-3-Clause (`LICENSE.txt`) | Hopper FP8 blockwise grouped GEMM (`examples/68_hopper_fp8_warp_specialized_grouped_gemm_with_blockwise_scaling`), Blackwell grouped GEMM (`examples/75_blackwell_grouped_gemm`), and Blackwell MoE FP4 grouped decode with mixed TMA (weight A) + CPASYNC (activation B) (`examples/92_blackwell_moe_gemm`). |
| VLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/537a79f0fc5ba564d2bef43d54915b2f80f9f77d) @ `537a79f0fc5ba564d2bef43d54915b2f80f9f77d` | Apache-2.0 (`LICENSE`) | Modular Fused MoE kernel boundary (`modular_kernel.py`), worst-case block alignment and EP `-1` masking (`moe_align_block_size.py`), DeepGEMM alignment shrinkage and scatter/PSUM helpers (`deep_gemm_utils.py`), and locked permute scratch (`moe_permute_unpermute.py`). |
| DEEPEP | [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219) @ `091d508330867de3e77c00c2c1afda14bb6e1219` | MIT (`LICENSE`) | Unified V2.6 `EPBuffer` API (`README.md`, `deep_ep/buffers/ep.py`, `csrc/kernels/ep/api.hpp`), token/mbarrier layout (`layout/ep/token.cuh`), and EPLB task/signal/weight-iterator layouts (`layout/ep/eplb.cuh`). **Strictly scoped to Accelerator / MoE-pipeline SM-budget and hot-expert-skew guidance; zero Network coverage credit.** |

[The hash-verified source inventory](source-inventory.json) retains exact byte
counts, Git blob SHAs, SHA-256 digests, pinned file URLs, and inspection scopes
for all 23 files. External original bytes are not vendored in this package.
Independent repository pins do not certify a compatible combined runtime stack.

## Non-overlap and ownership boundaries

| Topic | Canonical owner | Boundary enforced here |
| --- | --- | --- |
| Dense Hopper SM90 TMA/mbarrier/WGMMA, general grouped scheduling concepts, dense SM90 FP8 scaling | [reason-hopper-kernels](../../reason-hopper-kernels/SKILL.md) | Cross-linked only; not restated. Resolves the `fused MoE` portion of `reason-hopper-kernels/references/sources.md` line 59 without contradicting its existing grouped-scheduling exception. |
| Dense Blackwell SM100 `tcgen05`, TMEM, 1-CTA/2-CTA MMA, CLC, dense SM100 FP8/NVFP4/MXFP4 block scaling | [reason-blackwell-kernels](../../reason-blackwell-kernels/SKILL.md) | Cross-linked only; not restated. This skill adds only MoE-grouped SF outer-stride/PSUM/K-grouped/Mega-MoE and mixed TMA+CPASYNC decode deltas. |
| General custom-kernel write-or-decline & verification workflow | [kernel-writing-guide](../../../../../playbooks/optimization/kernel-writing-guide/SKILL.md) | Cross-linked only; not restated. |
| Multi-node RDMA/NVLink collective transport, NCCL Gin internals, or Network SearchSpace row | Out of scope | DeepEP V2.6 is limited here to GPU SM-budget contention, `do_cpu_sync`/PSUM/handle safety, and EPLB hot-expert skew. Zero Network coverage credit is claimed. |
| Ascend NPU / ROCm HIP MoE kernels | Out of scope | CUDA SM90/SM100 categorization establishes no Ascend or ROCm support. |

## Evidence classes and limits

- **Inspected-source fact:** The pinned file at the recorded commit and Git
  blob SHA directly states the mechanism, formula, alignment rule, or assert.
  This is static source evidence only.
- **Proposed:** Operational diagnostic checks, candidate hypotheses, and tuning
  trade-offs synthesized by InferRSI.
- **Locally unverified (`empirical_validation: not_run`):** CUDA compilation,
  JIT codegen, GPU numerical parity, `ncu`/`nsys` profiling, multi-node EP
  execution, serving throughput/latency, and agent efficacy were not run.
