# MoE grouped GEMM layouts, decode loading, and grouped scaling factors

Status: candidate (`empirical_validation: not_run`). Every mechanism below is
an **inspected-source fact** from pinned `deepseek-ai/DeepGEMM`
(`09e7d8e7edfb12b84042526bff814844b2c1dbbf`, MIT) and `NVIDIA/cutlass`
(`fec108a57c92430cf2802ca970302ba12fe01e5d`, BSD-3-Clause); operational tuning
recommendations are **proposed**.

Dense Hopper grouped scheduling concepts remain in
[reason-hopper-kernels](../../reason-hopper-kernels/SKILL.md) and dense
Blackwell SM100 `tcgen05` / FP8 / NVFP4 block-scaling contracts remain in
[reason-blackwell-kernels](../../reason-blackwell-kernels/SKILL.md). This
reference captures only the **MoE-specific grouped delta**.

## 1. DeepGEMM grouped GEMM layout modes

In `deep_gemm/include/deep_gemm/scheduler/gemm.cuh` and `csrc/apis/gemm.hpp`,
DeepGEMM separates MoE grouped GEMMs into four distinct layout contracts rather
than one generic grouped kernel:

| Layout mode | Index / offset contract | Padding & skip semantics | Primary workload fit |
| --- | --- | --- | --- |
| `MGroupedContiguous` | `grouped_layout[m_block]` holds expert index per aligned M-block | Blocks with negative index (`-1`) are skipped; each active expert occupies an integer multiple of `BLOCK_M` | Prefill / chunked prefill where tokens are already scattered into aligned contiguous buffers |
| `MGroupedContiguousWithPsumLayout` | `grouped_layout[g]` holds the **unaligned end offset** of expert `g` inside an aligned padded layout; `last_psum_m = align(current_psum_m, BLOCK_M)` advances to the next expert's aligned start | Computes valid rows inside each block; when `kSwapAB=true` and `not kEnsureZeroPadding`, `get_aligned_effective_m_in_block` rounds effective valid rows up to `UMMA_STEP_N = 16` | Decode / EP-dispatched batches (directly matches DeepEP `psum_num_recv_tokens_per_expert`) without per-block index arrays |
| `MGroupedMasked` | Fixed 3D `[num_groups, max_m, K]` tensor + device array `masked_m[g]` giving actual valid tokens per expert | Scheduler skips empty M-blocks dynamically on device with **zero host-device sync** | CUDA-Graph-captured decode with static tensor shapes and small dynamic per-expert token counts |
| `KGroupedContiguous` / `KGroupedContiguousWithPsumLayout` | Grouped along reduction dimension `K` (e.g., backward weight gradient) with `ks` or prefix-sum offsets | Requires `kKAlignment % 128 == 0` (FP8) or `256` (FP4); requires non-`None` FP32 `c`; passing `c is d` accumulates in-place and avoids a full `d.copy_(c)` (`csrc/apis/gemm.hpp`) | Backward MoE wgrad and K-grouped reductions |

### SM90 vs SM100 grouped heuristics and multicast asymmetry

From `csrc/jit_kernels/heuristics/sm100.hpp` (lines 34–46), `sm90.hpp`, and
`scheduler/gemm.cuh` (lines 122–135):

- **SM100 M-grouped `swap_ab = true`:** On Blackwell SM100, M-grouped layouts
  unconditionally set `swap_ab = true`, `block_n = 128`, and
  `block_m = get_mk_alignment_for_contiguous_layout()`. Swapping A and B maps
  the variable per-expert token dimension `M` onto UMMA's `N` dimension, fixing
  UMMA's `M` dimension (`layout_ad_m = 128`) while enabling `store_block_m = 16`
  (`UMMA_STEP_N = 16`) granularity on variable-M expert tails.
- **SM100 2-CTA cluster gate:** SM100 M-grouped enables `cluster_m = 1,
  cluster_n = 2` only when `ceil_div(desc.n, 128) % 2 == 0` **and**
  `desc.num_sms % 2 == 0`. If EP overlap leaves an odd SM budget for grouped
  GEMM, SM100 silently drops from 2-CTA to 1-CTA.
- **Dynamic multicast disable is SM90-only:** In `scheduler/gemm.cuh`,
  `#if __CUDA_ARCH__ < 1000` allows Hopper SM90 to dynamically disable TMA
  multicast on odd group tails (`(m_block_idx == num_m_blocks - 1)`). On
  Blackwell SM100, 2-CTA MMA pairs cannot dynamically turn off 2-CTA multicast
  mid-wave; multicast eligibility must hold cleanly across the cluster schedule.
- **SM90 grouped multicast limits (`sm90.hpp`):** For `MGroupedMasked` and
  `MGroupedContiguousWithPsumLayout`, multicast requires
  `ceil_div(desc.n, block_n) % (cluster_m * cluster_n) == 0`; for
  `KGroupedContiguous`, multicast is disabled whenever `num_groups > 4`.

## 2. CUTLASS grouped GEMM vs Blackwell MoE mixed TMA+CPASYNC decode

Directly inspecting three CUTLASS examples (`fec108a5`) clarifies why dense
pointer-array grouped GEMMs diverge from MoE decode kernels on Blackwell:

1. **SM90 FP8 blockwise grouped GEMM (`examples/68_hopper_fp8_warp_specialized_grouped_gemm_with_blockwise_scaling`):**
   Uses `GroupProblemShape` and SM90 on-the-fly device TMA descriptor
   modification (`CUTLASS_ARCH_MMA_MODIFIABLE_TMA_SM90_SUPPORTED`) across
   groups with `1x128x128` blockwise scaling.
2. **SM100 grouped GEMM (`examples/75_blackwell_grouped_gemm`):**
   Uses device-side TMA descriptor modification across groups, selecting
   between `KernelPtrArrayTmaWarpSpecialized1SmSm100` and `2SmSm100`.
3. **SM100 MoE FP4 grouped decode (`examples/92_blackwell_moe_gemm/92_blackwell_moe_gemm_fp4_grouped.cu`):**
   Uses **mixed TMA for weight matrix A + CPASYNC (`cp.async`) for activation
   matrix B**. In MoE decode, per-expert token counts are tiny and highly
   variable across experts; loading variable-length activations via CPASYNC
   avoids frequent per-expert TMA descriptor modification overhead while still
   streaming large fixed-shape expert weights via TMA.

**Discriminating check (proposed):** When profiling SM100 MoE decode with
`<= 16` average tokens per active expert, check whether the kernel is paying
per-group TMA descriptor update overhead on variable activation rows rather
than using a mixed TMA+CPASYNC loader or a masked/PSUM layout.

## 3. MoE-grouped scaling-factor (SF) contracts

Dense Blackwell UE8M0/UE4M3 packing rules live in
[reason-blackwell-kernels/references/block-scaled-fp4-fp8.md](../../reason-blackwell-kernels/references/block-scaled-fp4-fp8.md).
The **MoE-grouped delta** verified in `DeepGEMM/docs/scaling-factor-format.md`
and `csrc/apis/mega_moe_inference.hpp` adds four grouped-specific constraints:

1. **Per-group outer stride (`stride(-3)`):** For 3D grouped weight or
   activation scale tensors `[num_groups, ...]`, the outer group stride must
   satisfy `stride(-3) == stride(-1) * size(-1)` (contiguous across groups in
   the packed minor layout) so device group indexing does not read across
   adjacent experts.
2. **PSUM gap-skipping during SF transformation:** Under
   `MGroupedContiguousWithPsumLayout`, padding gaps exist between each
   expert's logical end offset and the next `BLOCK_M`-aligned start. Calling
   `transform_sf_into_required_layout` without `psum_layout` misaligns scale
   blocks across experts; passing `psum_layout` skips inter-expert alignment
   gaps cleanly.
3. **K-grouped SF offset tracking:** Under `KGroupedContiguous*`, each group's
   K-slice advances the scale tensor via `current_sf_k_cumsum` rather than a
   fixed per-group stride.
4. **Silent per-call transform and exact power-of-2 guard:** Passing raw
   `float32` scaling factors to DeepGEMM APIs silently triggers an extra
   layout/UE8M0 transform kernel on every call; additionally, UE8M0 conversion
   enforces exact power-of-2 values via the device check
   `(value & 0x807fffffu) == 0`.

## 4. SM100 Mega-MoE fused L1→L2 ring-buffer and SF contracts

In `DeepGEMM/csrc/apis/mega_moe_inference.hpp` and
`deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh`, the persistent
single-kernel SM100 Mega-MoE (fusing Linear1, activation/quantization, and
Linear2 across routed and optional shared experts) adds explicit layout and
deadlock-avoidance contracts:

- **Asymmetric SF majors:** Input activations `x_sf` must be **K-major**,
  whereas intermediate ring-buffer scale buffers `l1_acts_sf` and `l2_acts_sf`
  must be **M-major**.
- **Shape and ring alignment:** `hidden % 256 == 0` and
  `(intermediate_hidden * 2) % 256 == 0` (matching `kMegaMoEBlockN = 128` and
  `kNumCTAsPerCluster = 2` in `get_num_max_live_pool_blocks`; API checks
  `hidden % 128 == 0`, `intermediate_hidden % 128 == 0`, and
  `num_sf_ring_tokens % 4 == 0`).
- **L1→L2 deadlock and ring-generation parity:** `get_num_l1_warmup_waves`
  forces enough L1 warmup waves so that when `num_l1_n_clusters >
  num_l2_n_clusters`, interleaved scheduling never stalls waiting on unissued
  L1 blocks. `L2KBlockDependency` signals finished L1 N-blocks by XOR-toggling
  bits in a 64-bit mask (`ptx::red_xor_rel`, `kNumL1BlockNs <= 64`) and waits
  via `ptx::ld_acq_gpu` + `ptx::fence_async_global()`. Because parity alternates
  across ring generations (`generation_idx & 1`), the ring pool capacity must
  be at least `get_num_max_live_pool_blocks(...)` so a fast producer cannot
  wrap and corrupt an unread L2 generation.
