# SM100 Cluster Launch Control (CLC) and Hopper-to-Blackwell scheduling shifts

Read this reference when diagnosing SM utilization, tail-wave imbalance, grouped
MoE scheduling, or Hopper-to-Blackwell fusion regressions on SM100/SM100a.
Operational choices below are **proposed**; local GPU validation is **not_run**.

## Cluster Launch Control (CLC) vs software persistent scheduling

On Hopper SM90, persistent GEMM kernels launch roughly one CTA per SM and use a
software tile scheduler to iterate across output tiles. Blackwell SM100 adds
hardware-assisted **Cluster Launch Control (CLC)**:

- Launch the full logical grid of CTAs/clusters, and let resident CTAs query the
  hardware scheduler via `clusterlaunchcontrol.try_cancel` and
  `clusterlaunchcontrol.query_cancel` to steal not-yet-launched cluster work
  dynamically.
- **When CLC helps:**
  - Heterogeneous tile costs (e.g., variable-length prefill attention, ragged
    MoE grouped GEMM with skewed token counts per expert, or mixed-cost tiles)
    where static round-robin persistent assignment leaves straggler SMs on the
    last wave.
  - Preserving hardware load balancing across SMs without maintaining complex
    software work-queue atomics in global memory.
- **Counter-signals (when CLC can hurt or give no gain):**
  - Very short-K or tiny-tile kernels where CLC cancel/query round-trips and
    mbarrier coordination add measurable overhead per tile.
  - Grids with fewer total clusters than resident SMs: dynamic work stealing
    cannot invent missing parallelism (consider split-K, smaller tiles, or
    switching from 2-CTA to 1-CTA instead).
  - Cluster-level cancellation must stay uniform across all CTAs in a 2-CTA
    pair; divergent cancel handling corrupts tile ownership or hangs.

## Choosing 1-CTA vs 2-CTA cluster granularity

| Workload shape | Preferred starting hypothesis | Counter-signal to check |
| --- | --- | --- |
| Large prefill GEMM (large M, N, K) | Evaluate **2-CTA (`cta_group::2`)** to amortize TMA A/B loads across the CTA pair and widen the MMA tile | Check if SMEM/TMEM limits drop active clusters or if the grid is not cleanly divisible by the cluster shape. |
| Small-batch decode, thin M, or heavily skewed grouped MoE | Start with **1-CTA (`cta_group::1`)** and smaller M tiles (or swap A/B where layout permits) | 2-CTA doubles minimum cluster footprint and exacerbates wave quantization when active tokens per expert are small. |

## Re-evaluating operator fusion boundaries from SM90 to SM100

Moving a tuned Hopper pipeline to Blackwell changes the balance between compute,
HBM3e bandwidth, and launch latency:

1. **Higher compute-to-bandwidth ratio in FP8/FP4:** dense FP8 and NVFP4
   `tcgen05.mma` throughput rises steeply relative to HBM3e bandwidth, raising
   the ridge point (FLOP/byte). Operations that were compute-bound on SM90 can
   become memory-bandwidth-bound on SM100—especially decode projections and
   low-batch MoE experts.
2. **Launch-bound micro-kernels get exposed faster:** as GEMM and attention
   kernels shorten on SM100, unfused elementwise/norm/RoPE/quantization kernels
   between them occupy a larger fraction of step time. Verify with `nsys` and
   CUDA Graph coverage before rewriting an already fast GEMM.
3. **Always re-run a roofline/SOL check on SM100:** use
   [performance-ceiling-analysis](../../../../../playbooks/measurement/performance-ceiling-analysis/SKILL.md)
   with explicit SM100 rated/datasheet rates and measured kernel times to
   confirm whether the remaining gap is compute, HBM bandwidth, or launch/sync
   overhead before changing tile schedules.
