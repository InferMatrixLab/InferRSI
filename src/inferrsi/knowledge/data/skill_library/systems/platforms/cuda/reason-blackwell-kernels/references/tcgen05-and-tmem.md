# SM100 `tcgen05.mma` (UMMA) and Tensor Memory (TMEM) contracts

Read this reference when diagnosing Blackwell SM100/SM100a GEMM/attention
pipelines, accumulator resource limits, synchronization stalls or Hopper-to-Blackwell
porting regressions. These are architecture/ISA reasoning contracts; native
SM100 compilation, PTX/SASS inspection and GPU benchmarking remain **not_run**.

## Architectural shift from Hopper SM90 to Blackwell SM100

| Dimension | Hopper SM90 (`sm_90a`) | Blackwell SM100 (`sm_100a`) | Practical implication |
| --- | --- | --- | --- |
| MMA issue model | `wgmma.mma_async` issued cooperatively by a 128-thread warpgroup | `tcgen05.mma` (UMMA) issued asynchronously by a **single thread** | Eliminates warpgroup-wide issue coupling; frees consumer warps to focus on epilogue, softmax or quantization while one warp drives MMA issue. |
| Accumulator storage | Register file (RMEM) across the 128-thread warpgroup | Dedicated on-SM **Tensor Memory (TMEM)** (`tcgen05.alloc`/`ld`/`st`/`dealloc`) | Removes the acute Hopper RMEM pressure from large MMA accumulators, shifting the budget bottleneck to TMEM columns and TMEM-to-RMEM epilogue transfer. |
| Multi-CTA MMA | Thread-block cluster TMA multicast only; MMA stays 1-CTA | Native **1-CTA (`cta_group::1`)** and **2-CTA (`cta_group::2`)** collaborative MMA | 2-CTA shares A/B operands across a CTA pair and doubles effective MMA M/N tile reach, reducing SMEM traffic per CTA at the cost of pair-level coupling. |
| Completion tracking | `wgmma.commit_group` + `wgmma.wait_group` | Explicit mbarrier tracking via `tcgen05.commit` | TMA loads, UMMA execution and epilogue TMEM reads coordinate through uniform mbarrier phase protocols. |

## TMEM lifetime and resource budgeting

Tensor Memory is an explicitly managed on-chip memory space dedicated to
`tcgen05` operands, accumulators and block-scale factors. Treat TMEM as a first-class
resource budget alongside SMEM and registers:

1. **Explicit allocation ownership:** a warp allocates TMEM columns with
   `tcgen05.alloc` and releases them with `tcgen05.dealloc` before kernel exit.
   When dynamic allocation is finished, `tcgen05.relinquish_alloc_permit` lets
   other warps/CTAs proceed without stalling.
2. **Joint budget with epilogue and scales:** budget TMEM columns across:
   - Double-buffered (or multi-stage) MMA accumulators when overlapping the
     mainloop with the epilogue.
   - TMEM-resident A/B operands (when used in TS/TT modes) and block-scale
     factor buffers for MXFP8/MXFP4/NVFP4.
   - Epilogue warp-group `tcgen05.ld` slices moving accumulators into registers
     and then into SMEM/TMA store staging.
3. **Epilogue overlap bottleneck:** freeing registers from accumulation does not
   make the epilogue free. If `tcgen05.ld` + type conversion + TMA store takes
   longer than the mainloop K-reduction (common on short-K or small-batch
   projections), double-buffering TMEM accumulators can hide epilogue latency
   only if enough TMEM columns remain; otherwise it forces smaller tiles or
   lower occupancy.

## Synchronization and 1-CTA vs 2-CTA hazards

Check these invariants before tuning stage counts:

- **Mainloop input stages:** TMA producer warps arrive on full mbarriers with
  exact expected transaction bytes; the UMMA-issue thread waits on the full
  barrier, issues `tcgen05.mma`, and commits completion to the empty/epilogue
  mbarrier via `tcgen05.commit` (with the matching `cta_group` and optional
  multicast mask).
- **2-CTA (`cta_group::2`) alignment:**
  - The cluster shape must contain an even number of CTAs along the paired
    dimension.
  - Both CTAs in the pair must agree on barrier phases, tile coordinates and
    early-exit/tail conditions; asymmetric early returns deadlock the cluster.
  - Verify that the leader CTA issues `tcgen05.mma` and `tcgen05.commit` with
    peer-visible multicast completion so the peer CTA does not read TMEM before
    accumulation finishes.
- **TMEM read/write ordering:** insert `tcgen05.wait::ld` / `tcgen05.wait::st`
  and `tcgen05.fence::after_thread_sync` / `before_thread_sync` where required
  between TMEM accumulator consumption and reuse of the same TMEM columns for
  the next tile.

## Discriminating diagnostic signals

- **High register count or spills on SM100:** check whether the compiled kernel
  fell back to a Hopper WGMMA path or whether epilogue warps materialize an
  entire accumulator tile in registers instead of streaming slices via
  `tcgen05.ld`.
- **Long `mbarrier` / `tcgen05` wait stalls:** separate producer-starved waits
  (HBM/TMA bandwidth bound or too few input stages) from epilogue-starved waits
  (TMEM accumulator slots held by slow epilogue stores or unaligned TMA stores).
- **Correctness failures on multi-tile runs only:** suspect missing phase flips
  on mbarrier reuse, missing `tcgen05.wait::ld` before recycling TMEM columns,
  or asymmetric 2-CTA tail handling.
