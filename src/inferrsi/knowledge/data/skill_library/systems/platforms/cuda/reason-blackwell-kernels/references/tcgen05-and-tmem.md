# SM100 `tcgen05.mma` (UMMA) and Tensor Memory (TMEM) contracts

Read this reference when diagnosing Blackwell SM100/SM100a GEMM or attention
pipelines, accumulator resource limits, synchronization stalls or Hopper-to-Blackwell
porting regressions. These are architecture/ISA reasoning contracts (verify exact
mnemonics against the installed CUDA toolkit PTX ISA documentation); native
SM100 compilation, PTX/SASS inspection and GPU benchmarking remain **not_run**.

## Architectural shift from Hopper SM90 to Blackwell SM100

| Dimension | Hopper SM90 (`sm_90a`) | Blackwell SM100 (`sm_100a`) | Practical implication |
| --- | --- | --- | --- |
| MMA issue model | `wgmma.mma_async` issued cooperatively by a 128-thread warpgroup | `tcgen05.mma` (UMMA) issued asynchronously by a **single thread** | Removes warpgroup issue coupling; consumer warps handle epilogue/softmax while one warp issues MMA. |
| Accumulator storage | Register file (RMEM) across 128 threads | Dedicated on-SM **Tensor Memory (TMEM)** (`tcgen05.alloc`/`ld`/`st`/`dealloc`) | Removes Hopper RMEM accumulator pressure; shifts limits to TMEM columns and epilogue TMEM-to-RMEM reads. |
| Multi-CTA MMA | Cluster TMA multicast only; 1-CTA MMA | Native **1-CTA (`cta_group::1`)** and **2-CTA (`cta_group::2`)** collaborative MMA | 2-CTA shares operands across a CTA pair, doubling tile reach and cutting per-CTA SMEM traffic at pair-sync cost. |
| Completion tracking | `wgmma.commit_group` + `wgmma.wait_group` | Explicit mbarrier tracking via `tcgen05.commit` | TMA loads, UMMA execution and epilogue TMEM reads share uniform mbarrier phase protocols. |

## TMEM lifetime and resource budgeting

Tensor Memory is an explicitly managed on-chip memory space dedicated to
`tcgen05` operands, accumulators and block-scale factors. Treat TMEM as a first-class
resource budget alongside SMEM and registers:

1. **Explicit allocation ownership:** a warp allocates TMEM columns via
   `tcgen05.alloc` and frees them via `tcgen05.dealloc` before exit; call
   `tcgen05.relinquish_alloc_permit` once dynamic allocation completes.
2. **Joint budget across TMEM and SMEM:** per the
   [PTX `tcgen05.mma` contract](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#tensorcore-5th-generation-instructions-tcgen05-mma),
   matrix A may reside in shared memory (`a-desc`) or TMEM (`tmem-a`, SS/TS),
   while **matrix B data always comes from shared memory (`b-desc`)** (no TT
   matrix-data mainloop). Budget the two spaces separately:
   - **TMEM columns:** multi-stage MMA accumulators, optional TMEM **matrix A**
     (TS mode only), and—for block-scaled `tcgen05.mma` (MXFP8/MXFP4/NVFP4)—
     **A and B scale-factor tensors** (distinct from SMEM-resident B matrix data).
   - **SMEM bytes:** **matrix B** input stages (always via `b-desc`), matrix A
     stages (SS mode), and epilogue TMA store staging after `tcgen05.ld`.
3. **Epilogue overlap bottleneck:** freeing accumulator registers does not make
   the epilogue free. When `tcgen05.ld` + conversion + TMA store exceeds the
   mainloop K-reduction (short-K or small-batch ops), double-buffering TMEM
   accumulators hides latency only if enough TMEM columns remain.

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

- **High register count or spills on SM100:** inspect the actually dispatched
  kernel and generated SM100 PTX/SASS. Do **not** look for a Hopper WGMMA
  fallback—[`wgmma.mma_async`](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)
  requires architecture-specific `sm_90a` and is not forward-compatible to SM100
  ([Hopper Compatibility Guide](https://docs.nvidia.com/cuda/hopper-compatibility-guide/)).
  Instead, check whether dispatch fell back to a generic forward-compatible MMA
  path (such as `mma.sync` / SM80-style register accumulation) or whether
  epilogue warps materialize an entire accumulator tile in registers instead of
  streaming slices via `tcgen05.ld`.
- **Long `mbarrier` / `tcgen05` wait stalls:** separate producer-starved waits
  (HBM/TMA bandwidth bound or too few input stages) from epilogue-starved waits
  (TMEM accumulator slots held by slow epilogue stores or unaligned TMA stores).
- **Correctness failures on multi-tile runs only:** suspect missing phase flips
  on mbarrier reuse, missing `tcgen05.wait::ld` before recycling TMEM columns,
  or asymmetric 2-CTA tail handling.
