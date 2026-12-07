# Split-KV tile scheduling and Batch-MLA multi-backend dispatch

All items below are **source-derived inspected facts** (`empirical_validation`
is **not_run**). Multi-kernel PDL/GDC overlap internals remain out of scope;
only the MLA consumer boundary (`combine.cu`) and capability flag
(`supports_enable_pdl`) are recorded here.

## 1. FlashMLA split-KV gating, metadata planner, and combine (`98cea922`)

### Split-KV budget gate (`csrc/api/sparse_decode.cpp#L229,L420-L442`)

On CUDA builds, split-KV decode is controlled by a single explicit gate:

```cpp
bool enable_split_kv = !enable_batch_invariant && !(topk + extra_topk <= 640);
```

- Setting `enable_batch_invariant = true` forces `enable_split_kv = false` so
  floating-point results do not depend on how the batch is partitioned across
  SMs (`flash_mla_interface.py#L108-L110`).
- Even with `enable_batch_invariant = false`, requests whose combined
  `topk + extra_topk <= 640` bypass split-KV to avoid extra accumulator traffic
  and combine kernel launch cost.
- When `enable_split_kv` is `true`, C++ allocates FP32 split intermediates sized
  by `total_num_splits = b + params.num_sm_parts`: `lse_accum
  [total_num_splits, s_q, h_q]` and `o_accum [total_num_splits, s_q, h_q, d_v]`
  (`L422-L424`), then launches `smxx::decode::run_flash_mla_combine_kernel`
  (`L440`).

### Single-warp metadata kernel (`get_decoding_sched_meta.cu#L26-L120`)

- Launches `<<<1, 32, (4*b + 1) * sizeof(int)>>>` (`__launch_bounds__(32, 1, 1)`),
  holding `num_blocks [b]`, `num_splits [b + 1]`, `seqlens_k [b]`, and
  inclusive `last_block_idx [b]` in dynamic shared memory (`L36-L40`).
- Per-request preprocessing (`L43-L57`):
  - If `cur_s_k == 0`, clamps `cur_s_k = 1` so the decode main loop is never
    empty (`L45`).
  - When `HAVE_EXTRA_TOPK` is enabled, rounds primary `cur_s_k` **up** to a
    multiple of `block_size_topk` (`ku::ceil(cur_s_k, block_size_topk)`) before
    adding `extra_topk` / `extra_topk_length[i]` (`L46-L49`).
  - Adds `fixed_overhead_num_blocks` (`5` for Head64, `3` for Head128;
    `sparse_decode.cpp#L67,L103`) per request into `total_num_blocks`, reduced
    across the warp via `__shfl_xor_sync` (`L58-L61`).
- Single-lane greedy assignment (`cute::elect_one_sync()`, `L64-L116`):
  - `payload = ceil_div(total_num_blocks, num_sm_parts) + fixed_overhead_num_blocks` (`L65`).
  - Walks requests `0..b-1`, emitting one `DecodingSchedMeta` per SM partition
    (`KU_STG_256` on `KERUTILS_ENABLE_SM100A`, `L109-L113`).
  - Traps via `KU_TRAP_ONLY_DEVICE_ASSERT(now_req_idx == batch_size &&
    now_block == 0 && now_n_split_idx == 0)` (`L115`) if any KV block remains
    unassigned.

### Split-KV combine kernel (`combine.cu#L88-L98`)

- Calls `cudaGridDependencySynchronize()` (`L88`) to wait for the predecessor
  MLA decode kernel when launched under Programmatic Dependent Launch (PDL).
- **Non-`__ldg` hazard note (`L97`):** Loads `o_accum` via plain `float4`
  dereference rather than read-only cache `__ldg`, with the explicit source
  comment: `// NOTE We don't use __ldg here since it is incompatible with PDL`.
- Reduces `local_lse` across splits in registers / `smem_buf[BLOCK_SIZE_M][MAX_SPLITS]`
  and exits early when `my_num_splits == 1`.

## 2. CUTLASS SM100 MLA schedulers and reduction (`fec108a5`)

From `NVIDIA/cutlass` `examples/77_blackwell_fmha`:

- **`Sm100MlaIndividualTileScheduler`
  (`kernel/sm100_mla_tile_scheduler.hpp#L42-L82`):** Non-persistent 1-tile-per-CTA
  grid `dim3(get<0>(cluster_shape), batch, split_kv)`.
- **`Sm100MlaPersistentTileScheduler` (`L86-L120`):** Persistent grid sized by
  `hw_info.sm_count` over `num_blocks = size<0>(cluster_shape) * batch * split_kv`.
  If the caller passes `sm_count <= 1` **or** `sm_count % size<0>(cluster_shape) != 0`
  (`L109`), it silently falls back to
  `KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id)`
  (`L112`), overriding a caller-intended SM budget cap (important when sharing
  SMs with concurrent kernels).
- **`Sm100FmhaMlaReductionKernel`
  (`kernel/sm100_fmha_mla_reduction.hpp#L49-L100`):** `SharedStorageSize = 0`,
  `MaxThreadsPerBlock = 128`, grid `dim3(kNumHeads, 1, num_batches)`,
  `static_assert(kHeadDimLatent % MaxThreadsPerBlock == 0)` (`L57`), and
  `can_implement` requires `num_batches > 0 && split_kv > 0` (`L96-L99`).
  Supports variable `ptr_split_kv` clamping per sequence (`L68`).
- **Sample harness knobs (`77_blackwell_mla.cu#L75-L87`):** Defaults `page = 1`
  under `#ifdef CPASYNC` vs `page = -1` (non-paged) otherwise, and exposes
  `split_kv`, `is_var_split_kv`, `max_split_kv = 16`, and `is_fused_reduction`.

## 3. FlashInfer planned Batch-MLA multi-backend dispatch (`e50e8b05`)

### 9-backend candidate pool, CSR validation, and CUDA-Graph lock

From `flashinfer/mla/_batch_mla/_auto_policy.py#L55-L119` and `_planning.py#L39-L120`:

- `_AUTO_BACKEND_CANDIDATES` lists 9 concrete backends: `fa2`, `fa3`,
  `trtllm-gen`, `cute-dsl-monolithic`, `cute-dsl-modular`,
  `cute-dsl-rubin-mtp`, `cutlass`, `xqa`, and `cutile` (`L109-L119`).
- **Metadata validation runs first (`_auto_policy.py#L64`):** `plan_args.csr()`
  executes before backend probing so malformed metadata (non-rank-1, non-`int32`,
  non-contiguous, non-zero start, decreasing indptr, or mismatched batch lengths
  in `_planning.py#L39-L120`) fails loudly rather than silently masquerading as
  a backend support refusal.
- **Experimental gate (`_auto_policy.py#L89-L96`):** Any backend with
  `is_experimental=True` is rejected unless
  `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1` is set.
- **CUDA-Graph backend family lock (`L67-L68,L99-L100`):** When
  `plan_args._use_cuda_graph` is `True` and `_previous_backend_name` is already
  set, `candidates` is pinned to `(_previous_backend_name,)` — replanning will
  not silently hop to another backend family and raises immediately on rejection.

### Declarative `MLAPlanCapabilities` rejection guards (`_capabilities.py#L63-L128`)

Why features like **`Batch-MLA` `skip_softmax` combined with LSE** cannot be
enabled uniformly across all backends: every concrete backend publishes a frozen
`MLAPlanCapabilities` dataclass evaluated prior to launch/compile in
`flashinfer/mla/_batch_mla/_backends/_capabilities.py#L96-L122` (full function
`L89-L128`, structural helper `L63-L86`):

1. **Structural view eligibility (`L72-L86`):** `requires_packed_query` and
   `requires_packed_kv_cache` reject `query_kind == "independent-split"` /
   `query_layout == "split"` (and KV equivalents) with a typed
   `_BackendPlanUnsupportedError`.
2. **LSE contract (`L105-L106`):** Rejects when `lse_mode not in capabilities.lse_modes`.
3. **Combined `skip_softmax` + LSE guard (`L107-L115`):**
   ```python
   if (
       skip_softmax
       and lse_mode != "none"
       and not capabilities.supports_skip_softmax_with_lse
   ):
       return f"{backend_name} backend does not support the combined LSE and skip-softmax contract."
   ```
   A backend supporting `skip_softmax` alone **and** supporting `lse_mode != "none"`
   alone can still reject their combination unless `supports_skip_softmax_with_lse`
   is explicitly `True`.
4. **Remaining contract fields (`L116-L127`):** `kv_layouts` (`L116`),
   `output_scales` (`L118`), `scale_modes` (`L120`), `supports_skip_softmax`
   (`L122`), `supports_enable_pdl` when `enable_pdl is True` (`L124`), and
   `supports_sinks` when `use_sinks` is `True` (`L126`).

### Architecture ordering and SM100 eager work crossovers (`_auto_policy.py#L71-L82,L126-L310`)

- **SM80:** prefers `fa2`. **SM90a:** prefers `fa3`, then `fa2`.
- **SM100 / SM103 (`ordered_sm100_backends`, `L138-L264`):** Defines
  `work = heads * sum(q * kv)` and `output_work = heads * total_q`, with
  `small_work = (work <= 2**21 and output_work <= 32768)`. These are heuristic
  performance crossovers, not support restrictions (`L141-L143`):
  - **Eager mode (`not _use_cuda_graph`, `L162-L189`):** Keeps `fa2` ahead of
    `trtllm-gen` on small eager workloads (`small_work and max_kv <= 4096`, or
    secondary limits `work < 5 * 2**20` / `<= 2**22` with `output_work <= 32768`,
    `max_kv < 32768`, `total_kv < 5 * 2**14`, or `max_q == 1` small-batch
    decode) because packed conversion and launch costs erase the packed-kernel
    advantage.
  - **Base-2 LSE near-prefill (`L192-L202`):** Prefers `fa2` before `trtllm-gen`
    in both eager and graph modes for small short-context `base2` LSE requests
    meeting the `near_prefill` predicate.
  - **CUDA-Graph mode (`L203-L243`):** Alternates between `trtllm-gen` (short-context
    prefill / large head counts / small decode `work <= 2**20`) and
    `cute-dsl-monolithic` (longer prefixes, `min_kv >= 8192`, lower head counts).
  - **`cute-dsl-modular` promotion (`L259-L263`):** Inserted before `fa2` on
    larger multi-query eager work (`work >= 5 * 2**20` or `total_kv >= 5 * 2**14`),
    except small-head non-causal uniform `q_len == 4` (`heads <= 16`).
- **SM107 (`_ordered_sm107_backends`, `L267-L310`):** Gates Rubin MTP preference
  on exact FP8 (`e4m3fn` Q/KV/O), `num_heads == 128`, `512 + 64`, `page_size in
  (64, 128)`, causal packed inputs, default scale, no output scale / sinks /
  profiler / `skip_softmax` / `enable_pdl`, `32 <= batch <= 128`, uniform
  `q_len in (2, 4)`, and `min(kv_len) >= q_len`.

## 4. FlashInfer FP8 MLA KV packing (`flashinfer/mla_kv_pack.py#L38-L75`)

- Fixed non-absorbed head geometry for fused concat+FP8-quantize packing:
  `NOPE_DIM = 128`, `ROPE_DIM = 64`, `V_DIM = 128`, saturating to
  `float8_e4m3fn` max.
- Backends `("auto", "specialized", "cake")` with PyTorch fallback and call-time
  kill switch `FLASHINFER_SPECIALIZED_KERNEL_DISABLE`:
  - `specialized`: hand-written CUDA (`1` warp/token, compiled for compute
    capability `>= 10.0`), with a fully unrolled 12-local-head variant; selected
    by `"auto"` only for `_SPECIALIZED_AUTO_HEADS = frozenset({12})`.
  - `cake`: generated Cake programs targeting **exact `sm_100a` / `sm_103a`**
    (`8` warps / 256 threads per CTA, warp-level `head_group` planning); preferred
    by `"auto"` for all other head counts, falling back to `specialized` or
    PyTorch when layout or target mismatches.
