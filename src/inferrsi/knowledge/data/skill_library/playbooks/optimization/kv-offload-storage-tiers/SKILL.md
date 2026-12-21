---
name: kv-offload-storage-tiers
description: "Observe, profile, diagnose, configure, optimize, and verify multi-tier KV-cache offload across HBM, host DRAM, and NVMe/SSD using Mooncake Store, LMCache (raw_block, storage controllers, kv_load_policy, lazy offload), and FlexGen: read-vs-recompute crossover framing, bucket/offset-allocator/raw-block persistence and eviction contracts, prefetch/store admission budgets, fragmentation margins, and overlap schedules. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "Apache-2.0",
      "tags": [
        "ssd",
        "ram",
        "nvme",
        "kv-offload",
        "mooncake-store",
        "lmcache",
        "raw-block",
        "flexgen",
        "eviction",
        "prefetch",
        "fragmentation"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/kvcache-ai/Mooncake",
          "commit": "a6f4d2eb767117f5f3214486ac26773901ab92dc",
          "paths": [
            "mooncake-store/include/allocator.h",
            "mooncake-store/include/offset_allocator/offset_allocator.h",
            "mooncake-store/include/eviction/policy.h",
            "mooncake-store/include/eviction/evictor.h",
            "mooncake-store/include/metadata/eviction_index.h",
            "mooncake-store/include/storage_backend.h",
            "mooncake-store/include/file_storage.h",
            "docs/source/design/store/ssd-offload.md",
            "docs/source/design/store/ssd-prefetch.md",
            "docs/source/design/store/ssd-free-ratio-first-allocation.md",
            "docs/source/deployment/ssd/ssd-offload.md",
            "docs/source/performance/mooncake/ssd-offload-benchmark-results.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "Mooncake Store C++ SSD offload lifecycle, Bucket/OffsetAllocator backends, eviction, fencing, and fragmentation benchmark directly inspected; Rust Store-RS cold-tier excluded; no host SSD run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/LMCache/LMCache",
          "commit": "341dce2b9881e129ad14df8eba47a65d5feef471",
          "paths": [
            "lmcache/v1/distributed/config.py",
            "lmcache/v1/distributed/l1_manager/gds.py",
            "lmcache/v1/distributed/l2_adapters/raw_block/core.py",
            "lmcache/v1/distributed/l2_adapters/raw_block/key_codec.py",
            "lmcache/v1/multiprocess/kv_load_policy.py",
            "docs/design/v1/multiprocess/kv_load_policy.md",
            "docs/design/v1/distributed/l1_manager/l1-manager-types.md",
            "docs/design/v1/distributed/l2_adapters/raw_block.md",
            "docs/design/v1/distributed/l2_adapters/l2_eviction.md",
            "docs/design/v1/distributed/storage_controllers/prefetch_controller.md",
            "docs/design/v1/distributed/storage_controllers/store_policy.md",
            "docs/design/integration/vllm/lazy_offload_policy/eviction_aware.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "LMCache 341dce2b L1/L2 tier architecture, raw_block adapter, store/prefetch/eviction controllers, kv_load_policy, and eviction-aware lazy offload directly inspected (distinct from kv-tier-management c3b875a pin); no host run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/FMInference/FlexGen",
          "commit": "004ffef82b46e8dc8685c55d0cdda650bdaf1269",
          "paths": [
            "README.md",
            "flexllmgen/flex_opt.py",
            "flexllmgen/pytorch_backend.py",
            "flexllmgen/opt_config.py",
            "benchmark/flexllmgen/bench_suite.py"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "FlexGen 3-tier --percent placement, zig-zag block schedule, and multi-stream overlap loop directly inspected; throughput-oriented batch regime only; no benchmark executed."
        }
      ],
      "applicability": {
        "scope": "Multi-tier KV-cache offload design, sizing, eviction, and read-vs-recompute gating across HBM, host DRAM, and NVMe/SSD tiers.",
        "hardware": "GPU/NPU inference servers with host DRAM pools and local or shared NVMe/SSD tiers",
        "workload": "Long-context prefix reuse, memory-pool capacity spill, and throughput-oriented offline batch offload",
        "excluded_mechanisms": [
          "Mooncake Store-RS Rust cold-tier implementation (not inspected at pin a6f4d2eb)",
          "Generic unmeasured SSD latency or PCIe bandwidth constants (require target-box measurements)",
          "Online low-latency serving claims using FlexGen (upstream restricts FlexGen to throughput-oriented batch processing)"
        ]
      },
      "recommendations": [
        "Evaluate the read-vs-recompute crossover with measured target-box tier bandwidth, queueing delay, H2D copy time, and prefill FLOP throughput before enabling slow-tier loads; never equate cache hit rate with TTFT improvement.",
        "In Mooncake Store, never combine --offload_on_evict=true with --enable_oplog=true (neither normal offload enqueue path runs), enforce single-client directory ownership for BucketStorageBackend (flock), and set --offload_on_evict_async=true or queue/cap bounds to avoid unbounded in-flight copies.",
        "In LMCache (341dce2b), configure explicit per-adapter L2 eviction blocks and budget L1 for both store in-flight (default 64% = trigger_watermark * (1 - eviction_ratio)) and prefetch admission (default 0.5 watermark); validate raw_block slot_bytes, block_align, and two-copy meta_total_bytes upfront.",
        "Account for allocator fragmentation and rounding overhead (Mooncake OffsetAllocator bins and Bucket physical vs logical bytes, LMCache fixed raw_block slots and quarantined slots, and FlexGen preallocation) instead of sizing storage tiers at 100% nominal capacity."
      ],
      "provenance_readsets": [
        "references/tier-mechanics-and-boundaries.md",
        "references/sources.md"
      ],
      "references": [
        "../../../systems/engines/lmcache/kv-tier-management/SKILL.md",
        "../weight-loading-optimization/SKILL.md",
        "../../../systems/platforms/host/host-memory-management/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no NVMe offload, Mooncake Store, LMCache raw_block, or FlexGen run was executed.",
        "LMCache contracts here are pinned to 341dce2b and must not be merged blindly with kv-tier-management (pinned to c3b875a) without verifying paths at both commits.",
        "Mooncake Rust Store-RS, NvmeKvStorageBackend internals, and LMCache SPDK C++/Rust device internals were not inspected."
      ]
    }
---

# KV-Cache Offload Across Memory and Storage Tiers

Use this candidate skill to evaluate, configure, diagnose, and verify multi-tier
KV-cache offload across HBM, host DRAM, and NVMe/SSD. Contracts are
**source-derived** from `kvcache-ai/Mooncake` @
`a6f4d2eb767117f5f3214486ac26773901ab92dc`, `LMCache/LMCache` @
`341dce2b9881e129ad14df8eba47a65d5feef471`, and `FMInference/FlexGen` @
`004ffef82b46e8dc8685c55d0cdda650bdaf1269` (all Apache-2.0);
`empirical_validation` is **not_run**.

See [tier mechanics and failure boundaries](references/tier-mechanics-and-boundaries.md)
and [source qualification and readset boundaries](references/sources.md) for
complete parameter tables, controller equations, and upstream caveats.

## 1. Frame the read-vs-recompute crossover

1. **Decision inequality (derived from upstream cost terms):** for a prefix hit
   of `hit_tokens` resident only at tier `T`, compare critical-path fetch
   `T_read ~= T_queue + KV_bytes(hit_tokens) / BW_eff(T) + T_stage + T_h2d + T_lock_overhead`
   against `T_recompute ~= prefill_FLOPs(hit_tokens) / F_eff` on the same GPU
   and batch. Serving a slow-tier hit can be slower than recomputing prefill
   (`LMCache kv_load_policy.md`), and a declined load can still trigger
   re-storage into L1.
2. **Prefix continuity rule:** both LMCache `prefix` fetching and Mooncake
   full-attention prefix lookups stop at the first missing chunk. Evicting an
   early chunk invalidates the entire suffix (which is why LMCache LRU inserts
   `reversed(keys)` so later chunks evict first).
3. **Load-gating hook:** LMCache `KVLoadPolicy.should_load(ctx)` runs before
   `submit_prefetch_task` (seeing `num_lookup_tokens`, an upper bound, not
   actual hit length). With multiple MP servers, each decides independently and
   the connector takes the minimum hit, so one declining server forces a miss
   everywhere.

## 2. Configure tier mechanics and avoid known traps

### Mooncake Store (`a6f4d2eb`)

- **Eager vs evict offload:** `--enable_offload=true` defaults to eager offload
  at `PutEnd`; `--offload_on_evict=true` defers to eviction. **Never combine
  `--offload_on_evict=true` with `--enable_oplog=true`** (`OpLogReclaimer`
  preempts `OffloadingReclaimer` so neither enqueue path runs). Use
  `--offload_on_evict_async=true` (requires `offloading_queue_limit * offload_cap_ratio >= 1`)
  to bound in-flight copies.
- **Storage backend choice:**
  - `BucketStorageBackend` (default, 256 MB / 500 keys): enforces one live
    client per directory via `flock`; set `max_physical_bytes` to guard against
    logical-vs-physical drift from unlinked partial buckets. `--enable_ssd_prefetch=true`
    only works on `BucketStorageBackend`.
  - `OffsetAllocatorStorageBackend`: preallocated `kv_cache.data` with 4 KiB
    value alignment; default `eviction_policy=none` fails writes when full
    unless set to `fifo`; persistence defaults to `disabled` (truncates on start).
  - `MOONCAKE_OFFLOAD_USE_URING=true` has **no runtime POSIX fallback** on
    unsupported kernels/seccomp (`INTERNAL_ERROR`).
- **Disk fencing:** fatal errnos (`ENODEV`, `ENXIO`, `EROFS`, `ESHUTDOWN`) fence
  immediately (`FILE_READ_FAIL`); `EIO`/`ETIMEDOUT` probe the filesystem;
  `ENOSPC` does not fence.

### LMCache (`341dce2b`)

- **L1 medium vs L2 adapter:** L1 is not exclusively DRAM — `GdsL1Manager`
  addresses NVMe directly via GPUDirect Storage (no host buffer), alongside
  `DramL1Manager` and `DevDaxL1Manager`. L2 eviction (`L2EvictionController`) is
  **opt-in per adapter** via an explicit eviction config block; adapters without
  it can grow unbounded.
- **L1 capacity budgets:** default store in-flight budget is
  `trigger_watermark * (1 - eviction_ratio)` = `64%` (`0.8 * 0.8`), and
  `PrefetchController` admits requests under `--l2-prefetch-inflight-watermark`
  (default `0.5`) counting `staging_bytes + lookup_bytes + prefetch_locked_bytes`.
- **`raw_block` invariants:** `block_align` must be a power of two; `slot_bytes`,
  `header_bytes` (default 4096), and `meta_total_bytes` (default 256 MiB, two
  copies of the full index) must be aligned; changing `meta_total_bytes`
  invalidates the cache; `use_uring_cmd=true` requires `io_engine="io_uring"`
  and char device `/dev/ngXnY`; fixed buffers charge `RLIMIT_MEMLOCK`; SPDK
  reserves `4096 MiB` of hugepages from `vm.nr_hugepages`.
- **Lazy offload (`EVICTION_AWARE`):** buffers GPU->LMCache stores until blocks
  enter `danger_depth` (`horizon_steps` default `2.5`); does not drain on idle
  steps with zero scheduled tokens.

### FlexGen (`004ffef8`)

- **Throughput-oriented batch regime only:** `--percent` specifies six integers
  `(w_gpu, w_cpu, kv_gpu, kv_cpu, act_gpu, act_cpu)` with disk taking the
  remainder; activations must be 100% on one device and `compress_cache` cannot
  be combined with mixed KV devices. Keep `--overlap` enabled (default) for
  3-stream zig-zag overlap; `--overlap false` serializes all I/O.

## 3. Diagnose, verify, and refusal points

- **Capacity and fragmentation checks:** inspect Mooncake
  `allocation_strategy_bench --workload=size_class_churn` (`1 - largest_free_region / total_free_space`),
  `master_offload_evict_*` metrics, and LMCache `/status`
  (`fixed_buffers_registered`, `quarantined_slot_count`, `usable_capacity_bytes`,
  `worker_error`, `is_healthy`).
- **Refusal points:**
  - Refuse to claim offload improves latency without measured `BW_eff`,
    `T_h2d`, queueing delay, KV byte volume, and same-GPU prefill recompute
    time; report hit rate and TTFT separately.
  - Refuse configs combining Mooncake `offload_on_evict=true` with
    `enable_oplog=true`, sharing one Bucket directory across two live clients,
    or assuming LMCache L2 eviction runs without an explicit adapter eviction
    config.
  - Refuse to apply FlexGen to latency-sensitive small-batch serving or to
    port LMCache `341dce2b` paths onto `kv-tier-management` (`c3b875a`)
    without checking both commits.
