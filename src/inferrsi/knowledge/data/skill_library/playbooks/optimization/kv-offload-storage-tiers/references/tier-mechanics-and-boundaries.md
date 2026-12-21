# Multi-Tier KV Offload Mechanics and Failure Boundaries

All contracts below are source-derived from `kvcache-ai/Mooncake` @ `a6f4d2eb767117f5f3214486ac26773901ab92dc`, `LMCache/LMCache` @ `341dce2b9881e129ad14df8eba47a65d5feef471`, and `FMInference/FlexGen` @ `004ffef82b46e8dc8685c55d0cdda650bdaf1269` (all Apache-2.0). Engineering inferences are marked **Derived**.

## 1. Mooncake Store (`a6f4d2eb`) Storage & Offload Contracts

- **Replica & allocator model (`allocator.h`, `offset_allocator.h`, `ssd-free-ratio-first-allocation.md`):**
  - `ReplicaType`: `MEMORY=0`, `DISK=1`, `LOCAL_DISK=2`, `NOF_SSD=3`, `ALL=4`, `DFS=100`, `SHARED_NVME_KV=101`.
  - Memory pool uses CacheLib slab allocator; disk offsets use `OffsetAllocator` (32x8 = 256 leaf bins, max single bin ~3.75 GB, rounds allocations up to bin size).
  - Allocation strategies: `random` (default), `free_ratio_first`, `ssd_free_ratio_first` (eventually consistent `used_bytes`, samples up to `min(6 * remaining, total_segments)`). `--enable_cxl=true` overrides to CXL.
- **Eviction & offload config (`eviction/policy.h`, `evictor.h`, `offload_config.h`, `ssd-offload.md`):**
  - Hard-pinned or lease-active keys are never evicted; namespaces do not share cache.
  - Defaults: `enable_offload=false`, `offload_on_evict=false`, `offload_on_evict_async=false`, `offloading_queue_limit=50000`, `offload_cap_ratio=0.5`, `offload_on_evict_stall_ms=30000`, `offload_read_chunk_bytes=0`, `chunk_concurrency=4`, `promotion_on_hit=false` (`promotion_admission_threshold=2`, CountMinSketch).
  - **Incompatibility:** `--offload_on_evict=true` + `--enable_oplog=true` leaves both normal offload enqueue paths inactive because `OpLogReclaimer` preempts `OffloadingReclaimer`.
  - **Two-phase bucket eviction (`BucketStorageBackend`):** `PrepareEviction` selects whole buckets (256 MB / 500 keys) -> batched `BatchEvictDiskReplica` -> `FinalizeEviction` deletes `.meta`, waits up to 10 s for `inflight_reads_ == 0`, then deletes `.bucket`. Auto logical quota = 90% of FS when `<= 0`; `max_physical_bytes` scans `stat.st_blocks * 512` (cached 500 ms) to bound unlinked-bucket drift.
  - **Disk fencing:** `ENODEV`/`ENXIO`/`EROFS`/`ESHUTDOWN` fence immediately (`FILE_READ_FAIL`); `EIO`/`EUCLEAN`/`EBADMSG`/`ENODATA`/`EREMOTEIO`/`EILSEQ`/`ETIMEDOUT`/`ENOLINK` trigger `syncfs`+`fstat`/`stat` probe; `ENOSPC` is ignored. Only `BucketStorageBackend` wires `NotifyDiskError` and `GetObjectDataSize` (required for `enable_ssd_prefetch`).

## 2. LMCache (`341dce2b`) L1/L2, `raw_block`, and Controllers

- **L1 managers (`l1-manager-types.md`, `config.py`, `gds.py`):** `DramL1Manager`, `DevDaxL1Manager`, `GdsL1Manager` (NVMe slab via GDS, no host buffer), `ShadowL1Manager`. Defaults: `trigger_watermark=0.8`, `eviction_ratio=0.2`, `read_ttl_seconds=300`, `write_ttl_seconds=600`, `align_bytes=4096`, `init_size_in_bytes=20 GiB`. Eviction policies: `LRU` (inserts `reversed(keys)` for prefix preservation), `ARC`, `IsolatedLRU` (unregistered `cache_salt` gets 0 bytes), `noop`.
- **Store & Prefetch controllers (`store_policy.md`, `prefetch_controller.md`, `l2_eviction.md`):**
  - Store in-flight L1 budget = `trigger_watermark * (1 - eviction_ratio)` (default `64%`). Locked keys are skipped by eviction until L2 write finishes or `read_ttl_seconds` lapses.
  - Prefetch admission (`--l2-prefetch-inflight-watermark`, default `0.5`): requires `staging_bytes + lookup_bytes + prefetch_locked_bytes + request_bytes <= inflight_watermark * total_bytes` AND `total_bytes - used_bytes - lookup_bytes >= request_bytes`.
  - `L2EvictionController` loops every 1 s and skips any adapter lacking an explicit eviction config block.
- **`raw_block` adapter (`raw_block.md`, `raw_block/core.py`, `key_codec.py`):**
  - Engines: `posix` (default), `io_uring` (required for `use_uring_cmd` and FDP), `spdk` (forces `use_hugepages=True`, reserves 4096 MiB hugepages).
  - Fixed `slot_bytes` (no compaction; payload exceeding one slot fails to store); `meta_total_bytes` (default 256 MiB) holds two full index copies (checkpoint larger than one copy is skipped; changing `meta_total_bytes` invalidates recovery).
  - Batch failure on `io_uring` rolls back every key in that batch; permanent worker error or 30 s stall sets `is_healthy=False` and degrades lookups/loads to zero bitmaps so the engine recomputes.
  - Fixed buffers (`enable_zero_copy=true`) charge `RLIMIT_MEMLOCK` (non-fatal fallback to unfixed `io_uring` on failure). FDP requires `io_uring` + `use_uring_cmd=true`, rejects placement ID `0`, and requires disjoint checkpoint placement ID.
- **Load policy & lazy offload (`kv_load_policy.py`, `eviction_aware.md`):**
  - `KVLoadPolicy.should_load(ctx)` runs before existence lookup (knows `num_lookup_tokens` upper bound, not hit length); multi-server setups take the minimum hit across servers.
  - `EVICTION_AWARE` lazy offload (vLLM `LMCacheMPConnector` with prefix caching) drains when covered block rank `< ceil(max(EMA(alloc), feedforward) * horizon_steps)` (`horizon_steps=2.5`, `max_drain_per_step=64`); idle steps do not drain.

## 3. FlexGen (`004ffef8`) Placement & Overlap (`flex_opt.py`, `pytorch_backend.py`)

- `--percent` takes 6 integers: `[w_gpu, w_cpu, kv_gpu, kv_cpu, act_gpu, act_cpu]`; disk receives `100 - gpu - cpu`.
- Weights are assigned by cumulative midpoint size in `[disk, cpu, gpu]` order; rank `< 2` tensors stay pinned and uncompressed; activations must be 100% on one device (`NotImplementedError` otherwise); mixed KV device forbids `compress_cache`.
- Zig-zag block schedule reuses layer weights across `num_gpu_batches` (`<= 2x` optimal I/O complexity per paper Theorem 4.1) and overlaps `load_weight`, `load_cache`, `store_cache`, hidden transfers, and compute across 3 CUDA streams plus 4 `TorchDisk` copy threads when `--overlap` is enabled.
