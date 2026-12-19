# Source Qualification and Readset Boundaries (`kv-offload-storage-tiers`)

Read-only source verification performed via GitHub API on 2026-12-17. No local SSD offload, Mooncake Store, LMCache raw_block, or FlexGen benchmark was executed (`empirical_validation: not_run`).

## Pinned Repositories

1. **`kvcache-ai/Mooncake`** — commit `a6f4d2eb767117f5f3214486ac26773901ab92dc` (2026-12-17, Apache-2.0)
   - Verified paths: `mooncake-store/include/allocator.h`, `mooncake-store/include/offset_allocator/offset_allocator.h`, `mooncake-store/include/eviction/{policy,evictor}.h`, `mooncake-store/include/metadata/{eviction_index,namespace_policy}.h`, `mooncake-store/include/{storage_backend,file_storage}.h`, `mooncake-store/include/config/{offload_config,bucket_backend_config,offload_read_chunk_config}.h`, `mooncake-store/benchmarks/README.md`, `docs/source/design/store/{ssd-offload,ssd-prefetch,ssd-free-ratio-first-allocation}.md`, `docs/source/deployment/ssd/ssd-offload.md`, `docs/source/performance/mooncake/ssd-offload-benchmark-results.md`.
2. **`LMCache/LMCache`** — commit `341dce2b9881e129ad14df8eba47a65d5feef471` (2026-12-17, Apache-2.0)
   - Verified paths: `lmcache/v1/distributed/config.py`, `lmcache/v1/distributed/l1_manager/gds.py`, `lmcache/v1/distributed/l2_adapters/raw_block/{core,key_codec}.py`, `lmcache/v1/distributed/eviction_policy/lru.py`, `lmcache/v1/multiprocess/kv_load_policy.py`, `docs/design/v1/multiprocess/{kv_load_policy,multi_chunk_size}.md`, `docs/design/v1/object-key-identity.md`, `docs/design/v1/distributed/l1_manager/l1-manager-types.md`, `docs/design/v1/distributed/l2_adapters/{overall,raw_block,l2_eviction,nixl_store}.md`, `docs/design/v1/distributed/storage_controllers/{prefetch_controller,store_policy}.md`, `docs/design/integration/vllm/lazy_offload_policy/eviction_aware.md`, `docs/source/mp/{configuration,lazy_offload,l2_storage/raw_block}.rst`.
   - Pin separation: existing `kv-tier-management` pins `LMCache` @ `c3b875a`; paths added at `341dce2b` (`raw_block/`, `storage_controllers/`, `kv_load_policy.py`, `l1_manager/{devdax,gds,shadow}.py`) must not be retrofitted onto `c3b875a`.
3. **`FMInference/FlexGen`** — commit `004ffef82b46e8dc8685c55d0cdda650bdaf1269` (2024-10-28, Apache-2.0)
   - Verified paths: `README.md`, `flexllmgen/{flex_opt,pytorch_backend,opt_config}.py`, `benchmark/flexllmgen/bench_suite.py`; paper arXiv:2303.06865v2 referenced via `docs/paper.md`.

## Exclusions and Qualification Boundaries

- Mooncake Rust store (`mooncake-store/rust/`, `Store-RS`) and `NvmeKvStorageBackend` / `DistributedStorageBackend` internals were not inspected.
- LMCache SPDK C++ (`csrc/storage_backends/raw_block/*`) and Rust (`rust/raw_block/*`) internals were inspected only through design/user documentation.
- No generic SSD latency, PCIe bandwidth, or GPU TFLOPS constants are asserted; all crossover verdicts require target-hardware measurements.
