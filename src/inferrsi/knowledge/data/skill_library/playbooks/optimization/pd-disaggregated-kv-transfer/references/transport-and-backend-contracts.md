# Mooncake Transfer Engine & NIXL Transport Contracts Reference

All symbols, defaults, and failure contracts below were verified directly via
GitHub API against `kvcache-ai/Mooncake` @ `a6f4d2eb767117f5f3214486ac26773901ab92dc`
(Apache-2.0) and `ai-dynamo/nixl` @ `463d30455e2a09273c6067038fd0be93dfd0d51b`
(Apache-2.0) on 2026-12-17. Empirical validation is `not_run`.

## 1. Mooncake Transfer Engine (`mooncake-transfer-engine/`)

### 1.1 Transport routing and silent TCP fallback

- **`MultiTransport::selectTransport` (`src/multi_transport.cpp`):** routes by
  target segment `protocol`. Mixed-protocol segments (comma-separated, e.g.
  `rdma,hip`) select per request by buffer offset with priority:
  `hylink` (5) > `hip`/`maca`/`musa`/`shm` (4) > `cxl` (3) > `rdma` (2) > `tcp` (1).
  `MC_DISABLE_HYLINK/HIP/MACA/MUSA` zero out the respective priority.
- **Locality gate (`include/multi_transport_locality.h`):**
  `isLocalIpcReachableTarget(segment_name, local_server_name)` skips
  `hip`/`musa`/`shm` for cross-host targets so mixed segments fall through to `rdma`.
- **Init & fallback (`src/transfer_engine_impl.cpp`):**
  - `MC_FORCE_TCP`: installs TCP only (fails if `USE_TCP` not compiled).
  - `MC_FORCE_SHM` (without `ENABLE_MULTI_PROTOCOL`): SHM only.
  - Auto-discovery loads `MC_CUSTOM_TOPO_JSON` if set, else `local_topology_->discover(...)`.
  - Default non-NVLink branch: installs RDMA if `getHcaList().size() > 0 && !MC_FORCE_TCP` or `MC_FORCE_HCA`; otherwise installs TCP and logs `"Using TCP transport (no HCA detected)"`.
  - NVLink/MUSA branch: `MC_INTRANODE_NVLINK` -> `nvlink_intra`; `MC_FORCE_MNNVL` or (`no_hca && !MC_FORCE_HCA`) -> `nvlink`/`musa` when compiled; else falls through to TCP.
  - `USE_EFA`: installed before per-build fallback so EFA+NVLink builds do not fall back to TCP or non-EFA NICs.
  - `isTcpOnly()` ignores `shm` and returns true only when `tcp` is the sole remaining transport.

### 1.2 Topology, RDMA registration, and config levers

- **`Topology::discoverCudaTopology` (`src/topology.cpp`):** maps each `cuda:N`
  to `preferred_hca` (same-NUMA, minimum `getPciDistance`) and `avail_hca` (all
  remaining HCAs). `selectDevice(storage_type, retry_count, device_filter)` picks
  from `preferred_hca` when `retry_count == 0` (round-robin unless
  `MC_PATH_ROUNDROBIN=0/false`), and walks `preferred_hca` then `avail_hca` via
  `(retry_count - 1) % total` on `retry_count > 0`.
- **RDMA registration (`src/transport/rdma_transport/rdma_transport.cpp`):**
  - Exports one `dma_buf` fd for GPU buffers and imports into each NIC PD; host memory uses `ibv_reg_mr`.
  - Buffers larger than `max_mr_size` split into multiple MRs / `BufferDesc` entries (avoids silent `ibv_reg_mr` truncation and `IBV_WC_REM_ACCESS_ERR`).
  - HugeTLB sub-view fallback (`transfer_engine.h` L176-192): retries over enclosing huge pages on `EINVAL`; rkey covers full huge pages.
  - `enableMemoryRegistrationReuse()`: rejected if `nvmeof` or `barex` is installed (`supportsRegistrationReuse`); must not run concurrently with registration.
- **Key config levers (`include/config.h`, `src/config.cpp`):**

| Env / Lever | Default | Verified Contract |
| --- | --- | --- |
| `MC_RDMA_NIC_SELECTION` | `all` | `local` restricts GPU MR registration to `preferred_hca` (zero keys on skipped HCAs; fails closed if none). |
| `MC_RDMA_DATA_DIRECT_PAIRING` | off | With `MC_RDMA_DATA_DIRECT`, fail-closed (`ERR_DEVICE_NOT_FOUND`) if any NIC/GPU lacks pairing. |
| `MC_ENABLE_HCA_PEER_AFFINITY` / `MC_ENABLE_DEST_DEVICE_AFFINITY` / `MC_RDMA_WRITE_PREFER_DEST_NIC` | off | `config.cpp` rejects `MC_RDMA_WRITE_PREFER_DEST_NIC` + `MC_ENABLE_HCA_PEER_AFFINITY` and `MC_ENABLE_HCA_PEER_AFFINITY` + `MC_ENABLE_DEST_DEVICE_AFFINITY`. |
| `MC_MAX_CONCURRENT_REG_MR` | `0` (unbounded) | Bounds concurrent registrations inside `registerLocalMemoryBatch`. |
| `MC_SLICE_SIZE` / `MC_RETRY_CNT` / `MC_WORKERS_PER_CTX` | `65536` / `9` / `2` | RDMA slice size, failover retries, and per-context worker threads. |
| `MC_NUM_QP_PER_EP` / `MC_CONN_PAUSE_TTL_MS` / `MC_CONTEXT_PAUSE_TTL_MS` | `2` / `0` / `5000` | QP count per endpoint and endpoint/RNIC circuit-breaker pauses. |
| `MC_TCP_LANES_PER_PEER` / `MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER` / `MC_TCP_ADMISSION_TIMEOUT_MS` | `4` / `1024` / `1000` | Per-peer TCP lanes and queue bounds (`num_io_threads_=1`; failure counters `QUEUE_FULL`, `QUEUE_TIMEOUT`, etc.). |

### 1.3 Completion, cancellation, and notifications

- `TransferStatusEnum`: `WAITING`, `PENDING`, `INVALID`, `CANCELED`, `COMPLETED`, `TIMEOUT`, `FAILED`.
- `tryParallelBatchTransfer` / `transferSyncBatch`: `Status::OK()` does not imply every task succeeded; check `info.allCompleted(states, COMPLETED)` and `info.all_drained` before reusing buffers.
- `freeBatchID`: `OK` or `BatchCleanupDeferred` invalidates the batch ID; deferred cleanup means in-flight work may still own buffers.
- `cancelBatch`: best-effort; RDMA cancels unposted slices only (posted WRs may still complete); TENT returns `NotImplemented`.
- `sendNotifyByID` / `sendNotifyByName`: RDMA success means queued on the notification QP, not remote delivery; TCP fallback is synchronous.
- Classic TE vs TENT: `TransferRequest` fields `transport_hint`, `producer_event`, `intent_type`, `priority` are TENT-only; `nic_hint` is advisory for classic RDMA/barex initial submission.

## 2. NIXL (`src/api`, `src/core`, `src/plugins/{ucx,mooncake,cuda_gds}`)

### 2.1 Agent lifecycle, backend preference, and memory sections

- Memory types (`nixl_types.h`): `DRAM_SEG`, `VRAM_SEG`, `BLK_SEG`, `OBJ_SEG`, `FILE_SEG`.
- Backend preference (`src/core/nixl_agent.cpp`): creation order in `memToBackend[mem_type]` (max 64 backends, 1 per type). `selectBackendAndPopulateDescs` picks the first backend in creation order whose local+remote registrations cover all descriptors; returns `NIXL_ERR_NOT_FOUND` otherwise.
- `illegal_plugin_combinations`: `{"GDS", "GDS_MT"}` cannot coexist in one `nixlAgent`.
- `registerMem` / `deregisterMem`: fans out across matching backends; `deregisterMem` or re-registration invalidates `remoteSections_` weak-ref generations; stale handles fail `postXferReq` with `NIXL_ERR_NOT_FOUND`.
- Transfer lifecycle: `postXferReq` returns `NIXL_IN_PROG` or `NIXL_SUCCESS`; repost while active returns `NIXL_ERR_REPOST_ACTIVE`; `getXferStatus` polls `checkXfer` while `NIXL_IN_PROG` (decode consumption requires `NIXL_SUCCESS`; negative terminal statuses must be rejected); `releaseXferReq` never cancels, refuses active handles, and returns `NIXL_ERR_REPOST_ACTIVE` if backend `releaseReqH` rejects/defers release even after a terminal status (reuse buffers only after `releaseXferReq == NIXL_SUCCESS`); agent destruction is not a completion barrier.
- Notifications: `genNotif` is independent of transfer completion unless passed via `extra_params` on `postXferReq`; `getNotifs` is best-effort across backends; `registerNotifCallback` callbacks must never call back into `nixlAgent`.
- Environment variables (`fern/docs/pages/resources/environment-variables.md`): read once at agent initialization.

### 2.2 Backend plugin contracts

| Plugin | Supported Mems | Key Verified Contracts & Parameters |
| --- | --- | --- |
| **UCX** (`src/plugins/ucx/`) | `DRAM_SEG`, `VRAM_SEG` | Env precedence: `NIXL_UCX_<key>` > `UCX_<key>` > `ucx.conf`. NIXL defaults (when unset): `RNDV_THRESH=inf`, `MAX_RMA_RAILS=2`, `IB_PCI_RELAXED_ORDERING=try`, `CUDA_IPC_ENABLE_GET_ZCOPY=on`, `RC_FENCE=none`, `MAX_HCA_PER_GPU=auto`, `IB_AH_CACHE_TTL=0`. `device_proxy=true` is incompatible with `num_threads > 0` and `device_api=none`. |
| **Mooncake** (`src/plugins/mooncake/`) | `DRAM_SEG`, `VRAM_SEG` | Uses `createTransferEngine("P2PHANDSHAKE", ...)` and `openSegmentNoCache`. Params: `num_threads` (`NIXL_MOONCAKE_NUM_THREADS`, default 0), `split_batch_size` (`NIXL_MOONCAKE_SPLIT_BATCH_SIZE`). `num_threads > 1` requires `HAVE_MOONCAKE_BATCH_STATUS` (`getBatchTransferStatus()`, cites Mooncake#3198 & #2850). Per-address refcount avoids repeat `ibv_reg_mr` for identical base addresses only. Single `free_pool_` teardown thread. |
| **GDS** (`src/plugins/cuda_gds/`) | `DRAM_SEG`, `VRAM_SEG`, `FILE_SEG` | Params: `mode` (`batch` default or `mt`), `batch_pool_size=16`, `batch_limit=128`, `max_request_size=16777216`, `thread_count`. Path-mode `FILE_SEG` needs unique `devId` per file. Requires cuFile (`nvidia_fs`) + GDS-capable FS; mutually exclusive with `GDS_MT`. |
