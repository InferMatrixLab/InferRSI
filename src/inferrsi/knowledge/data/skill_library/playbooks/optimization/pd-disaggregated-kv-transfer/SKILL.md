---
name: pd-disaggregated-kv-transfer
description: "Diagnose, configure, optimize, and verify Prefill-Decode (PD) disaggregated KV-cache transport over RDMA, NVLink/IPC, TCP, and GPUDirect Storage using Mooncake Transfer Engine and NIXL: routing and silent TCP fallback detection, NIC-GPU NUMA affinity and fail-closed local registration, MR reuse and max_mr_size chunking, terminal drain visibility, and L0/L1/L4 verification contracts. Source-derived candidate guidance with empirical_validation not_run."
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
      "tags": [
        "network",
        "ram",
        "ssd",
        "rdma",
        "nvlink",
        "prefill-decode",
        "disaggregated-serving",
        "mooncake",
        "nixl",
        "ucx",
        "gds"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/kvcache-ai/Mooncake",
          "commit": "a6f4d2eb767117f5f3214486ac26773901ab92dc",
          "paths": [
            "LICENSE",
            "mooncake-transfer-engine/include/transfer_engine.h",
            "mooncake-transfer-engine/include/multi_transport.h",
            "mooncake-transfer-engine/include/multi_transport_locality.h",
            "mooncake-transfer-engine/include/topology.h",
            "mooncake-transfer-engine/include/config.h",
            "mooncake-transfer-engine/include/batch_submit.h",
            "mooncake-transfer-engine/include/transport/transport.h",
            "mooncake-transfer-engine/include/transport/rdma_transport/rdma_transport.h",
            "mooncake-transfer-engine/include/transport/tcp_transport/tcp_transport.h",
            "mooncake-transfer-engine/include/transport/intranode_nvlink_transport/intranode_nvlink_transport.h",
            "mooncake-transfer-engine/src/transfer_engine_impl.cpp",
            "mooncake-transfer-engine/src/multi_transport.cpp",
            "mooncake-transfer-engine/src/topology.cpp",
            "mooncake-transfer-engine/src/config.cpp",
            "mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp",
            "mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp",
            "mooncake-transfer-engine/src/transport/nvlink_transport/nvlink_transport.cpp"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "Mooncake Transfer Engine classic TE core API, MultiTransport selection and locality gates, init/TCP fallback, CUDA/NUMA topology discovery, RDMA/TCP/NVLink transports, config levers, and batch executor directly inspected; no hardware run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/ai-dynamo/nixl",
          "commit": "463d30455e2a09273c6067038fd0be93dfd0d51b",
          "paths": [
            "LICENSE",
            "src/api/cpp/nixl.h",
            "src/api/cpp/nixl_types.h",
            "src/api/cpp/backend/backend_engine.h",
            "src/api/cpp/backend/backend_plugin.h",
            "src/core/nixl_agent.cpp",
            "src/core/agent_data.h",
            "src/plugins/ucx/ucx_backend.cpp",
            "src/plugins/ucx/ucx_utils.cpp",
            "src/plugins/ucx/config.h",
            "src/plugins/ucx/memory_policy.h",
            "src/plugins/mooncake/mooncake_backend.h",
            "src/plugins/mooncake/mooncake_backend.cpp",
            "src/plugins/cuda_gds/gds_backend.h",
            "src/plugins/cuda_gds/gds_backend.cpp",
            "docs/BackendGuide.md",
            "docs/nixl.md",
            "docs/telemetry.md",
            "fern/docs/pages/getting-started/architecture.md",
            "fern/docs/pages/resources/environment-variables.md",
            "fern/docs/pages/resources/troubleshooting.md",
            "fern/docs/pages/user-guide/backends/ucx.md",
            "fern/docs/pages/user-guide/backends/mooncake.md",
            "fern/docs/pages/user-guide/backends/gds.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "NIXL core agent, memory section generation invalidation, backend selection, UCX/Mooncake/GDS plugin contracts, and environment-variable precedence directly inspected; examples/device/ep and runtime/ep (MIT DeepEP derivatives) excluded; no hardware run executed."
        }
      ],
      "applicability": {
        "scope": "Prefill-Decode disaggregated inference transport over RDMA, NVLink/IPC, TCP, and GPUDirect Storage using Mooncake and NIXL.",
        "hardware": "Multi-node or intra-node GPU hosts with RDMA HCAs, NVLink/IPC, TCP, or GDS-capable NVMe",
        "workload": "Prefill-Decode disaggregated LLM serving",
        "excluded_mechanisms": [
          "NIXL examples/device/ep and runtime/ep (MIT DeepEP derivatives; owned by ep-alltoall-dispatch-combine)",
          "Mooncake Store multi-tier disk eviction policies",
          "Mooncake TENT-only runtime internals beyond classic TE contract boundaries"
        ]
      },
      "recommendations": [
        "Verify active transport explicitly after initialization: check isTcpOnly(), getTransport('rdma'), getLocalTopologyString(), and target segment protocol in Mooncake, or queryXferBackend() and NIXL_UCX_* / UCX_TLS settings in NIXL before attributing latency to RDMA.",
        "Pin NIC-GPU locality with MC_RDMA_NIC_SELECTION=local (fail-closed) or aligned peer-rail affinity (observing mutually exclusive env combinations) in Mooncake, and verify NET_DEVICES / MAX_HCA_PER_GPU in NIXL UCX; pre-register KV slabs at initialization and avoid concurrent enableMemoryRegistrationReuse() or incompatible nvmeof/barex reuse assumptions.",
        "Enforce separate consumption and buffer-reuse gates (Mooncake: allCompleted + all_drained; NIXL: hand KV to decode only on getXferStatus == NIXL_SUCCESS, reject failed terminal transfers, and return buffers to the pool only after releaseXferReq itself returns NIXL_SUCCESS), and validate L0 byte parity, L1 transfer rate vs NIC line rate, and L4 TTFT/TPOT under matched P/D ratio."
      ],
      "validation_plan": [
        "L0 byte parity: transfer deterministic patterns across the real P/D path and memcmp/hash every KV block on decode against prefill, covering max_mr_size chunk boundaries, each selected NIC, zero-key HCA slots under MC_RDMA_NIC_SELECTION=local, non-power-of-two block sizes, and GDS file readback.",
        "L1 transfer microbench: measure achieved GB/s and P50/P99 latency across KV transfer sizes vs NIC line rate, recording selected HCA vs topology preferred (getLocalTopologyString, MC_LOG_RDMA_SLICE_AFFINITY, getNicLoadStats), slice_size, retries, and TCP lane/queue counters if TCP is active.",
        "L4 end-to-end serving: measure TTFT and TPOT under fixed model, hardware, revision, precision, workload, and matched P:D ratio against a non-disaggregated baseline while checking for TCP fallback and push/pull head-of-line contention."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no multi-node RDMA, NVLink, TCP, or GDS transfer benchmark was executed.",
        "Covers Mooncake Transfer Engine classic TE (a6f4d2eb) and NIXL core + UCX/Mooncake/GDS plugins (463d3045); TENT-only internals and NIXL EP plugins are excluded.",
        "Compiled transport flags (USE_TCP, USE_EFA, NVLink/MUSA) and runtime version differences (e.g., Mooncake >= v0.3.12 batch status and TCP WRITE completion fixes) alter fallback and completion behavior."
      ],
      "provenance_readsets": [
        "references/transport-and-backend-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../../../systems/engines/lmcache/kv-tier-management/SKILL.md",
        "../../measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# Prefill-Decode disaggregated KV transfer (Mooncake Transfer Engine & NIXL)

Use this procedure to observe, profile, diagnose, configure, optimize, and verify
Prefill-Decode (PD) disaggregated KV-cache transfers across RDMA, NVLink/IPC,
TCP, and GPUDirect Storage (GDS) using Mooncake Transfer Engine
(`kvcache-ai/Mooncake` @ `a6f4d2eb767117f5f3214486ac26773901ab92dc`, Apache-2.0)
and NIXL (`ai-dynamo/nixl` @ `463d30455e2a09273c6067038fd0be93dfd0d51b`,
Apache-2.0). All technical contracts are **source-derived**; `empirical_validation`
is **not_run**.

See [transport and backend contracts](references/transport-and-backend-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
full API contracts, environment-variable precedence, and excluded paths.

## 1. Observe: verify active transport, build flags, and topology

Before tuning P/D KV latency, establish ground truth on both prefill and decode workers:

1. **Detect silent TCP fallback:**
   - **Mooncake:** check `isTcpOnly()`, `getTransport("rdma")`, `showLinks()`,
     `getLocalTopologyString()`, and target segment `protocol`. Auto-discovery
     with zero HCAs silently installs TCP (`"Using TCP transport (no HCA detected)"`)
     and returns success; `MC_FORCE_TCP` also forces TCP-only.
   - **NIXL:** check `queryXferBackend()` on active transfer handles and inspect
     backend creation order (`memToBackend` selects the first matching backend in
     creation order). Verify `NIXL_UCX_TLS` / `UCX_TLS` so UCX is not silently
     using TCP; when using the NIXL Mooncake backend, verify Mooncake itself did
     not fall back to TCP.
2. **Verify locality and IPC boundaries:** same-host GPU IPC transports
   (`hip`/`musa`/`shm`, Mooncake `nvlink_transport` via `cudaIpcOpenMemHandle`)
   are gated by `isLocalIpcReachableTarget` and cannot operate cross-host.
3. **Inspect NIC-GPU affinity matrix:** record `getLocalTopologyString()`
   (`preferred_hca` vs `avail_hca` per `cuda:N` / `cpu:N`) and verify whether
   RDMA retries or `MC_RDMA_NIC_SELECTION=all` allow cross-NUMA HCA selection.
4. **Verify static env timing (NIXL):** NIXL reads environment variables at
   `nixlAgent` creation; mutating `NIXL_UCX_*` or `NIXL_MOONCAKE_*` after agent
   initialization has no effect.

## 2. Profile and diagnose P/D transfer bottlenecks

Separate control-plane registration stalls, fabric locality faults, and queue contention:

1. **Cross-NUMA NIC traversal:**
   - In Mooncake `Topology::discoverCudaTopology`, `preferred_hca` holds
     same-NUMA minimum-PCIe-distance HCAs while `avail_hca` holds remaining HCAs.
     On `retry_count > 0`, `selectDevice` walks `avail_hca`, silently crossing
     NUMA boundaries. Default `MC_RDMA_NIC_SELECTION=all` registers GPU buffers
     on every HCA so remote peers can pick non-local HCAs.
   - In NIXL UCX, `MAX_HCA_PER_GPU=auto`, `MAX_RMA_RAILS=2`, and `NET_DEVICES`
     govern rail choice; a backend device list forces `NET_DEVICES=<dev>:1,...`.
2. **Memory registration thrash on dynamic KV blocks:**
   - Mooncake `registerLocalMemory` runs per-NIC `ibv_reg_mr` (or single
     `dma_buf` fd imported into each NIC PD for GPU buffers), chunked at
     `max_mr_size` (preventing silent `ibv_reg_mr` truncation and remote
     `IBV_WC_REM_ACCESS_ERR`). Overlapping regions fail with `ERR_ADDRESS_OVERLAPPED`.
   - NIXL `registerMem` fans out to every backend matching the memory type
     (`DRAM_SEG`, `VRAM_SEG`, `FILE_SEG`, `BLK_SEG`, `OBJ_SEG`). Calling
     `deregisterMem` or re-registering expires `remoteSections_` weak-ref
     generations, causing `postXferReq` to reject existing handles with
     `NIXL_ERR_NOT_FOUND`.
   - **HugeTLB caveat (Mooncake):** if `ibv_reg_mr` rejects a sub-view with
     `EINVAL`, Mooncake retries over enclosing huge pages, exposing whole huge
     pages in the MR/rkey; the published range is only a cooperative boundary.
3. **Head-of-line blocking between prefill push and decode pull:**
   - Mooncake RDMA feeds slices (`MC_SLICE_SIZE`, default 65536 B) into
     per-context worker pools (`MC_WORKERS_PER_CTX=2`); concurrent transfers on
     the same RNIC compete in that pool. `cancelBatch` only cancels unposted
     RDMA slices.
   - Mooncake TCP defaults to `num_io_threads_=1`, `lanes_per_peer=4`,
     `max_queued_transfers_per_peer=1024`, `admission_timeout=1000 ms`; watch
     `QUEUE_FULL` and `QUEUE_TIMEOUT` counters.
   - NIXL handles allow only one active transfer at a time (`NIXL_ERR_REPOST_ACTIVE`
     on repost while `NIXL_IN_PROG`) with no built-in cross-handle priority.
4. **Incomplete transfer visibility and premature buffer reuse:**
   - **Mooncake:** `submitTransfer` only queues. `Status::OK()` from
     `tryParallelBatchTransfer` / `transferSyncBatch` does **not** prove every
     task succeeded — check `info.allCompleted(states, COMPLETED)` and
     `info.all_drained` before reusing buffers. `freeBatchID` returning
     `BatchCleanupDeferred` means in-flight work may still access buffers.
     `sendNotifyByID` RDMA success means queued on the notify QP, not delivered.
   - **NIXL:** `postXferReq` returns `NIXL_IN_PROG` or `NIXL_SUCCESS`; poll
     `getXferStatus` until terminal (`!= NIXL_IN_PROG`), but hand KV data to
     decode **only** on `NIXL_SUCCESS` and reject failed terminal states (`< 0`).
     Separately, `releaseXferReq` never cancels, refuses active handles, and can
     still return `NIXL_ERR_REPOST_ACTIVE` if the backend `releaseReqH` defers or
     refuses release even after a terminal status; return buffers to the pool
     only after `releaseXferReq` returns `NIXL_SUCCESS`. `genNotif` is
     independent of data arrival unless attached to a posted request.

## 3. Configure and optimize

Apply one bounded lever at a time:

1. **Pre-register KV slabs at startup:** register static KV memory slabs once
   during initialization so RDMA MRs and NIXL metadata (`getLocalMD`/`loadRemoteMD`)
   stay off the request critical path. For unavoidable dynamic allocations, use
   NIXL partial metadata (`getLocalPartialMD`/`sendLocalPartialMD`) or Mooncake
   `enableMemoryRegistrationReuse()` (only when `nvmeof`/`barex` are not
   installed and never concurrently with active registrations) and cap batch
   concurrency with `MC_MAX_CONCURRENT_REG_MR`.
2. **Enforce NIC-GPU locality:** set `MC_RDMA_NIC_SELECTION=local` in Mooncake
   to restrict GPU MRs to topology-preferred HCAs (fail-closed if none; skipped
   HCAs hold zero keys). For rail-aligned fabrics, choose one valid peer-affinity
   mode (`MC_ENABLE_HCA_PEER_AFFINITY` + `MC_NIC_PEER_AFFINITY`, or
   `MC_ENABLE_DEST_DEVICE_AFFINITY` / `MC_RDMA_WRITE_PREFER_DEST_NIC` — note
   `config.cpp` rejects conflicting combinations). Use `MC_RDMA_DATA_DIRECT_PAIRING`
   for fail-closed Data Direct pairing.
3. **Tune NIXL backend concurrency and env precedence:** remember
   `NIXL_UCX_<key>` > `UCX_<key>` > `ucx.conf`. For UCX, choose one compatible
   engine mode (`device_proxy=true` is incompatible with `num_threads > 0` and
   `device_api=none`). For NIXL Mooncake backend, `num_threads > 1` requires
   Mooncake `getBatchTransferStatus()` (`HAVE_MOONCAKE_BATCH_STATUS`). Use
   strided `nixl_stride_dlist_t` for regular KV-cache layouts.
4. **GDS SSD/NVMe KV transfer constraints:** NIXL `GDS` (`batch` or `mt` mode)
   supports `{DRAM_SEG, VRAM_SEG, FILE_SEG}` and requires cuFile (`nvidia_fs`),
   a GDS-capable filesystem, and a unique `devId` per path-mode file. Never
   instantiate both `GDS` and `GDS_MT` in the same `nixlAgent` (`illegal_plugin_combinations`).

## 4. Verify (L0 / L1 / L4)

1. **L0 byte parity:** copy deterministic KV patterns through the real P/D path
   and `memcmp`/hash every block on decode against prefill, covering `max_mr_size`
   chunk boundaries, every selected NIC, zero-key HCA slots under
   `MC_RDMA_NIC_SELECTION=local`, non-power-of-two block sizes, and GDS file
   readback.
2. **L1 transfer bandwidth and latency vs NIC line rate:** measure transferred
   bytes / elapsed time per request size against NIC line rate (e.g., 200/400 Gb/s
   port -> 25/50 GB/s ideal); record selected HCA vs `getLocalTopologyString()`,
   `MC_LOG_RDMA_SLICE_AFFINITY`, `MC_SLICE_SIZE`, retries, `getNicLoadStats`,
   latency percentiles, and TCP lane/queue counters when TCP is active.
3. **L4 end-to-end TTFT/TPOT under matched P/D ratio:** fix model, hardware,
   revision, input spec, steps, precision, parallel/offload config, and P:D
   worker ratio; compare against a non-disaggregated baseline while checking
   `isTcpOnly()==false` and push/pull head-of-line queue waits.

## Refusal points

- Refuse to claim RDMA/NVLink usage without showing installed transports,
  segment protocols, topology JSON, and `isTcpOnly()==false`.
- Refuse to treat `submitTransfer`, `postXferReq`, `sendNotifyByID`, `genNotif`,
  or `Status::OK()` alone as completion or safe buffer reuse before terminal
  status and `all_drained` (or deferred batch cleanup completion).
- Refuse to assume cross-host GPU IPC (`hip`/`musa`/`shm`), concurrent
  `enableMemoryRegistrationReuse()` or reuse with `nvmeof`/`barex`, valid NIXL
  handles after `invalidateRemoteMD`/re-registration, HugeTLB sub-view hardware
  isolation, coexisting `GDS` + `GDS_MT`, or post-init NIXL env mutation.
