# Source Qualification and Readset Boundaries (`pd-disaggregated-kv-transfer`)

All technical claims in `pd-disaggregated-kv-transfer` were verified directly
via GitHub API against the two pinned upstream commits below on 2026-12-17.
No multi-node RDMA, NVLink, TCP, or GPUDirect Storage transfer run or serving
benchmark was executed (`empirical_validation: not_run`).

## Pinned repositories

1. **`kvcache-ai/Mooncake`** (`https://github.com/kvcache-ai/Mooncake`)
   - **Commit:** `a6f4d2eb767117f5f3214486ac26773901ab92dc` (`[Store-RS] Extract node lifecycle, peer RPC and route authority into crates (#6447)`)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths (`mooncake-transfer-engine/`):** `include/transfer_engine.h`,
     `include/multi_transport.h`, `include/multi_transport_locality.h`,
     `include/topology.h`, `include/config.h`, `include/batch_submit.h`,
     `include/transport/transport.h`,
     `include/transport/rdma_transport/rdma_transport.h`,
     `include/transport/tcp_transport/tcp_transport.h`,
     `include/transport/intranode_nvlink_transport/intranode_nvlink_transport.h`,
     `src/transfer_engine_impl.cpp`, `src/multi_transport.cpp`,
     `src/topology.cpp`, `src/config.cpp`,
     `src/transport/rdma_transport/rdma_transport.cpp`,
     `src/transport/tcp_transport/tcp_transport.cpp`,
     `src/transport/nvlink_transport/nvlink_transport.cpp`.
2. **`ai-dynamo/nixl`** (`https://github.com/ai-dynamo/nixl`)
   - **Commit:** `463d30455e2a09273c6067038fd0be93dfd0d51b` (`kvbench: keep whole KV heads and the MLA latent per TP rank in io size (#2831)`)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `src/api/cpp/nixl.h`, `src/api/cpp/nixl_types.h`,
     `src/api/cpp/backend/backend_engine.h`, `src/api/cpp/backend/backend_plugin.h`,
     `src/core/nixl_agent.cpp`, `src/core/agent_data.h`,
     `src/plugins/ucx/{ucx_backend.cpp,ucx_utils.cpp,config.h,memory_policy.h}`,
     `src/plugins/mooncake/{mooncake_backend.h,mooncake_backend.cpp}`,
     `src/plugins/cuda_gds/{gds_backend.h,gds_backend.cpp}`,
     `docs/{BackendGuide.md,nixl.md,telemetry.md}`,
     `fern/docs/pages/getting-started/architecture.md`,
     `fern/docs/pages/resources/{environment-variables.md,troubleshooting.md}`,
     `fern/docs/pages/user-guide/backends/{ucx,mooncake,gds}.md`.

## Explicit exclusions and boundaries

1. **NIXL EP paths excluded:** `examples/device/ep` and `runtime/ep` in
   `ai-dynamo/nixl` are MIT DeepEP derivatives and were explicitly excluded.
2. **Mooncake Store excluded here:** object placement, eviction, and
   multi-tier disk policies in `mooncake-store/` are separated from the
   Transfer Engine transport layer.
3. **Classic TE vs TENT:** guidance targets Mooncake classic Transfer Engine;
   TENT-only `TransferRequest` fields are explicitly marked as non-classic.
4. **No measured claims:** upstream source comments (such as the trn2.48xlarge
   EFA topology comment in `topology.cpp`) are attributed context, not local
   verification evidence.
