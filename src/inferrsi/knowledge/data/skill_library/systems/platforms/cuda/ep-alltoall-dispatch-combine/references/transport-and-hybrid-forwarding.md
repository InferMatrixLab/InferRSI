# DeepEP V2.6 Transport Mechanics and Hybrid Forwarding Reference

All symbols, constants, formulas, and assertions below were directly verified
against `deepseek-ai/DeepEP` @ `009ee50ae7f076c2e73a15318a4429a442971c5f`
(`__version__ == '2.6.0'`, MIT). Empirical device validation is `not_run`.

## 1. Domain model and NCCL Gin windows

Source: `csrc/kernels/comm/context.cpp`, `deep_ep/buffers/ep.py`,
`deep_ep/include/deep_ep/comm/handle.cuh`.

- **Physical domains** (`get_physical_domain_size`): derived from NCCL teams:
  `num_rdma_ranks = ncclTeamWorld.nRanks / ncclTeamLsa.nRanks`,
  `num_nvlink_ranks = ncclTeamLsa.nRanks`.
- **Logical domains** (`get_logical_domain_size(nccl_comm, allow_hybrid_mode)`):
  - `allow_hybrid_mode=True`: `(scaleout = num_rdma_ranks, scaleup = num_nvlink_ranks)`.
  - `allow_hybrid_mode=False`: `(scaleout = 1, scaleup = num_rdma_ranks * num_nvlink_ranks)`.
  - `is_scaleup_nvlink = (num_scaleup_ranks == num_nvlink_ranks)`.
  - Rank mapping invariant: `rank_idx == rdma_rank_idx * num_nvl_ranks + nvl_rank_idx`.
- **NCCL Gin connection mode** (`context.cpp`):
  - `allow_hybrid_mode=True` (with `num_rdma_storage_bytes == 0` for `EPBuffer`): `NCCL_GIN_CONNECTION_RAIL` (`props.railedGinType`).
  - `allow_hybrid_mode=False`: `NCCL_GIN_CONNECTION_FULL` (`props.ginType`).
- **Split NCCL windows (commit `#863`):**
  - Signal workspace window: `NCCL_WIN_STRICT_ORDERING`.
  - Data buffer window: `NCCL_WIN_DEFAULT`.
- **Gin context allocation:** `ginContextCount = num_allocated_qps`,
  `ginExclusiveContexts = true`, `ginQueueDepth = kDefaultQPDepth` (`1024`),
  `ginSignalCount = num_ranks + 4`.

## 2. Direct vs hybrid kernel families

Source: `csrc/kernels/ep/dispatch.hpp`, `combine.hpp`, `csrc/buffers/ep.hpp`,
`deep_ep/include/deep_ep/impls/ep/{dispatch,hybrid_dispatch,combine,hybrid_combine}.cuh`.

All EP kernels are DeepJIT-compiled and launched cooperatively with
`cluster_dim = dim3(2 - (num_sms % 2), 1, 1)`. Copy and reduce epilogues enable
Programmatic Dependent Launch (`enable_pdl = true`).

| Path | Active condition | Mechanics summary |
| --- | --- | --- |
| Direct dispatch (`dispatch.cuh`) | `num_scaleout_ranks == 1` | 4 notify warps (`0` in cached handle mode) exchange counts; dispatch warps TMA-load tokens, deduplicate destination ranks, write NVLink peers via `gin.get_data_ptr<team_t>` + `ptx::tma_store_1d`, and non-NVLink peers via local send buffer + `gin.put_data<team_t>`. Ends with `gpu_barrier` (`kDispatchTag1`) + PDL trigger. |
| Hybrid dispatch (`hybrid_dispatch.cuh`) | `num_scaleout_ranks > 1` | Two-level notify (`ncclTeamTagRail` -> `ncclTeamTagLsa`). Scale-out send warps send inter-node tokens via `gin.put_data<ncclTeamTagRail>` (`ncclGinOptFlagsAggregateRequests`) and update signaled tails every `kScaleoutUpdateInterval=6` slots via `gin.red_add_rel<ncclTeamTagRail>`. Separate forward warps poll tails (`ptx::ld_acquire_sys`, up to `kNumSlotsPerForwardChunk=6`) and fan out over NVLink TMA (`gin.get_data_ptr<ncclTeamTagLsa>`). Ends with scale-up-only barrier (`kHybridDispatchTag1`). |
| Direct combine (`combine.cuh`) | `num_scaleout_ranks == 1` | Reads `src_metadata`, optionally reduces locally (`kAllowMultipleReduction`), writes NVLink peers via TMA store and remote peers via `gin.put_data<team_t>`. |
| Hybrid combine (`hybrid_combine.cuh`) | `num_scaleout_ranks > 1` | Scale-up warps reduce within LSA domain (`kNumScaleupUpdateInterval=3`, 40 regs); forward warps replay `token_metadata_at_forward` and send over `ncclTeamTagRail` (216 regs when `kNumChannelsPerSM in {4, 8}` and not expanded). |

## 3. QP-to-warp mapping, SM estimation, and SL precedence

- **QP allocation defaults (`ep.py`, `ep.hpp`):**
  - `num_allocated_qps == 0`: hybrid defaults to `65` (if `check_fast_rdma_atomic_support()`) else `129`; direct defaults to `17`. C++ adds `+1` context QP when `num_rdma_ranks > 1`.
  - `get_theoretical_num_qps(num_sms)`: direct `min(num_sms, 9)`; hybrid `num_sms * 16 + 1`, capped by `num_allocated_qps`.
- **QP-to-warp assignment (`comm/barrier.cuh`, `get_qp_mode`):**
  - `kNumQPs == 1`: QP 0 grid-shared.
  - Notify warp uses QP 0 (CTA-shared); data channels start at `kQPStartIdx = kWithNotifyWarps`.
  - When `kNumSMs <= kNumAvailableQPs`, each SM gets dedicated QPs (CTA-shared); otherwise all SMs share available QPs across the grid.
- **Traffic & SM formula (`ep.py`, `get_theoretical_num_sms`):**
  - Balanced gate expectation: `get_expected_topk(G) = G * (1 - C(E - E/G, k) / C(E, k))` (asserts `num_scaleout_topk == 0`; source explicitly warns against using it for group-limited gates).
  - Hybrid bottleneck selects RDMA if `rdma_traffic / rdma_gbs > nvlink_traffic / nvlink_gbs`, else NVLink.
  - Default rates (`utils/envs.py`): `sm_read_gbs = 180`, `sm_write_gbs = 45`, NVLink from `nvidia-smi nvlink -s * 0.9`, RDMA from `ibstat / 8`.
  - `num_sms` scales by `1.3x`, aligns up to 4, floors at `64` when `prefer_overlap_with_compute=False`, and caps at `device_sms // 2 * 2`.
- **RDMA Service Level (`context.cpp`, `README.md`):**
  - Precedence: `EP_OVERRIDE_RDMA_SL` > `EPBuffer(..., sl_idx=...)` > `EP_DEFAULT_RDMA_SL` > NCCL default.

## 4. Verified constants, environment variables, and hard assertions

Constants (`common/compiled.cuh`, `layout/ep/workspace.cuh`, `csrc/buffers/ep.hpp`):

| Limit / Constant | Verified Value |
| --- | --- |
| `kNumTMAAlignmentBytes` / `kNumRDMAAlignmentBytes` | `32` B / `64` B (hidden bytes also require 16 B `int4` alignment) |
| `kNumAllocationAlignmentBytes` | `2 MB` (`num_bytes` and LB bytes must be aligned) |
| `kNumMaxRanks` / `kNumMaxQPs` / `kDefaultQPDepth` | `1024` / `1024` / `1024` |
| `kNumMaxExperts` / `kNumMaxExpertsPerRank` | `2048` / `512` |
| `kNumMaxSMs` / `kNumMaxChannelsPerSM` / `kNumMaxChannels` | `160` / `8` (4 if `prefer_overlap_with_compute=False`) / `1280` |
| Hybrid static limits | `topk <= 32`, `num_scaleout_ranks <= 32`, `num_scaleup_ranks <= 64`, `num_sms >= 2` |

Key environment variables (`README.md`, `comm/handle.py`, `ep.hpp`):

- `EP_BUFFER_DEBUG`: prints init, topology, and SM estimation diagnostics.
- `EP_REUSE_NCCL_COMM` (default `1`): reuses PyTorch process group `_comm_ptr`.
- `EP_DISABLE_GIN` (default `0`): skips Gin init for NVLink-only runs (RDMA requires Gin).
- `EP_AVOID_RECORD_STREAM` (default `0`): retains tensors in completion event instead of `record_stream`.
- `EP_DEFAULT_RDMA_SL` / `EP_OVERRIDE_RDMA_SL`: RDMA SL traffic isolation.
- `EP_GIN_GDAKI_DEBUG` (default `0`): enables NCCL Gin GDAKI device debug in DeepJIT.
- `EP_SUPPRESS_NCCL_CHECK` (default `0`): bypasses duplicate-NCCL `.so` check.

Key runtime assertions to triage immediately:

- `num_experts % num_ranks != 0`, `num_qps > num_allocated_qps`, `do_handle_copy=True`, `do_zero_padding` without `do_expand`, cached handle with `do_cpu_sync=True`, `previous_event` without `allocate_on_comm_stream=True`, `allow_hybrid_mode=False` on multi-plane network (`NCCL_GIN_CONNECTION_FULL` unavailable), PCIe GPUs with EP > 2, and `resize()` on RDMA storage or shared symmetric memory.
