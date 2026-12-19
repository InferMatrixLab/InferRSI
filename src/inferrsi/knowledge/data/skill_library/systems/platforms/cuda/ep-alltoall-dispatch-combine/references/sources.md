# Source Qualification and Readset Boundaries (`ep-alltoall-dispatch-combine`)

All technical claims in `ep-alltoall-dispatch-combine` are derived strictly
from the pinned upstream commit below, inspected via GitHub API on 2026-12-17.
No GPU compilation, multi-node InfiniBand/RoCE run, NCCL Gin profile, or
serving benchmark was executed (`empirical_validation: not_run`).

## Pinned repository

- **Repository:** `deepseek-ai/DeepEP` (`https://github.com/deepseek-ai/DeepEP`)
- **Pinned commit:** `009ee50ae7f076c2e73a15318a4429a442971c5f` (`2026-12-14`, `Split signal and data NCCL windows (#863)`)
- **Package version:** `2.6.0` (`deep_ep/__init__.py`)
- **License:** MIT (`LICENSE`)

## Inspected readset

- `LICENSE`, `README.md`
- `deep_ep/__init__.py`, `deep_ep/buffers/ep.py`, `deep_ep/comm/handle.py`,
  `deep_ep/utils/envs.py`, `deep_ep/utils/event.py`
- `csrc/python_api.cpp`, `csrc/buffers/ep.hpp`, `csrc/buffers/base.hpp`,
  `csrc/kernels/comm/context.cpp`, `csrc/kernels/ep/dispatch.hpp`,
  `csrc/kernels/ep/combine.hpp`
- `deep_ep/include/deep_ep/common/compiled.cuh`,
  `deep_ep/include/deep_ep/comm/handle.cuh`,
  `deep_ep/include/deep_ep/comm/barrier.cuh`,
  `deep_ep/include/deep_ep/impls/ep/dispatch.cuh`,
  `deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh`,
  `deep_ep/include/deep_ep/impls/ep/combine.cuh`,
  `deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh`,
  `deep_ep/include/deep_ep/layout/ep/workspace.cuh`,
  `deep_ep/include/deep_ep/layout/ep/token.cuh`
- `tests/ep/test_ep.py`

## Explicit exclusions and boundaries

1. **DeepEP V1 / NVSHMEM removed:** `README.md` (V2.5 release note) confirms
   full removal of V1 APIs, the NVSHMEM backend, and legacy V1 files
   (`deep_ep/buffer.py`, `csrc/deep_ep.cpp`, `intranode.cu`, `internode.cu`,
   `internode_ll.cu`, `configs.cuh`, `ibgda_device.cuh`). Legacy V1 knobs are
   excluded.
2. **Overlap disposition with `reason-moe-kernels`:** `reason-moe-kernels`
   owns Accelerator-only MoE grouped-GEMM layouts, scaling-factor contracts, and
   SM-budget/EPLB compute interaction with zero Network coverage credit. This
   skill owns the Communication/Network transport mechanics (NCCL Gin domains,
   hybrid NVLink/RDMA forwarding, split windows, QP/SL allocation, and stream
   overlap).
3. **Out of scope:** zero-SM RDMA EP (unsupported upstream), experimental
   Bucket/Engram/PP buffers, unmerged experimental PR branches, and
   DeepEP-Ascend (separate repository).
4. **No performance claims:** formulas in `get_theoretical_num_sms` and
   `utils/envs.py` are analytical sizing heuristics, not measured throughput or
   latency evidence.
