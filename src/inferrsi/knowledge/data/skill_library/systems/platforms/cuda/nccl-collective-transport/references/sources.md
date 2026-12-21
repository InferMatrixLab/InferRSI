# Source Qualification and Readset Boundaries (`nccl-collective-transport`)

All technical claims in `nccl-collective-transport` were verified directly via
GitHub API against the two pinned upstream commits below on 2026-12-17. No GPU
or cluster `nccl-tests` run was executed (`empirical_validation: not_run`).

## Pinned repositories

1. **`NVIDIA/nccl`** (`https://github.com/NVIDIA/nccl`)
   - **Commit:** `351f33fd087e0c4d0cfb99f1c61dc13da7996c28` (`Merge v2.32.7-1 release into master`, 2026-11-24)
   - **License:** Apache-2.0 with BSD-3-Clause parts (`LICENSE.txt`)
   - **Inspected paths:** `LICENSE.txt`, `src/transport.cc`,
     `src/transport/{p2p.cc,shm.cc,net.cc,nvls.cc}`,
     `src/transport/net_ib/{init.cc,common.cc,connect.cc,gdr.cc,reg.cc}`,
     `src/graph/{paths.cc,topo.cc,search.cc,xml.cc}`,
     `src/tuning/{tuning.cc,tuning_general.cc,ring.cc,tree.cc,nvls.cc,cost_model.cc}`,
     `src/include/param.h`, `src/misc/param.cc`,
     `docs/userguide/source/{env.rst,troubleshooting.rst}`.
2. **`NVIDIA/nccl-tests`** (`https://github.com/NVIDIA/nccl-tests`)
   - **Commit:** `2aba2b06a8a90ef2d2c57daf5672c37889182b9c` (`Add an SSH launcher for MPI-free nccl-tests`, 2026-12-16)
   - **License:** BSD-3-Clause (`LICENSE.txt`)
   - **Inspected paths:** `LICENSE.txt`, `doc/PERFORMANCE.md`,
     `src/{common.cu,all_reduce.cu,alltoall.cu,reduce_scatter.cu,all_gather.cu,broadcast.cu,reduce.cu}`.

## Path audit and exclusions

1. **Verified path layout at v2.32.7:** legacy paths `src/graph/tuning.cc` and
   `src/transport/net_ib.cc` do not exist at `351f33fd`; tuning lives under
   `src/tuning/` and IB transport under `src/transport/net_ib/`.
2. **Exclusions:** internal numeric tuning-table constants, NCCL Gin device-API
   MoE EP kernels (owned by `ep-alltoall-dispatch-combine`), Ascend HCCL
   collectives (`ascend-distributed-parallel`), and proprietary external
   net/tuner plugins.
