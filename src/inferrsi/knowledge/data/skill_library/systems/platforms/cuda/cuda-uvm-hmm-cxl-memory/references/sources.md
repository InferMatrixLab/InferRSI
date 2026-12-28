# Source Qualification and Readset Boundaries (`cuda-uvm-hmm-cxl-memory`)

All technical claims in `cuda-uvm-hmm-cxl-memory` were verified directly via
GitHub API against the two pinned upstream commits below on 2026-12-22. No UVM,
HMM, or CXL.mem benchmark was executed (`empirical_validation: not_run`).

## Pinned repositories

1. **`NVIDIA/open-gpu-kernel-modules`** (`https://github.com/NVIDIA/open-gpu-kernel-modules`)
   - **Commit:** `f6913565e860631c94879f463d0f3e0a7e7da9e2` (2026-12-22)
   - **License:** MIT / GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `kernel-open/nvidia-uvm/uvm_hmm.c`,
     `kernel-open/nvidia-uvm/uvm_perf_thrashing.c`.
2. **`torvalds/linux`** (`https://github.com/torvalds/linux`)
   - **Commit:** `c912c0c963de8cfd561de2f7711a06eb3a623f6c` (2026-12-22)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`,
     `Documentation/driver-api/cxl/theory-of-operation.rst`.

## Overlap and external boundaries

1. **Overlap boundaries:** `cuda-vmm-pluggable-allocator` owns CUDA VMM
   (`cuMem*`) and PyTorch `MemPool`/`CuMemAllocator`; `host-memory-management`
   owns Linux host NUMA/THP policy. This skill owns NVIDIA UVM/HMM kernel
   thrashing parameters and Linux CXL.mem HDM decoder topology.
2. **External boundaries:** User-space `cudaMemAdvise`/`cudaMemPrefetchAsync`
   runtime APIs and `daxctl`/`ndctl` region provisioning are external to this
   readset.
