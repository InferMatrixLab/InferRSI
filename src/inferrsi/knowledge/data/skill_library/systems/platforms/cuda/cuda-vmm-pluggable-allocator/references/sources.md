# Source Qualification and Readset Boundaries (`cuda-vmm-pluggable-allocator`)

All technical claims in `cuda-vmm-pluggable-allocator` were verified directly
via GitHub API against the two pinned upstream commits below on 2026-12-21. No
GPU allocation, sleep/wake, or `cuMem*` benchmark was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`vllm-project/vllm`** (`https://github.com/vllm-project/vllm`)
   - **Commit:** `941027281d7aa73e5fcd66261256d5c5bead792e` (2026-12-21)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `vllm/device_allocator/cumem.py`,
     `vllm/device_allocator/alloc_conf.py`,
     `vllm/device_allocator/sleep_mode_backend.py`,
     `csrc/cumem_allocator.cpp`.
2. **`pytorch/pytorch`** (`https://github.com/pytorch/pytorch`)
   - **Commit:** `010e007f61122d407d7b65a91e5018bde694ec51` (2026-12-21)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `torch/cuda/memory.py`,
     `torch/csrc/cuda/CUDAPluggableAllocator.cpp`.

## Overlap and external boundaries

1. **Overlap boundaries:** `cuda-cudagraph-pool-lifecycle` owns CUDAGraph
   capture `PrivatePool` reclamation and serving graph replay;
   `linux-memory-allocator-tuning` and `host-memory-management` own Linux host
   allocators, THP, and NUMA policy; `torchnpu-device-memory-lifecycle` and
   `torchnpu-pinned-host-memory-lifecycle` own Ascend NPU memory lifecycles.
   This skill owns CUDA VMM (`cuMem*`), PyTorch `CUDAPluggableAllocator` /
   `MemPool`, `PYTORCH_ALLOC_CONF` mutation rules, and vLLM `CuMemAllocator`
   sleep/wake offload.
2. **External boundaries:** Third-party sleep-mode backends (CUDA process
   checkpoint, CRIU, durable snapshot), NVIDIA UVM/HMM oversubscription, and
   CXL memory pooling are outside these pinned files.
