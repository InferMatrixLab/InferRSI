# Source Qualification and Readset Boundaries (`cuda-green-contexts-mps-mig`)

All technical claims in `cuda-green-contexts-mps-mig` were verified directly
via GitHub API against the two pinned upstream commits below on 2026-12-22. No
GPU SM-partitioning, MPS, or MIG benchmark was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`pytorch/pytorch`** (`https://github.com/pytorch/pytorch`)
   - **Commit:** `8ab8c8434c914357a2d4b0929be2177286e30eab` (2026-12-22)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `torch/cuda/green_contexts.py`.
2. **`NVIDIA/k8s-device-plugin`** (`https://github.com/NVIDIA/k8s-device-plugin`)
   - **Commit:** `c1969123a5d3b48578b2f624871eed5b0a2273a3` (2026-12-22)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `README.md`.

## Overlap and external boundaries

1. **Overlap boundaries:** `cuda-vmm-pluggable-allocator` owns CUDA VMM
   (`cuMem*`) and PyTorch `CUDAPluggableAllocator`/`MemPool` lifecycles;
   `cuda-cudagraph-pool-lifecycle` owns CUDAGraph `PrivatePool` capture/replay;
   `linux-scheduler-irq-dvfs-tuning` owns host CPU scheduling and IRQ affinity.
   This skill owns CUDA Green Context SM partitioning, workqueue scopes, and
   Kubernetes MIG/MPS/time-slicing sharing boundaries.
2. **External boundaries:** Low-level `nvidia-smi mig` profile creation commands
   and standalone `nvidia-cuda-mps-control` daemon CLI flags outside
   `NVIDIA/k8s-device-plugin` `README.md` are external to this readset.
