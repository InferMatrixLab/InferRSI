# Source Qualification and Readset Boundaries (`cuda-graph-capture-pool-lifecycle`)

All technical claims in `cuda-graph-capture-pool-lifecycle` were verified
directly via GitHub API against the two pinned upstream commits below on
2026-12-18. No GPU CUDA Graph capture, replay latency, or allocator benchmark
was executed (`empirical_validation: not_run`).

## Pinned repositories

1. **`pytorch/pytorch`** (`https://github.com/pytorch/pytorch`)
   - **Commit:** `5cde184dc71754c83786a9c0461889e58991a85e` (2026-12-18)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `aten/src/ATen/cuda/CUDAGraph.cpp`,
     `torch/cuda/graphs.py`, `c10/cuda/CUDACachingAllocator.cpp`.
2. **`vllm-project/vllm`** (`https://github.com/vllm-project/vllm`)
   - **Commit:** `e96f2ae050dd4411eab193f44fc6db4610b0ed89` (2026-12-18)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `vllm/compilation/cuda_graph.py`,
     `vllm/compilation/cudagraph_pool.py`.

## Overlap and external boundaries

1. **Overlap boundaries:** `ascend-aclgraph-capture-replay` owns Ascend NPU
   ACLGraph capture/replay; `host-overhead-profiling` owns launch-bound vs
   kernel-bound bottleneck attribution; `reason-hopper-kernels` /
   `reason-blackwell-kernels` own GPU kernel microarchitecture. This skill owns
   NVIDIA CUDA Graph stream capture rules, PyTorch `CUDACachingAllocator`
   `PrivatePool` sharing and teardown, and vLLM `CUDAGraphWrapper` / `cuMem`
   pool lifecycle invariants.
2. **External boundaries:** TorchInductor `CUDAGraphTrees` internal compiler
   passes, SGLang-specific CUDA Graph runners, and empirical GPU speedup
   numbers are outside these pinned files.
