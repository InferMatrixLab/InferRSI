# Source Qualification and Readset Boundaries (`cuda-cudagraph-pool-lifecycle`)

All technical claims in `cuda-cudagraph-pool-lifecycle` were verified directly
via GitHub API against the two pinned upstream commits below on 2026-12-18. No
GPU recording, replay latency, or allocator benchmark was executed
(`empirical_validation: not_run`).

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

1. **Overlap boundaries:** Existing Record
   `pytorch.cuda.compiler.cudagraph_shapes_and_lifetimes` owns
   `torch.compile`/Inductor compile guards, dynamic-shape recompilation, and
   Inductor CUDAGraph Trees input-mutation/output-lifetime guidance;
   `ascend-aclgraph-capture-replay` and `ascend-graph-mode` own Ascend NPU
   execution; `host-overhead-profiling` owns launch-bound vs kernel-bound
   attribution; `reason-hopper-kernels` / `reason-blackwell-kernels` own GPU
   kernel microarchitecture. This skill owns non-Inductor PyTorch `CUDAGraph`
   stream/pool setup, `CUDACachingAllocator` `PrivatePool` three-stage
   reclamation, and vLLM `CUDAGraphWrapper` / `CuMemAllocator` pool lifecycle
   invariants.
2. **External boundaries:** SGLang-specific graph runners and empirical GPU
   speedup numbers are outside these pinned files.
