---
name: cuda-graph-capture-pool-lifecycle
description: "Diagnose, configure, optimize, and verify PyTorch and vLLM CUDA Graph capture, private memory pool sharing, and replay lifecycle for inference servers: non-default capture streams, cudaStreamCaptureMode, CUDACachingAllocator PrivatePool (beginAllocateToPool/endAllocateToPool/releasePool) vs cudaMallocAsync, cuBLAS workspace cleanup, weak-ref output retention, cuMem sleep-mode graph pools, offloader stream join/sync, and batch-descriptor replay address validation. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "BSD-3-Clause AND Apache-2.0",
      "tags": [
        "cuda",
        "cuda-graph",
        "pytorch",
        "vllm",
        "memory-pool",
        "private-pool",
        "cudacachingallocator",
        "stream-capture",
        "replay",
        "weak-ref"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/pytorch/pytorch",
          "commit": "5cde184dc71754c83786a9c0461889e58991a85e",
          "paths": [
            "LICENSE",
            "aten/src/ATen/cuda/CUDAGraph.cpp",
            "torch/cuda/graphs.py",
            "c10/cuda/CUDACachingAllocator.cpp"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "PyTorch CUDAGraph capture_begin/capture_end/instantiate/replay/reset C++ contracts, torch.cuda.graph context manager synchronization/empty_cache/GC behavior, and CUDACachingAllocator PrivatePool beginAllocateToPool/endAllocateToPool/releasePool and expandable_segments IPC contracts directly inspected; no GPU capture or replay benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/vllm-project/vllm",
          "commit": "e96f2ae050dd4411eab193f44fc6db4610b0ed89",
          "paths": [
            "LICENSE",
            "vllm/compilation/cuda_graph.py",
            "vllm/compilation/cudagraph_pool.py"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "vLLM CUDAGraphWrapper FULL/PIECEWISE dispatch, BatchDescriptor keying, global graph pool vs CuMemAllocator sleep-mode pool routing, gc_disable capture-latency optimization, weak_ref_tensors output retention, offloader stream join/sync, and debug-mode input data_ptr replay checks directly inspected; no vLLM serving run executed."
        }
      ],
      "applicability": {
        "scope": "CUDA Graph stream capture correctness, private memory pool sharing and reclamation, multi-shape capture overhead, and static-address replay invariants in PyTorch and vLLM GPU inference servers.",
        "hardware": "NVIDIA CUDA GPUs running PyTorch and vLLM inference serving",
        "workload": "Latency-sensitive decode and piecewise/full-graph inference loops capturing multiple batch shapes in shared allocator pools",
        "prerequisites": [
          "Warm up kernels, cuBLAS handles, and collectives on a non-default stream before starting CUDA Graph capture",
          "Ensure static input tensor addresses remain valid across capture and replay (enable DEBUG logging in vLLM to verify input data_ptr equality)",
          "Record baseline GPU memory footprint, eager step share, and padding ratio before changing graph pool or capture mode settings"
        ],
        "refusal_point": "Refuse to capture a CUDA Graph on the default CUDA stream, share a HostMemPool handle as a device graph capture pool, pass user-created pools while expecting backend:cudaMallocAsync to honor them, or mutate/reallocate replay input tensor addresses without copying into static buffers.",
        "excluded_mechanisms": [
          "Ascend NPU ACLGraph capture and replay (covered by ascend-aclgraph-capture-replay)",
          "GPU kernel microarchitecture and launch-bound profiling (covered by host-overhead-profiling and CUDA kernel reasoning skills)",
          "torch.compile Dynamo/Inductor graph breaks and fusion passes outside CUDA Graph capture/pool lifecycle",
          "NCCL collective algorithm tuning (external to PyTorch CUDAGraph and vLLM graph-wrapper pins)"
        ]
      },
      "recommendations": [
        "Always capture on a non-default CUDA stream after warmup (replaying on the default stream or any stream is allowed after capture) and order any prior stream work before replaying on a different stream; pass a shared graph pool handle across sequential shape captures (largest-to-smallest or shared global pool) so PrivatePool blocks are reused instead of duplicating VRAM per shape.",
        "Account for CUDACachingAllocator PrivatePool lifetime: releasePool() only marks a pool freeable when use_count reaches 0 (every graph sharing the pool is reset/destroyed and no live output tensors keep blocks pinned), and CUDAGraph::reset() clears cached cuBLAS workspaces for the capture stream so private pool blocks can be reclaimed; remember backend:cudaMallocAsync ignores user-created MemPool handles and uses CUDA's default async pool.",
        "For multi-piece or multi-shape capture in vLLM (CUDAGraphWrapper), avoid repeated gc.collect() and empty_cache() pauses across per-layer captures (gc_disable / torch.compiler.config.force_cudagraph_gc=False), return strong output references during capture while storing weak_ref_tensors(output) in CUDAGraphEntry (using weak_ref_output only when no subsequent graph consumes that output), and join any forked auxiliary streams (such as offloader copy streams) before capture_end.",
        "Under sleep mode or cuMem offloading, route captures through CuMemAllocator's cudagraph_pool (and sync NCCL's graph pool id via set_graph_pool_id), while keeping throwaway memory-profiling captures outside cuMem (capture_outside_cumem_pool) so profiling graphs free memory normally; verify replay safety with DEBUG input_addresses data_ptr checks and monitor CUDAGraphLogging eager share and padding ratio."
      ],
      "validation_plan": [
        "Verify zero capture-time stream errors (no default-stream capture, no unjoined auxiliary streams, no forbidden syncs under cudaStreamCaptureModeGlobal) across all configured BatchDescriptor shapes.",
        "Confirm VRAM stability across sequential shape captures and full graph teardown (clear_all_graphs / CUDAGraph.reset + empty_cache) by verifying PrivatePool use_count drops to zero and memory returns to baseline.",
        "Enable vLLM DEBUG logging on a validation run to confirm input_addresses data_ptr assertions pass on replay, and inspect CUDAGraphLogging tables for FULL/PIECEWISE/NONE step share and padding percentage."
      ],
      "provenance_readsets": [
        "references/cuda-graph-pool-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../host-overhead-profiling/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no GPU CUDA Graph capture, replay latency, or VRAM pool benchmark was executed.",
        "PyTorch CUDAGraph.cpp also contains ROCm/HIP conditional paths (hipBLASLt handle pre-creation, destructor cudaDeviceSynchronize); those branches are noted for contrast but not empirically validated.",
        "TorchInductor CUDAGraphTrees internal partitioning and SGLang-specific graph runners are outside the pinned PyTorch/vLLM files."
      ]
    }
---

# CUDA Graph Capture and Memory Pool Lifecycle

Use this candidate skill to diagnose, configure, optimize, and verify PyTorch
and vLLM CUDA Graph capture, `CUDACachingAllocator` private memory pool
sharing/reclamation, and static-address replay invariants on NVIDIA CUDA GPUs.
Contracts are **source-derived** from `pytorch/pytorch`
(`5cde184dc71754c83786a9c0461889e58991a85e`, BSD-3-Clause) and
`vllm-project/vllm` (`e96f2ae050dd4411eab193f44fc6db4610b0ed89`, Apache-2.0);
`empirical_validation` is **not_run**.

See [CUDA Graph and pool contracts](references/cuda-graph-pool-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact C++/Python checks, pool lifecycles, and caveats.

## 1. Stream capture prerequisites and failure modes (`CUDAGraph.cpp`)

1. **Non-default stream requirement (`CUDAGraph.cpp:173-180`):**
   `CUDAGraph::capture_begin()` rejects the default CUDA stream
   (`TORCH_CHECK(stream != at::cuda::getDefaultCUDAStream())`). Capture must
   run on a non-default stream (after capture finishes, `replay()` may run on
   the default stream or any stream, provided prior work on the capture stream
   is ordered before replay on another stream).
2. **Single-owner instance & capture mode (`CUDAGraph.cpp:160-171, 260-264`):**
   A `CUDAGraph` instance that already owns a captured graph or pool cannot
   re-capture until `reset()` is called. `capture_begin()` defaults to
   `cudaStreamCaptureModeGlobal`, which blocks unsafe cross-thread CUDA API
   calls while capture is underway; passing a `HostMemPool` handle as a device
   capture pool is explicitly rejected before allocator routing changes.
3. **Instantiation flags and RNG states (`CUDAGraph.cpp:186-195, 373-434`):**
   - PyTorch instantiates CUDA graphs with
     `cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUseNodePriority`
     so graph-internal allocations not freed between replays do not leak under
     `cudaMallocAsync` and node priorities are preserved.
   - Native CUDA RNG ops register capture generator states (`num_rng_states`)
     replayed via `replay_prologue()` before `cudaGraphLaunch()`.
   - When `keep_graph=false` (default), `capture_end()` instantiates and
     destroys the template `cudaGraph_t`; `raw_cuda_graph()`,
     `enable_debug_mode()`, and repeated `instantiate()` require
     `keep_graph=true`.

## 2. Private memory pool sharing and reclamation (`CUDACachingAllocator.cpp`)

1. **Pool routing during capture (`CUDAGraph.cpp:219-258`,
   `CUDACachingAllocator.cpp:3505-3563`):**
   - `capture_begin()` calls `beginAllocateToPool(capture_dev_, mempool_id_, filter)`
     *before* `cudaStreamBeginCapture()` so allocations (and autograd frees) on
     the capture stream route into `PrivatePool` rather than triggering invalid
     `cudaEventRecord` calls.
   - `MempoolId_t` pairs distinguish pool origin: `{first > 0, 0}` is created
     by another graph's `capture_begin()`; `{0, second > 0}` is created by
     `torch.cuda.graph_pool_handle()`. Passing a handle with both components
     nonzero fails `TORCH_INTERNAL_ASSERT`.
   - **`cudaMallocAsync` caveat (`CUDAGraph.cpp:227-235`):** under
     `backend:cudaMallocAsync`, user-created pools (`pool.second != 0`) are
     **ignored** with a warning (`TORCH_WARN_ONCE`) and reset to `{0, 0}` so
     CUDA manages captured graph memory through the default async pool.
   - `beginAllocateToPoolNoGrow()` is rejected whenever any CUDA graph capture
     is active on the device (`CUDACachingAllocator.cpp:3527-3530`).
2. **Why VRAM stays high after dropping one graph (`CUDACachingAllocator.cpp:1387-1421, 3657-3679`):**
   - Each `PrivatePool` tracks `use_count` (live graphs sharing the pool) and
     `cudaMalloc_count` (unfreed `cudaMalloc` segments in that pool).
   - `releasePool()` decrements `use_count` and only inserts the pool into
     `graph_pools_freeable` once `use_count == 0`—meaning **every** graph
     sharing the pool must be reset/destroyed AND all live output tensors
     allocated from that pool must be dropped before `empty_cache()` /
     `free_cached_blocks()` can `cudaFree` those segments.
   - `CUDAGraph::reset()` (`CUDAGraph.cpp:493-531`) cleans up abandoned
     captures (`endAllocateToPool`), calls
     `clearCublasWorkspacesForStream(capture_stream_)` so cached cuBLAS
     workspaces do not pin private pool blocks, releases all retained device
     and host pools, and destroys `cudaGraph_t` / `cudaGraphExec_t`.
3. **Avoid capture-time GC/empty_cache storms (`graphs.py:2239-2254`,
   `vllm/compilation/cuda_graph.py:326-355`):**
   - `torch.cuda.graph.__enter__()` runs `torch.cuda.synchronize()`,
     `torch.cuda.empty_cache()`, `torch._C._host_emptyCache()`, and (when
     `torch.compiler.config.force_cudagraph_gc` is true) `gc.collect()`.
   - When capturing dozens of piecewise/per-layer graphs in sequence, running
     GC and `empty_cache()` on every piece dominates startup latency; vLLM's
     `CUDAGraphOptions.gc_disable` suppresses redundant `gc.collect()` and
     `empty_cache()` calls after the first piece.

## 3. Serving-engine graph dispatch and pool routing (`vllm`)

1. **`FULL` vs `PIECEWISE` dispatch (`vllm/compilation/cuda_graph.py:186-306`):**
   - `CUDAGraphWrapper` binds to one `runtime_mode` (`FULL` or `PIECEWISE`)
     and dispatches using `forward_context.cudagraph_runtime_mode` and
     `batch_descriptor`. If no forward context is active (e.g., vision encoder)
     or modes do not match (`CUDAGraphMode.NONE`), it runs eagerly without
     capture or replay.
   - `CUDAGraphLogging` reports per-mode/per-batch step share, eager step
     share, average/max unpadded tokens, padding percentage
     (`1 - tokens / padded`), and how many eager steps exceeded
     `max_prefill_cudagraph_capture_tokens`.
2. **Static input address contract and `weak_ref_tensors` (`cuda_graph.py:202-209, 319-413`):**
   - `CUDAGraphWrapper` does **not** allocate or copy persistent input buffers
     internally; the caller must populate static input tensors before replay.
     With DEBUG logging enabled, `CUDAGraphWrapper` records `x.data_ptr()` at
     capture time and asserts exact pointer equality on replay.
   - Outputs are stored as `weak_ref_tensors(output)` in `CUDAGraphEntry` to
     avoid retaining strong references inside the cache, while the capture call
     itself returns the strong `output` so PyTorch tracks capture memory
     correctly; setting `weak_ref_output=True` *inside* the `with torch.cuda.graph`
     block is safe **only** when no downstream CUDA graph consumes that output
     (e.g., the final piece in piecewise mode).
3. **Auxiliary streams & sleep-mode `cuMem` pools (`cuda_graph.py:360-377, 409-412`,
   `cudagraph_pool.py:21-45`):**
   - Any auxiliary stream forked during forward (such as weight-offloader copy
     streams) must sync prior work before capture/replay (`sync_prev_onload`)
     and join back onto the capture stream before `capture_end()`
     (`join_after_forward`), otherwise `cudaStreamEndCapture` fails with an
     unjoined-stream error.
   - When `vllm_config.use_cumem_cudagraph_pool` is enabled (sleep-mode graph
     offloading), `capture_pool()` routes both PyTorch capture and NCCL's graph
     allocator (`set_graph_pool_id`) into `CuMemAllocator.cudagraph_pool()`.
     Memory-profiling throwaway captures must wrap inside
     `capture_outside_cumem_pool()` so those temporary graphs release memory
     normally.

## 4. Refusal points

- Refuse to start CUDA Graph capture on the default CUDA stream or pass a
  `HostMemPool` handle as a device graph capture pool.
- Refuse to assume user-created `graph_pool_handle()` pools isolate memory
  under `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` (PyTorch ignores user
  pools there and falls back to CUDA's default async pool).
- Refuse to enable `weak_ref_output=True` inside capture on an intermediate
  piecewise graph whose output feeds a subsequent captured graph.
- Refuse to conclude a private graph pool leaked memory before verifying all
  sharing graphs have been reset/cleared (`use_count == 0`), all captured
  output tensor references are dropped, and `empty_cache()` has run.
