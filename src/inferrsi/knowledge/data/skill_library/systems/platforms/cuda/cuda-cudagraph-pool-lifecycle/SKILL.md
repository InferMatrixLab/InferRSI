---
name: cuda-cudagraph-pool-lifecycle
description: "Diagnose, configure, optimize, and verify PyTorch CUDACachingAllocator PrivatePool sharing/reclamation and vLLM CUDAGraphWrapper pool/stream lifecycle for NVIDIA serving engines: beginAllocateToPool/endAllocateToPool/releasePool vs cudaMallocAsync, cuBLAS workspace cleanup, weak_ref_tensors output retention, CuMemAllocator sleep-mode cudagraph pools, offloader stream join/sync, and BatchDescriptor replay pointer validation. Source-derived candidate guidance with empirical_validation not_run."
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
        "cudagraph",
        "cudacachingallocator",
        "private-pool",
        "memory-pool",
        "pytorch",
        "vllm",
        "cumem",
        "weak-ref",
        "replay",
        "stream-lifecycle"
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
          "scope": "PyTorch CUDAGraph stream/pool setup, instantiate/replay/reset C++ contracts, torch.cuda.graph context manager synchronization/GC/empty_cache order, and CUDACachingAllocator PrivatePool beginAllocateToPool/endAllocateToPool/releasePool/release_cached_blocks and expandable_segments IPC contracts directly inspected; no GPU benchmark executed."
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
          "scope": "vLLM CUDAGraphWrapper FULL/PIECEWISE dispatch, BatchDescriptor keying, global pool vs CuMemAllocator sleep-offload pool routing, gc_disable startup optimization, weak_ref_tensors output retention, offloader stream join/sync, and debug-level input data_ptr replay checks directly inspected; no vLLM serving run executed."
        }
      ],
      "applicability": {
        "scope": "PyTorch CUDACachingAllocator PrivatePool sharing and reclamation, vLLM CUDAGraphWrapper runtime dispatch, CuMemAllocator sleep-offload pool routing, and auxiliary-stream/pointer lifecycle invariants on NVIDIA serving hosts.",
        "hardware": "NVIDIA GPUs running PyTorch and vLLM serving stacks",
        "workload": "Multi-shape decode and piecewise serving loops sharing PrivatePool segments across recorded CUDAGraph entries",
        "prerequisites": [
          "Pre-initialize kernels, cuBLAS handles, and collectives on a non-default stream before recording",
          "Keep static input tensor addresses fixed across recording and replay (enable DEBUG logging in vLLM to verify input data_ptr equality)",
          "Record baseline VRAM footprint, eager step share, and padding ratio before tuning pool or wrapper options"
        ],
        "refusal_point": "Refuse to record on the default stream, pass a HostMemPool handle as a device pool, assume user-created MemPool handles isolate memory under backend:cudaMallocAsync, or mutate/reallocate replay input addresses without copying into static buffers.",
        "excluded_mechanisms": [
          "Inductor CUDAGraph Trees compile guards, dynamic-shape recompilation, and compiler-managed replay lifetimes (covered by Record pytorch.cuda.compiler.cudagraph_shapes_and_lifetimes)",
          "Ascend NPU ACLGraph and NPU execution pipelines (covered by ascend-aclgraph-capture-replay and ascend-graph-mode)",
          "Launch-bound vs kernel-bound bottleneck attribution (covered by host-overhead-profiling)",
          "NCCL collective algorithm tuning (external to PyTorch CUDAGraph and vLLM wrapper pins)"
        ]
      },
      "recommendations": [
        "Always record on a non-default stream after pre-initialization (replaying on the default or another stream is allowed afterward once prior stream work is ordered); share a single pool handle across sequential shapes so PrivatePool segments are reused instead of duplicating VRAM per shape.",
        "Distinguish three CUDACachingAllocator PrivatePool reclamation states (CUDACachingAllocator.cpp:3657-3679, 4897-4920): (1) once use_count reaches 0, releasePool() marks the pool freeable and release_cached_blocks()/empty_cache() immediately cudaFrees unsplit free segments from small_blocks/large_blocks; (2) segments containing still-live output tensors or split active blocks stay allocated until those references drop; (3) the PrivatePool entry is erased from graph_pools only when cudaMalloc_count reaches 0. CUDAGraph::reset() clears cached cuBLAS workspaces for the recording stream so they do not hold blocks; remember backend:cudaMallocAsync ignores user-created MemPool handles.",
        "For multi-piece recording in vLLM (CUDAGraphWrapper), use gc_disable (or torch.compiler.config.force_cudagraph_gc=False) to skip repeated gc.collect() and empty_cache() pauses across per-layer pieces, return strong output references during recording while storing weak_ref_tensors(output) in CUDAGraphEntry (enabling weak_ref_output inside the block only for a final piece whose output no subsequent piece reads), and join any forked offloader copy stream before ending recording.",
        "Under sleep offloading (use_cumem_cudagraph_pool), route recording into CuMemAllocator.cudagraph_pool() and synchronize NCCL's allocator via set_graph_pool_id(), while wrapping throwaway memory-profiling runs in capture_outside_cumem_pool() so temporary allocations free normally; verify replay safety with DEBUG input_addresses data_ptr assertions and CUDAGraphLogging padding/eager tables."
      ],
      "validation_plan": [
        "Verify zero recording-time stream errors (non-default stream, joined auxiliary offloader streams, no forbidden cross-thread syncs under cudaStreamCaptureModeGlobal) across all configured BatchDescriptor shapes.",
        "Confirm VRAM reclamation across sequential shape recordings and teardown (clear_all_graphs / CUDAGraph.reset + empty_cache) by distinguishing unsplit segments freed once use_count == 0, segments still held by live output tensors, and full PrivatePool removal once cudaMalloc_count == 0.",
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
        "Source-derived candidate guidance (empirical_validation: not_run); no GPU recording, replay latency, or VRAM pool benchmark was executed.",
        "PyTorch CUDAGraph.cpp also contains ROCm/HIP conditional paths (hipBLASLt handle pre-creation, destructor cudaDeviceSynchronize); those branches are noted for contrast but not empirically validated.",
        "TorchInductor CUDAGraph Trees compile guards and recompilation diagnostics are owned by Record pytorch.cuda.compiler.cudagraph_shapes_and_lifetimes; SGLang-specific runners are outside the pinned PyTorch/vLLM files."
      ]
    }
---

# CUDAGraph PrivatePool and Serving Replay Lifecycle

Use this candidate skill to diagnose, configure, optimize, and verify PyTorch
`CUDACachingAllocator` `PrivatePool` sharing/reclamation and vLLM
`CUDAGraphWrapper` / `CuMemAllocator` pool and stream lifecycle invariants on
NVIDIA GPUs. Contracts are **source-derived** from `pytorch/pytorch`
(`5cde184dc71754c83786a9c0461889e58991a85e`, BSD-3-Clause) and
`vllm-project/vllm` (`e96f2ae050dd4411eab193f44fc6db4610b0ed89`, Apache-2.0);
`empirical_validation` is **not_run**.

For `torch.compile`/Inductor compile guards, dynamic-shape recompilations, and
Inductor CUDAGraph Trees input-mutation skips, consult the existing Record
`pytorch.cuda.compiler.cudagraph_shapes_and_lifetimes`. See
[CUDAGraph pool contracts](references/cuda-graph-pool-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
C++/Python checks and caveats.

## 1. Stream recording prerequisites and C++ contracts (`CUDAGraph.cpp`)

1. **Non-default stream requirement (`CUDAGraph.cpp:173-180`):**
   `CUDAGraph::capture_begin()` rejects the default stream
   (`TORCH_CHECK(stream != at::cuda::getDefaultCUDAStream())`). Recording must
   run on a non-default stream; afterward, `replay()` may run on the default or
   any stream, provided prior work on the recording stream is ordered before
   replaying elsewhere.
2. **Single-owner instance & safety scope (`CUDAGraph.cpp:160-171, 260-264`):**
   A `CUDAGraph` instance that already owns a recorded executable or pool
   cannot re-record until `reset()` runs. `capture_begin()` defaults to
   `cudaStreamCaptureModeGlobal`, blocking unsafe cross-thread runtime calls
   during recording, and rejects a `HostMemPool` handle before mutating
   allocator routing.
3. **Instantiation flags and RNG states (`CUDAGraph.cpp:186-195, 373-465`):**
   - PyTorch instantiates executables with
     `cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUseNodePriority`
     so internal allocations not freed between replays do not leak under
     `cudaMallocAsync` and node priorities are preserved.
   - Native RNG ops register `captured_generator_states_` replayed via
     `replay_prologue()` before `cudaGraphLaunch()`.
   - When `keep_graph=false` (default), `capture_end()` instantiates and
     destroys the template `cudaGraph_t`; `raw_cuda_graph()`,
     `enable_debug_mode()`, and repeated `instantiate()` require
     `keep_graph=true`.

## 2. `PrivatePool` sharing and three-stage reclamation (`CUDACachingAllocator.cpp`)

1. **Pool routing (`CUDAGraph.cpp:219-258`, `CUDACachingAllocator.cpp:3505-3563`):**
   - `capture_begin()` calls `beginAllocateToPool(capture_dev_, mempool_id_, filter)`
     *before* `cudaStreamBeginCapture()` so allocations (and autograd frees) on
     the recording stream route into `PrivatePool` rather than issuing invalid
     `cudaEventRecord` calls.
   - `MempoolId_t` pairs encode pool origin: `{first > 0, 0}` comes from
     another `CUDAGraph`, while `{0, second > 0}` comes from
     `torch.cuda.graph_pool_handle()`. Setting both components nonzero fails
     `TORCH_INTERNAL_ASSERT`.
   - **`cudaMallocAsync` caveat (`CUDAGraph.cpp:227-235`):** under
     `backend:cudaMallocAsync`, user-created pools (`pool.second != 0`) emit
     `TORCH_WARN_ONCE` and reset to `{0, 0}` so the runtime's default async
     pool manages recorded memory.
   - `beginAllocateToPoolNoGrow()` is rejected whenever any recording is active
     on the device (`CUDACachingAllocator.cpp:3527-3530`).
2. **Three distinct reclamation states (`CUDACachingAllocator.cpp:1387-1421, 3657-3679, 4897-4920`):**
   - Each `PrivatePool` tracks `use_count` (live `CUDAGraph` owners sharing the
     pool) and `cudaMalloc_count` (unfreed `cudaMalloc` segments in that pool).
   - **Stage A — unsplit free segments become releasable at `use_count == 0`:**
     `releasePool()` decrements `use_count`; once `use_count == 0`, it inserts
     the pool into `graph_pools_freeable`. On subsequent
     `release_cached_blocks()` / `empty_cache()`, PyTorch calls
     `release_blocks()` on `small_blocks` and `large_blocks`, immediately
     `cudaFree`ing unsplit cached segments even if other segments in the pool
     are still occupied.
   - **Stage B — segments held by live or split blocks remain allocated:** any
     segment still containing live output tensors or active split blocks cannot
     be `cudaFree`d until those tensor references drop and coalesce (partial
     reclamation while outputs stay alive is expected, not a leak).
   - **Stage C — full pool erasure at `cudaMalloc_count == 0`:** only when
     every segment in the pool has been freed (`cudaMalloc_count == 0`) does
     `release_cached_blocks()` erase the pool from `graph_pools` and
     `graph_pools_freeable`.
   - `CUDAGraph::reset()` (`CUDAGraph.cpp:493-531`) cleans up abandoned
     recordings (`endAllocateToPool`), calls
     `clearCublasWorkspacesForStream(capture_stream_)` so cached cuBLAS
     workspaces do not keep pool blocks pinned, releases retained device/host
     pools, and destroys `cudaGraph_t` / `cudaGraphExec_t`.
3. **Avoid per-piece GC and cache-flush overhead (`graphs.py:2239-2254`,
   `vllm/compilation/cuda_graph.py:326-355`):**
   - `torch.cuda.graph.__enter__()` runs in exact order:
     `torch.cuda.synchronize()` -> conditional `gc.collect()` (only when
     `torch.compiler.config.force_cudagraph_gc` is true) ->
     `torch.cuda.empty_cache()` -> `torch._C._host_emptyCache()`.
   - Source rationale (not locally measured): when recording many per-layer
     pieces sequentially, repeating `gc.collect()` and `empty_cache()` on every
     piece can add substantial startup overhead; vLLM's
     `CUDAGraphOptions.gc_disable` patches out `gc.collect()`,
     `torch.accelerator.empty_cache()`, and `torch.<device>.empty_cache()` for
     subsequent pieces.

## 3. Serving-engine wrapper dispatch and `cuMem` pools (`vllm`)

1. **Runtime dispatch and telemetry (`vllm/compilation/cuda_graph.py:31-209, 276-306`):**
   - `CUDAGraphWrapper` binds to one runtime tier (`FULL` or `PIECEWISE`) and
     dispatches using `forward_context.cudagraph_runtime_mode` and
     `batch_descriptor`. Outside a forward context (e.g., vision encoder) or
     when the requested tier is `NONE` / mismatched, it runs eagerly.
   - `CUDAGraphLogging` reports per-tier/per-batch step share, eager step
     share, average/max unpadded tokens, padding percentage
     (`1 - tokens / padded`), and eager steps exceeding
     `max_prefill_cudagraph_capture_tokens`.
2. **Static input pointers and `weak_ref_tensors` (`cuda_graph.py:202-209, 319-413`):**
   - `CUDAGraphWrapper` does **not** own persistent input buffers or copy
     inputs; callers must preserve static addresses across replays. With
     `DEBUG` logging enabled, `CUDAGraphWrapper` records `x.data_ptr()` during
     recording and asserts exact pointer equality before `replay()`.
   - Cached entries store `entry.output = weak_ref_tensors(output)` while the
     recording call returns the strong `output` so PyTorch tracks allocations
     properly. Setting `weak_ref_output=True` *inside* `with torch.cuda.graph`
     is safe **only** for a final piece whose output no downstream recorded
     piece reads.
3. **Auxiliary streams & sleep-offload `cuMem` pools (`cuda_graph.py:360-377, 409-412`,
   `cudagraph_pool.py:21-45`):**
   - Auxiliary streams forked during forward (such as weight-offloader copy
     streams) must sync prior work before recording/replay (`sync_prev_onload`)
     and join back onto the recording stream before exit
     (`join_after_forward`) to avoid unjoined-stream errors.
   - When `vllm_config.use_cumem_cudagraph_pool` is active, `capture_pool()`
     routes both PyTorch and NCCL (`set_graph_pool_id`) into
     `CuMemAllocator.cudagraph_pool()`. Wrap throwaway memory-profiling runs in
     `capture_outside_cumem_pool()` so temporary allocations release normally.

## 4. Refusal points

- Refuse to start recording on the default stream or pass a `HostMemPool`
  handle as a device pool.
- Refuse to assume user-created `graph_pool_handle()` pools isolate memory
  under `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` (PyTorch ignores user
  pools there and falls back to the runtime's default async pool).
- Refuse to enable `weak_ref_output=True` inside recording on an intermediate
  piece whose output feeds a subsequent recorded piece.
- Refuse to treat partial VRAM retention as a `PrivatePool` leak without
  checking all three states: `use_count == 0` (freeable unsplit segments),
  segments still held by live output tensors or split blocks, and full pool
  erasure only once `cudaMalloc_count == 0` after `empty_cache()`.
