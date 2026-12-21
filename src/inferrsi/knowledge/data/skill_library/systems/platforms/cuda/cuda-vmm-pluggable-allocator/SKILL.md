---
name: cuda-vmm-pluggable-allocator
description: "Configure, diagnose, and verify CUDA Virtual Memory Management (cuMemAddressReserve/cuMemCreate/cuMemMap/cuMemSetAccess), PyTorch CUDAPluggableAllocator and MemPool lifecycles, PYTORCH_ALLOC_CONF whole-string mutation rules, and vLLM CuMemAllocator sleep/wake/discard offload contracts. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "Apache-2.0; BSD-3-Clause",
      "tags": [
        "cuda-vmm",
        "cumem",
        "pluggable-allocator",
        "mempool",
        "sleep-mode",
        "expandable-segments",
        "alloc-conf",
        "vllm",
        "pytorch"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/vllm-project/vllm",
          "commit": "941027281d7aa73e5fcd66261256d5c5bead792e",
          "paths": [
            "LICENSE",
            "vllm/device_allocator/cumem.py",
            "vllm/device_allocator/alloc_conf.py",
            "vllm/device_allocator/sleep_mode_backend.py",
            "csrc/cumem_allocator.cpp"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "vLLM CuMemAllocator singleton, two-phase MemPool/allocator teardown, stream sync before cuMemUnmap, sleep/wake_up/discard offload policy, PYTORCH_ALLOC_CONF whole-string rewrite helpers, SleepModeBackendFactory, and C++ cuMem* VMM driver API lifecycle directly inspected; no GPU run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/pytorch/pytorch",
          "commit": "010e007f61122d407d7b65a91e5018bde694ec51",
          "paths": [
            "LICENSE",
            "torch/cuda/memory.py",
            "torch/csrc/cuda/CUDAPluggableAllocator.cpp"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "PyTorch _set_allocator_settings, get_allocator_backend, CUDAPluggableAllocator C++ 4-argument free_fn ABI (CUDAPluggableAllocator.cpp:28, 139), change_current_allocator pre-init requirement, and MemPool / MemPool.from_py_allocator contracts directly inspected; no GPU run executed."
        }
      ],
      "applicability": {
        "scope": "CUDA Virtual Memory Management (cuMem*) pluggable allocators, PyTorch MemPool lifetime/teardown, PYTORCH_ALLOC_CONF runtime mutation, and vLLM sleep/wake VRAM offload.",
        "hardware": "Linux hosts with NVIDIA GPUs supporting CUDA Virtual Memory Management (cuMem*) and PyTorch CUDAPluggableAllocator",
        "workload": "Inference serving with sleep/wake VRAM reclamation, weight offload, or custom CUDA VMM memory pools",
        "prerequisites": [
          "Inspect live allocator settings via torch.cuda.memory._snapshot().get('allocator_settings') or PYTORCH_ALLOC_CONF before toggling expandable_segments",
          "Confirm whether the workload uses CUDAPluggableAllocator / CuMemAllocator (singleton) and record baseline allocated/reserved VRAM before sleep/wake transitions",
          "Verify driver/context support for cuMemGetAllocationGranularity and cuMemCreate (CU_MEM_HANDLE_TYPE_FABRIC or POSIX_FILE_DESCRIPTOR fallback)"
        ],
        "refusal_point": "Refuse to pass a single flag like 'expandable_segments:False' to _set_allocator_settings without preserving existing PYTORCH_ALLOC_CONF fields, assume torch.cuda.empty_cache() reclaims unused segments from a pluggable-allocator MemPool, or unmap/free cuMem allocations without first synchronizing the device stream.",
        "excluded_mechanisms": [
          "CUDAGraph capture PrivatePool lifecycle, replay stream ordering, and vLLM CUDAGraphWrapper (covered by cuda-cudagraph-pool-lifecycle)",
          "Linux host glibc/jemalloc/tcmalloc/THP/NUMA memory tuning (covered by linux-memory-allocator-tuning and host-memory-management)",
          "Ascend NPU PrivateUse1 device and pinned host memory lifecycles (covered by torchnpu-device-memory-lifecycle and torchnpu-pinned-host-memory-lifecycle)",
          "NVIDIA UVM/HMM unified memory oversubscription and CXL memory pooling (external to pinned vLLM and PyTorch allocator files)"
        ]
      },
      "recommendations": [
        "Always read the full live allocator config before mutating any PYTORCH_ALLOC_CONF flag at runtime: PyTorch parseArgs resets every omitted option to its default, so toggling expandable_segments:False alone silently drops max_split_size_mb, garbage_collection_threshold, and roundup_power2_divisions for the rest of the process (vllm/device_allocator/alloc_conf.py:5-16, 81-90, 124-135).",
        "Disable expandable_segments around pluggable-allocator MemPool contexts and release unused segments only through the allocator's own tracked trim path: expandable segments are incompatible with CuMemAllocator sleep-mode pools (pytorch/pytorch#147851), and torch.accelerator.empty_cache() does not release unused pluggable-allocator segments (pytorch/pytorch#145168); observe pool.snapshot() and invoke the allocator's own release entry point on retired pools (e.g., CuMemAllocator._trim, which verifies pointer_to_data ownership and awake state before invoking its free callback).",
        "Enforce strict two-phase teardown and pre-unmap synchronization for CUDAPluggableAllocator + MemPool: drain pending kernels with torch.accelerator.synchronize(device) before cuMemUnmap to prevent CUDA_ERROR_ILLEGAL_ADDRESS races, and drop MemPool references + gc.collect() BEFORE releasing the owning CUDAPluggableAllocator wrapper so ~MemPool never invokes a freed allocator vtable.",
        "Respect CUDA VMM granularity, singleton callback ownership, and sleep/wake policy boundaries: align cuMemAddressReserve/cuMemCreate sizes to CU_MEM_ALLOC_GRANULARITY_MINIMUM, keep CuMemAllocator as a process singleton (the C extension stores global callback pointers), note that NCCL buffers live outside CuMemBackend pools, and never expect sleep() or discard() to change the backup policy of already-asleep allocations."
      ],
      "validation_plan": [
        "Verify current_alloc_conf() preserves unrelated options (e.g. max_split_size_mb) before, during, and after entering a non_expandable_allocations() or use_memory_pool() context.",
        "Check per-tag allocated bytes before sleep(), during sleep() (confirming expected GiB offloaded to CPU vs discarded and unmapped), and after wake_up(tags), verifying zero policy-conflict warnings and zero CUDA_ERROR_ILLEGAL_ADDRESS errors under concurrent frees.",
        "Verify clean process exit with release_pools() registered via atexit (no 'pure virtual method called' abort during interpreter shutdown)."
      ],
      "provenance_readsets": [
        "references/cuda-vmm-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../cuda-cudagraph-pool-lifecycle/SKILL.md",
        "../../host/linux-memory-allocator-tuning/SKILL.md",
        "../../host/host-memory-management/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no GPU allocation, sleep/wake, or cuMem benchmark was executed.",
        "Third-party sleep-mode backends (CUDA process checkpoint, CRIU, durable snapshot) are extension points in SleepModeBackendFactory and are not implemented in the pinned files.",
        "CUDAPluggableAllocator (.so loading via ctypes.CDLL) is documented as Unix-only in torch/cuda/memory.py:1646-1647."
      ]
    }
---

# CUDA VMM and Pluggable Allocator Lifecycle (`cuMem*`, `MemPool`, `CuMemAllocator`)

Use this candidate skill to configure, diagnose, and verify CUDA Virtual Memory
Management (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` /
`cuMemSetAccess`), PyTorch `CUDAPluggableAllocator` and `MemPool` lifecycles,
`PYTORCH_ALLOC_CONF` runtime mutation rules, and vLLM `CuMemAllocator`
sleep/wake VRAM offload. Contracts are **source-derived** from
`vllm-project/vllm` (`941027281d7aa73e5fcd66261256d5c5bead792e`, Apache-2.0)
and `pytorch/pytorch` (`010e007f61122d407d7b65a91e5018bde694ec51`,
BSD-3-Clause); `empirical_validation` is **not_run**.

See [CUDA VMM and pluggable allocator contracts](references/cuda-vmm-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact C/Python signatures, teardown order, and caveats.

## 1. Mutate `PYTORCH_ALLOC_CONF` as a whole string (`alloc_conf.py`)

PyTorch's allocator config parser (`parseArgs`) resets every option not present
in the string passed to `torch._C._accelerator_setAllocatorSettings` /
`torch.cuda.memory._set_allocator_settings` (`vllm/device_allocator/alloc_conf.py:5-16`,
`torch/cuda/memory.py:1401-1403`):

1. **Precedence order (`alloc_conf.py:27-31`):** `PYTORCH_ALLOC_CONF` wins over
   `PYTORCH_CUDA_ALLOC_CONF`, which wins over `PYTORCH_HIP_ALLOC_CONF`.
2. **Read live state first (`alloc_conf.py:48-69`):** query
   `torch.cuda.memory._snapshot().get("allocator_settings")` before falling back
   to `os.environ`, so runtime writes by other components are not lost.
3. **Flip only the target key (`alloc_conf.py:81-90, 124-135`):** rewrite the
   full comma-separated string when toggling `expandable_segments:False`, then
   restore the saved string in `finally`. Passing a bare
   `"expandable_segments:False"` silently resets `max_split_size_mb`,
   `garbage_collection_threshold`, and `roundup_power2_divisions`.

## 2. PyTorch `CUDAPluggableAllocator` and `MemPool` contracts

Verified against `pytorch/pytorch@010e007f` (`torch/cuda/memory.py:1628-1745`)
and `vllm-project/vllm@94102728` (`vllm/device_allocator/cumem.py:220-257, 453-506`):

1. **Global vs scoped custom allocators:**
   - `change_current_allocator(allocator)` (`memory.py:1662-1673`) errors if the
     current CUDA allocator has already been initialized/used.
   - `CUDAPluggableAllocator(path_to_so_file, alloc_fn_name, free_fn_name)`
     (`memory.py:1628-1660`, Unix-only) loads C symbols dispatched by
     `torch/csrc/cuda/CUDAPluggableAllocator.cpp:27-28, 139` with four-argument
     free ABI: `void* alloc_fn(size_t size, int device, cudaStream_t stream)`
     and `void free_fn(void* ptr, size_t size, int device, cudaStream_t stream)`
     (matching vLLM `csrc/cumem_allocator.cpp:487`; note that the Python
     docstring at `memory.py:1644` omits `device`).
   - `MemPool(allocator=..., use_on_oom=False, no_split=False)` (and
     `MemPool.from_py_allocator`, `memory.py:1685-1745`) scopes a custom
     allocator to the current device at creation time.
2. **Incompatible with `expandable_segments` (`cumem.py:453-465`):**
   disable `expandable_segments` while entering a `CuMemAllocator`
   `use_memory_pool(tag)` context (`pytorch/pytorch#147851`) and restore the
   previous config on exit.
3. **`empty_cache()` does not reclaim pluggable-allocator pools (`cumem.py:482-506`):**
   `torch.accelerator.empty_cache()` does not free unused segments held by a
   pluggable-allocator `MemPool` (`pytorch/pytorch#145168`). Use
   `pool.snapshot()` to observe unused segments (`allocated_size == 0`, e.g.,
   transient high-precision tensors freed during online quantization), and
   release them only through the allocator's own tracked entry point on pools
   that will not be allocated from again (e.g., `CuMemAllocator._trim(pool)`,
   which checks `self.pointer_to_data` and `not data.is_asleep` before calling
   `self._unmap_and_release(self._python_free_callback(...))`) rather than
   manually unmapping arbitrary snapshot rows.
4. **Two-phase teardown to prevent pure-virtual-call aborts (`cumem.py:220-254`):**
   `MemPool` holds a non-owning pointer to the C++ allocator owned by Python's
   `CUDAPluggableAllocator`. During shutdown (`atexit`), drop `MemPool`
   references and run `gc.collect()` **before** clearing the
   `CUDAPluggableAllocator` wrappers; otherwise `~MemPool -> emptyCache ->
   release_block` can call into a freed allocator (`pytorch/pytorch#145168`).

## 3. CUDA VMM driver lifecycle (`csrc/cumem_allocator.cpp`)

1. **Context & granularity (`cumem_allocator.cpp:109, 131-132, 370-375`):**
   call `ensure_context(device)`, query `cuMemGetAllocationGranularity` with
   `CU_MEM_ALLOC_GRANULARITY_MINIMUM`, and round allocation sizes up to a
   multiple of `granularity`.
2. **Reserve -> create -> map -> set access (`cumem_allocator.cpp:147-242, 379`):**
   - `cuMemAddressReserve(&d_mem, alignedSize, 0, 0, 0)` reserves a virtual
     address range that survives `sleep()`/`wake_up()` at the same pointer.
   - `cuMemCreate` allocates physical memory (`CU_MEM_ALLOCATION_TYPE_PINNED`,
     `CU_MEM_LOCATION_TYPE_DEVICE`, `CU_MEM_ALLOCATION_COMP_NONE`), attempting
     `CU_MEM_HANDLE_TYPE_FABRIC` and falling back to
     `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`.
   - `cuMemMap` binds the handle to `d_mem`, and `cuMemSetAccess` grants
     `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`.
3. **Synchronize before unmap (`cumem.py:291-296`, `cumem_allocator.cpp:261-267, 588-593`):**
   because pluggable-allocator frees do not defer reclaim like the native
   caching allocator, call `torch.accelerator.synchronize(device)` before
   `cuMemUnmap` + `cuMemRelease` (and `cuMemAddressFree` on final free) to
   prevent in-flight kernels from hitting `CUDA_ERROR_ILLEGAL_ADDRESS`.

## 4. Sleep/wake offload contracts (`cumem.py`, `sleep_mode_backend.py`)

- **Singleton ownership (`cumem.py:94-118`):** `CuMemAllocator` must remain a
  singleton because `csrc/cumem_allocator.cpp:103-104` stores global Python
  malloc/free callback pointers.
- **Offload vs discard (`cumem.py:305-436`, `sleep_mode_backend.py:78-103`):**
  `CuMemBackend.suspend()` offloads `("weights", "runtime", "cudagraph")`
  (excluding caller-specified `discardable` addresses) and discards other tags
  such as KV cache; NCCL buffers live outside the allocator pool and remain
  untouched. Already-asleep allocations keep their original backup policy even
  if `sleep()` or `discard()` is called again with a different policy.
- **Host page-table locking (`cumem.py:149-191`):** when
  `cudaDevAttrPageableMemoryAccessUsesHostPageTables == 1` (e.g., Grace),
  `CuMemAllocator` calls `mlock` on `cudaHostAlloc` CPU backups so host reclaim
  does not unmap backup pages and stall wake-up copies.

## 5. Refusal points

- Refuse to call `_set_allocator_settings("expandable_segments:False")` without
  reading and preserving the rest of `current_alloc_conf()`.
- Refuse to assume `torch.cuda.empty_cache()` releases unused segments inside a
  pluggable-allocator `MemPool`.
- Refuse to call `cuMemUnmap` on active pool allocations without first
  synchronizing the owning device stream.
- Refuse to instantiate multiple `CuMemAllocator` instances in one process or
  expect `sleep()`/`discard()` to retroactively alter already-asleep
  allocations.
