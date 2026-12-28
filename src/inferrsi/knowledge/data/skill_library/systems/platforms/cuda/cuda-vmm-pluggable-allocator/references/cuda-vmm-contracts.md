# CUDA VMM and Pluggable Allocator Contracts

Verified directly against `vllm-project/vllm`
(`941027281d7aa73e5fcd66261256d5c5bead792e`, Apache-2.0) and
`pytorch/pytorch` (`010e007f61122d407d7b65a91e5018bde694ec51`, BSD-3-Clause)
on 2026-12-21. Empirical validation is `not_run`.

## 1. PyTorch Allocator Config and `MemPool` Contracts (`pytorch/pytorch` @ `010e007f`, `vllm` @ `94102728`)

| API / Control | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `ALLOC_CONF_ENV_VARS` & `set_alloc_conf` | Precedence: `PYTORCH_ALLOC_CONF` > `PYTORCH_CUDA_ALLOC_CONF` > `PYTORCH_HIP_ALLOC_CONF`. `set_alloc_conf` calls `torch._C._accelerator_setAllocatorSettings` (or `torch.cuda.memory._set_allocator_settings`). | PyTorch `parseArgs` resets every option omitted from the string; toggling one flag requires reading `current_alloc_conf()` (live `_snapshot()["allocator_settings"]` -> env) and writing the full string back. | `vllm/device_allocator/alloc_conf.py:5-16, 27-90, 115-135`; `torch/cuda/memory.py:1401-1403` |
| `get_allocator_backend()` | Returns active allocator backend (`"native"` or `"cudaMallocAsync"`). | Reflects `PYTORCH_ALLOC_CONF` backend selection. | `torch/cuda/memory.py:1406-1415` |
| `CUDAPluggableAllocator` & `change_current_allocator` | Dynamically loads `alloc_fn(size_t, int, cudaStream_t)` and `free_fn(void*, size_t, int, cudaStream_t)` from a `.so` file via `ctypes.CDLL`; C++ dispatcher invokes `free_fn_(ptr, size, device_idx, stream)`. | Unix-only; `change_current_allocator` errors if the current allocator is already initialized/used. Note: `torch/cuda/memory.py:1644` docstring omits the `device` parameter; follow the C++ dispatcher ABI (`CUDAPluggableAllocator.cpp:28, 139`, matching vLLM `csrc/cumem_allocator.cpp:487`). | `torch/csrc/cuda/CUDAPluggableAllocator.cpp:26-29, 125-140`; `torch/cuda/memory.py:1628-1673` |
| `MemPool` & `MemPool.from_py_allocator` | Scopes a custom allocator to the current device at creation (`use_on_oom=False`, `no_split=False`). | `MemPool` holds a non-owning pointer to the allocator; releasing `CUDAPluggableAllocator` before `~MemPool` can abort with `"pure virtual method called"` (`pytorch/pytorch#145168`). | `torch/cuda/memory.py:1685-1745`; `vllm/device_allocator/cumem.py:220-254` |

## 2. CUDA VMM Driver API & `CuMemAllocator` Contracts (`vllm-project/vllm` @ `94102728`)

| Mechanism | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| Granularity & virtual address reserve | `my_malloc` calls `ensure_context(device)`, queries `cuMemGetAllocationGranularity(..., CU_MEM_ALLOC_GRANULARITY_MINIMUM)`, rounds up `alignedSize`, and calls `cuMemAddressReserve(&d_mem, alignedSize, 0, 0, 0)`. | Virtual address stays reserved across `sleep()`/`wake_up()` so tensor pointers remain valid after physical pages are remapped. | `csrc/cumem_allocator.cpp:109-133, 355-379` |
| Physical allocation & mapping | `create_and_map` calls `cuMemCreate` (`PINNED`, `DEVICE`, `COMP_NONE`; tries `CU_MEM_HANDLE_TYPE_FABRIC`, falls back to `POSIX_FILE_DESCRIPTOR`), `cuMemMap`, and `cuMemSetAccess(..., PROT_READWRITE)`. | `unmap_and_release` calls `cuMemUnmap` + `cuMemRelease`; `my_free` additionally calls `cuMemAddressFree`. | `csrc/cumem_allocator.cpp:137-285, 487-593` |
| Pre-unmap stream sync | `_python_free_callback` calls `torch.accelerator.synchronize(data.handle[0])` before returning the handle to C++ `cuMemUnmap`. | Pluggable allocators do not defer reclaim like the native caching allocator; omitting sync races in-flight kernels (`CUDA_ERROR_ILLEGAL_ADDRESS`). | `vllm/device_allocator/cumem.py:275-303` |
| `use_memory_pool(tag)` & `_trim(pool)` | Temporarily disables `expandable_segments` (`pytorch/pytorch#147851`), keeps strong refs in `allocator_and_pools` (`pytorch/pytorch#146431`), and trims `allocated_size == 0` segments on exit (`pytorch/pytorch#145168`). | `torch.accelerator.empty_cache()` does not release pluggable-allocator segments; explicit `_trim` is required. | `vllm/device_allocator/cumem.py:438-506` |
| `sleep` / `discard` / `wake_up` & `CuMemBackend` | `CuMemBackend.suspend()` offloads `("weights", "runtime", "cudagraph")` (minus `discardable` addresses) to CPU (`cudaHostAlloc` + `mlock` on host-page-table devices, else `mmap`), unmaps physical memory, and remaps on `wake_up(tags)`. | Singleton only (`g_python_malloc_callback`/`g_python_free_callback` are C++ globals). NCCL buffers are outside the pool. Calling `sleep`/`discard` on already-asleep allocations does not change their backup policy (`has_policy_conflict`). | `vllm/device_allocator/cumem.py:94-118, 149-191, 305-436`; `vllm/device_allocator/sleep_mode_backend.py:78-103` |
