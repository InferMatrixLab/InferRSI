---
name: gpudirect-storage-cufile
description: "Observe, diagnose, configure, optimize, and verify NVIDIA GPUDirect Storage (GDS), cuFile, KvikIO, and the nvidia-fs kernel driver for direct NVMe/RDMA storage-to-GPU I/O: KVIKIO_COMPAT_MODE (AUTO/ON/OFF), KVIKIO_NTHREADS, KVIKIO_TASK_SIZE, KVIKIO_GDS_THRESHOLD, KVIKIO_BOUNCE_BUFFER_SIZE, O_DIRECT dual-fd registration, sync_default_stream ordering, fsync/O_SYNC metadata durability, and /proc/driver/nvidia-fs/{version,modules,bridges,peer_affinity,peer_distance,stats} BAR1 and cross-root-port telemetry. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "Apache-2.0; GPL-2.0",
      "tags": [
        "gds",
        "gpudirect-storage",
        "cufile",
        "kvikio",
        "nvidia-fs",
        "o-direct",
        "nvme",
        "bar1",
        "storage",
        "checkpoint"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/rapidsai/kvikio",
          "commit": "e4bd3f9ddb3b946f998429ba704696a72be5d0dc",
          "paths": [
            "LICENSE",
            "cpp/src/defaults.cpp",
            "cpp/src/file_handle.cpp",
            "cpp/include/kvikio/file_handle.hpp",
            "cpp/include/kvikio/shim/cufile.hpp"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "KvikIO runtime environment variables and defaults (KVIKIO_COMPAT_MODE, KVIKIO_NTHREADS/KVIKIO_NUM_THREADS, KVIKIO_TASK_SIZE, KVIKIO_GDS_THRESHOLD, KVIKIO_BOUNCE_BUFFER_SIZE, KVIKIO_AUTO_DIRECT_IO_*, KVIKIO_THREAD_POOL_PER_BLOCK_DEVICE), dual-fd O_DIRECT FileHandle contract and pread/pwrite size < gds_threshold POSIX shortcut (cpp/src/file_handle.cpp), cuFile default-stream ordering (sync_default_stream), fsync/O_SYNC durability rules, and cuFile dynamic shim directly inspected; no GDS I/O run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/gds-nvidia-fs",
          "commit": "6a65099b667e1838109952a87dcc6c9414ebf81f",
          "paths": [
            "LICENSE",
            "README.md",
            "src/nvfs-core.c",
            "src/nvfs-proc.c",
            "src/nvfs-stat.c"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "nvidia-fs kernel module O_DIRECT enforcement, module parameters (max_devices, dbg_enabled, info_enabled, rw_stats_enabled, peer_stats_enabled, require_cap_sys_admin, keep_dma_ops_registered), and /proc/driver/nvidia-fs/{devcount,version,bridges,modules,stats,peer_affinity,peer_distance} BAR1/shadow-buffer/cross-root-port telemetry directly inspected; no kernel module or NVMe benchmark executed."
        }
      ],
      "applicability": {
        "scope": "GPUDirect Storage (GDS / cuFile / KvikIO / nvidia-fs) host-to-GPU direct I/O verification, compatibility-mode fallback diagnosis, threadpool/chunk/threshold tuning, and BAR1/PCIe topology telemetry.",
        "hardware": "Linux hosts with NVIDIA GPUs, NVMe or RDMA-capable storage, and optional nvidia-fs.ko + libcufile",
        "workload": "Large checkpoint/weight loading, tensor offload, and direct NVMe-to-VRAM streaming workloads",
        "prerequisites": [
          "Inspect /proc/driver/nvidia-fs/{version,modules,bridges,peer_affinity,peer_distance,stats} and lsmod | grep nvidia_fs before assuming true GDS DMA is active",
          "Confirm filesystem support (ordered-mode ext4/XFS on NVMe/NVMeOF or supported RDMA parallel FS) and O_DIRECT compatibility",
          "Record baseline storage throughput and CPU bounce-buffer memory before changing KVIKIO_* or nvidia-fs module parameters"
        ],
        "refusal_point": "Refuse to claim GDS zero-copy DMA is active from KVIKIO_COMPAT_MODE=OFF alone without verifying I/O buffer size >= gds_threshold (pread/pwrite take a POSIX shortcut below gds_threshold regardless of compat mode) and per-window /proc/driver/nvidia-fs/stats counter deltas, assume cuFileRead/Write is implicitly ordered on the CUDA default stream without sync_default_stream=true, or rely on GDS writes surviving crash without explicit fsync(2) or O_SYNC.",
        "excluded_mechanisms": [
          "General Linux NVMe blk-mq, I/O schedulers, ext4/XFS mount flags, and io_uring tuning (covered by nvme-filesystem-io-tuning)",
          "PCIe ACS, root-complex P2PDMA topology, and IOMMU domain configuration (covered by pcie-iommu-hardware-topology)",
          "Storage benchmark methodology and fio/iostat measurement rigor (covered by storage-io-measurement)",
          "Vendor cufile.json undocumented fields and proprietary storage-array firmware tuning (external to pinned KvikIO and gds-nvidia-fs sources)"
        ]
      },
      "recommendations": [
        "Verify whether the host is actually running true GDS DMA or silently using POSIX compatibility mode before benchmarking: KvikIO defaults to KVIKIO_COMPAT_MODE=AUTO, which checks is_cufile_available() once and falls back to CompatMode::ON if libcufile or nvidia-fs is unavailable; inspect /proc/driver/nvidia-fs/{version,modules,stats} (enabling rw_stats_enabled=1 and peer_stats_enabled=1 on nvidia-fs when needed) to verify Reads/Writes, Active Shadow-Buffer (MiB), Bar1-map, and cross_root_port(%) directly.",
        "Respect the O_DIRECT, alignment, and stream-ordering contracts of cuFile and nvidia-fs: nvidia-fs rejects I/O lacking O_DIRECT with -EINVAL (nvfs-core.c:1708-1712), KvikIO FileHandle maintains dual file descriptors (one with O_DIRECT and one without), and cuFile read/write is NOT automatically ordered with respect to prior work in the CUDA default (null) stream — keep sync_default_stream=true (the KvikIO default) unless explicitly ordering on a non-default stream.",
        "Tune KvikIO parallelism and chunking explicitly via environment variables instead of relying on the single-thread default (KVIKIO_NTHREADS/KVIKIO_NUM_THREADS defaults to 1): size KVIKIO_TASK_SIZE (default 4 MiB), KVIKIO_GDS_THRESHOLD (default 16 KiB — below this size pread/pwrite bypasses the thread pool and uses POSIX directly), KVIKIO_BOUNCE_BUFFER_SIZE (default 16 MiB for compatibility/fallback paths), and KVIKIO_THREAD_POOL_PER_BLOCK_DEVICE (default false) to match device queue depth and PCIe topology.",
        "Handle durability and buffer lifetimes explicitly: GDS updates filesystem metadata in system memory without guaranteeing disk persistence on crash (call fsync(2) or open with O_SYNC when durability is required), pass the registered allocation base address as devPtr_base with relative devPtr_offset for cuFileBufRegister'd buffers, and ensure any std::future returned by FileHandle::pread/pwrite is consumed before destroying the FileHandle or ThreadPool."
      ],
      "validation_plan": [
        "Treat KVIKIO_COMPAT_MODE resolving to OFF as a precondition only (not proof of GDS DMA): for each measured I/O window, also verify the API path, device buffer size >= KVIKIO_GDS_THRESHOLD (since pread/pwrite route size < gds_threshold to POSIX regardless of compat mode, cpp/src/file_handle.cpp:334-335, 385-397, 530-543), and matching backend/counter increments.",
        "Read /proc/driver/nvidia-fs/{version,modules,bridges,peer_affinity,peer_distance,stats} before and after each I/O window (writing to /proc/driver/nvidia-fs/stats resets counters; enable rw_stats_enabled=1 for full throughput/byte counts) to confirm direct Reads/Writes increment for that window with zero unexplained err / io_state_err / dma-map / cpu-gpu-pages errors.",
        "Check per-GPU max_pinned_MiB= (and Registered_MiB= / Cache_MiB=) plus cross_root_port(%) in /proc/driver/nvidia-fs/stats (with peer_stats_enabled=1) to verify NVMe-to-GPU locality avoids cross-root-port PCIe bottlenecks."
      ],
      "provenance_readsets": [
        "references/gds-cufile-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../nvme-filesystem-io-tuning/SKILL.md",
        "../pcie-iommu-hardware-topology/SKILL.md",
        "../storage-io-measurement/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no NVMe, cuFile, KvikIO, or nvidia-fs benchmark was executed.",
        "cufile.json runtime configuration keys and distributed filesystem client setup (Exascaler, WekaFS, VAST) are outside the pinned KvikIO and gds-nvidia-fs source files.",
        "nvidia-fs read/write throughput/latency counters and cross_root_port(%) remain inactive until module parameters rw_stats_enabled and peer_stats_enabled are enabled."
      ]
    }
---

# GPUDirect Storage (`cuFile`, KvikIO, and `nvidia-fs`)

Use this candidate skill to observe, diagnose, configure, optimize, and verify
NVIDIA GPUDirect Storage (GDS) direct storage-to-GPU I/O via `rapidsai/kvikio`
and the `NVIDIA/gds-nvidia-fs` kernel driver (`nvidia-fs.ko`). Contracts are
**source-derived** from `rapidsai/kvikio`
(`e4bd3f9ddb3b946f998429ba704696a72be5d0dc`, Apache-2.0) and
`NVIDIA/gds-nvidia-fs` (`6a65099b667e1838109952a87dcc6c9414ebf81f`, GPL-2.0);
`empirical_validation` is **not_run**.

See [GDS, KvikIO, and `nvidia-fs` contracts](references/gds-cufile-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
verified environment variables, kernel parameters, `/proc` counters, and
caveats.

## 1. Preflight: verify `nvidia-fs` driver health and true GDS mode

Never assume GDS DMA is active just because KvikIO succeeded:

1. **Kernel driver procfs (`src/nvfs-proc.c:243-279`, `src/nvfs-stat.c:167-298`):**
   `nvidia-fs` exposes `/proc/driver/nvidia-fs/` with:
   - `version`, `devcount`, `modules`, `bridges`
   - `peer_affinity` and `peer_distance` (GPU-to-storage PCIe affinity)
   - `stats` (read-write `0644`; writing any string resets all counters via
     `nvfs_stats_clear` at `nvfs-stat.c:618-622`).
2. **Module parameters (`src/nvfs-core.c:103-107, 2569-2581`):**
   - `rw_stats_enabled` (default `0`) gates full `Reads`/`Writes` byte counts,
     bandwidth (`MiB/s`), and average latency (`usec`) in `stats` (only error
     counts show when `0`).
   - `peer_stats_enabled` (default `0`) gates per-GPU `cross_root_port(%)`
     PCIe locality reporting (`nvfs-stat.c:150-152`).
   - `max_devices`, `dbg_enabled` (`0`), `info_enabled` (`1`),
     `require_cap_sys_admin`, and `keep_dma_ops_registered`.
3. **KvikIO compatibility-mode check (`cpp/src/defaults.cpp:99, 193-200`):**
   `KVIKIO_COMPAT_MODE` defaults to `AUTO`, which evaluates
   `is_cufile_available()` once and resolves to `CompatMode::OFF` (GDS enabled)
   or silently falls back to `CompatMode::ON` (POSIX host bounce buffer). Set
   `KVIKIO_COMPAT_MODE=OFF` during validation if silent fallback must fail
   loudly.

## 2. Diagnose `nvidia-fs` counters: BAR1, shadow buffer, and errors

Inspect `/proc/driver/nvidia-fs/stats` before and after a matched I/O window
(`src/nvfs-stat.c:184-296`):

- **`Active Shadow-Buffer (MiB)`** & **`Bar1-map` (`n`, `ok`, `err`, `free`,
  `callbacks`, `active`, `delay-frees`):** rising `Bar1-map err` or high
  per-GPU `max_pinned_MiB=` (printed alongside `Registered_MiB=` and
  `Cache_MiB=` at `nvfs-stat.c:134-147`) indicates GPU BAR1 mapping exhaustion
  (`nvfs-core.c:1246-1252` pins GPU pages via
  `nvfs_nvidia_p2p_get_pages_persistent`).
- **`Error` (`cpu-gpu-pages`, `sg-ext`, `dma-map`, `dma-ref`):** flags mixed
  CPU/GPU buffers, scatter-gather limits, or IOMMU/DMA mapping failures
  (cross-check `pcie-iommu-hardware-topology`).
- **`Writes` `pg-cache` / `pg-cache-fail` / `pg-cache-eio` & `Sparse Reads`:**
  identifies page-cache fallback or sparse file hole handling.
- **`cross_root_port(%)`:** with `peer_stats_enabled=1`, non-zero values mean
  storage-to-GPU DMA crosses CPU root ports (verify PCIe/NUMA topology).

## 3. Configure KvikIO defaults and `O_DIRECT` / chunking contracts

Verified against `rapidsai/kvikio@e4bd3f9d` (`cpp/src/defaults.cpp:82-182`,
`cpp/include/kvikio/file_handle.hpp:36-88, 225-290`):

1. **Thread pool sizing:** `KVIKIO_NTHREADS` (alias `KVIKIO_NUM_THREADS`)
   defaults to **`1`** thread (`defaults.cpp:86-91`) — scale explicitly to
   saturate multi-queue NVMe devices, and evaluate
   `KVIKIO_THREAD_POOL_PER_BLOCK_DEVICE` (default `false`) on multi-NVMe hosts.
2. **Task chunking & small-I/O shortcut:**
   - `KVIKIO_TASK_SIZE` defaults to **`4 MiB`** (`4 * 1024 * 1024`) — `pread` /
     `pwrite` partition each operation into `task_size` tasks across the thread
     pool.
   - `KVIKIO_GDS_THRESHOLD` defaults to **`16 KiB`** (`16 * 1024`) — in
     `cpp/src/file_handle.cpp:334-335, 385-397, 530-543`, `pread`/`pwrite`
     evaluate `uses_posix = is_host || size < gds_threshold || is_compat_mode_preferred()`
     and take a direct synchronous POSIX shortcut whenever `size < gds_threshold`,
     **even when `KVIKIO_COMPAT_MODE=OFF`**. Never treat `CompatMode::OFF` alone
     as proof that small-buffer I/O used GDS DMA; verify both buffer size
     `>= gds_threshold` and per-window `/proc/driver/nvidia-fs/stats` deltas.
   - `KVIKIO_BOUNCE_BUFFER_SIZE` defaults to **`16 MiB`** (`16 * 1024 * 1024`)
     for host-staging / compatibility paths.
3. **`O_DIRECT` dual-descriptor contract:**
   - `nvidia-fs` enforces `O_DIRECT` on incoming I/O and returns **`-EINVAL`**
     if `(file->f_flags & O_DIRECT) == 0` (`nvfs-core.c:1708-1712`).
   - KvikIO `FileHandle` opens two file descriptors per file — one with
     `O_DIRECT` and one without (`file_handle.hpp:36-38, 71-73`) — and
     controls POSIX direct-I/O fallback via `KVIKIO_AUTO_DIRECT_IO_READ`
     (`false`), `KVIKIO_AUTO_DIRECT_IO_READ_OVERREAD` (`false`), and
     `KVIKIO_AUTO_DIRECT_IO_WRITE` (`true`).
   - Unaligned offsets/sizes still return correct data via `FileHandle::read` /
     `write`, but do not match aligned GDS throughput (`file_handle.hpp:156-157`).

## 4. Stream ordering, buffer registration, durability, and lifetime traps

1. **CUDA default-stream ordering trap (`file_handle.hpp:173-179, 210-216`):**
   unlike standard synchronous CUDA APIs, `cuFile` is **not** implicitly
   ordered with respect to prior non-`cuFile` work on the CUDA default (null)
   stream. Keep `sync_default_stream = true` (KvikIO default) when mixing
   `cuFile` I/O with default-stream kernels (in compatibility mode or host
   memory, operations are already default-stream ordered and
   `sync_default_stream` is ignored).
2. **Registered buffer base pointer (`file_handle.hpp:160-172`):** when using
   `cuFileBufRegister` / `buffer_register`, pass the **registered base
   address** as `devPtr_base` and put any slice offset in `devPtr_offset`
   (rather than adding the offset to `devPtr_base`).
3. **Crash durability (`file_handle.hpp:196-201`):** GDS updates standard
   filesystem metadata in system memory and does **not** flush it to persistent
   storage; call `fsync(2)` explicitly (or open with `O_SYNC`) when checkpoint
   or artifact durability is required.
4. **Async future lifetime (`file_handle.hpp:255-257`):** any `std::future`
   returned by `FileHandle::pread`/`pwrite` **must** finish (`get()`/`wait()`)
   before destroying the `FileHandle` or `ThreadPool` (otherwise undefined
   behavior).
5. **Driver lifecycle (`shim/cufile.hpp:63-74`):** every `cuFileDriverOpen()`
   must be paired with a matching `cuFileDriverClose()`.

## 5. Refusal points

- Refuse to report GDS performance numbers from `KVIKIO_COMPAT_MODE=OFF` alone
  without also confirming `size >= KVIKIO_GDS_THRESHOLD` (for `pread`/`pwrite`,
  small buffers still take the POSIX shortcut when mode is `OFF`) and per-window
  `/proc/driver/nvidia-fs/stats` counter increments.
- Refuse to disable `sync_default_stream` while launching dependent GPU kernels
  on the default CUDA stream without explicit stream synchronization.
- Refuse to assume GDS writes are crash-durable without `fsync(2)` or `O_SYNC`.
- Refuse to expect direct `nvidia-fs` I/O on a file descriptor opened without
  `O_DIRECT` (`nvfs-core.c` rejects it with `-EINVAL`).
