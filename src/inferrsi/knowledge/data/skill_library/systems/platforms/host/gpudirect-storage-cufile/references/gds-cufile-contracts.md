# GPUDirect Storage (`cuFile`, KvikIO, and `nvidia-fs`) Contracts

Verified directly against `rapidsai/kvikio`
(`e4bd3f9ddb3b946f998429ba704696a72be5d0dc`, Apache-2.0) and
`NVIDIA/gds-nvidia-fs` (`6a65099b667e1838109952a87dcc6c9414ebf81f`, GPL-2.0) on
2026-12-18. Empirical validation is `not_run`.

## 1. KvikIO environment defaults and `FileHandle` contracts (`rapidsai/kvikio` @ `e4bd3f9d`)

| Control / API | Verified Semantics & Default | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `KVIKIO_COMPAT_MODE` | Default `AUTO`. `infer_compat_mode_if_auto()` evaluates `is_cufile_available()` once and resolves to `CompatMode::OFF` (GDS) or `CompatMode::ON` (POSIX compatibility). | Silent fallback to `ON` masks broken GDS/driver setups unless explicitly checked or forced to `OFF`. | `cpp/src/defaults.cpp:48-55, 97-100, 193-200` |
| `KVIKIO_NTHREADS` (`KVIKIO_NUM_THREADS`) | Default **`1`** thread (`> 0` required); `KVIKIO_THREAD_POOL_PER_BLOCK_DEVICE` defaults to `false`. | Default single worker thread under-utilizes multi-queue NVMe unless scaled explicitly. | `cpp/src/defaults.cpp:82-92, 150-153` |
| `KVIKIO_TASK_SIZE`, `KVIKIO_GDS_THRESHOLD`, `KVIKIO_BOUNCE_BUFFER_SIZE` | Defaults: `task_size = 4 MiB` (`> 0`), `gds_threshold = 16 KiB` (`>= 0`), `bounce_buffer_size = 16 MiB` (`> 0`). | In `pread`/`pwrite`, `size < gds_threshold` bypasses the thread pool and uses POSIX directly. | `cpp/src/defaults.cpp:101-120`; `cpp/include/kvikio/file_handle.hpp:228-233, 270-275` |
| `KVIKIO_AUTO_DIRECT_IO_*` | Defaults: `AUTO_DIRECT_IO_READ = false`, `AUTO_DIRECT_IO_READ_OVERREAD = false`, `AUTO_DIRECT_IO_WRITE = true`. `FileHandle` opens two fds (with and without `O_DIRECT`). | `FileHandle::handle()` requires `!closed()` and `!is_compat_mode_preferred()`. | `cpp/src/defaults.cpp:143-148`; `cpp/include/kvikio/file_handle.hpp:36-38, 71-73, 110-129` |
| `FileHandle::{read,write,pread,pwrite}` | Supports `devPtr_base` + relative `devPtr_offset` for registered buffers and `sync_default_stream = true` (default). | `cuFile` is NOT implicitly ordered against non-`cuFile` work on the default CUDA stream (requires `sync_default_stream=true` or explicit sync; ignored in compat mode/host mem). GDS writes do not flush metadata to disk without `fsync(2)` or `O_SYNC`. Returned `std::future` must not outlive `FileHandle` or `ThreadPool`. | `cpp/include/kvikio/file_handle.hpp:152-290` |
| `cuFileAPI` dynamic shim | Loads `libcufile` via `dlopen` (`cuFileHandleRegister`, `cuFileRead`/`Write`, `cuFileBufRegister`, `cuFileBatchIO*`, `cuFileReadAsync`/`WriteAsync`, `cuFileStreamRegister`). Version encoded as `1000*major + 10*minor` (or `0` if `< 1.8`). | Every `cuFileDriverOpen()` call requires a matching `cuFileDriverClose()` call. | `cpp/include/kvikio/shim/cufile.hpp:19-111` |

## 2. `nvidia-fs` kernel driver & `/proc/driver/nvidia-fs/` contracts (`NVIDIA/gds-nvidia-fs` @ `6a65099b`)

| Mechanism / Path | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| Supported storage & requirements | Direct DMA/RDMA from storage to GPU memory via `nvidia-fs.ko`: XFS/EXT4 in ordered mode on NVMe/NVMeOF/ScaleFlux CSD, NFS over RDMA (MOFED >= 5.1), DDN Exascaler, WekaFS, VAST. | Requires `O_DIRECT` on open files; `nvfs-core.c` returns `-EINVAL` (`O_DIRECT flag is not set`) when `O_DIRECT` is absent. | `README.md:5-26`; `src/nvfs-core.c:1707-1713` |
| Module parameters | `max_devices`, `dbg_enabled` (`0`), `info_enabled` (`1`), `rw_stats_enabled` (`0`), `peer_stats_enabled` (`0`), `require_cap_sys_admin`, `keep_dma_ops_registered`. | Full `Reads`/`Writes` throughput/latency counters require `rw_stats_enabled=1`; per-GPU `cross_root_port(%)` requires `peer_stats_enabled=1`. | `src/nvfs-core.c:103-107, 502, 2231, 2292, 2569-2581` |
| `/proc/driver/nvidia-fs/*` | `proc_mkdir("driver/nvidia-fs")` creates read-only `devcount`, `version`, `bridges`, `modules`, `peer_affinity`, `peer_distance` (`0444`) and read-write `stats` (`0644`). | Writing to `/proc/driver/nvidia-fs/stats` triggers `nvfs_stats_clear()` and resets all counters (including per-GPU `max_bar_memory_pinned` and peer affinity). | `src/nvfs-proc.c:243-280`; `src/nvfs-stat.c:112-121, 580-639` |
| `stats` telemetry fields | Reports `Active Shadow-Buffer (MiB)`, `Active Process`, `Batches` (`n`/`ok`/`err`/`Avg-Submit-Latency`), `Reads`/`Writes` (`err`, `io_state_err`, `pg-cache`, `pg-cache-fail`, `pg-cache-eio`, plus `readMiB`/`writeMiB`/`Bandwidth`/`Avg-Latency` when `rw_stats_enabled`), `Sparse Reads`, `Mmap`, `Bar1-map` (`n`/`ok`/`err`/`free`/`callbacks`/`active`/`delay-frees`), `Error` (`cpu-gpu-pages`, `sg-ext`, `dma-map`, `dma-ref`), `Ops`, and per-GPU BAR1 & `cross_root_port(%)`. | Note: comments in `nvfs-stat.c` mention legacy `/proc/fs/nvfs/stats`, while `nvfs-proc.c:243-279` creates all entries under `/proc/driver/nvidia-fs/`. | `src/nvfs-stat.c:134-298`; `src/nvfs-proc.c:243-279` |
