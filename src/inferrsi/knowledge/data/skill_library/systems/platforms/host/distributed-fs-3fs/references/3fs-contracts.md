# DeepSeek 3FS Client and Configuration Contracts

Verified directly against `deepseek-ai/3FS`
(`a17ef08a098acd5427c9179dbed7c3d82335e3f7`, MIT) on 2026-12-22. Empirical
validation is `not_run`.

## 1. Python USRBIO Contracts (`hf3fs_fuse/io.py`)

| API / Control | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `register_fd` / `deregister_fd` | Registers an open OS file descriptor with the 3FS USRBIO client before `ioring.prepare(...)` and deregisters it before `os.close(fd)`. | `ioring` and `iovec` wrappers have no `close()` method. Follow `read_file()` cleanup in `finally`: (1) `deregister_fd(fd)` then `os.close(fd)`; (2) release `ior` and wrapped/shared `iov` via `del` (call `iov.destroy()` only on `make_owner_iovec` owner handles, never on shared/wrapped handles); (3) the shared-memory creator calls `shm.close()` and `shm.unlink()`. | `hf3fs_fuse/io.py:2-3, 10-54, 152-165` |
| `make_owner_iovec` vs `make_iovec` | `make_owner_iovec(mount, size, block_size=0, numa=-1)` creates an owner `iovec` owning its shm (`iov.destroy()` releases it). `make_iovec(shm, mount, block_size=0, numa=-1, use_dev_shm=True)` symlinks `/dev/shm/<shm.name>` into `<mount>/3fs-virt/iovs/<uuid>[.b<block_size>]`. | Never call `iov.destroy()` on shared/wrapped handles. Set `block_size > 0` for large buffers to avoid IB memory-registration driver issues. | `hf3fs_fuse/io.py:10-35, 59-88` |
| `make_ioring` (`io_depth`, `priority`, `flags`) | `io_depth == 0` submits all queued IOs; `io_depth > 0` submits `io_depth` IOs per batch; `io_depth < 0` submits up to `-io_depth` IOs per poll. `IorPriority`: `HIGH=-1`, `NORMAL=0`, `LOW=1`. | With `io_depth > 0`, failing to enqueue at least `io_depth` operations causes `wait()` to block. `flags=2` returns an error on file holes instead of zero-filling. | `hf3fs_fuse/io.py:54-57, 90-109` |

## 2. FUSE Client Configuration Defaults (`configs/hf3fs_fuse_main.toml`)

| Section / Key | Default | Operational Role | Source |
| --- | --- | --- | --- |
| Top-level cache & timeouts | `enable_read_cache = true`, `enable_writeback_cache = false`, `file_keep_cache = false`, `attr_timeout = 30.0`, `entry_timeout = 30.0`, `negative_timeout = 5.0`, `usrbio_enforce_access = true` | Controls FUSE page-cache policy, metadata TTLs, and USRBIO access enforcement. | `configs/hf3fs_fuse_main.toml:2-53` |
| `[async_fuse_worker]` | `threads_num = 32`, `coroutines_num = 256`, `queue_size = 1024` | Bounds asynchronous FUSE worker concurrency. | `configs/hf3fs_fuse_main.toml:55-58` |
| `[io_bufs]` | `max_buf_size = '1MB'`, `max_readahead = '1MB'`, `write_buf_size = '1MB'`, `write_pool_size = 64`, `write_pool_threshold = '2MB'`, `write_pool_wait_when_full = true` | Controls FUSE read-ahead and write-buffer pool sizing. | `configs/hf3fs_fuse_main.toml:243-249` |
| `[client.io_worker]` & `ibsocket` | `rdma_buf_pool_size = 1024`, `rdma_connect_timeout = '5s'`, `rdma_poll_interval = '50ms'`, `max_rdma_wr = 128`, `max_rdma_wr_per_post = 32`, `record_rdma_latency = true`, `enable_rdma_control = false` | Controls client RDMA work-request depth and connection timeouts. | `configs/hf3fs_fuse_main.toml:45, 83, 93-128` |
| `[meta]` | `network_type = 'RDMA'`, `max_concurrent_requests = 128`, `dynamic_stripe = true`, `inode_routing = true`, `stat_version_cache_enable = true`, `stat_version_cache_shards = 16`, `stat_version_cache_size = '64MB'` | Controls metadata transport, striping, and stat-version caching. | `configs/hf3fs_fuse_main.toml:251-271` |

## 3. Runtime & Build Prerequisites (`README.md`)

| Requirement | Verified Rule | Source |
| --- | --- | --- |
| `io_uring` & seccomp (storage/test scope) | Storage test suites (`test_storage_store`, `test_storage*`), `TestLibUring` (`test_common`), and integration suites that start storage services require `sysctl kernel.io_uring_disabled=0`; Docker default seccomp blocks `io_uring_setup`, `io_uring_enter`, and `io_uring_register` (allow those specific syscalls via a custom seccomp profile; `--security-opt seccomp=unconfined` is only for disposable test containers). | Scoped to storage services and those test suites — does not require FUSE/USRBIO/native clients to change host sysctl or container seccomp policy. | `README.md:179-182` |
| Install prefix | Install into a dedicated prefix (e.g., `/opt/hf3fs`) rather than `/usr` or `/usr/local` so bundled `libjemalloc.so.2`, `libfdb_c.so`, and `fusermount3` do not shadow system packages. | `README.md:119` |
