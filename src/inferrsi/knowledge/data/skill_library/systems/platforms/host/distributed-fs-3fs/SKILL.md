---
name: distributed-fs-3fs
description: "Observe, configure, and verify DeepSeek Fire-Flyer File System (3FS) FUSE and USRBIO (user-space ring I/O) clients for AI training, checkpointing, and KVCache storage: hf3fs_fuse_main.toml cache/readahead/RDMA defaults, register_fd/deregister_fd, make_owner_iovec vs make_iovec /dev/shm symlinks, make_ioring io_depth semantics (0, >0, <0), and storage/test io_uring prerequisites. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "MIT",
      "tags": [
        "3fs",
        "hf3fs",
        "usrbio",
        "distributed-fs",
        "fuse",
        "rdma",
        "io-uring",
        "kvcache",
        "checkpoint"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/deepseek-ai/3FS",
          "commit": "a17ef08a098acd5427c9179dbed7c3d82335e3f7",
          "paths": [
            "LICENSE",
            "README.md",
            "hf3fs_fuse/io.py",
            "configs/hf3fs_fuse_main.toml"
          ],
          "readset": "references/sources.md",
          "license": "MIT",
          "scope": "3FS CRAQ architecture, FUSE vs USRBIO vs native KVCache client boundaries, Python USRBIO bindings (iovec, ioring, io_depth, IorPriority, register_fd/deregister_fd), hf3fs_fuse_main.toml defaults (writeback/read cache, io_bufs, RDMA ibsocket, meta routing), and io_uring/seccomp build-test prerequisites directly inspected; no 3FS cluster or fio benchmark executed."
        }
      ],
      "applicability": {
        "scope": "DeepSeek 3FS distributed parallel filesystem client configuration (FUSE and USRBIO ring I/O), memory/iovec lifecycle, and RDMA/io_uring deployment prerequisites.",
        "hardware": "Linux hosts with NVMe SSDs, RDMA (InfiniBand/RoCE) NICs, and Linux kernel supporting io_uring",
        "workload": "Distributed AI training data loading, burst checkpoint writes, and SSD-backed inference KVCache storage",
        "prerequisites": [
          "Confirm whether the workload uses FUSE, USRBIO (hf3fs_fuse/io.py), or the native KVCache chunk client before tuning hf3fs_fuse_main.toml",
          "When running storage test suites (test_storage_store, test_storage*), TestLibUring, or integration suites that start storage services, verify kernel.io_uring_disabled=0 and allow io_uring_setup/io_uring_enter/io_uring_register in container seccomp policy (not required for FUSE/USRBIO/native clients)",
          "Verify RDMA connectivity and /dev/shm capacity before creating shared-memory USRBIO iovecs"
        ],
        "refusal_point": "Refuse to call iov.destroy() on shared or wrapped iovecs (only make_owner_iovec handles own their shm), set io_depth > 0 in make_ioring without guaranteeing at least io_depth queued operations (otherwise wait() blocks), or assume Docker default seccomp permits storage/TestLibUring io_uring test suites without allowing io_uring_* syscalls.",
        "excluded_mechanisms": [
          "Local Linux NVMe blk-mq, ext4/XFS mount flags, and local io_uring tuning (covered by nvme-filesystem-io-tuning)",
          "NVIDIA GPUDirect Storage / cuFile / KvikIO direct storage-to-VRAM DMA (covered by gpudirect-storage-cufile)",
          "RDMA verbs MR registration, RoCEv2 PFC/ECN, and NIC counters (covered by rdma-roce-ib-fabric-tuning)",
          "Lustre, GPFS, and WekaFS distributed filesystem tuning (external to pinned deepseek-ai/3FS sources)"
        ]
      },
      "recommendations": [
        "Choose the matching 3FS access path for the workload: standard FUSE mount for POSIX compatibility, USRBIO (hf3fs_fuse/io.py) for high-throughput user-space ring I/O via shared-memory iovecs, or the dedicated KVCache chunk client (vnext) when serving LLM KVCache directly against the storage service without FUSE overhead.",
        "Follow strict USRBIO handle and io_depth contracts in hf3fs_fuse/io.py: pair register_fd(fd) with deregister_fd(fd), call iov.destroy() ONLY on owner handles created by make_owner_iovec() (never on shared/wrapped handles), size block_size on make_iovec() to avoid IB memory-registration driver limits, and choose io_depth carefully (0 submits all queued IOs, >0 waits until io_depth IOs accumulate and can hang wait() if underfilled, <0 submits up to -io_depth IOs per poll).",
        "Audit hf3fs_fuse_main.toml defaults before tuning throughput or metadata latency: enable_writeback_cache defaults to false, enable_read_cache defaults to true, io_bufs.max_buf_size and max_readahead default to 1MB (write_pool_size=64, write_pool_threshold=2MB), client.io_worker.ibsocket defaults to max_rdma_wr=128 / max_rdma_wr_per_post=32, and meta.network_type defaults to RDMA with stat_version_cache_enable=true (64MB, 16 shards).",
        "Satisfy host and install prerequisites for the matching role: for storage test suites (test_storage_store, test_storage*), TestLibUring, and integration suites starting storage services, ensure sysctl kernel.io_uring_disabled=0 and a custom container seccomp profile allowing io_uring_setup/io_uring_enter/io_uring_register (do not require client-only FUSE/USRBIO hosts to change host policy, and keep production containers at minimal privilege); install binaries into a dedicated prefix (e.g., /opt/hf3fs) rather than /usr or /usr/local so bundled libjemalloc.so.2, libfdb_c.so, and fusermount3 do not shadow system packages."
      ],
      "validation_plan": [
        "Verify RDMA device reachability on client and storage nodes before running fio_usrbio or client workloads (and verify sysctl kernel.io_uring_disabled=0 only when running storage/TestLibUring or storage-service integration suites).",
        "Confirm USRBIO cleanup leaves no leaked /dev/shm segments, dangling <mount>/3fs-virt/iovs/<uuid> symlinks, or unregistered file descriptors after read/write loops.",
        "Check hf3fs_fuse_main.toml effective settings (enable_writeback_cache, io_bufs.max_readahead, ibsocket.max_rdma_wr, meta.stat_version_cache_size) and verify baseline vs tuned bandwidth and latency with benchmarks/fio_usrbio."
      ],
      "provenance_readsets": [
        "references/3fs-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../nvme-filesystem-io-tuning/SKILL.md",
        "../gpudirect-storage-cufile/SKILL.md",
        "../rdma-roce-ib-fabric-tuning/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no 3FS cluster, FUSE mount, or fio_usrbio benchmark was executed.",
        "Server-side storage_main, meta_main, FoundationDB cluster sizing, and erasure-coding worker tuning are outside the client-focused files inspected in this readset.",
        "Production bandwidth figures cited in README.md are author-reported cluster measurements, not locally reproduced baselines."
      ]
    }
---

# Distributed Parallel Filesystem (`3FS` FUSE and USRBIO)

Use this candidate skill to observe, configure, and verify DeepSeek Fire-Flyer
File System (`3FS`) FUSE and USRBIO (user-space ring-based I/O) clients for AI
training, burst checkpointing, and SSD-backed KVCache storage. Contracts are
**source-derived** from `deepseek-ai/3FS`
(`a17ef08a098acd5427c9179dbed7c3d82335e3f7`, MIT); `empirical_validation` is
**not_run**.

See [3FS client and configuration contracts](references/3fs-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
`hf3fs_fuse/io.py` APIs, `hf3fs_fuse_main.toml` defaults, and caveats.

## 1. Choose the right 3FS access interface (`README.md:7-22, 52`)

3FS implements Chain Replication with Apportioned Queries (CRAQ) over NVMe SSDs
and RDMA networks, exposing three distinct client paths:

1. **FUSE mount (`hf3fs_fuse_main`):** standard POSIX filesystem interface.
2. **USRBIO (`hf3fs_fuse/io.py`):** user-space ring-based I/O over shared
   memory (`iovec` + `ioring`) for high-throughput reads/writes and `fio_usrbio`
   benchmarking.
3. **Native KVCache / Blob clients (`vnext`):** direct chunk-API access to the
   storage service without a FUSE mount.

## 2. USRBIO Python contracts (`hf3fs_fuse/io.py`)

Verified against `deepseek-ai/3FS@a17ef08a` (`hf3fs_fuse/io.py:1-165`):

1. **File descriptor registration:** every `os.open()` file descriptor used
   with `ioring.prepare(...)` must be registered with `register_fd(fd)` and
   released with `deregister_fd(fd)` in `finally` before `os.close(fd)`.
2. **Owner vs shared `iovec` lifecycle:**
   - `make_owner_iovec(mount, size, block_size=0, numa=-1)` creates an owner
     handle that owns its shm; release it with `iov.destroy()`.
   - `make_iovec(shm, mount, block_size=0, numa=-1, use_dev_shm=True)` links
     `/dev/shm/<shm.name>` into `<mount>/3fs-virt/iovs/<uuid>[.b<block_size>]`
     and unlinks the symlink in `__del__`. Do **not** call `iov.destroy()` on
     shared or wrapped handles.
   - Set `block_size > 0` when allocating large shared-memory buffers so memory
     is chunked and avoids InfiniBand memory-registration driver limits.
3. **`make_ioring` `io_depth` semantics:**
   - `io_depth == 0`: submits all queued IOs on each background poll/notify.
   - `io_depth > 0`: submits strictly `io_depth` IOs at a time — if fewer than
     `io_depth` operations are ever queued, **`wait()` will block**.
   - `io_depth < 0`: submits at most `-io_depth` IOs per poll/notify.
   - `IorPriority` values: `HIGH = -1`, `NORMAL = 0`, `LOW = 1`; `flags = 2`
     errors on file holes instead of zero-filling.

## 3. Audit `hf3fs_fuse_main.toml` defaults

Verified against `configs/hf3fs_fuse_main.toml`:

- **FUSE caching & timeouts:** `enable_read_cache = true`,
  `enable_writeback_cache = false`, `file_keep_cache = false`,
  `attr_timeout = 30.0`, `entry_timeout = 30.0`, `negative_timeout = 5.0`,
  `usrbio_enforce_access = true`.
- **I/O buffers & workers:** `[io_bufs]` defaults to `max_buf_size = '1MB'`,
  `max_readahead = '1MB'`, `write_buf_size = '1MB'`, `write_pool_size = 64`,
  `write_pool_threshold = '2MB'`, `write_pool_wait_when_full = true`;
  `[async_fuse_worker]` defaults to `threads_num = 32`, `coroutines_num = 256`,
  `queue_size = 1024`.
- **RDMA client transport:** `rdma_buf_pool_size = 1024`,
  `[client.io_worker]` `rdma_connect_timeout = '5s'`, `rdma_poll_interval = '50ms'`,
  `[client.io_worker.ibsocket]` `max_rdma_wr = 128`, `max_rdma_wr_per_post = 32`,
  `record_rdma_latency = true`; `[client]` `enable_rdma_control = false`.
- **Metadata client:** `[meta]` `network_type = 'RDMA'`,
  `max_concurrent_requests = 128`, `dynamic_stripe = true`,
  `inode_routing = true`, `stat_version_cache_enable = true`,
  `stat_version_cache_shards = 16`, `stat_version_cache_size = '64MB'`.

## 4. Deployment and container prerequisites (`README.md:88-120, 179-182`)

- **`io_uring` & Docker seccomp (storage/test scope only):** storage test
  suites (`test_storage_store`, `test_storage*`), `TestLibUring` (`test_common`),
  and integration suites that start storage services require
  `sysctl kernel.io_uring_disabled=0`. Docker's default seccomp profile blocks
  `io_uring_setup`, `io_uring_enter`, and `io_uring_register`; for those suites,
  use a minimal custom seccomp profile allowing only those syscalls (keep
  production containers at minimal privilege; `--security-opt seccomp=unconfined`
  applies only to disposable test containers, not production or client-only
  FUSE/USRBIO/native hosts).
- **Install prefix isolation:** install into a dedicated prefix such as
  `/opt/hf3fs` rather than `/usr` or `/usr/local` so bundled `libjemalloc.so.2`,
  `libfdb_c.so`, and `fusermount3` do not shadow system libraries.

## 5. Refusal points

- Refuse to call `iov.destroy()` on shared or wrapped `iovec` handles (only
  `make_owner_iovec` handles own their backing shm).
- Refuse to set `io_depth > 0` in `make_ioring()` without guaranteeing enough
  queued IOs to satisfy the batch, or `wait()` will hang.
- Refuse to run 3FS storage/`TestLibUring` or storage-service integration
  containers under Docker's default seccomp profile without allowing `io_uring`
  syscalls and `kernel.io_uring_disabled=0` (and refuse to require host
  `io_uring` or seccomp relaxation on client-only FUSE/USRBIO hosts).
- Refuse to install 3FS into `/usr` or `/usr/local` where bundled `libjemalloc`
  or `fusermount3` can shadow system packages.
