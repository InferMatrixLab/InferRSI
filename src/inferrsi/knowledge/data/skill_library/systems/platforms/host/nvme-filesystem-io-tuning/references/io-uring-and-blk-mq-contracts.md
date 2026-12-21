# `io_uring` and Linux v6.12 `blk-mq` Contracts Reference

Verified against `axboe/liburing` @ `26a29cecc4fead12c7dd3a821f86787dec8bbb6c`
(MIT) and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`,
GPL-2.0) on 2026-12-17. Empirical validation is `not_run`.

## 1. `io_uring` setup and registration contracts (`liburing` @ `26a29cec`)

Source: `man/io_uring_setup.2`, `man/io_uring_register.2`,
`man/io_uring_prep_read_fixed.3`, `man/io_uring_prep_write_fixed.3`,
`src/include/liburing/io_uring.h`.

| Flag / Primitive | Verified Preconditions & Behavior |
| --- | --- |
| `IORING_SETUP_IOPOLL` | Busy-polls completions instead of IRQ notifications. Requires `O_DIRECT` fd on a pollable block device (`nvme.poll_queues > 0`); restricted to pollable storage opcodes; requires kernel entry (`IORING_ENTER_GETEVENTS`) unless paired with `SQPOLL`. |
| `IORING_SETUP_SQPOLL` | Spawns kernel polling thread (`iou-sqp-<pid>`). Sleeps after `sq_thread_idle` ms and sets `IORING_SQ_NEED_WAKEUP` (requires `IORING_ENTER_SQ_WAKEUP`, handled by `io_uring_submit`). Never sleeps under sustained submission load (100% of one core). |
| `IORING_SETUP_SQ_AFF` | Pins `SQPOLL` thread to `sq_thread_cpu`; valid only with `IORING_SETUP_SQPOLL`. |
| `IORING_SETUP_SINGLE_ISSUER` | Enables lockless single-submitter fast paths; non-owner submitter fails with `-EEXIST`. |
| `IORING_SETUP_DEFER_TASKRUN` | Defers completion `task_work` until owner enters kernel waiting for events (`IORING_ENTER_GETEVENTS`). Requires `IORING_SETUP_SINGLE_ISSUER`; incompatible with `IORING_SETUP_SQPOLL`. |
| `IORING_SETUP_COOP_TASKRUN` | Runs `task_work` cooperatively at user/kernel transitions to reduce IPI interruptions. |
| `IORING_REGISTER_BUFFERS` (`io_uring_register_buffers`) | Pre-pins user `iovec` buffers for `io_uring_prep_read_fixed` / `write_fixed` (`buf_index`). Cap: **1 GiB per buffer** (`SZ_1G`, rejected with `-EFAULT` in `io_uring/rsrc.c` `io_buffer_validate`); accounts against `RLIMIT_MEMLOCK` (`-ENOMEM` when budget exceeded); resizing requires unregistering first, and ring shutdown may unpin pages asynchronously (`man/io_uring_register.2`). |
| `IORING_REGISTER_FILES` (`io_uring_register_files`) | Fixed-file descriptor table (`IOSQE_FIXED_FILE`) eliminating per-op `fget`/`fput` atomic refcount traffic; sparse updates via `IORING_REGISTER_FILES_UPDATE`. |

## 2. Linux v6.12 `blk-mq`, NVMe, and `O_DIRECT` contracts (`adc21867`)

### 2.1 `blk-mq` queues and `queue/io_poll` kernel-vs-ABI conflict

- **Two-level queues (`Documentation/block/blk-mq.rst`):** per-CPU/node
  software staging queues (`ctx`) map onto NVMe hardware dispatch queues
  (`hctx`, `nr_hw_queues`) via `blk_mq_map_queues`.
- **Default elevator (`block/elevator.c`, `drivers/nvme/host/pci.c`):**
  `elevator_get_default()` selects `none` whenever `nr_hw_queues != 1`. NVMe
  sets `BLK_MQ_F_SHOULD_MERGE`, keeping `none` as default while remaining
  switchable via `/sys/block/<dev>/queue/scheduler` (`switching-sched.rst`).
- **`queue/io_poll` doc-vs-kernel conflict (`Documentation/ABI/stable/sysfs-block` vs `block/blk-sysfs.c`):**
  - ABI text still marks `queue/io_poll` RW.
  - In v6.12 `block/blk-sysfs.c`, `queue_poll_store()` **ignores writes** (logs
    `"writes to the poll attribute are ignored"`). `queue_poll_show()` reflects
    `BLK_FEAT_POLL`, which `block/blk-mq.c` (`blk_mq_can_poll`) sets when
    `HCTX_TYPE_POLL` queues are present — enabled in `drivers/nvme/host/pci.c`
    only when `nvme.poll_queues > 0`.

### 2.2 Sysfs block queue controls (`Documentation/ABI/stable/sysfs-block`, `block/blk-sysfs.c`)

| Attribute (`/sys/block/<dev>/queue/...`) | Verified v6.12 Semantics |
| --- | --- |
| `scheduler` | Active elevator (`none`, `mq-deadline`, `kyber`, `bfq`); multi-queue NVMe defaults to `none`. |
| `nr_requests` | Max tag/request depth per direction per cgroup/hctx pool. |
| `read_ahead_kb` | Page-cache readahead window (KiB) for buffered reads only; ignored by `O_DIRECT`. |
| `rq_affinity` | `0` any CPU; `1` submitting CPU group; `2` exact submitting CPU (higher IPI cost if IRQ diverges). |
| `nomerges` | `0` full merges; `1` disable complex merges; `2` disable all merges. |
| `max_sectors_kb` | Caps single request size (KiB) up to `max_hw_sectors_kb`. |
| `write_cache` | `write back` vs `write through`. |
| `wbt_lat_usec` | Writeback throttling target latency (us); `0` disables WBT. |
| `io_poll` | Read-only in v6.12 kernel (`blk-sysfs.c` ignores writes); true iff `BLK_FEAT_POLL` (`nvme.poll_queues > 0`). |

### 2.3 `O_DIRECT` alignment (`block/fops.c`, `include/linux/blkdev.h`)

- Offset and every iovec/total length must align to `bdev_logical_block_size(bdev)` (512 B or 4096 B).
- Every iovec base address must align to `bdev_dma_alignment(bdev)` (4 KiB satisfies both 512 B and 4096 B LBAs).
- Raw block devices return **`-EINVAL`** immediately on misalignment with no buffered fallback (`blkdev_dio_invalid` in `block/fops.c`). Filesystem-specific partial-block fallback varies by filesystem and must be checked explicitly.

### 2.4 Block stats (`Documentation/block/stat.rst`)

`/sys/block/<dev>/stat` exposes 17 counters (`read/write I/Os`, `merges`, `sectors` [512 B], `ticks` [ms], `in_flight`, `io_ticks`, `time_in_queue`, `discard*`, `flush*`).
