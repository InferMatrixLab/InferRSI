---
name: nvme-filesystem-io-tuning
description: "Configure, optimize, and verify Linux NVMe, blk-mq, and io_uring kernel paths for model-weight loading and KV-offload SSD spills: IORING_SETUP_IOPOLL/SQPOLL/SINGLE_ISSUER/DEFER_TASKRUN preconditions, IORING_REGISTER_BUFFERS/FILES limits, Linux v6.12 queue/io_poll vs nvme.poll_queues conflict, blk-mq scheduler and queue sysfs controls, and O_DIRECT alignment contracts. Source-derived candidate guidance with empirical_validation not_run."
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
      "tags": [
        "ssd",
        "nvme",
        "os",
        "linux",
        "io_uring",
        "liburing",
        "blk-mq",
        "weight-loading",
        "kv-offload"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/axboe/liburing",
          "commit": "26a29cecc4fead12c7dd3a821f86787dec8bbb6c",
          "paths": [
            "LICENSE",
            "man/io_uring_setup.2",
            "man/io_uring_register.2",
            "man/io_uring_prep_read_fixed.3",
            "man/io_uring_prep_write_fixed.3",
            "src/include/liburing/io_uring.h"
          ],
          "readset": "references/sources.md",
          "license": "MIT",
          "scope": "liburing man pages and io_uring.h setup/registration flags (IOPOLL, SQPOLL, SQ_AFF, SINGLE_ISSUER, DEFER_TASKRUN, COOP_TASKRUN, REGISTER_BUFFERS/FILES) directly inspected; no host I/O benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "COPYING",
            "Documentation/block/blk-mq.rst",
            "Documentation/block/switching-sched.rst",
            "Documentation/block/stat.rst",
            "Documentation/ABI/stable/sysfs-block",
            "block/blk-sysfs.c",
            "block/elevator.c",
            "block/fops.c",
            "include/linux/blkdev.h",
            "drivers/nvme/host/pci.c",
            "block/blk-mq.c",
            "io_uring/rsrc.c",
            "io_uring/io_uring.c"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 blk-mq architecture, elevator default selection, queue sysfs implementation (including ignored queue/io_poll writes and BLK_FEAT_POLL in block/blk-mq.c vs nvme.poll_queues), O_DIRECT alignment enforcement (blkdev_dio_invalid in block/fops.c), block stat counters, io_uring/rsrc.c io_buffer_validate (-EFAULT >1 GiB vs -ENOMEM RLIMIT_MEMLOCK), and io_uring/io_uring.c io_uring_create setup flag checks directly inspected; no host I/O benchmark executed."
        }
      ],
      "applicability": {
        "scope": "Linux NVMe blk-mq and io_uring kernel path tuning for model-weight loading and KV-offload SSD spills (Linux v6.12, liburing).",
        "hardware": "Linux hosts with NVMe SSDs",
        "workload": "Model-weight loading and KV-offload SSD spills",
        "excluded_mechanisms": [
          "Distributed parallel filesystems (Lustre/GPFS/Weka) server-side tuning",
          "GPUDirect Storage (cuFile/nvidia_fs) kernel module internals",
          "Vendor-specific NVMe firmware or hardware SLC-cache sizing",
          "Windows/macOS stacks"
        ]
      },
      "recommendations": [
        "Keep multi-queue NVMe on default scheduler=none (verified in block/elevator.c when nr_hw_queues != 1) unless mixed foreground/background contention requires kyber or mq-deadline, and inspect /sys/block/<dev>/stat (in_flight, time_in_queue) to separate queueing delay from device service time.",
        "For dedicated single-thread async weight-loader or KV-tier workers, pair IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN with IORING_REGISTER_BUFFERS (4 KiB-aligned, <= 1 GiB per buffer, sized within RLIMIT_MEMLOCK) and IORING_REGISTER_FILES (IOSQE_FIXED_FILE).",
        "Reserve IORING_SETUP_IOPOLL (+ nvme.poll_queues > 0 and O_DIRECT) for latency-critical small-block KV fetches with dedicated CPU budget; avoid SQPOLL on shared serving cores, enforce logical_block_size and dma_alignment on O_DIRECT paths, and validate under steady-state preconditioned workloads."
      ],
      "validation_plan": [
        "Verify sysfs state (scheduler, nr_requests, max_sectors_kb, rq_affinity, nomerges, wbt_lat_usec, io_poll, nvme.poll_queues) and RLIMIT_MEMLOCK before running matched fio (--ioengine=io_uring --direct=1) at actual weight-loading (1-4 MiB seq) and KV-spill (64 KiB-1 MiB rand) block sizes and queue depths.",
        "Record /sys/block/<dev>/stat deltas, host CPU utilization, page-cache/RSS growth, and sustained-write latency/throughput (checking for post-burst NAND/SLC degradation) alongside end-to-end weight-load or KV-fetch application timing."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no NVMe fio or serving benchmark was executed.",
        "Kernel contracts are pinned to Linux v6.12 (adc21867) and liburing (26a29cec); Documentation/block/queue-sysfs.rst and Documentation/filesystems/direct-io.rst do not exist at v6.12 (contracts verified directly in sysfs-block ABI and block/*.c).",
        "NVMe SLC write-cache exhaustion and thermal throttling are external hardware considerations not documented in the two pinned software trees."
      ],
      "provenance_readsets": [
        "references/io-uring-and-blk-mq-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../storage-io-measurement/SKILL.md",
        "../os-process-placement/SKILL.md",
        "../../../../playbooks/optimization/weight-loading-optimization/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# Linux NVMe, blk-mq, O_DIRECT, and io_uring I/O tuning

Use this procedure to observe, profile, diagnose, configure, optimize, and verify
Linux NVMe block-layer (`blk-mq`), `O_DIRECT`, and `io_uring` storage paths for
model-weight loading and KV-cache SSD spill/fetch workloads. Contracts are
source-derived from `axboe/liburing` @ `26a29cecc4fead12c7dd3a821f86787dec8bbb6c`
(MIT) and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`,
GPL-2.0); `empirical_validation` is **not_run**.

See [io_uring and blk-mq contracts](references/io-uring-and-blk-mq-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact flags, sysfs semantics, and kernel-vs-ABI discrepancies.

## 1. Observe: capture NVMe queue, alignment, and memlock state

Record the storage baseline before changing any flag or sysfs knob:

1. **Block queue sysfs (`/sys/block/<dev>/queue/`):** record `scheduler`,
   `nr_requests`, `read_ahead_kb`, `rq_affinity`, `nomerges`, `max_sectors_kb`,
   `write_cache`, `wbt_lat_usec`, `io_poll`, `logical_block_size`,
   `physical_block_size`, and `dma_alignment`.
2. **NVMe poll queues:** inspect `/sys/module/nvme/parameters/poll_queues`.
   On Linux v6.12, `queue/io_poll` reflects `BLK_FEAT_POLL`, which is enabled
   only when `nvme.poll_queues > 0` (`drivers/nvme/host/pci.c`).
3. **Process limits and path mode:** record `ulimit -l` (`RLIMIT_MEMLOCK`),
   filesystem mount options vs raw block device, and whether the engine uses
   buffered reads/mmap or `O_DIRECT`.

## 2. Profile and diagnose storage bottlenecks

1. **Separate queueing delay from device service time:** sample
   `/sys/block/<dev>/stat` (17 fields in `Documentation/block/stat.rst`:
   `in_flight`, `time_in_queue`, read/write `I/Os`, `sectors`, `ticks`) with
   `iostat -xz` or `fio --ioengine=io_uring --direct=1` at matched block sizes
   (1-4 MiB sequential for weights; 64 KiB-1 MiB random for KV blocks).
2. **Triage common verified failure signatures:**
   - **`-EINVAL` on `O_DIRECT`:** offset or iovec length not aligned to
     `bdev_logical_block_size`, or buffer base not aligned to `bdev_dma_alignment`.
     Raw block devices fail immediately with no silent buffered fallback (`block/fops.c`).
   - **`IORING_SETUP_IOPOLL` fails or never polls:** check that the fd is
     `O_DIRECT` AND `nvme.poll_queues > 0`. Writing `1` to `queue/io_poll` on
     v6.12 is silently ignored (`block/blk-sysfs.c`).
   - **`-EEXIST` on `io_uring_enter`:** another thread submitted to a ring
     created with `IORING_SETUP_SINGLE_ISSUER`.
   - **`-EFAULT` on `io_uring_register_buffers`:** single buffer exceeds 1 GiB
     (`SZ_1G` check in `io_buffer_validate`) or spans an invalid user address
     range; split buffers to `<= 1 GiB` instead of raising `RLIMIT_MEMLOCK`.
   - **`-ENOMEM` on `io_uring_register_buffers`:** total registered anonymous
     buffers exceed the `RLIMIT_MEMLOCK` accounting budget or kernel memory
     allocation fails.
   - **Host RSS / OOM during weight load or KV spill:** buffered I/O filling
     Linux page cache alongside pinned host tensors (double buffering).
   - **Unexpected 100% CPU core burn:** `IORING_SETUP_SQPOLL` kernel thread
     never sleeps under sustained submission rate.

## 3. Configure and optimize

1. **Keep `scheduler=none` on multi-queue NVMe:** `elevator_get_default()`
   chooses `none` whenever `nr_hw_queues != 1` (`block/elevator.c`). Switch to
   `kyber` or `mq-deadline` only if mixed background writeback starves
   foreground reads (`wbt_lat_usec` also throttles buffered writeback).
2. **Single-issuer async `io_uring` worker:** for a dedicated weight-loading or
   KV-tier I/O thread, combine `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`
   (incompatible with `SQPOLL`) with `IORING_REGISTER_BUFFERS` (4 KiB-aligned,
   <= 1 GiB chunks, `io_uring_prep_read_fixed`/`write_fixed`) and
   `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`) to eliminate per-I/O page
   pinning and `fget`/`fput` reference-count overhead.
3. **Polling discipline:** enable `IORING_SETUP_IOPOLL` only with `O_DIRECT` +
   `nvme.poll_queues > 0` when dedicated CPU cycles are budgeted for ultra-low-
   latency small KV fetches. Avoid `IORING_SETUP_SQPOLL` on cores shared with
   tokenizers or schedulers; if used, set `sq_thread_idle` and pin via
   `IORING_SETUP_SQ_AFF`.
4. **Queue and alignment hygiene:** align `O_DIRECT` buffers, offsets, and
   lengths to at least 4 KiB (satisfies both 512 B and 4096 B LBAs); tune
   `max_sectors_kb` for large sequential weight reads; use `nomerges=2` only
   for strictly random fixed-size block workloads; note `read_ahead_kb` affects
   buffered reads only, not `O_DIRECT`.

## 4. Verify

1. Confirm active sysfs values, `nvme.poll_queues`, and `RLIMIT_MEMLOCK`.
2. Run matched `fio` (`--ioengine=io_uring --direct=1`) and end-to-end
   weight-load / KV-spill checks under **steady-state** conditions (not empty-
   drive burst windows; note external NAND SLC write-cache exhaustion and
   thermal throttling can collapse sustained write throughput after short bursts).
3. Report `/sys/block/<dev>/stat` deltas, CPU utilization, RSS/page-cache
   delta, and application-level load/fetch latency alongside device metrics.

## Refusal points

- Refuse to claim `IOPOLL` is active after writing `queue/io_poll` without
  confirming `nvme.poll_queues > 0`, `O_DIRECT`, and `queue/io_poll == 1`.
- Refuse to treat buffered page-cache hits or short cool-drive burst `fio`
  numbers as steady-state KV-spill or cold weight-loading evidence.
