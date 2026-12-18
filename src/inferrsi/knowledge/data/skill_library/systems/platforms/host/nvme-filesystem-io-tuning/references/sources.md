# Source Qualification and Readset Boundaries (`nvme-filesystem-io-tuning`)

All technical claims in `nvme-filesystem-io-tuning` were verified directly via
GitHub API against the two pinned upstream commits below on 2026-12-17. No NVMe
`fio` or application storage benchmark was executed (`empirical_validation: not_run`).

## Pinned repositories

1. **`axboe/liburing`** (`https://github.com/axboe/liburing`)
   - **Commit:** `26a29cecc4fead12c7dd3a821f86787dec8bbb6c` (2026-12-15)
   - **License:** MIT (`LICENSE`; dual-license headers in `COPYING` / `COPYING.GPL`)
   - **Inspected paths:** `LICENSE`, `man/io_uring_setup.2`,
     `man/io_uring_register.2`, `man/io_uring_prep_read_fixed.3`,
     `man/io_uring_prep_write_fixed.3`, `src/include/liburing/io_uring.h`.
2. **`torvalds/linux`** (`https://github.com/torvalds/linux`)
   - **Commit:** `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, 2024-11-17)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `Documentation/block/blk-mq.rst`,
     `Documentation/block/switching-sched.rst`, `Documentation/block/stat.rst`,
     `Documentation/ABI/stable/sysfs-block`, `block/blk-sysfs.c`,
     `block/blk-mq.c`, `block/elevator.c`, `block/fops.c`,
     `include/linux/blkdev.h`, `drivers/nvme/host/pci.c`,
     `io_uring/rsrc.c`, `io_uring/io_uring.c`.

## Path audit and external boundaries

1. **Verified 404 paths at Linux `v6.12` (not cited):**
   `Documentation/block/queue-sysfs.rst` and `Documentation/filesystems/direct-io.rst`
   do not exist at `adc21867`; sysfs ABI and `O_DIRECT` alignment contracts were
   verified directly in `Documentation/ABI/stable/sysfs-block`, `block/blk-sysfs.c`,
   `block/fops.c`, and `include/linux/blkdev.h`.
2. **External hardware context (not in pinned trees):** NVMe NAND SLC
   write-cache exhaustion and thermal throttling during sustained KV-spill writes
   are labeled as external operational verification considerations.
3. **Overlap boundaries:** `storage-io-measurement` owns `fio`/`sysstat`
   measurement hygiene and reporting schemas; `weight-loading-optimization` owns
   model-format loaders (`safetensors`/`fastsafetensors`/`mmap`). This skill
   owns the Linux `io_uring`, `blk-mq`, NVMe sysfs, and `O_DIRECT` tuning layer.
