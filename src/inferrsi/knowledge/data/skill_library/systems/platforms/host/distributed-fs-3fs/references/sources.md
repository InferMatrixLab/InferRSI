# Source Qualification and Readset Boundaries (`distributed-fs-3fs`)

All technical claims in `distributed-fs-3fs` were verified directly via GitHub
API against the pinned upstream commit below on 2026-12-22. No 3FS cluster,
FUSE mount, or `fio_usrbio` benchmark was executed
(`empirical_validation: not_run`).

## Pinned repository

1. **`deepseek-ai/3FS`** (`https://github.com/deepseek-ai/3FS`)
   - **Commit:** `a17ef08a098acd5427c9179dbed7c3d82335e3f7` (2026-12)
   - **License:** MIT (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `README.md`, `hf3fs_fuse/io.py`,
     `configs/hf3fs_fuse_main.toml`.

## Overlap and external boundaries

1. **Overlap boundaries:** `nvme-filesystem-io-tuning` owns local NVMe
   `blk-mq`, ext4/XFS mount flags, and local `io_uring`;
   `gpudirect-storage-cufile` owns NVIDIA GDS / `cuFile` / KvikIO direct
   storage-to-GPU DMA; `rdma-roce-ib-fabric-tuning` owns RDMA verbs MR
   registration and RoCEv2/IB fabric tuning. This skill owns DeepSeek 3FS
   FUSE/USRBIO client interfaces, `hf3fs_fuse_main.toml` defaults, and
   3FS `io_uring`/prefix deployment prerequisites.
2. **External boundaries:** Server-side `storage_main`/`meta_main` sizing,
   FoundationDB operations, and non-3FS parallel filesystems (Lustre, GPFS,
   WekaFS) are outside these pinned files.
