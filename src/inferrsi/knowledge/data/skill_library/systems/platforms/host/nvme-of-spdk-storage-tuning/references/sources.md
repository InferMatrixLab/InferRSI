# Source Qualification and Readset Boundaries (`nvme-of-spdk-storage-tuning`)

All technical claims in `nvme-of-spdk-storage-tuning` were verified directly
via GitHub API against the pinned upstream commit below on 2026-12-22. No SPDK
target, fio plugin, or NVMe-oF benchmark was executed
(`empirical_validation: not_run`).

## Pinned repository

1. **`spdk/spdk`** (`https://github.com/spdk/spdk`)
   - **Commit:** `c9c171ad11fcb0630c34436fdf1e3ca375409661` (2026-12-22)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `doc/system_configuration.md`,
     `doc/nvme.md`, `doc/nvmf.md`.

## Overlap and external boundaries

1. **Overlap boundaries:** `gpudirect-storage-cufile` owns GPUDirect Storage /
   cuFile / KvikIO GPU-to-NVMe paths; `distributed-fs-3fs` owns 3FS FUSE and
   USRBIO paths; `rdma-roce-ib-fabric-tuning` owns RDMA/RoCE fabric PFC/ECN/GID
   tuning. This skill owns SPDK user-space NVMe and NVMe-oF configuration and
   lockless queue-pair scaling.
2. **External boundaries:** Fibre Channel (FC) target setup, NVMe-oF TLS/in-band
   authentication key provisioning, and SPDK bdev/blobstore internals are
   external to this readset.
