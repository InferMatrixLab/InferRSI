# Source Qualification and Readset Boundaries (`gpudirect-storage-cufile`)

All technical claims in `gpudirect-storage-cufile` were verified directly via
GitHub API against the two pinned upstream commits below on 2026-12-18. No
NVMe, `cuFile`, KvikIO, or `nvidia-fs` benchmark was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`rapidsai/kvikio`** (`https://github.com/rapidsai/kvikio`)
   - **Commit:** `e4bd3f9ddb3b946f998429ba704696a72be5d0dc` (2026-12-17)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `cpp/src/defaults.cpp`,
     `cpp/src/file_handle.cpp`, `cpp/include/kvikio/file_handle.hpp`,
     `cpp/include/kvikio/shim/cufile.hpp`.
2. **`NVIDIA/gds-nvidia-fs`** (`https://github.com/NVIDIA/gds-nvidia-fs`)
   - **Commit:** `6a65099b667e1838109952a87dcc6c9414ebf81f` (`2.31.5`, 2026-10-20)
   - **License:** GPL-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `README.md`, `src/nvfs-core.c`,
     `src/nvfs-proc.c`, `src/nvfs-stat.c`.

## Overlap and external boundaries

1. **Overlap boundaries:** `nvme-filesystem-io-tuning` owns Linux NVMe
   `blk-mq`, I/O schedulers, ext4/XFS mount flags, and `io_uring`;
   `pcie-iommu-hardware-topology` owns PCIe ACS, P2PDMA topology, and IOMMU
   domains; `storage-io-measurement` owns `fio`/`iostat` measurement protocol.
   This skill owns GPUDirect Storage (`cuFile`, KvikIO runtime defaults and
   stream/buffer contracts, and `nvidia-fs` kernel driver `/proc` telemetry).
2. **External boundaries:** Undocumented `cufile.json` vendor fields and
   proprietary parallel-filesystem client setup (DDN Exascaler, WekaFS, VAST)
   are outside these pinned repositories.
