# SPDK and NVMe-oF Contracts

Source-derived contracts from `spdk/spdk@c9c171ad11fcb0630c34436fdf1e3ca375409661`
(BSD-3-Clause). `empirical_validation: not_run`.

## 1. System configuration (`doc/system_configuration.md`)

| Area | Pinned Contract | Line Reference |
| --- | --- | --- |
| IOMMU + `vfio-pci` | Use `vfio-pci` when IOMMU is enabled (`scripts/setup.sh` auto-selects). | `system_configuration.md:5-9` |
| `uio_pci_generic` / `igb_uio` | Disable IOMMU or set passthrough (`intel_iommu=off`, `amd_iommu=off`, `intel_iommu=on iommu=pt`, `iommu.passthrough=1` on arm64); use `DRIVER_OVERRIDE=/path/to/igb_uio.ko` if `uio_pci_generic` fails to bind. | `system_configuration.md:11-22` |
| Non-root `hugetlbfs` | Mount dedicated `hugetlbfs` with `uid=spdk` and pass `--huge-dir`. | `system_configuration.md:32-42` |
| IOMMU group access | VFIO isolation is per IOMMU group; `chown` `/dev/vfio/<group>` for all devices in the group. | `system_configuration.md:47-87` |
| `RLIMIT_MEMLOCK` | Raise `memlock` to `unlimited` (or via `prlimit` before first device attach) to avoid `vfio_pin_pages: RLIMIT_MEMLOCK`. | `system_configuration.md:89-135` |

## 2. NVMe driver scaling & memory (`doc/nvme.md`)

| Area | Pinned Contract | Line Reference |
| --- | --- | --- |
| Lockless `spdk_nvme_qpair` | No locks or atomics; single-thread ownership only (multi-thread use is undefined behavior). | `nvme.md:158-165` |
| Threading model | Dedicate 1 queue pair and 1 pinned CPU core per thread with message passing. | `nvme.md:176-189` |
| Tracker & ring memory (upper bounds) | Maximum bounds per I/O queue: trackers `(MQES + 1) * 4 KiB`, SQE/CQE rings `(MQES + 1) * (64 + 16)` bytes. Actual host memory depends on configured queue size, MQES, and whether SQ is placed in host memory or Controller Memory Buffer (CMB). | `nvme.md:191-209` |

## 3. NVMe-oF target & host (`doc/nvmf.md`)

| Area | Pinned Contract | Line Reference |
| --- | --- | --- |
| RDMA MR exhaustion | 2048 MRs x 2 MB hugepages caps dynamic DMA memory at ~4 GB; use 1 GB hugepages or `-s`/`--mem-size` pre-reservation (single MR). | `nvmf.md:106-116` |
| E810 RoCE caveat | Known issue: qpair destroy can stall if posted work requests do not flush. | `nvmf.md:118-120` |
| TCP / XLIO | TCP built-in; optional XLIO requires `--with-rdma --with-xlio` and `SPDK_XLIO_PATH` (loaded via `dlopen()`). | `nvmf.md:122-144` |
| NUMA & `-m` mask | Place NICs, NVMe drives, and `-m` reactor cores on the same NUMA node; interrupt mode sleeps idle reactors. | `nvmf.md:267-287` |
| Linux kernel host | `modprobe nvme-rdma` / `nvme-tcp`; `nvme discover`, `nvme connect`, `nvme disconnect`. | `nvmf.md:289-318` |
