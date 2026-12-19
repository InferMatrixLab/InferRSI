# Source Qualification and Readset Boundaries (`pcie-iommu-hardware-topology`)

Read-only source verification performed via GitHub API on 2026-12-17. No local topology probe, kernel boot-parameter change, or P2P bandwidth test was executed (`empirical_validation: not_run`).

## Pinned Repositories

1. **`open-mpi/hwloc`** — commit `8cd87540c02797777bad29ca55f47f4fc101f376` (2026-12-14, BSD-3-Clause, `COPYING`, developer snapshot `3.0.0a1-git` per `VERSION`)
   - Verified paths: `COPYING`, `VERSION`, `utils/lstopo/lstopo-no-graphics.1in`, `utils/lstopo/lstopo.c`, `utils/lstopo/lstopo-text.c`, `utils/lstopo/lstopo-ascii.c`, `utils/lstopo/lstopo-draw.c`, `hwloc/topology-linux.c`, `hwloc/pci-common.c`, `hwloc/topology-pci.c`, `hwloc/topology.c`, `hwloc/distances.c`, `hwloc/topology-xml.c`, `include/private/misc.h`, `include/hwloc/plugins.h`, `doc/hwloc.doxy`.
   - Verified absent at pin: `utils/lstopo/lstopo.1in` (404; actual man source is `utils/lstopo/lstopo-no-graphics.1in`).
2. **`torvalds/linux`** — commit `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, GPL-2.0, `COPYING`)
   - Verified paths: `Documentation/driver-api/pci/p2pdma.rst`, `Documentation/admin-guide/kernel-parameters.txt`, `Documentation/ABI/testing/sysfs-bus-pci`, `Documentation/ABI/testing/sysfs-kernel-iommu_groups`, `Documentation/PCI/sysfs-pci.rst`, `Documentation/PCI/pci.rst`, `Documentation/PCI/pciebus-howto.rst`, `Documentation/arch/x86/x86_64/boot-options.rst`, `drivers/pci/p2pdma.c`, `drivers/pci/pci-sysfs.c`, `drivers/iommu/iommu.c`, `drivers/iommu/intel/iommu.c`, `drivers/iommu/amd/init.c`, `arch/x86/kernel/pci-dma.c`, `include/uapi/linux/pci_regs.h`, `include/linux/dma-map-ops.h`, `include/linux/pci-p2pdma.h`, `include/linux/pci.h`, `Makefile`.

## Exclusions and Qualification Boundaries

- `lspci` (pciutils), `nvidia-smi topo -m`, and `npu-smi` are external tools outside both pins; only Linux PCIe/ACS register definitions are verified.
- Switch aggregate oversubscription modeling and numeric IOMMU DMA translation overhead are not present in either pinned repository.
