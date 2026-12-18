# hwloc, Linux v6.12 P2PDMA, and IOMMU Contracts

All contracts below are source-derived from `open-mpi/hwloc` @ `8cd87540c02797777bad29ca55f47f4fc101f376` (3.0a1-git snapshot, BSD-3-Clause) and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0). Items outside those pins are marked **External** or **Inference**.

## 1. hwloc / `lstopo` Linux PCIe Discovery (`8cd87540`)

- **Object model (`doc/hwloc.doxy:1619-1810`):** I/O objects are `HWLOC_OBJ_OS_DEVICE`, `HWLOC_OBJ_PCI_DEVICE`, and `HWLOC_OBJ_BRIDGE`. They are attached as I/O children with `NULL` cpusets/nodesets; locality comes from `hwloc_get_non_io_ancestor_obj()`. Library callers have I/O discovery disabled by default (`lstopo` enables `HWLOC_TYPE_FILTER_KEEP_IMPORTANT` at `utils/lstopo/lstopo.c:1785-1786`). Real I/O locality is Linux-only.
- **Tree build (`hwloc/topology-linux.c:6971-7177`, `hwloc/pci-common.c:949-1264`):** scans `/sys/bus/pci/devices/`, caches first 256 bytes of `config` (extended config space is root-only), classifies bridges (`class == 0x0604` and header type `1`), synthesizes `HostBridge` objects per upstream bus, and filters to important classes (`0x03`, `0x02`, `0x01`, `0x00`, `0x0b`, `0x12`, `0x0c04`, `0x0c06`, `0x0502`, `0x06`, `include/hwloc/plugins.h:513-527`).
- **Link speed (`hwloc/pci-common.c:1214-1233`, `hwloc/topology-linux.c:7100-7117`, `include/private/misc.h:416-433, 575-607`):** prefers PCIe capability `LNKSTA` (`0x12`), falls back to sysfs `current_link_speed`/`current_link_width`. Per-lane data rates: Gen1 `0.25`, Gen2 `0.5`, Gen3 `1`, Gen4 `2`, Gen5 `4`, Gen6 `8`, Gen7 `16`, Gen8 `32` GB/s (`linkspeed = per_lane * lanes`). Reports **currently configured** speed, which can drop when idle (`lstopo-no-graphics.1in:746-752`).
- **Locality (`hwloc/topology-linux.c:5569-5740`, `hwloc/pci-common.c:38-80, 1023-1173`):** reads `/sys/bus/pci/devices/<BDF>/local_cpus` and attaches under the smallest covering object (inserting `HWLOC_GROUP_KIND_IO` if needed). `HWLOC_PCI_LOCALITY` overrides hwloc only (`doc/hwloc.doxy:1108-1139`). NVIDIA GPU memory NUMA nodes come from `/proc/driver/nvidia/gpus/<busid>/numa_status` (`hwloc/topology-linux.c:3530-3579`).
- **Non-modeled aspects:** `hwloc/distances.c` has 0 PCI references (only `NUMALatency`, `XGMIBandwidth`/`XGMIHops`, `XeLinkBandwidth`, `NVLinkBandwidth`, `doc/hwloc.doxy:2476-2548`); hwloc does not model switch oversubscription or guarantee bandwidth (`doc/hwloc.doxy:4020-4067`).
- **Output formats:** `--of txt` is an alias for `ascii` (draws bridge links/speeds, `utils/lstopo/lstopo.c:775-776`); `--of console` omits links (`utils/lstopo/lstopo-text.c`); `--of xml` exports `pci_busid`, `pci_type`, `pci_link_speed`, `bridge_pci`, `bridge_type` (`hwloc/topology-xml.c:2643-2673`).

## 2. Linux v6.12 P2PDMA Distance, ACS, and Host-Bridge Allowlist

- **Base rule (`Documentation/driver-api/pci/p2pdma.rst:12-21`):** PCIe does not require forwarding between Root Port hierarchy domains; kernel P2PDMA supports endpoints behind the same PCI bridge or an allowlisted host bridge.
- **ACS check (`drivers/pci/p2pdma.c:382-402`, `include/uapi/linux/pci_regs.h:988-999`):** `pci_bridge_has_acs_redir()` triggers on any of `PCI_ACS_RR | PCI_ACS_CR | PCI_ACS_EC` (`PCI_ACS_UF` is not part of this check).
- **Distance & map types (`drivers/pci/p2pdma.c:538-725`, `include/linux/dma-map-ops.h:438-470`):**
  - Same function: `0`; sibling function on same device: `2`; two devices behind same PCIe switch without ACS redirect: `4` (`PCI_P2PDMA_MAP_BUS_ADDR`).
  - Path with ACS redirect or crossing root ports: consults `cpu_supports_p2pdma()` (AMD x86 family `>= 0x17`, Zen+, `drivers/pci/p2pdma.c:412-423`) or `pci_p2pdma_whitelist[]` (Intel Xeon E5/E7/Skylake-E IDs `0x3c00/0x3c01`, `0x2f00/0x2f01` with `REQ_SAME_HOST_BRIDGE`, `0x2030-0x2033`, `0x2020`, `0x09a2`, `drivers/pci/p2pdma.c:425-531`). Returns `PCI_P2PDMA_MAP_THRU_HOST_BRIDGE` if allowed, else `PCI_P2PDMA_MAP_NOT_SUPPORTED` (`-1` from `pci_p2pdma_distance_many()`).
  - Kernel verbose logs (`drivers/pci/p2pdma.c:642-656`): `"ACS redirect is set between the client and provider (%s)"` + `"pci=disable_acs_redir=%s"`.

## 3. Linux v6.12 IOMMU, ACS, PCIe Sysfs, and Bus Tuning

| Parameter / Sysfs | Verified Behavior (`v6.12`) | Source |
|---|---|---|
| `intel_iommu=on\|off` | Clears/sets `dmar_disabled` (default `!CONFIG_INTEL_IOMMU_DEFAULT_ON`). | `drivers/iommu/intel/iommu.c:205, 240-248`; `kernel-parameters.txt:2210-2241` |
| `amd_iommu=` | Valid values: `fullflush` (deprecated), `off`, `force_isolation`, `force_enable`, `pgtbl_v1`, `pgtbl_v2`, `irtcachedis`, `nohugepages`, `v2_pgsizes_only`. **`on` is NOT valid** (`Unknown option - 'on'`). | `drivers/iommu/amd/init.c:3476-3513`; `kernel-parameters.txt:325-345` |
| `iommu=pt\|nopt\|off`, `iommu.passthrough=0\|1`, `iommu.strict=0\|1` | `pt`/`passthrough=1` sets `IOMMU_DOMAIN_IDENTITY`; translated domains follow `iommu_dma_strict` (initialized from `CONFIG_IOMMU_DEFAULT_DMA_STRICT` at `iommu.c:44`, overridden by `iommu.strict=0\|1`) and select `IOMMU_DOMAIN_DMA_FQ` only when the effective policy is lazy (`!iommu_dma_strict` at `iommu.c:205-208`), otherwise `IOMMU_DOMAIN_DMA`. Memory-encryption safeguard only overrides CONFIG default (`!(iommu_cmd_line & IOMMU_CMD_LINE_DMA_API)`); explicit `iommu=pt` is honored and breaks AMD SEV-SNP. | `arch/x86/kernel/pci-dma.c:115-174`; `drivers/iommu/iommu.c:44, 172-219, 678-694, 2804-2816`; `drivers/iommu/amd/init.c:3199-3211` |
| `/sys/kernel/iommu_groups/<id>/type` | `DMA`, `DMA-FQ`, `identity` ("Maximum performance but zero protection"), `auto`. Requires device unbind to change. | `Documentation/ABI/testing/sysfs-kernel-iommu_groups` |
| `pci=disable_acs_redir=...`, `pci=config_acs=<bits>@<dev>` | Disables/configures ACS bits (0 SV, 1 TB, 2 RR, 3 CR, 4 UF, 5 EC, 6 DT) at boot; removes isolation and may merge IOMMU groups. | `kernel-parameters.txt:4636-4676` |
| `pci=pcie_bus_{tune_off,safe,perf,peer2peer}`, `pcie_aspm=off\|force` | Controls MPS/MRRS (`PCI_EXP_DEVCTL_PAYLOAD`/`READRQ`) and ASPM (`force` may cause lockups). | `kernel-parameters.txt:4557-4571, 4682-4687`; `pci_regs.h:507-524` |
| `/sys/bus/pci/devices/<BDF>/{current,max}_link_{speed,width}`, `numa_node`, `local_cpus` | Link files are read-only; `numa_node == -1` yields `cpu_online_mask` in `local_cpus`; writing `numa_node` requires `CAP_SYS_ADMIN` and sets `TAINT_FIRMWARE_WORKAROUND`. | `drivers/pci/pci-sysfs.c:102-130, 189-239, 335-367`; `sysfs-bus-pci:344-355` |
