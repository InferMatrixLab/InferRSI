---
name: pcie-iommu-hardware-topology
description: "Observe, profile, diagnose, configure, and verify Linux PCIe and IOMMU hardware topology for GPU/NIC/NVMe co-location using hwloc (lstopo) and Linux v6.12: HostBridge/PCIBridge discovery, current vs max PCIe link speed/width, P2PDMA distance and ACS redirect rules, host-bridge allowlist and AMD Zen+ bypass, IOMMU passthrough/strict/group-type semantics (including invalid amd_iommu=on), and MPS/MRRS bus policies. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "BSD-3-Clause; GPL-2.0",
      "tags": [
        "os",
        "network",
        "ram",
        "pcie",
        "iommu",
        "acs",
        "p2pdma",
        "hwloc",
        "lstopo",
        "numa"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/open-mpi/hwloc",
          "commit": "8cd87540c02797777bad29ca55f47f4fc101f376",
          "paths": [
            "COPYING",
            "VERSION",
            "utils/lstopo/lstopo-no-graphics.1in",
            "utils/lstopo/lstopo.c",
            "utils/lstopo/lstopo-text.c",
            "utils/lstopo/lstopo-draw.c",
            "hwloc/topology-linux.c",
            "hwloc/pci-common.c",
            "hwloc/distances.c",
            "hwloc/topology-xml.c",
            "include/private/misc.h",
            "include/hwloc/plugins.h",
            "doc/hwloc.doxy"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "hwloc 3.0a1-git snapshot I/O object model, Linux PCI/bridge/NUMA discovery, negotiated link speed calculation, XML/ASCII/console formats, and distance matrix scope directly inspected; no host topology run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "Documentation/driver-api/pci/p2pdma.rst",
            "Documentation/admin-guide/kernel-parameters.txt",
            "Documentation/ABI/testing/sysfs-bus-pci",
            "Documentation/ABI/testing/sysfs-kernel-iommu_groups",
            "Documentation/PCI/sysfs-pci.rst",
            "drivers/pci/p2pdma.c",
            "drivers/pci/pci-sysfs.c",
            "drivers/iommu/iommu.c",
            "drivers/iommu/intel/iommu.c",
            "drivers/iommu/amd/init.c",
            "arch/x86/kernel/pci-dma.c",
            "include/uapi/linux/pci_regs.h",
            "include/linux/dma-map-ops.h",
            "include/linux/pci-p2pdma.h"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 PCIe P2PDMA distance/ACS/allowlist rules, IOMMU passthrough/strict/group ABI, AMD/Intel boot parameter parsing, PCIe link/NUMA sysfs, and MPS/MRRS kernel parameters directly inspected; no host hardware run executed."
        }
      ],
      "applicability": {
        "scope": "Linux PCIe link, switch, P2PDMA, ACS, and IOMMU topology inspection and configuration for GPU, NIC, and NVMe co-location.",
        "hardware": "Multi-GPU / multi-NIC / NVMe Linux servers with PCIe switches and Intel/AMD IOMMU",
        "workload": "Host PCIe/NUMA locality verification, P2P compatibility triage, and IOMMU/ACS boot-option governance",
        "excluded_mechanisms": [
          "External vendor CLI outputs (lspci, nvidia-smi topo -m, npu-smi) beyond Linux PCIe/ACS register definitions",
          "PCIe switch firmware/retimer electrical diagnostics",
          "Non-Linux OS I/O topology (hwloc attaches I/O objects to topology root outside Linux)"
        ]
      },
      "recommendations": [
        "Resolve GPU, NIC, and NVMe identity by PCI BDF and XML topology (lstopo --of xml) or /sys/bus/pci/devices/<BDF>/{local_cpus,numa_node} rather than logical GPU index, and re-read current_link_speed/current_link_width under load against max_link_speed/max_link_width.",
        "Verify kernel P2P compatibility via dmesg ACS/whitelist messages and bridge ACSCtl bits (PCI_ACS_RR/CR/EC) before assuming direct GPU-NIC or NVMe-NIC P2PDMA; hwloc distances.c does not model PCIe P2P distance or switch oversubscription.",
        "Never write amd_iommu=on into Linux v6.12 boot recipes (parse_amd_iommu_options logs Unknown option - 'on'; AMD IOMMU is enabled by default when IVRS is present), and never disable ACS or force iommu=pt/identity on shared or multi-tenant hosts without explicit security approval.",
        "Remember that explicit iommu=pt overrides the kernel's memory-encryption passthrough guard (and breaks AMD SEV-SNP), HWLOC_PCI_LOCALITY only changes hwloc's view, and writing PCI sysfs numa_node taints the kernel with TAINT_FIRMWARE_WORKAROUND."
      ],
      "provenance_readsets": [
        "references/hwloc-p2pdma-iommu-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../os-process-placement/SKILL.md",
        "../host-memory-management/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no host PCIe or P2P bandwidth measurement was executed.",
        "Pinned open-mpi/hwloc commit (8cd87540) is an unreleased 3.0a1-git developer snapshot; verify flag names against the installed hwloc version.",
        "lspci, nvidia-smi topo -m, and npu-smi output formats are external to the pinned repositories, and IOMMU translation overhead is not numerically quantified in the pinned kernel docs."
      ]
    }
---

# PCIe and IOMMU Hardware Topology

Use this candidate skill to observe, profile, diagnose, configure, and verify
Linux PCIe switch hierarchies, link negotiation, P2PDMA/ACS forwarding rules,
and IOMMU domain policies for GPU, NIC, and NVMe placement. Contracts are
**source-derived** from `open-mpi/hwloc` @
`8cd87540c02797777bad29ca55f47f4fc101f376` (3.0a1-git snapshot, BSD-3-Clause)
and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`,
GPL-2.0); `empirical_validation` is **not_run**.

See [hwloc, P2PDMA, and IOMMU contracts](references/hwloc-p2pdma-iommu-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact kernel allowlists, boot-parameter parsers, and sysfs ABI details.

## 1. Observe: capture PCIe hierarchy, link state, and NUMA locality

1. **Structured topology capture:** run `lstopo --of xml` for scripting
   (`pci_busid`, `pci_type`, `pci_link_speed`, `bridge_pci`, `bridge_type`) or
   `lstopo --of txt` (alias of `ascii`, draws bridge links and negotiated GB/s).
   Do not expect `lstopo --of console` to draw bridges/links; add
   `--whole-io --no-collapse -v` when inspecting non-default classes or SR-IOV
   VFs.
2. **Kernel PCI sysfs truth:** for every GPU, NIC, NVMe, and intermediate
   bridge BDF, read `/sys/bus/pci/devices/<BDF>/{numa_node,local_cpus,local_cpulist,current_link_speed,current_link_width,max_link_speed,max_link_width}`.
   Remember `numa_node == -1` means unknown (causing `local_cpus` to return
   `cpu_online_mask` and hwloc to attach the device to the root/package).
3. **IOMMU and boot-log state:** inspect
   `ls -l /sys/kernel/iommu_groups/*/devices/`,
   `cat /sys/kernel/iommu_groups/*/type` (`DMA`, `DMA-FQ`, `identity`, `auto`),
   and `dmesg | grep -E "Default domain type|DMA domain TLB invalidation policy|Unknown option|ACS redirect|peer-to-peer"`.
4. **External cross-checks (not in pins):** use `lspci -vvv -s <BDF>` for
   `LnkCap`/`LnkSta`/`DevCtl`/`ACSCtl` register fields and vendor tools
   (`nvidia-smi topo -m`, `npu-smi`) for pairwise fabric classification.

## 2. Profile and diagnose topology bottlenecks

1. **NUMA and CPU mapping:** run `hwloc-calc pci=<BDF>` or `hwloc-calc os=<dev>`
   (I/O objects have `NULL` cpusets/nodesets; walk to the non-I/O ancestor).
   Do not equate logical GPU index (`cuda0`/`nvml0`) with PCI BDF order or NUMA
   node 0 (`doc/hwloc.doxy`).
2. **Link down-training and switch oversubscription:** compare `current_*` vs
   `max_*` **under load** (idle power management can downclock links). Because
   hwloc records only per-link negotiated speed and has no switch-aggregation
   model, manually check each PCIe switch's upstream bridge link against the
   aggregate downstream GPU/NIC/NVMe links (**Inference**).
3. **P2PDMA compatibility and ACS redirect:** Linux `drivers/pci/p2pdma.c`
   returns `PCI_P2PDMA_MAP_BUS_ADDR` (distance `0`/`2`/`4`) only when endpoints
   share a root port and no bridge on the path sets `PCI_ACS_RR | PCI_ACS_CR | PCI_ACS_EC`.
   Otherwise traffic traverses the host bridge (`PCI_P2PDMA_MAP_THRU_HOST_BRIDGE`
   on AMD Zen+ family `>= 0x17` or allowlisted Intel host bridges, else
   `PCI_P2PDMA_MAP_NOT_SUPPORTED`). Note `hwloc/distances.c` tracks NUMA SLIT /
   NVLink / XGMI / XeLink only, not PCIe P2P distance.

## 3. Configure: boot-time IOMMU, ACS, and MPS/MRRS controls

1. **IOMMU driver enablement:**
   - Intel: `intel_iommu=on|off` (`drivers/iommu/intel/iommu.c`).
   - AMD: omit to use default IVRS detection, or `amd_iommu=off` / `iommu=off`.
     **Never use `amd_iommu=on`** on Linux v6.12 (`drivers/iommu/amd/init.c`
     prints `Unknown option - 'on'`).
2. **IOMMU translation mode (security-gated):** `iommu=pt` /
   `iommu.passthrough=1` sets default domain `IOMMU_DOMAIN_IDENTITY` (zero DMA
   isolation); `iommu=nopt` / `iommu.passthrough=0` uses translated domains
   whose TLB invalidation policy is initialized from build config
   `CONFIG_IOMMU_DEFAULT_DMA_STRICT` (`drivers/iommu/iommu.c:44`) and overridden
   by `iommu.strict=0|1` — selecting `IOMMU_DOMAIN_DMA_FQ` only when the
   effective policy is lazy (`!iommu_dma_strict`, `iommu.c:205-208`) and
   `IOMMU_DOMAIN_DMA` when strict. Explicit `iommu=pt` bypasses the kernel's
   memory-encryption safeguard (which only checks CONFIG defaults) and disables
   AMD SEV-SNP (`drivers/iommu/amd/init.c`).
3. **ACS redirect (security-gated):** `pci=disable_acs_redir=<BDF>[;...]` or
   `pci=config_acs=<bits>@<BDF>` are boot-time parameters that remove device
   isolation and can merge IOMMU groups (`kernel-parameters.txt`). Require
   explicit security approval on shared or multi-tenant hosts.
4. **MPS / MRRS policy:** `pci=pcie_bus_perf` (max MPS/MRRS), `pcie_bus_safe`,
   `pcie_bus_peer2peer` (forces 128 B MPS for P2P compatibility), or
   `pcie_bus_tune_off`.
5. **Locality overrides:** `HWLOC_PCI_LOCALITY` adjusts hwloc's view only
   (kernel `local_cpus`/`numa_node` are unchanged). Writing sysfs `numa_node`
   requires `CAP_SYS_ADMIN` and sets `TAINT_FIRMWARE_WORKAROUND`; reserve for
   confirmed firmware `_PXM` bugs.

## 4. Verify and refusal points

- **Post-change checks:** re-run `lstopo --of xml`, inspect `dmesg` for
  effective `Default domain type`, `DMA domain TLB invalidation policy`, and
  absence of `Unknown option` / P2P warnings, verify `current_link_speed` and
  `current_link_width` **under active workload**, and measure actual host
  GPU-NIC-NVMe throughput (**external**; hwloc models structure, not achieved
  bandwidth).
- **Refusal points:**
  - Refuse to recommend `pci=disable_acs_redir`, `pci=config_acs`, `iommu=pt`,
    or IOMMU group `type=identity` on multi-tenant/untrusted hosts without
    explicit security approval.
  - Refuse to emit `amd_iommu=on` in Linux v6.12 boot recipes.
  - Refuse to certify PCIe link rate from a single idle snapshot or infer
    achieved P2P throughput from `lstopo` link numbers alone.
