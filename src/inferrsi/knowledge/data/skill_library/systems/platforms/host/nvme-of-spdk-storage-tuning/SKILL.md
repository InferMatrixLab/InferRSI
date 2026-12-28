---
name: nvme-of-spdk-storage-tuning
description: "Configure, diagnose, and verify SPDK user-space NVMe and NVMe over Fabrics (NVMe-oF) storage paths, including IOMMU/VFIO non-root setup, RLIMIT_MEMLOCK hugepage pinning, lockless per-thread NVMe queue pairs, RDMA MR limits, and Linux nvme-rdma/nvme-tcp host connections. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "BSD-3-Clause",
      "tags": [
        "spdk",
        "nvme",
        "nvme-of",
        "vfio-pci",
        "hugepages",
        "rdma",
        "storage-tuning",
        "qpair"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/spdk/spdk",
          "commit": "c9c171ad11fcb0630c34436fdf1e3ca375409661",
          "paths": [
            "LICENSE",
            "doc/system_configuration.md",
            "doc/nvme.md",
            "doc/nvmf.md"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "SPDK IOMMU/VFIO non-root configuration, hugetlbfs and RLIMIT_MEMLOCK rules, lockless per-thread NVMe queue pair scaling and tracker/SQE/CQE memory formulas, NVMe-oF RDMA MR limits, XLIO TCP option, core mask/NUMA alignment, and Linux nvme-rdma/nvme-tcp host commands directly inspected; no storage benchmark executed."
        }
      ],
      "applicability": {
        "scope": "SPDK user-space NVMe driver and NVMe over Fabrics (NVMe-oF) target/host configuration, IOMMU/VFIO setup, and lockless queue-pair scaling.",
        "hardware": "Linux hosts with NVMe SSDs and optional RDMA or TCP NICs running SPDK or Linux kernel nvme-rdma/nvme-tcp",
        "workload": "Low-latency checkpoint, weight, or KV-cache storage I/O over local NVMe or NVMe-oF",
        "prerequisites": [
          "Check IOMMU status and bind NVMe devices via scripts/setup.sh (vfio-pci when IOMMU is enabled, or uio_pci_generic with IOMMU disabled/passthrough)",
          "Verify hugetlbfs mount permissions and ulimit -l (RLIMIT_MEMLOCK) before attaching the first VFIO device",
          "Confirm NIC and NVMe devices share the same NUMA node as the SPDK -m core mask"
        ],
        "refusal_point": "Refuse to share a single spdk_nvme_qpair across multiple threads without external synchronization, run non-root VFIO with default 16 MB RLIMIT_MEMLOCK, or rely on many dynamically allocated 2 MB hugepages when RDMA NIC MR limits cap DMA memory.",
        "excluded_mechanisms": [
          "GPUDirect Storage / cuFile / KvikIO direct GPU-to-SSD paths (covered by gpudirect-storage-cufile)",
          "Distributed parallel filesystem 3FS FUSE and USRBIO paths (covered by distributed-fs-3fs)",
          "RDMA/RoCE/IB fabric-level PFC, ECN, and GID tuning (covered by rdma-roce-ib-fabric-tuning)",
          "Linux kernel io_uring and block-layer scheduler tuning (covered by linux-storage-io-tuning)"
        ]
      },
      "recommendations": [
        "Match the kernel driver to IOMMU state: use vfio-pci when IOMMU is enabled (auto-selected by scripts/setup.sh); if uio_pci_generic is required, disable IOMMU or set passthrough (intel_iommu=off, amd_iommu=off, intel_iommu=on iommu=pt, or iommu.passthrough=1 on arm64), or override with igb_uio via DRIVER_OVERRIDE when uio_pci_generic fails to bind (doc/system_configuration.md:5-22).",
        "For non-root VFIO deployments, grant RW access to a dedicated hugetlbfs mount (--huge-dir), chown the entire /dev/vfio/<iommu_group>, and raise RLIMIT_MEMLOCK to unlimited before the first device attach to avoid vfio_pin_pages: RLIMIT_MEMLOCK failures (doc/system_configuration.md:24-135).",
        "Dedicate one lockless struct spdk_nvme_qpair and one pinned CPU core to each I/O thread: queue pairs contain no locks or atomics and concurrent multi-thread access causes undefined behavior; treat (MQES + 1) * 4 KiB per I/O queue (trackers) and (MQES + 1) * 80 B per I/O queue pair (SQE/CQE rings) as maximum upper bounds—actual host memory depends on configured queue size, MQES, and whether the submission queue is placed in host memory or Controller Memory Buffer (doc/nvme.md:158-209).",
        "Avoid RDMA NIC memory-region exhaustion on NVMe-oF targets (e.g., 2048 MRs x 2 MB hugepages = 4 GB cap) by using 1 GB hugepages or pre-reserving memory at startup with -s/--mem-size so all pre-reserved memory registers as a single MR, and co-locate NICs, NVMe drives, and -m reactor cores on the same NUMA node (doc/nvmf.md:106-116, 267-280)."
      ],
      "validation_plan": [
        "Verify ulimit -l reports unlimited (or sufficient KB for reserved hugepages + vhost memory) and /dev/vfio/<group> permissions before starting nvmf_tgt.",
        "Confirm single-thread-per-qpair core pinning and NUMA locality between NIC, NVMe device, and -m core mask.",
        "On Linux NVMe-oF hosts, verify modprobe nvme-rdma or nvme-tcp followed by nvme discover and nvme connect against the target NQN."
      ],
      "provenance_readsets": [
        "references/spdk-nvmf-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../gpudirect-storage-cufile/SKILL.md",
        "../distributed-fs-3fs/SKILL.md",
        "../rdma-roce-ib-fabric-tuning/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no SPDK nvmf_tgt, fio plugin, or nvme-cli benchmark was executed.",
        "Intel E810 NICs in RoCE mode have a documented known issue where NVMe-oF target qpair teardown can hang if posted work requests fail to flush (doc/nvmf.md:118-120)."
      ]
    }
---

# NVMe-oF and SPDK User-Space Storage Tuning

Use this candidate skill to configure, diagnose, and verify SPDK user-space
NVMe and NVMe over Fabrics (NVMe-oF) storage paths. Contracts are
**source-derived** from `spdk/spdk` (`c9c171ad11fcb0630c34436fdf1e3ca375409661`,
BSD-3-Clause); `empirical_validation` is **not_run**.

See [SPDK and NVMe-oF contracts](references/spdk-nvmf-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
line citations, memory formulas, and caveats.

## 1. IOMMU, VFIO, and non-root prerequisites (`doc/system_configuration.md`)

1. **Driver vs IOMMU (`system_configuration.md:5-22`):**
   - When IOMMU is enabled, bind devices to `vfio-pci` (`scripts/setup.sh`
     selects it automatically).
   - If a device must use `uio_pci_generic`, disable IOMMU or set passthrough
     (`intel_iommu=off`, `amd_iommu=off`, `intel_iommu=on iommu=pt`, or
     `iommu.passthrough=1` on arm64). If `uio_pci_generic` fails to bind, use
     `DRIVER_OVERRIDE=/path/to/igb_uio.ko`.
2. **Non-root VFIO setup (`system_configuration.md:24-135`):**
   - Create a dedicated `hugetlbfs` mount (`mount -t hugetlbfs -o uid=spdk,size=<value> none /mnt/spdk_hugetlbfs`) and pass `--huge-dir /mnt/spdk_hugetlbfs`.
   - Grant ownership of the entire IOMMU group (`/dev/vfio/<group>`), as VFIO
     isolation is per IOMMU group.
   - Raise `RLIMIT_MEMLOCK` (`limits.conf` `memlock unlimited` or
     `prlimit --pid <pid> --memlock=...` **before** attaching the first device)
     so VFIO DMA pinning does not fail with `vfio_pin_pages: RLIMIT_MEMLOCK`.

## 2. Lockless NVMe queue pairs and memory (`doc/nvme.md`)

1. **One thread per `spdk_nvme_qpair` (`nvme.md:158-190`):** queue pairs contain
   no locks or atomics; concurrent multi-thread access causes undefined
   behavior. Dedicate one queue pair and one pinned CPU core per thread using a
   message-passing architecture.
2. **Zero-copy I/O and internal queue memory upper bounds (`nvme.md:191-209`):**
   - I/O commands are zero-copy (no internal data buffers).
   - Per I/O queue tracker memory **upper bound**: `(MQES + 1) * 4 KiB` (4096 B
     per tracker; actual tracker count depends on requested queue size and MQES).
   - Per I/O queue pair ring memory **upper bound**: `(MQES + 1) * (64 + 16)`
     bytes (64 B SQE + 16 B CQE). For actual host memory budgeting, account for
     configured queue depth and ring placement (host memory vs Controller Memory
     Buffer when SQ is placed in PCI BAR space).

## 3. NVMe-oF target and Linux host (`doc/nvmf.md`)

1. **RDMA memory-region cap (`nvmf.md:106-116`):** NICs with a low MR limit
   (e.g., 2048 MRs) cap dynamically allocated 2 MB hugepages at ~4 GB. Use
   **1 GB hugepages** or pre-reserve memory at startup with `-s` / `--mem-size`
   so all pre-reserved memory registers as a single MR.
2. **TCP transport and XLIO (`nvmf.md:122-144`):** TCP transport is built into
   `nvmf_tgt` by default. Optional userspace TCP via `libxlio` requires
   `--with-rdma --with-xlio` and `SPDK_XLIO_PATH` at runtime.
3. **Core mask, NUMA, and interrupt mode (`nvmf.md:267-287`):** co-locate NICs
   and NVMe devices on the same NUMA node as the `-m` core mask (e.g.,
   `nvmf_tgt -m 0xF000000`). Enable interrupt mode for vfio-user/TCP/RDMA when
   idle CPU reduction is required.
4. **Linux kernel host (`nvmf.md:289-318`):** load `modprobe nvme-rdma` or
   `modprobe nvme-tcp`, then use `nvme discover -t <rdma|tcp> -a <ip> -s 4420`,
   `nvme connect -t <rdma|tcp> -n "<nqn>" -a <ip> -s 4420`, and
   `nvme disconnect -n "<nqn>"`.

## 4. Refusal points

- Refuse to share a single `spdk_nvme_qpair` across threads without external
  locking.
- Refuse to run non-root VFIO SPDK without raising `RLIMIT_MEMLOCK` before the
  first device attach.
- Refuse to rely on dynamic 2 MB hugepages for large RDMA NVMe-oF targets
  without checking NIC MR limits or passing `-s` / `--mem-size` / 1 GB
  hugepages.
