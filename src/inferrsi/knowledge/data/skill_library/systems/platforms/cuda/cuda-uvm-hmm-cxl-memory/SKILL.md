---
name: cuda-uvm-hmm-cxl-memory
description: "Configure, diagnose, and verify NVIDIA UVM/HMM kernel module parameters (uvm_disable_hmm, thrashing detection/pinning/nap/epoch tunables) and Linux CXL.mem HDM decoder topology and interleaving (cxl list, SPA-to-DPA decode). Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "MIT; GPL-2.0",
      "tags": [
        "cuda-uvm",
        "hmm",
        "cxl",
        "cxl-mem",
        "thrashing",
        "unified-memory",
        "hdm-decoder",
        "memory-pooling"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/open-gpu-kernel-modules",
          "commit": "f6913565e860631c94879f463d0f3e0a7e7da9e2",
          "paths": [
            "COPYING",
            "kernel-open/nvidia-uvm/uvm_hmm.c",
            "kernel-open/nvidia-uvm/uvm_perf_thrashing.c"
          ],
          "readset": "references/sources.md",
          "license": "MIT; GPL-2.0",
          "scope": "NVIDIA open-gpu-kernel-modules uvm_disable_hmm module parameter and UVM thrashing prevention tunables (enable, threshold, pin_threshold, lapse_usec, nap, epoch, pin, max_resets) directly inspected; no GPU UVM run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "c912c0c963de8cfd561de2f7711a06eb3a623f6c",
          "paths": [
            "COPYING",
            "Documentation/driver-api/cxl/theory-of-operation.rst"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux CXL.mem theory of operation, HDM decoder SPA-to-DPA hierarchy (root/port/endpoint), interleave options, and cxl list inspection commands directly inspected; no CXL hardware run executed."
        }
      ],
      "applicability": {
        "scope": "NVIDIA UVM/HMM kernel driver module parameters for unified-memory thrashing control and Linux CXL.mem memory-expander decoder topology inspection.",
        "hardware": "Linux hosts with NVIDIA open GPU kernel modules (UVM/HMM) and/or CXL.mem memory expanders",
        "workload": "Memory-oversubscribed inference, CPU-GPU shared-page workloads, or CXL-attached host memory tiers",
        "prerequisites": [
          "Check /sys/module/nvidia_uvm/parameters/uvm_disable_hmm and ATS compatibility before assuming HMM is active",
          "Inspect UVM thrashing parameters under /sys/module/nvidia_uvm/parameters/uvm_perf_thrashing_* before tuning migration behavior",
          "Inspect CXL.mem topology and root decoders with cxl list -BEMPu and cxl list -BDMu before configuring interleaved memory regions"
        ],
        "refusal_point": "Refuse to assume HMM is enabled solely because uvm_disable_hmm=false (build config or ATS conflicts can still disable HMM), set uvm_perf_thrashing_pin=0 without accounting for permanent remote-access pinning, or assume CXL Port objects exist before cxl_pci attaches to a CXL Memory Expander.",
        "excluded_mechanisms": [
          "CUDA VMM cuMem* pluggable allocators and vLLM CuMemAllocator sleep/wake offload (covered by cuda-vmm-pluggable-allocator)",
          "Linux host glibc/jemalloc/THP/NUMA memory tuning (covered by linux-memory-allocator-tuning and host-memory-management)",
          "CUDA Green Contexts, MPS, and MIG SM partitioning (covered by cuda-green-contexts-mps-mig)"
        ]
      },
      "recommendations": [
        "Verify HMM activation beyond uvm_disable_hmm: uvm_disable_hmm defaults to false (read-only 0444 module param), but HMM remains inactive if not enabled in the driver build configuration or if ATS settings conflict with HMM (uvm_hmm.c:29-37).",
        "Tune UVM thrashing prevention with awareness of its multiplier units: uvm_perf_thrashing_lapse_usec (default 500 us) is the base time unit for uvm_perf_thrashing_nap (default 1), uvm_perf_thrashing_epoch (default 2000), and uvm_perf_thrashing_pin (default 300; 0 pins forever, risking severe remote-access slowdown once thrashing ends) (uvm_perf_thrashing.c:244-314).",
        "Inspect CXL.mem HDM decoder capabilities before choosing striping vs fault isolation: use cxl list -BEMPu to view root/port/endpoint topology and cxl list -BDMu -d root -m <memdev> to check which volatile/pmem interleave decoders (decoder<port_id>.<instance_id>) a memory expander can join (theory-of-operation.rst:8-36, 183-256, 312)."
      ],
      "validation_plan": [
        "Treat reads of /sys/module/nvidia_uvm/parameters/uvm_disable_hmm and uvm_perf_thrashing_* as supplied-input checks only (both uvm_disable_hmm and thrashing module parameters are read-only via sysfs); verify that supplied values are within valid bounds (invalid inputs fall back to defaults in internal g_* variables without changing the raw sysfs value, e.g., lapse_usec=0 falls back to 500) and confirm actual VA-space/HMM enablement evidence before claiming effective configuration—if unavailable, explicitly leave effective state unverified.",
        "Run cxl list -BEMPu and cxl list -BDMu -d root -m <memdev> on CXL-equipped hosts to verify NUMA node mapping, volatile/pmem capacity, and decoder target counts."
      ],
      "provenance_readsets": [
        "references/uvm-hmm-cxl-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../cuda-vmm-pluggable-allocator/SKILL.md",
        "../../host/host-memory-management/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no UVM page-fault, HMM, or CXL.mem bandwidth benchmark was executed.",
        "User-space cudaMemAdvise / cudaMemPrefetchAsync runtime APIs and ndctl/daxctl region creation commands are external to the pinned kernel driver files."
      ]
    }
---

# CUDA UVM, HMM, and CXL.mem Memory Tuning

Use this candidate skill to configure, diagnose, and verify NVIDIA UVM/HMM
kernel module parameters (`uvm_disable_hmm`, `uvm_perf_thrashing_*`) and Linux
CXL.mem HDM decoder topology (`cxl list`). Contracts are **source-derived**
from `NVIDIA/open-gpu-kernel-modules` (`f6913565e860631c94879f463d0f3e0a7e7da9e2`,
MIT/GPL-2.0) and `torvalds/linux` (`c912c0c963de8cfd561de2f7711a06eb3a623f6c`,
GPL-2.0); `empirical_validation` is **not_run**.

See [UVM, HMM, and CXL.mem contracts](references/uvm-hmm-cxl-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
parameter defaults, line citations, and caveats.

## 1. NVIDIA UVM HMM & thrashing tunables (`nvidia-uvm`)

1. **HMM activation gate (`uvm_hmm.c:29-37, 142-165`):** `uvm_disable_hmm` is a
   read-only (`0444`) boolean module parameter defaulting to `false`. Even when
   `false`, HMM has separate system and VA-space enablement gates and remains
   inactive if unsupported by the driver build configuration or if ATS settings
   conflict with HMM.
2. **Thrashing detection and pinning (`uvm_perf_thrashing.c:244-327, 355-387, 577-607`):**
   - All `uvm_perf_thrashing_*` module parameters are read-only via sysfs
     (`uvm_perf_thrashing.c:318-327`). Reading sysfs reports only the supplied
     module input, not the effective runtime value: invalid inputs are replaced
     in internal `g_*` variables during initialization without mutating the raw
     parameter (e.g., `lapse_usec=0` falls back to `500`), and per-VA-space
     initialization derives effective timing.
   - `uvm_perf_thrashing_enable` (default `1`), `uvm_perf_thrashing_threshold`
     (default `3` consecutive thrashing events), and
     `uvm_perf_thrashing_pin_threshold` (default `10` throttling operations
     before remote mapping).
   - `uvm_perf_thrashing_lapse_usec` (default `500` us) defines the base window
     multiplied by `uvm_perf_thrashing_nap` (default `1`),
     `uvm_perf_thrashing_epoch` (default `2000`), and `uvm_perf_thrashing_pin`
     (default `300`). Setting `uvm_perf_thrashing_pin=0` pins pages **forever**,
     which causes severe performance loss if a page stops thrashing and remains
     mapped remotely (`uvm_perf_thrashing.c:296-309`).

## 2. Linux CXL.mem HDM decoder topology (`theory-of-operation.rst`)

1. **SPA-to-DPA hierarchy (`L8-36, 183-198`):** CXL.mem devices contribute
   volatile and/or persistent memory to System Physical Address (SPA) space via
   HDM decoders (`root` -> `port` -> `endpoint` SPA-to-DPA). `cxl_port` objects
   are enumerated only when `cxl_pci` attaches to a CXL Memory Expander.
2. **Interleaving vs fault isolation (`L21-36, 200-256, 312`):**
   - Inspect topology with `cxl list -BEMPu` and per-device decoder eligibility
     with `cxl list -BDMu -d root -m <memdev>` (decoders named
     `decoder<port_id>.<instance_id>`).
   - Environments can stripe across Host Bridges/Root Ports/Switches for
     bandwidth (RAID0-style) or disable striping for fault tolerance.

## 3. Refusal points

- Refuse to assume HMM is active solely because `uvm_disable_hmm=false`.
- Refuse to set `uvm_perf_thrashing_pin=0` without accounting for permanent
  remote-access pinning after thrashing subsides.
- Refuse to assume CXL Port objects exist before `cxl_pci` attaches to a CXL
  Memory Expander.
