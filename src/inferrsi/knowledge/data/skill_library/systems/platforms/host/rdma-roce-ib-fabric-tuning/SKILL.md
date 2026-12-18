---
name: rdma-roce-ib-fabric-tuning
description: "Observe, diagnose, configure, optimize, and verify Linux RDMA, RoCEv2, and InfiniBand fabric paths for distributed inference and training hosts: verbs/RDMA-CM QP state transitions and MR ordering semantics (IBV_ACCESS_RELAXED_ORDERING, IBV_ACCESS_UNORDERED, ODP, ibv_reg_dmabuf_mr, mlx5dv_reg_dmabuf_mr Data Direct), GPUDirect RDMA dma-buf vs legacy nvidia-peermem kernel contracts, perftest (ib_write_bw/ib_read_bw/ib_write_lat) microbenchmarking with CUDA VMM/dma-buf flags, and mlx5/IB sysfs hardware congestion, PFC, ECN/CNP, and retransmission counters. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "GPL-2.0; OpenIB.org BSD; MIT",
      "tags": [
        "rdma",
        "roce",
        "infiniband",
        "mlx5",
        "ibverbs",
        "gpudirect-rdma",
        "dma-buf",
        "nvidia-peermem",
        "perftest",
        "pfc",
        "ecn",
        "cnp",
        "relaxed-ordering"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/linux-rdma/rdma-core",
          "commit": "035047aa52f787fb981da5a1f040f6e6d7dbb688",
          "paths": [
            "COPYING.md",
            "libibverbs/man/ibv_reg_mr.3",
            "libibverbs/man/ibv_modify_qp.3",
            "librdmacm/man/rdma_cm.7",
            "providers/mlx5/man/mlx5dv.7",
            "providers/mlx5/man/mlx5dv_reg_dmabuf_mr.3.md"
          ],
          "readset": "references/sources.md",
          "license": "Dual GPL-2.0 OR OpenIB.org BSD (MIT)",
          "scope": "libibverbs ibv_reg_mr/ibv_reg_dmabuf_mr/ibv_reg_mr_ex access flags and ordering semantics, ibv_modify_qp RC/UC/UD/RAW_PACKET state transition contracts, librdmacm connection lifecycle, and mlx5dv / mlx5dv_reg_dmabuf_mr Data Direct contracts directly inspected; no fabric benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/linux-rdma/perftest",
          "commit": "820c15302f1604d9db1b1e66f3c1c901341889bc",
          "paths": [
            "COPYING",
            "README",
            "src/perftest_parameters.h",
            "src/perftest_parameters.c",
            "src/cuda_memory.c"
          ],
          "readset": "references/sources.md",
          "license": "Dual GPL-2.0 OR OpenIB.org BSD",
          "scope": "perftest benchmark options, defaults, counter reporting (-W/--report-counters), GID/SL/TOS/MTU/QP/timeout parameters, and CUDA VMM/device/dma-buf/PCIe-mapping/Data-Direct allocation paths directly inspected; no perftest run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "COPYING",
            "Documentation/infiniband/user_verbs.rst",
            "Documentation/networking/device_drivers/ethernet/mellanox/mlx5/counters.rst",
            "drivers/infiniband/core/sysfs.c",
            "drivers/infiniband/hw/mlx5/counters.c",
            "drivers/infiniband/hw/mlx5/mr.c"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 ib_uverbs memory pinning (RLIMIT_MEMLOCK), InfiniBand core sysfs port/GID/counter layout, mlx5 IB hw_counters (congestion/ECN/CNP/retransmission/error groups), mlx5 Ethernet PFC/ECN/PCIe integrity counters, and mlx5_ib MR/dma-buf/Data-Direct/relaxed-ordering driver implementation directly inspected; no kernel or NIC setting changed."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/open-gpu-kernel-modules",
          "commit": "f6913565e860631c94879f463d0f3e0a7e7da9e2",
          "paths": [
            "COPYING",
            "kernel-open/nvidia/nv-dmabuf.c",
            "kernel-open/nvidia-peermem/nvidia-peermem.c"
          ],
          "readset": "references/sources.md",
          "license": "MIT / Dual BSD-GPL",
          "scope": "NVIDIA open kernel module dma-buf exporter attach/peer2peer/FORCE_PCIE/BAR1 mapping rules and legacy nvidia-peermem peer-memory registration contracts directly inspected; no GPU driver or kernel module changed."
        }
      ],
      "applicability": {
        "scope": "Linux RDMA, RoCEv2, and InfiniBand fabric observation, GPUDirect RDMA registration triage (dma-buf vs nvidia-peermem), perftest microbenchmarking, and mlx5 hardware congestion/error diagnosis for multi-node inference and training hosts.",
        "hardware": "Linux servers with InfiniBand or RoCEv2 RDMA NICs (especially mlx5 / ConnectX HCAs) and optional GPUDirect RDMA GPUs",
        "workload": "Multi-node collective fabrics, disaggregated serving RDMA data paths, and point-to-point GPU-to-NIC microbenchmark validation",
        "prerequisites": [
          "Inspect /sys/class/infiniband/<dev>/ports/<p>/ state, link_layer, rate, gid_attrs, counters, and hw_counters before modifying transport settings",
          "Sufficient RLIMIT_MEMLOCK (ulimit -l) for pinned ib_uverbs MRs and operator approval before changing NIC/switch QoS, PFC, ECN, or kernel module state",
          "Matched HCA/switch link health and PCIe topology verification before attributing throughput drops to software"
        ],
        "refusal_point": "Refuse to rely on last-byte memory polling when IBV_ACCESS_RELAXED_ORDERING or IBV_ACCESS_UNORDERED is active, assume RoCEv2 PFC/ECN counters are active when PFC is disabled on that priority, or treat legacy nvidia-peermem as available without MLNX ib_register_peer_memory_client kernel symbols.",
        "excluded_mechanisms": [
          "NCCL collective algorithm, channel, and env-var tuning (covered by dedicated collective transport skills)",
          "Disaggregated prefill/decode engine connector routing (covered by dedicated disaggregated serving skills)",
          "PCIe ACS, root-complex P2PDMA topology, and IOMMU domain configuration (covered by dedicated PCIe/IOMMU topology skills)",
          "Switch-side DCQCN/PFC firmware CLI, mlnx_qos/ethtool switch orchestration, and vendor-proprietary firmware tools (external to pinned sources)"
        ]
      },
      "recommendations": [
        "Diagnose fabric health from /sys/class/infiniband/<dev>/ports/<p>/{state,phys_state,rate,link_layer,gid_attrs/{ndevs,types},counters,hw_counters} and mlx5 Ethernet PFC/ECN/PCIe integrity counters before tuning application queues; separate ECN/CNP congestion (np_ecn_marked_roce_packets, np_cnp_sent, rp_cnp_handled/ignored) and PFC pause buildup (rx/tx_prio[p]_pause_duration) from packet loss/retransmission (out_of_sequence, packet_seq_err, rnr_nak_retry_err, local_ack_timeout_err, rx_icrc_encapsulated) and physical PCIe errors (rx/tx_pci_signal_integrity).",
        "Prefer kernel dma-buf GPUDirect RDMA (ibv_reg_dmabuf_mr / mlx5dv_reg_dmabuf_mr) over legacy nvidia-peermem on kernels with CONFIG_INFINIBAND_ON_DEMAND_PAGING enabled: verify page-offset alignment between offset and iova (page-aligned IOVA for Data Direct KSM mode), verify importer peer2peer support and PCIe topology acceptance in nv_dma_buf_attach, and check BAR1 mapping bounds for discrete GPUs.",
        "Isolate bare-metal RDMA and GPUDirect RDMA ceilings with perftest (ib_write_bw, ib_read_bw, ib_write_lat) using explicit symmetric parameters (-x/--gid-index, -m/--mtu, -q/--qp, -t/--tx-depth, -S/--sl, -R/--rdma_cm with -T/--tos 0-255, --report_gbits, -W/--report-counters), and test GPU buffers explicitly with --use_cuda=<id> plus --use_cuda_dmabuf (and --use_cuda_pcie_mapping or --use_data_direct where supported) while accounting for auto VMM (CU_MEM_ALLOCATION_TYPE_PINNED + gpuDirectRDMACapable=1) vs legacy device fallback.",
        "Treat IBV_ACCESS_RELAXED_ORDERING and IBV_ACCESS_UNORDERED as optional hardware hints that preserve CQ event visibility while relaxing write-after-write (and for UNORDERED, read-after-write) ordering; always synchronize on CQEs rather than polling target memory bytes, and verify NIC/PCIe capability before assuming relaxed ordering took effect."
      ],
      "validation_plan": [
        "Snapshot /sys/class/infiniband/<dev>/ports/<p>/{state,phys_state,rate,link_layer,gid_attrs/{types,ndevs}}, counters/, hw_counters/, and mlx5 Ethernet rx/tx_prio[p]_pause* and pci_signal_integrity counters before and after any fabric run.",
        "Run matched host-memory and GPUDirect RDMA perftest baselines (ib_write_bw / ib_write_lat with explicit -x, -m, -q, -t, -S, --report_gbits, and -W counter deltas) to confirm wire-rate bandwidth, low one-way latency, and zero unexplained growth in error/retransmission/PCIe-integrity counters.",
        "Verify MR registration path explicitly (dma-buf fd export via cuMemGetHandleForAddressRange vs legacy nvidia-peermem) and confirm RLIMIT_MEMLOCK headroom when scaling concurrent QPs or large pinned buffers."
      ],
      "provenance_readsets": [
        "references/rdma-fabric-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../os-process-placement/SKILL.md",
        "../linux-scheduler-irq-dvfs-tuning/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no InfiniBand, RoCEv2, or GPUDirect RDMA benchmark was executed.",
        "Switch-side PFC/ECN/DCQCN CLI settings, NIC firmware parameters (mlxconfig/mlnx_qos), and non-mlx5 provider-specific counters are outside the pinned upstream repositories.",
        "mlx5 hardware counter availability depends on NIC model, firmware capabilities (for example rx_icrc_encapsulated_counter), vport vs physical-port mode, and whether PFC is enabled on priority p."
      ]
    }
---

# RDMA, RoCEv2, and InfiniBand Fabric Tuning

Use this candidate skill to observe, diagnose, configure, optimize, and verify
Linux RDMA, RoCEv2, and InfiniBand host-to-fabric paths (verbs, RDMA-CM,
GPUDirect RDMA dma-buf vs `nvidia-peermem`, `perftest`, and `mlx5`/IB hardware
counters). Contracts are **source-derived** from
`linux-rdma/rdma-core` (`035047aa52f787fb981da5a1f040f6e6d7dbb688`),
`linux-rdma/perftest` (`820c15302f1604d9db1b1e66f3c1c901341889bc`),
`torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`), and
`NVIDIA/open-gpu-kernel-modules` (`f6913565e860631c94879f463d0f3e0a7e7da9e2`);
`empirical_validation` is **not_run**.

See [RDMA, RoCEv2, and GPUDirect contracts](references/rdma-fabric-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
line-verified kernel, verbs, `perftest`, and driver details.

## 1. Preflight: verify port state, GID table, and baseline counters

Before tuning application parameters or attributing stalls to collective
libraries, inspect the kernel InfiniBand sysfs hierarchy
(`drivers/infiniband/core/sysfs.c`):

1. **Link and transport identity:** inspect
   `/sys/class/infiniband/<dev>/ports/<p>/{state,phys_state,rate,link_layer}`
   to confirm active width/speed and whether the port runs InfiniBand or
   Ethernet (RoCE).
2. **GID index and netdev mapping:** inspect
   `/sys/class/infiniband/<dev>/ports/<p>/gid_attrs/{types,ndevs}/<idx>` to
   match the intended RoCEv2 GID index and netdev before passing `-x` to
   `perftest` or configuring RDMA clients.
3. **Memory-pinning budget (`Documentation/infiniband/user_verbs.rst`):**
   `ib_uverbs` pins user MRs via `get_user_pages()` and accounts them against
   `pinned_vm` and `RLIMIT_MEMLOCK` (pages pinned multiple times are counted
   each time). Verify `ulimit -l` covers total registered host memory before
   scaling QP count or buffer pools.
4. **Hardware counters baseline:** snapshot both standard
   `ports/<p>/counters/*` (`port_xmit_data`, `port_rcv_data`, `port_xmit_wait`,
   `symbol_error`, `link_downed`, `port_rcv_errors`, `port_xmit_discards`) and
   `ports/<p>/hw_counters/*` (see Section 2).

## 2. Diagnose congestion vs loss vs PCIe errors (`mlx5` counters)

Compare before/after counter deltas across a matched load window using
`drivers/infiniband/hw/mlx5/counters.c` and
`Documentation/networking/device_drivers/ethernet/mellanox/mlx5/counters.rst`:

1. **RoCEv2 ECN/CNP congestion signaling (`hw_counters` `cong_cnts`):**
   - `np_ecn_marked_roce_packets` and `np_cnp_sent` rising at the receiver
     indicate switch/fabric ECN marking is firing.
   - `rp_cnp_handled` vs `rp_cnp_ignored` at the sender shows whether CNPs are
     actively rate-limiting QPs or being ignored.
   - `roce_slow_restart*` / `roce_adp_retrans*` track adaptive retransmission
     and slow-restart transitions.
2. **Ethernet PFC pause and buffer discards (`mlx5` Ethernet counters):**
   - `rx_prio[p]_pause` / `rx_prio[p]_pause_duration` / `rx_prio[p]_pause_transition`
     rising means the downstream network is pausing adapter TX on priority `p`.
   - `tx_prio[p]_pause` / `tx_prio[p]_pause_duration` rising means the local
     adapter cannot absorb incoming traffic fast enough (often host/PCIe/GPU
     backpressure). These PFC counters are **available only if PFC is enabled
     on priority `p`**.
   - `rx_prio[p]_buf_discard`, `rx_prio[p]_cong_discard`, `rx_prio[p]_discards`,
     and IB `out_of_buffer` flag receiver-side buffer exhaustion.
3. **Packet loss, sequence errors, and timeouts (`hw_counters`):**
   - `out_of_sequence`, `packet_seq_err`, `implied_nak_seq_err`,
     `local_ack_timeout_err`, `req_transport_retries_exceeded`, and
     `rx_icrc_encapsulated` (when supported by firmware capability
     `rx_icrc_encapsulated_counter`) separate fabric drops/corruption from
     congestion throttling.
   - `rnr_nak_retry_err` and `req_rnr_retries_exceeded` indicate receiver
     posted-WR starvation (increase receive queue depth / SRQ headroom or tune
     `min_rnr_timer` / `rnr_retry`).
   - `req_cqe_error`, `resp_cqe_error`, `req_remote_access_errors`, and
     `resp_local_length_error` point to MR key/permission/length mismatches.
4. **PCIe physical link integrity:** check `rx_pci_signal_integrity` and
   `tx_pci_signal_integrity` (`mlx5/counters.rst:1292-1300`). Rising values
   indicate PCIe framing/CRC recovery transitions (hardware slot, riser, BIOS,
   or NIC firmware issue rather than network tuning).

## 3. Verify MR registration, ordering flags, and QP contracts

1. **MR access and ordering (`ibv_reg_mr.3`, `mlx5/mr.c:74-82`):**
   - Enabling `IBV_ACCESS_REMOTE_WRITE` or `IBV_ACCESS_REMOTE_ATOMIC` requires
     `IBV_ACCESS_LOCAL_WRITE`.
   - `IBV_ACCESS_RELAXED_ORDERING` relaxes write-after-write ordering (including
     intra-message ordering and RDMA READ local-write placement) while
     preserving read-after-write ordering; `IBV_ACCESS_UNORDERED` additionally
     drops read-after-write ordering so gather reads need not stall behind
     in-flight writes.
   - **Mandatory rule:** both flags are optional hints (`mlx5` gates them on
     firmware caps and `pcie_relaxed_ordering_enabled()` for read RO) and
     **never** change CQE visibility, so applications **must** rely on CQ
     events (`ibv_poll_cq`) rather than polling the last byte of a destination
     buffer.
   - Implicit ODP requires `IBV_ACCESS_ON_DEMAND` with `addr=0` and
     `length=SIZE_MAX`; `IBV_ACCESS_HUGETLB` applies only with explicit ODP and
     requires never breaking huge pages.
2. **QP state machine and RDMA-CM (`ibv_modify_qp.3`, `rdma_cm.7`):**
   - RC QPs require `INIT` (`PKEY_INDEX`, `PORT`, `ACCESS_FLAGS`) -> `RTR`
     (`AV`, `PATH_MTU`, `DEST_QPN`, `RQ_PSN`, `MAX_DEST_RD_ATOMIC`,
     `MIN_RNR_TIMER`) -> `RTS` (`SQ_PSN`, `MAX_QP_RD_ATOMIC`, `RETRY_CNT`,
     `RNR_RETRY`, `TIMEOUT`).
   - When `IBV_QPF_GRH_REQUIRED` is set (standard for RoCE), `ah_attr` must set
     `is_global = 1` with populated `grh`.
   - When using `librdmacm`, use an explicit event channel for asynchronous
     setup (`ADDR_RESOLVED` -> `ROUTE_RESOLVED` -> `ESTABLISHED` ->
     `DISCONNECTED`) and acknowledge every event with `rdma_ack_cm_event()`.

## 4. Configure and troubleshoot GPUDirect RDMA (`dma-buf` vs `nvidia-peermem`)

1. **Kernel `dma-buf` path (preferred on modern Linux):**
   - `ibv_reg_dmabuf_mr(pd, offset, length, iova, fd, access)` supports only
     `LOCAL_WRITE`, `REMOTE_WRITE`, `REMOTE_READ`, `REMOTE_ATOMIC`,
     `RELAXED_ORDERING`, and `UNORDERED`; `iova` must share the page offset of
     `offset`.
   - In `torvalds/linux@adc21867` `drivers/infiniband/hw/mlx5/mr.c:1678-1714`,
     `mlx5_ib_reg_user_mr_dmabuf()` requires **both**
     `CONFIG_INFINIBAND_USER_MEM` and `CONFIG_INFINIBAND_ON_DEMAND_PAGING`
     (returning `-EOPNOTSUPP` otherwise) and `mlx5r_umr_can_load_pas()`. Standard
     `dma-buf` attaches dynamically with `allow_peer2peer = 1` and
     `move_notify` invalidation (`mlx5_ib_dmabuf_invalidate_cb`).
   - **mlx5 Data Direct (`mlx5dv_reg_dmabuf_mr.3.md`, `mr.c:1626-1676`):**
     passing `MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT` uses KSM pinned mode on the
     bonded Data Direct PCI device; it requires page-aligned `iova`, rejects
     `IB_ACCESS_ON_DEMAND`, and masks out `IB_ACCESS_RELAXED_ORDERING` on the
     internal data-direct mkey.
   - **NVIDIA exporter checks (`nv-dmabuf.c:1011-1108`):** `nv_dma_buf_attach()`
     rejects non-`peer2peer` importers when memory has no `struct page`
     (`-ENOTSUPP`), rejects GPU-to-GPU self-attach on framebuffer memory, and
     validates PCIe P2P topology (`nv_grdma_pci_topology_supported`, or
     `nv_pci_is_valid_topology_for_direct_pci` + `skip_iommu = NV_TRUE` under
     `NV_DMABUF_EXPORT_MAPPING_TYPE_FORCE_PCIE`). On GPUs where BAR1 is smaller
     than framebuffer size, `dma-buf` maps the whole exported buffer into BAR1
     (`nv-dmabuf.c:1371-1376`).
2. **Legacy `nvidia-peermem` path (`nvidia-peermem.c:55-78, 641-682`):**
   - Registers via `ib_register_peer_memory_client()` only when built against
     `NV_MLNX_IB_PEER_MEM_SYMBOLS_PRESENT` (otherwise module init returns
     `-EINVAL`), aligning ranges to `GPU_PAGE_SIZE = 64 KiB` (`1 << 16`) and
     pinning via `nvidia_p2p_get_pages*()`. Module params `peerdirect_support`
     and `persistent_api_support` (`0`/`1`) control legacy OFED compatibility.

## 5. Benchmark ceiling with `perftest` (`ib_write_bw`, `ib_read_bw`, `ib_write_lat`)

Use `linux-rdma/perftest` (`src/perftest_parameters.c`, `src/cuda_memory.c`) to
measure bare-metal NIC and GPUDirect RDMA headroom before diagnosing higher
layers:

1. **Symmetric transport flags:** match both sides on `-m/--mtu` (`256`–`4096`
   for IB/RoCE), `-q/--qp` (default `1`), `-s/--size` (default `65536` BW / `2`
   lat), `-x/--gid-index` (RoCEv2 GID), `-S/--sl` (default `0`), `-t/--tx-depth`
   (default `128` BW / `1` lat), `-u/--qp-timeout` (`4 usec * 2^timeout`,
   default `14`), `-b/--bidirectional`, `--report_gbits` (10^9 bits/s vs MiB/s),
   and `-R/--rdma_cm` (required for `-T/--tos` `0`–`255` enforced via
   `MIN_TOS=0` / `MAX_TOS=255` in `perftest_parameters.h:156-157` and `case 'T'`
   in `perftest_parameters.c:3663` — the usage text's `0-256` is rejected at
   `256` — and `--retry_count`).
2. **Inline counter delta reporting:** pass `-W/--report-counters` (for example
   `-W counters/port_xmit_data,hw_counters/out_of_buffer`) to capture counter
   deltas directly over the measured run window.
3. **GPUDirect RDMA flags (`cuda_memory.c:265-531`):**
   - `--use_cuda=<id>` or `--use_cuda_bus_id=<pci>` targets the GPU;
     `--cuda_mem_type` defaults to `auto` (tries non-localized VMM with
     `CU_MEM_ALLOCATION_TYPE_PINNED` and `allocFlags.gpuDirectRDMACapable=1`,
     falling back to legacy `cuMemAlloc` device memory unless an explicit type
     such as `0` device or `5` VMM is specified).
   - `--use_cuda_dmabuf` exports the page-aligned range via
     `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)`;
     `--use_cuda_pcie_mapping` sets `CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`
     (requires CUDA driver >= 12.8); `--use_data_direct` exercises mlx5 Data
     Direct where supported.
4. **Methodology note (`perftest/README`):** `ib_*_lat` measures round-trip
   time and reports half as one-way latency using the CPU cycle counter; ensure
   CPU frequency/isolation stability (`linux-scheduler-irq-dvfs-tuning`) and
   NUMA/NIC locality (`os-process-placement`) when comparing runs.

## 6. Refusal points

- Refuse to poll destination memory bytes instead of CQ events (`ibv_poll_cq`)
  when `IBV_ACCESS_RELAXED_ORDERING` or `IBV_ACCESS_UNORDERED` is enabled.
- Refuse to conclude "zero PFC pauses" without verifying PFC is actually
  enabled on priority `p` (the `rx/tx_prio[p]_pause*` counters are only
  available when PFC is enabled on priority `p`).
- Refuse to assume `mlx5` `dma-buf` MR registration works on kernels built
  without `CONFIG_INFINIBAND_ON_DEMAND_PAGING`, or that `nvidia-peermem` loads
  on kernels lacking `NV_MLNX_IB_PEER_MEM_SYMBOLS_PRESENT`.
- Refuse to claim network tuning fixes rising `rx_pci_signal_integrity` /
  `tx_pci_signal_integrity` counts before inspecting PCIe slot, BIOS, and
  adapter firmware health.
