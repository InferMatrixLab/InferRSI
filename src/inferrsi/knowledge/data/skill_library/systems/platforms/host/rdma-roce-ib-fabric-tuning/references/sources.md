# Source Qualification and Readset Boundaries (`rdma-roce-ib-fabric-tuning`)

All technical claims in `rdma-roce-ib-fabric-tuning` were verified directly via
GitHub API against the four pinned upstream commits below on 2026-12-18. No
InfiniBand, RoCEv2, or GPUDirect RDMA benchmark or NIC change was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`linux-rdma/rdma-core`** (`https://github.com/linux-rdma/rdma-core`)
   - **Commit:** `035047aa52f787fb981da5a1f040f6e6d7dbb688` (2026-12-06)
   - **License:** Dual GPL-2.0 OR OpenIB.org BSD (MIT variant) (`COPYING.md`)
   - **Inspected paths:** `COPYING.md`, `libibverbs/man/ibv_reg_mr.3`,
     `libibverbs/man/ibv_modify_qp.3`, `librdmacm/man/rdma_cm.7`,
     `providers/mlx5/man/mlx5dv.7`,
     `providers/mlx5/man/mlx5dv_reg_dmabuf_mr.3.md`.
2. **`linux-rdma/perftest`** (`https://github.com/linux-rdma/perftest`)
   - **Commit:** `820c15302f1604d9db1b1e66f3c1c901341889bc` (2026-12-14)
   - **License:** Dual GPL-2.0 OR OpenIB.org BSD (`COPYING`)
   - **Inspected paths:** `COPYING`, `README`, `src/perftest_parameters.h`,
     `src/perftest_parameters.c`, `src/cuda_memory.c`.
3. **`torvalds/linux`** (`https://github.com/torvalds/linux`)
   - **Commit:** `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, 2024-11-17)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `Documentation/infiniband/user_verbs.rst`,
     `Documentation/networking/device_drivers/ethernet/mellanox/mlx5/counters.rst`,
     `drivers/infiniband/core/sysfs.c`,
     `drivers/infiniband/hw/mlx5/counters.c`,
     `drivers/infiniband/hw/mlx5/mr.c`.
4. **`NVIDIA/open-gpu-kernel-modules`** (`https://github.com/NVIDIA/open-gpu-kernel-modules`)
   - **Commit:** `f6913565e860631c94879f463d0f3e0a7e7da9e2` (`620.85.02`, 2026-12-02)
   - **License:** MIT / Dual BSD-GPL (`COPYING`, `nvidia-peermem.c` `Dual BSD/GPL`)
   - **Inspected paths:** `COPYING`, `kernel-open/nvidia/nv-dmabuf.c`,
     `kernel-open/nvidia-peermem/nvidia-peermem.c`.

## Overlap and external boundaries

1. **Overlap boundaries:** Dedicated collective transport skills own NCCL
   collective algorithms, channels, and `NCCL_*` env vars; dedicated
   disaggregated serving skills own engine connectors and prefill/decode
   routing; dedicated PCIe/IOMMU skills own PCIe ACS, P2PDMA fabric topology,
   and IOMMU domains; `os-process-placement` and
   `linux-scheduler-irq-dvfs-tuning` own CPU NUMA/IRQ/DVFS host isolation. This
   skill owns Linux verbs/RDMA-CM MR and QP contracts, GPUDirect RDMA `dma-buf`
   vs `nvidia-peermem` kernel behavior, `perftest` microbenchmarking, and
   `mlx5`/IB hardware counters.
2. **External boundaries:** Switch-side DCQCN/PFC/ECN CLI configuration, NIC
   firmware tuning (`mlxconfig`/`mlnx_qos`), and non-`mlx5` provider hardware
   counters are outside these pinned repositories.
