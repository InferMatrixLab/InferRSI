# Source Qualification and Readset Boundaries (`linux-tcp-container-network-tuning`)

All technical claims in `linux-tcp-container-network-tuning` were verified
directly via GitHub API against the pinned upstream commit below on 2026-12-22.
No network benchmark was executed (`empirical_validation: not_run`).

## Pinned repository

1. **`torvalds/linux`** (`https://github.com/torvalds/linux`)
   - **Commit:** `c912c0c963de8cfd561de2f7711a06eb3a623f6c` (2026-12-22)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `Documentation/networking/ip-sysctl.rst`,
     `Documentation/networking/scaling.rst`.

## Overlap and external boundaries

1. **Overlap boundaries:** `rdma-roce-ib-fabric-tuning` owns RDMA/RoCE/IB
   fabric tuning; `ucx-transport-tuning` owns UCX transports and OpenMPI
   integration; `linux-scheduler-irq-dvfs-tuning` owns host CPU scheduler and
   IRQ affinity. This skill owns Linux TCP/IP sysctls and hardware RSS.
2. **External boundaries:** Kubernetes CNI datapath implementations (Cilium,
   Calico, Flannel) and eBPF XDP programs are external to this readset.
