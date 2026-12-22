# UCX Transport, Multi-Rail, and GPU Contracts

Verified directly against `openucx/ucx`
(`4a6df22c6d4a228b9db06ac5b1905c89f7dce202`, BSD-3-Clause) on 2026-12-22.
Empirical validation is `not_run`.

## 1. Transport, Device, Multi-Rail, and RoCE Controls (`docs/source/faq.md`)

| Variable / Command | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `UCX_NET_DEVICES` & `ucx_info -d` | Restricts UCX to listed devices (e.g. `mlx5_2:1`, `eth2`); `ucx_info -d` lists all available devices and transports. | Default selects best devices by bandwidth, latency, and NUMA locality. | `docs/source/faq.md:174-184` |
| `UCX_TLS` | Restricts transports (`all`, `sm`/`shm`, `rc`, `ud`, `dc`, `rc_x`, `rc_v`, `ud_x`, `ud_v`, `cuda`, `rocm`, `tcp`, `self`; prefix `^` for deny-list). | `rc_verbs`/`rc_mlx5` require `ud_verbs`/`ud_mlx5` for bootstrap (`^ud` keeps `ud:aux`; use `^ud,ud:aux` to disable completely). GPU apps must include `cuda`/`rocm`. | `docs/source/faq.md:186-242` |
| `UCX_MAX_RNDV_RAILS` | Controls number of rails used to split large rendezvous messages (default `2`; up to `4` supported; `1` uses single closest NUMA device). | Proportional split across unequal link speeds; single device can also be forced via `UCX_NET_DEVICES=<dev>`. | `docs/source/faq.md:245-273` |
| `UCX_IB_AR_ENABLE` | Enables adaptive routing for IB (first AR-enabled SL) and RoCE (if HW supports it). | `yes` errors if unsupported; `try` silently ignores lack of support. | `docs/source/faq.md:277-290` |
| `UCX_IB_SL`, `UCX_IB_TRAFFIC_CLASS`, `UCX_IB_GID_INDEX` | Selects IB service level, RoCE DSCP priority, and RoCE GID index (inspect via `show_gids`). | Must match fabric/switch QoS and RoCEv2 GID configuration. | `docs/source/faq.md:292-309` |
| `UCX_LOG_LEVEL=info`, `UCX_PROTO_ENABLE=y`, `UCX_PROTO_INFO=y` | Logs active `ep_cfg` transports and detailed protocol-v2 selection tables. | Use for verifying effective transport and zero-copy selection. | `docs/source/faq.md:405-425` |

## 2. GPU Support, `dmabuf`, and Deployment Contracts (`docs/source/faq.md`, `docs/source/running.md`)

| Area | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| GPU API support | Full GPU memory support: Tag (`ucp_tag_*`), Stream (`ucp_stream_*`), Active Messages (`ucp_am_*`). Partial support: RMA (`ucp_put_*`/`ucp_get_*`), Atomics (`ucp_atomic_*`). | GPU pointer segfaults indicate missing CUDA/ROCm module or memtype cache misdetection (`UCX_MEMTYPE_CACHE=n` disables the cache). | `docs/source/faq.md:315-367` |
| GPU RDMA zero-copy (`dmabuf`) | Rendezvous zero-copy requires a peer-memory driver or `dmabuf` (UCX >= 1.14.0, Linux >= 5.12, CUDA >= 11.7 with `-m=kernel-open`). | Assumes uniform `dmabuf` support across all GPUs; cross-NUMA NIC-to-GPU zero-copy is inefficient. | `docs/source/faq.md:382-399` |
| OpenMPI `btl/uct` & build | Build with `../contrib/configure-release`; run OpenMPI with `-mca pml ucx -mca btl ^uct` (or `--enable-mca-no-build=btl-uct`). | `btl/uct` can cause data corruption due to OPAL/UCM `malloc` hook conflict. | `docs/source/running.md:43, 105-115` |
| Docker containers (per-transport) | First confirm active transport via `ucx_info -d` / `UCX_TLS`. TCP-only needs no extra capability, host IPC, or RDMA device. Intra-container shm: `--cap-add CAP_SYS_PTRACE --shm-size="8g"`; cross-container shm: `--cap-add CAP_SYS_PTRACE --ipc host`. RDMA: `--device=/dev/infiniband/rdma_cm --device=/dev/infiniband/uverbsX` and `ulimit -l` sized for transport buffers (`128MB` recommended, higher for large working sets). | Do not apply shm or RDMA privileges to TCP-only containers; RDMA also requires `rdma-core`, `libibverbs`, or `MLNX_OFED`. | `docs/source/running.md:159-174` |
