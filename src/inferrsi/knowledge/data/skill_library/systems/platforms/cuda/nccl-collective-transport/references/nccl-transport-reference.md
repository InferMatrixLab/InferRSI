# NVIDIA/nccl v2.32.7 & nccl-tests Transport Reference

Verified against `NVIDIA/nccl` @ `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
(v2.32.7, Apache-2.0 with BSD-3-Clause parts) and `NVIDIA/nccl-tests` @
`2aba2b06a8a90ef2d2c57daf5672c37889182b9c` (BSD-3-Clause) on 2026-12-17.
Empirical validation is `not_run`.

## 1. Transport selection order (`src/transport.cc`)

`ncclTransports = { &p2pTransport, &shmTransport, &netTransport, &collNetTransport }`.
`selectTransport` picks the first transport whose `canConnect` sets `ret == 1`.
CollNet and NVLS `canConnect` return `0` for P2P edges.

- **P2P (`src/transport/p2p.cc`):** same host or MNNVL; checks `ncclTopoCheckP2p`
  (`<= NCCL_P2P_LEVEL`, default `PATH_PXB`; AMD x86 small-DEV `PATH_SYS`), NVML
  P2P status, `cudaDeviceCanAccessPeer`, `NCCL_P2P_DISABLE != 1`. NVLink GPUs
  with NVML P2P disabled error with `ncclUnhandledCudaError` unless `NCCL_IGNORE_DISABLED_P2P=1`.
- **SHM (`src/transport/shm.cc`):** same-host fallback when `NCCL_SHM_DISABLE != 1`.
- **NET (`src/transport/net.cc`, `src/transport/net_ib/`):** inter-node (or
  intra-node unless `NCCL_NET_DISABLE_INTRA=1`); checks `ncclTopoCheckNet` and
  `ncclTopoCheckGdr` (`<= NCCL_NET_GDR_LEVEL`, default `PATH_PXB`).
- **PXN (`src/transport/net.cc`):** Proxy over NVLink (`NCCL_PXN_DISABLE=0`,
  `NCCL_P2P_PXN_LEVEL=2`); auto-disabled on non-Linux or net plugin v4.
- **NVLS (`src/transport/nvls.cc`):** `NCCL_NVLS_ENABLE=2` (auto) checks
  `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED` and fails on alloc errors (2.29+).
  `NCCL_NVLS_ENABLE=1` with multiple ranks per GPU returns `ncclInvalidUsage`.

## 2. Topology path constants (`src/include/graph.h`, `src/graph/paths.cc`, `src/graph/topo.cc`)

| Constant | Value | String | Scope |
| --- | --- | --- | --- |
| `PATH_LOC` | `0` | `LOC` | Same device |
| `PATH_NVL` | `1` | `NVL` | NVLink (not representable in legacy integer levels!) |
| `PATH_NVB` | `2` | `NVB` | NVLink via intermediate GPU |
| `PATH_C2C` | `3` | `C2C` | Chip-to-Chip (Grace-Hopper/Blackwell) |
| `PATH_PIX` | `4` | `PIX` | Single PCIe switch |
| `PATH_PXB` | `5` | `PXB` | Multiple PCIe switches (same host bridge) |
| `PATH_P2C` | `6` | `P2C` | GPU-NIC via C2C to CPU and PCIe to NIC |
| `PATH_PXN` | `7` | `PXN` | Peer GPU NIC via NVLink |
| `PATH_PHB` | `8` | `PHB` | Same PCIe Host Bridge / NUMA node |
| `PATH_SYS` | `9` | `SYS` | Cross-NUMA (QPI/UPI/xGMI) |
| `PATH_NET` | `10` | `NET` | Network |
| `PATH_DIS` | `11` | `DIS` | Disconnected |

Legacy integer level map (`ncclGetLevel`): `0=LOC, 1=PIX, 2=PXB, 3=PHB, 4=SYS`.

## 3. Verified environment variables (`src/include/param.h`, `env.rst`)

| Variable | Default | Verified Source Behavior |
| --- | --- | --- |
| `NCCL_ALGO` | auto | Allow/exclude (`^`); no implicit `ring` fallback since 2.24; `a+^a` -> `ncclInvalidArgument`. |
| `NCCL_PROTO` | auto | `LL`, `LL128`, `SIMPLE`; forcing `LL128` on unsupported platforms risks data corruption (`env.rst`). |
| `NCCL_P2P_LEVEL` / `NCCL_P2P_DISABLE` | `PXB` / `0` | P2P cutoff; disabling triggers silent `SHM`/`NET` fallback. |
| `NCCL_NET_GDR_LEVEL` / `NCCL_NET_GDR_READ` / `NCCL_NET_GDR_C2C` | `PXB` / auto / `1` | GPUDirect RDMA cutoff, GDR reads, and C2C GDR. |
| `NCCL_PXN_DISABLE` / `NCCL_P2P_PXN_LEVEL` | `0` / `2` | Proxy-over-NVLink controls; disabled on net plugin v4. |
| `NCCL_CROSS_NIC` | `2` (auto) | `0` rail-optimized; `1` non-rail single-switch; `2` auto. |
| `NCCL_NVLS_ENABLE` | `2` (auto) | `0` off; `1` require; `2` auto. |
| `NCCL_IB_DISABLE` | `0` | Fails IB plugin -> falls back to `NET/Socket` (TCP). |
| `NCCL_IB_HCA` | auto | Prefix match by default; use `=` for exact match (`=mlx5_0:1`), `^=` to exclude. |
| `NCCL_IB_GID_INDEX` | auto | Do **not** set on NCCL 2.21+ (dynamic GID selection). |
| `NCCL_IB_QPS_PER_CONNECTION` / `NCCL_IB_TC` | `1` / unset | Multi-QP striping and IB/RoCE Traffic Class. |
| `NCCL_BUFFSIZE` / `NCCL_MIN_CTAS` / `NCCL_MAX_CTAS` | `4194304` / auto | Channel buffer bytes and CTA bounds. |
| `NCCL_IGNORE_CPU_AFFINITY` / `NCCL_NET_DISABLE_INTRA` | `0` / `0` | Bypass `ncclTopoGetCpuAffinity`; block intra-node NET fallback. |
| `NCCL_TOPO_FILE` / `NCCL_TOPO_DUMP_FILE` | unset | Override or dump discovered XML topology graph. |

## 4. Tuning cost model (`src/tuning/`)

- `time = lat * latCount + nBytes / (1000.0 * bw)` (`ncclTuningSelectBestTuning` picks min time).
- Ring (`ring.cc`): `bw = (nNodes == 1) ? bwIntra : bwInter`; `busBw = bw * nChannels`; AllReduce `nSteps = 2*(nRanks-1)`; LL caps at `min(llMaxBw, busBw*0.5)`; LL128 packs `120/128`.
- Tree (`tree.cc`): logarithmic hops; tree LL `busBw/3.8`; single-node LL128 tree `7/9`.
- NVLS (`nvls.cc`): `SIMPLE` only; multi-node requires `collnetEnable != 0` (CollNet failure falls back to P2P net); `NVLSTree` is AllReduce-only and disabled on single-node.

## 5. `nccl-tests` `busbw` formulas and flags (`NVIDIA/nccl-tests` @ `2aba2b06`)

`algbw = S / t`; `busbw = algbw * factor` (`doc/PERFORMANCE.md`, `src/common.cu`):

| Collective | `S` Definition | `busbw` Factor |
| --- | --- | --- |
| AllReduce | Buffer bytes per rank | `2 * (n - 1) / n` |
| ReduceScatter | Total input bytes (`n * recv_chunk`) | `(n - 1) / n` |
| AllGather | Total output bytes (`n * send_chunk`) | `(n - 1) / n` |
| AlltoAll | Total send/recv bytes per rank | `(n - 1) / n` |
| Broadcast / Reduce | Buffer bytes | `1` |

`BenchTime` defaults: `-n 20`, `-w 1`, `-b 32M -e 32M` (must pass `-b`, `-e`, `-f` to sweep), `-c 1` (`#wrong` check). Version-gated flags: `-U` (algo/proto print, NCCL >= 2.28), `-D`/`-H` (device/symmetric reg with `-R 2`; `-H` requires NCCL >= 2.31), `NCCL_TESTS_SPLIT`.
