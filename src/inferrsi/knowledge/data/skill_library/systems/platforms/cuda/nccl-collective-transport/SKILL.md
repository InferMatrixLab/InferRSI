---
name: nccl-collective-transport
description: "Observe, profile, diagnose, configure, optimize, and verify CUDA NCCL collective transport on NVLink, PCIe, InfiniBand, and RoCE fabrics using NVIDIA/nccl v2.32.7 and NVIDIA/nccl-tests: selectTransport fallback ordering (p2p -> shm -> net -> collNet), topology path levels, GDR/PXN/NVLS/IB/RoCE env controls, Ring/Tree/NVLS tuning cost model, and busbw vs algbw normalization. Source-derived candidate guidance with empirical_validation not_run."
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
      "tags": [
        "cuda",
        "network",
        "os",
        "nccl",
        "nccl-tests",
        "nvlink",
        "nvls",
        "rdma",
        "infiniband",
        "roce",
        "gdr",
        "pxn",
        "collectives"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/nccl",
          "commit": "351f33fd087e0c4d0cfb99f1c61dc13da7996c28",
          "paths": [
            "LICENSE.txt",
            "src/transport.cc",
            "src/transport/p2p.cc",
            "src/transport/shm.cc",
            "src/transport/net.cc",
            "src/transport/nvls.cc",
            "src/transport/net_ib/init.cc",
            "src/transport/net_ib/common.cc",
            "src/transport/net_ib/connect.cc",
            "src/transport/net_ib/gdr.cc",
            "src/transport/net_ib/reg.cc",
            "src/graph/paths.cc",
            "src/graph/topo.cc",
            "src/graph/search.cc",
            "src/graph/xml.cc",
            "src/tuning/tuning.cc",
            "src/tuning/tuning_general.cc",
            "src/tuning/ring.cc",
            "src/tuning/tree.cc",
            "src/tuning/nvls.cc",
            "src/tuning/cost_model.cc",
            "src/include/param.h",
            "src/misc/param.cc",
            "docs/userguide/source/env.rst",
            "docs/userguide/source/troubleshooting.rst"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0 with BSD-3-Clause parts",
          "scope": "NVIDIA/nccl v2.32.7 transport selection, topology path levels, GDR/PXN/NVLS/IB/SHM/P2P predicates, src/tuning/ cost model, env var definitions, and troubleshooting guidance directly inspected; no GPU/cluster run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/nccl-tests",
          "commit": "2aba2b06a8a90ef2d2c57daf5672c37889182b9c",
          "paths": [
            "LICENSE.txt",
            "doc/PERFORMANCE.md",
            "src/common.cu",
            "src/all_reduce.cu",
            "src/alltoall.cu",
            "src/reduce_scatter.cu",
            "src/all_gather.cu",
            "src/broadcast.cu",
            "src/reduce.cu"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "busbw vs algbw formulas, collective payload definitions, BenchTime defaults (-n 20, -w 1, -b 32M -e 32M, -c 1), and version-gated CLI flags directly inspected; no GPU/cluster run executed."
        }
      ],
      "applicability": {
        "scope": "CUDA multi-GPU and multi-node collective transport selection, topology diagnosis, GDR/PXN/NVLS/IB/RoCE tuning, and nccl-tests busbw verification on Linux systems across Network and OS/System layers.",
        "architectures": [
          "sm80",
          "sm90",
          "sm90a",
          "sm100",
          "sm100a"
        ],
        "excluded_mechanisms": [
          "NCCL Gin device-API MoE EP kernels (owned by ep-alltoall-dispatch-combine)",
          "Ascend HCCL collectives (owned by ascend-distributed-parallel)",
          "External proprietary net/tuner plugin internals beyond NCCL_NET_PLUGIN / NCCL_TUNER_PLUGIN hooks"
        ],
        "prerequisites": "Confirm CUDA/NCCL version (contracts pinned to v2.32.7), single-node vs multi-node topology (NVLink/NVSwitch/PCIe/IB/RoCE), active net plugin (built-in IB/Socket vs external plugin), and exact collective kind, message-size sweep, and rank count.",
        "input_contract": "NCCL_DEBUG=INFO (INIT,GRAPH,ENV,NET,TUNING) logs, NCCL_TOPO_DUMP_FILE XML, nvidia-smi topo -m / ibstat / ulimit -l output, active NCCL_* environment variables, and nccl-tests sweep output (algbw, busbw, #wrong).",
        "produced_artifact": "A source-qualified NCCL transport diagnosis and minimal, reversible configuration plan with explicit fallback checks, tuning-model reasoning, and busbw-normalized nccl-tests verification steps.",
        "failure_modes": [
          "Comparing algbw instead of busbw against hardware link peaks (forgetting 2(n-1)/n for AllReduce and (n-1)/n for ReduceScatter/AllGather/AlltoAll) or extrapolating single-node NVLink benchmarks to multi-node IB/RoCE",
          "Silent intra-node SHM/NET fallback when P2P is rejected (ACS, NVML P2P disabled, or tight NCCL_P2P_LEVEL) or silent NET/Socket TCP fallback when NCCL_IB_DISABLE=1 or IB plugin init fails",
          "Using prefix-matching NCCL_IB_HCA=mlx5_1 (which also matches mlx5_10..19) instead of exact match =mlx5_1:1, or setting NCCL_IB_GID_INDEX manually on NCCL 2.21+ where GID selection is dynamic",
          "Forcing NCCL_PROTO=LL128 on unsupported platforms (risking silent data corruption per env.rst), or forcing NCCL_ALGO combinations with contradictory a+^a or expecting implicit ring fallback (removed in NCCL 2.24)",
          "Running bare nccl-tests without -b/-e/-f sweep (defaulting to a single 32M size) or ignoring NCCL_NVLS_ENABLE=1 multi-rank-per-GPU ncclInvalidUsage and PXN auto-disable on net plugin v4"
        ],
        "refusal_point": "Declines to claim NVLink/NVLS/GDR/IB transport performance without NCCL_DEBUG INIT/GRAPH/NET logs confirming the actual selected transport and algorithm, and refuses bandwidth comparisons using algbw, single-size nccl-tests, or single-node results extrapolated to multi-node fabrics."
      },
      "recommendations": [
        "Verify active transport selection via NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV,NET,TUNING and NCCL_TOPO_DUMP_FILE before tuning, confirming p2p/NVLS intra-node and IB/GDR/PXN inter-node rather than silent SHM or NET/Socket fallback.",
        "Prefer minimal, reversible overrides: use exact HCA matching (NCCL_IB_HCA==mlx5_0:1,...), set NCCL_CROSS_NIC=0 on rail-optimized fabrics (1 on non-rail single-switch, 2 auto), leave NCCL_IB_GID_INDEX unset on NCCL 2.21+, and avoid forcing NCCL_ALGO or NCCL_PROTO=LL128 in production unless empirically verified.",
        "Verify every transport change with nccl-tests across a full message-size sweep (-b 8 -e 1G -f 2 -c 1) reporting busbw (normalized to link peak), small-message latency (8 B-64 KiB), and zero #wrong before testing end-to-end serving latency."
      ],
      "validation_plan": [
        "Run nccl-tests (all_reduce_perf, reduce_scatter_perf, all_gather_perf, alltoall_perf) with -b 8 -e 1G -f 2 -c 1 (and -U on NCCL >= 2.28 to verify algo/proto), confirming #wrong == 0 and comparing busbw against physical NVLink and IB/RoCE link ceilings.",
        "Archive NCCL_DEBUG INIT/GRAPH/NET logs, NCCL_TOPO_DUMP_FILE, ibstat/rdma statistic counters, and ulimit -l alongside matched end-to-end multi-rank inference step times."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no GPU or multi-node nccl-tests benchmark was executed.",
        "Pinned to NVIDIA/nccl v2.32.7 (351f33fd) and NVIDIA/nccl-tests (2aba2b06); internal numeric tuning table constants and NCCL Gin device-API microbenchmarks were not extracted.",
        "External net/tuner plugins (AWS EFA/OFI, custom RoCE tuners) may override built-in IB transport and cost-model defaults."
      ],
      "provenance_readsets": [
        "references/nccl-transport-reference.md",
        "references/sources.md"
      ],
      "references": [
        "../host-overhead-profiling/SKILL.md",
        "../../host/os-process-placement/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# CUDA NCCL collective transport (NVIDIA/nccl v2.32.7 & nccl-tests)

Use this procedure to observe, profile, diagnose, configure, optimize, and verify
CUDA NCCL collective communication over NVLink, NVLS, PCIe, InfiniBand, and RoCE.
All contracts are **source-derived** from `NVIDIA/nccl` @
`351f33fd087e0c4d0cfb99f1c61dc13da7996c28` (v2.32.7, Apache-2.0 with BSD-3-Clause
parts) and `NVIDIA/nccl-tests` @ `2aba2b06a8a90ef2d2c57daf5672c37889182b9c`
(BSD-3-Clause); `empirical_validation` is **not_run**.

See [NCCL transport and tuning reference](references/nccl-transport-reference.md)
and [source qualification and readset boundaries](references/sources.md) for
path-level tables, env-var defaults, tuning formulas, and verification flags.

## 1. Observe: confirm active transport, topology, and host limits

Never assume NVLink, NVLS, or GPUDirect RDMA is active without logs:

1. **Capture NCCL init and graph logs:** run with
   `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV,NET,TUNING` and
   `NCCL_TOPO_DUMP_FILE=/tmp/topo.xml`.
2. **Verify `selectTransport` outcome (`src/transport.cc`):** NCCL tries
   `{p2p, shm, net, collNet}` in order and takes the **first** `canConnect`
   success. Confirm intra-node edges use `P2P` (or `NVLS` collectives) rather
   than silently falling back to `SHM` or `NET`, and inter-node edges use
   `NET/IB` (or target net plugin) with `GDRDMA` rather than `NET/Socket` (TCP).
3. **Inspect host and fabric state:** check `nvidia-smi topo -m`, `ibstat`,
   `rdma statistic`, `ethtool` (RoCE), and `ulimit -l` (memlock required for
   `ibv_reg_mr`/`ibv_create_qp`), plus `NCCL_IGNORE_CPU_AFFINITY` when debugging
   CPU/NUMA thread pinning.

## 2. Profile and diagnose transport and scaling bottlenecks

1. **Normalize with `busbw`, not `algbw` (`NVIDIA/nccl-tests` `doc/PERFORMANCE.md`):**
   - `algbw = S / t` varies with rank count `n` and does not represent link speed.
   - `busbw = algbw * factor`: `2*(n-1)/n` for **AllReduce**, `(n-1)/n` for
     **ReduceScatter / AllGather / AlltoAll**, and `1` for **Broadcast / Reduce**.
   - Separate **small-message latency** (`-b 8 -e 64K -f 2`, inspect `time (us)`) from
     **large-message bandwidth** (`-b 1M -e 1G -f 2`, inspect `busbw (GB/s)`);
     omitting `-f` falls back to the default `+1 MiB` additive step (`-b 8 -e 64K`
     alone only runs `8 B`).
2. **Diagnose silent fallbacks and topology blocks:**
   - **Silent SHM fallback:** happens when `p2pCanConnect` fails (ACS enabled,
     tight `NCCL_P2P_LEVEL`, or `NCCL_P2P_DISABLE=1`). Note that if NVLink GPUs
     report NVML P2P disabled, NCCL returns `ncclUnhandledCudaError` unless
     `NCCL_IGNORE_DISABLED_P2P=1`.
   - **Silent TCP (`NET/Socket`) fallback:** `NCCL_IB_DISABLE=1` forces IB init
     failure and falls back to TCP sockets rather than disabling networking.
   - **Missing GDR or PXN:** `ncclTopoCheckGdr` gates GDR at `NCCL_NET_GDR_LEVEL`
     (default `PATH_PXB`); `PXN` (Proxy over NVLink, default `NCCL_PXN_DISABLE=0`,
     `NCCL_P2P_PXN_LEVEL=2`) auto-disables on non-Linux or net plugin v4.
   - **NVLS errors:** `NCCL_NVLS_ENABLE=2` (auto) skips unsupported hardware but
     fails on resource-allocation failure (silent fallback was removed in 2.29 to
     prevent partial-rank hangs). `NCCL_NVLS_ENABLE=1` with multiple ranks per
     GPU returns `ncclInvalidUsage`. NVLS supports `SIMPLE` protocol only.
3. **Check `src/tuning/` cost-model regime:** NCCL picks the `(algo, proto)`
   minimizing `time = lat * latCount + nBytes / (1000 * bw)`. Small messages
   favor `Tree` + `LL`; large messages favor `Ring` (`bwIntra` single-node,
   `bwInter` multi-node) or `NVLS` (`SIMPLE` only; `NVLSTree` is AllReduce-only
   and disabled on single-node).

## 3. Configure and optimize (minimal, reversible overrides)

`docs/userguide/source/env.rst` discourages hardcoded production forcing:

1. **Pin IB HCAs safely:** `NCCL_IB_HCA` performs **prefix matching** by default
   (`mlx5_1` also matches `mlx5_10..19`). Use `=` for exact match
   (`NCCL_IB_HCA==mlx5_0:1,mlx5_1:1`) and `^=` to exclude.
2. **Match rail topology:** set `NCCL_CROSS_NIC=0` on rail-optimized fabrics,
   `1` on non-rail single-switch topologies, or keep `2` (auto).
3. **GDR / PXN / RoCE hygiene:** keep `NCCL_NET_GDR_LEVEL` using string levels
   (`LOC|PIX|PXB|PHB|SYS`; legacy integers cannot express `NVL`). Do **not** set
   `NCCL_IB_GID_INDEX` on NCCL 2.21+ (GID is selected dynamically). Tune
   `NCCL_IB_QPS_PER_CONNECTION` and `NCCL_IB_TC` only with matched fabric QoS.
4. **Algorithm/protocol guards:** avoid forcing `NCCL_PROTO=LL128` on
   unverified platforms (`env.rst` warns it can cause data corruption). Note
   NCCL 2.24+ removed implicit `ring` fallback on `NCCL_ALGO` and rejects
   contradictory `a+^a` rules with `ncclInvalidArgument`.

## 4. Verify

1. Sweep full message sizes with `nccl-tests` (`-b 8 -e 1G -f 2 -c 1`, default
   `-n 20 -w 1`; bare invocation only runs 32 MiB!). On NCCL >= 2.28 pass `-U`
   to print active algorithm/protocol; confirm `#wrong == 0`.
2. Isolate intra-node (`nvbandwidth`/`nvloom`) and raw NIC (`ib_write_bw`,
   `rping`) ceilings before blaming NCCL.
3. Confirm improvements on end-to-end multi-rank inference step time with
   matched model, precision, rank count, and fabric state.

## Refusal points

- Refuse bandwidth claims based on `algbw`, single-size (`32M`) runs, or
  single-node NVLink results extrapolated to multi-node IB/RoCE.
- Refuse transport tuning claims without `NCCL_DEBUG` `INIT,GRAPH,NET` logs
  proving `P2P`/`NVLS`/`NET/IB+GDR` (not silent `SHM` or `NET/Socket`).
- Refuse forcing `NCCL_PROTO=LL128` without verified platform support and `-c 1`
  correctness checks.
