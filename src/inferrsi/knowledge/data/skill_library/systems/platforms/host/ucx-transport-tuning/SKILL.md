---
name: ucx-transport-tuning
description: "Observe, diagnose, configure, and verify Unified Communication X (UCX) transports, devices, multi-rail rendezvous, RoCE/InfiniBand QoS, GPU memory/dmabuf zero-copy, and container prerequisites: UCX_NET_DEVICES, UCX_TLS (bootstrap UD and GPU transport rules), UCX_MAX_RNDV_RAILS, UCX_IB_AR_ENABLE, UCX_IB_SL, UCX_IB_TRAFFIC_CLASS, UCX_IB_GID_INDEX, UCX_MEMTYPE_CACHE, UCX_LOG_LEVEL/UCX_PROTO_INFO, and OpenMPI btl/uct conflict avoidance. Source-derived candidate guidance with empirical_validation not_run."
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
        "ucx",
        "ucp",
        "uct",
        "rdma",
        "roce",
        "infiniband",
        "multi-rail",
        "dmabuf",
        "gpu-direct"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/openucx/ucx",
          "commit": "4a6df22c6d4a228b9db06ac5b1905c89f7dce202",
          "paths": [
            "LICENSE",
            "docs/source/running.md",
            "docs/source/faq.md"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "UCX transport and device selection (UCX_NET_DEVICES, UCX_TLS, ud:aux bootstrap), multi-rail (UCX_MAX_RNDV_RAILS), adaptive routing (UCX_IB_AR_ENABLE), RoCE SL/DSCP/GID (UCX_IB_SL, UCX_IB_TRAFFIC_CLASS, UCX_IB_GID_INDEX), GPU API support levels and dmabuf/UCX_MEMTYPE_CACHE rules, introspection (UCX_LOG_LEVEL=info, UCX_PROTO_ENABLE=y, UCX_PROTO_INFO=y), OpenMPI btl/uct conflict, and Docker container flags directly inspected; no UCX benchmark executed."
        }
      ],
      "applicability": {
        "scope": "UCX (UCP/UCT) transport selection, multi-rail rendezvous, RoCE/IB QoS, GPU memory/dmabuf zero-copy, protocol introspection, and OpenMPI/container deployment.",
        "hardware": "Linux hosts with InfiniBand, RoCE, TCP, shared memory, and optional NVIDIA CUDA or AMD ROCm GPUs",
        "workload": "Distributed inference, KV-cache exchange, and HPC/MPI workloads using UCX as the underlying point-to-point transport",
        "prerequisites": [
          "Run ucx_info -d to enumerate available devices, transports, and GPU memory modules (cuda/rocm) before setting UCX_TLS or UCX_NET_DEVICES",
          "Inside Docker containers, first confirm the active transport (ucx_info -d and effective UCX_TLS) and grant only the minimum flags that transport needs: TCP-only needs no extra capabilities, host IPC, or RDMA devices; shared memory needs --cap-add CAP_SYS_PTRACE with --shm-size=\"8g\" (or --ipc host across containers); RDMA needs rdma-core/libibverbs/MLNX_OFED, /dev/infiniband/{rdma_cm,uverbsX}, and a raised ulimit -l (128MB recommended, higher for large working sets)",
          "Capture baseline protocol selection with UCX_LOG_LEVEL=info or UCX_PROTO_ENABLE=y UCX_PROTO_INFO=y before tuning rails or transports"
        ],
        "refusal_point": "Refuse to set UCX_TLS to RDMA-only (e.g. rc_mlx5) without including ud/ud_mlx5 bootstrap and cuda/rocm GPU transports when GPU buffers are used, enable OpenMPI btl/uct alongside pml/ucx (risks data corruption from OPAL/UCM malloc-hook conflict), or assume UCX RMA/atomic APIs have full GPU memory support.",
        "excluded_mechanisms": [
          "Low-level RDMA verbs MR registration, RoCEv2 switch PFC/ECN, and perftest tuning (covered by rdma-roce-ib-fabric-tuning)",
          "NCCL collective rings/trees, PXN, and NCCL_IB_* environment variables (covered by nccl-collective-transport)",
          "Engine-level prefill/decode KV orchestration (covered by pd-disaggregated-kv-transfer)",
          "UCX C API programming and UCP/UCT internal source-code scheduling (external to pinned UCX user/FAQ docs)"
        ]
      },
      "recommendations": [
        "Inspect active devices and protocols with ucx_info -d, UCX_LOG_LEVEL=info, and UCX_PROTO_ENABLE=y UCX_PROTO_INFO=y before overriding UCX_TLS or UCX_NET_DEVICES; remember that rc_verbs/rc_mlx5 require ud_verbs/ud_mlx5 for bootstrap (UCX_TLS=^ud still leaves ud:aux unless ^ud,ud:aux is specified) and GPU workloads must include cuda or rocm in explicit UCX_TLS lists.",
        "Tune multi-rail and RoCE/IB fabric controls explicitly: UCX defaults to 2 rails for large rendezvous messages (configurable up to 4 via UCX_MAX_RNDV_RAILS, or 1 for single closest NUMA device), enable adaptive routing with UCX_IB_AR_ENABLE=try (or yes to fail fast on unsupported fabrics), and set RoCE QoS/addressing via UCX_IB_SL, UCX_IB_TRAFFIC_CLASS (DSCP), and UCX_IB_GID_INDEX (from show_gids).",
        "Verify GPU memory and zero-copy prerequisites carefully: UCX Tag, Stream, and Active Messages APIs have full GPU support while RMA (ucp_put/get) and Atomics have partial support; zero-copy GPU RDMA requires a peer-memory driver or dmabuf (UCX >= 1.14.0, Linux >= 5.12, CUDA >= 11.7 with -m=kernel-open, uniform across GPUs), and GPU-pointer segfaults from memtype misdetection can be diagnosed with ucx_info -d | grep cuda and UCX_MEMTYPE_CACHE=n.",
        "Avoid known OpenMPI and container deployment traps: disable OpenMPI btl/uct (--enable-mca-no-build=btl-uct or -mca btl ^uct) to prevent OPAL/UCM malloc-hook data corruption, build UCX with ../contrib/configure-release for performance, and in Docker containers scope privileges to the actual transport confirmed via ucx_info -d (TCP-only requires no extra capabilities, host IPC, or RDMA devices; shared memory uses --cap-add CAP_SYS_PTRACE with --shm-size=8g or --ipc host across containers; RDMA uses /dev/infiniband/{rdma_cm,uverbsX} and a raised ulimit -l, with 128MB recommended and higher for large working sets)."
      ],
      "validation_plan": [
        "Run ucx_info -d and confirm expected NICs, transports, and cuda/rocm modules are loaded.",
        "Run a matched communication check with UCX_LOG_LEVEL=info and UCX_PROTO_ENABLE=y UCX_PROTO_INFO=y to verify the selected transport, rail count, and zero-copy rendezvous path.",
        "Verify OpenMPI runs exclude btl/uct (-mca pml ucx -mca btl ^uct) and Docker containers report sufficient memlock (ulimit -l) and shared memory."
      ],
      "provenance_readsets": [
        "references/ucx-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../rdma-roce-ib-fabric-tuning/SKILL.md",
        "../../cuda/nccl-collective-transport/SKILL.md",
        "../../../../playbooks/optimization/pd-disaggregated-kv-transfer/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no UCX, OpenMPI, or OSU bandwidth benchmark was executed.",
        "Exact default thresholds for eager vs rendezvous switching (UCX_RNDV_THRESH) and internal UCP protocol-v2 cost models are outside the inspected documentation files."
      ]
    }
---

# UCX Transport Selection and Tuning (`UCP` / `UCT`)

Use this candidate skill to observe, diagnose, configure, and verify Unified
Communication X (`UCX`) transports, multi-rail rendezvous, RoCE/InfiniBand QoS,
GPU memory/dmabuf zero-copy, and OpenMPI/container deployment. Contracts are
**source-derived** from `openucx/ucx`
(`4a6df22c6d4a228b9db06ac5b1905c89f7dce202`, BSD-3-Clause);
`empirical_validation` is **not_run**.

See [UCX transport and GPU contracts](references/ucx-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
environment variables, API support levels, and caveats.

## 1. Introspect before overriding (`faq.md:174-242, 405-425`)

1. **Enumerate devices and transports:** run `ucx_info -d` to list available
   devices, transports, and GPU memory support (`ucx_info -d | grep cuda` or
   `grep rocm`).
2. **Inspect active protocol selection:**
   - Set `UCX_LOG_LEVEL=info` to log selected endpoint transports (`ep_cfg[...]`).
   - Set `UCX_PROTO_ENABLE=y` and `UCX_PROTO_INFO=y` to print detailed
     protocol-v2 selection tables.
3. **Safe `UCX_TLS` and `UCX_NET_DEVICES` overrides:**
   - `UCX_NET_DEVICES=mlx5_2:1` (RDMA port) or `eth2` (TCP) restricts devices.
   - `UCX_TLS` accepts allow-lists or `^` deny-lists (`rc`, `dc`, `ud`, `sm`/`shm`,
     `tcp`, `self`, `cuda`, `rocm`).
   - **Bootstrap trap:** `rc_verbs`/`rc_mlx5` require `ud_verbs`/`ud_mlx5` for
     bootstrap. `UCX_TLS=^ud` still keeps UD for bootstrap; only
     `UCX_TLS=^ud,ud:aux` disables UD completely.
   - **GPU trap:** explicit `UCX_TLS` lists for GPU applications **must**
     include `cuda` (or `rocm`), e.g. `UCX_TLS=rc,cuda`, or GPU pointers will
     not be recognized.

## 2. Multi-rail, adaptive routing, and RoCE QoS (`faq.md:245-309`)

- **Multi-rail:** UCX defaults to the **2** best network devices and splits
  large rendezvous messages proportionally to link speed. Tune with
  `UCX_MAX_RNDV_RAILS=<1..4>` (`1` selects the single closest NUMA device; up
  to `4` supported), or pin a single device with `UCX_NET_DEVICES=<dev>`.
- **Adaptive routing:** `UCX_IB_AR_ENABLE=yes` enables IB/RoCE adaptive routing
  and errors if unsupported; `UCX_IB_AR_ENABLE=try` silently ignores lack of
  support.
- **RoCE addressing and QoS:** set `UCX_IB_SL=<sl>`,
  `UCX_IB_TRAFFIC_CLASS=<num>` (DSCP), and `UCX_IB_GID_INDEX=<num>` (inspect
  available GID indexes with `show_gids`).

## 3. GPU memory, `dmabuf`, and segfault triage (`faq.md:315-399`)

- **API support boundaries:** Tag (`ucp_tag_*`), Stream (`ucp_stream_*`), and
  Active Messages (`ucp_am_*`) have **full** GPU memory support; RMA
  (`ucp_put_*`/`ucp_get_*`) and Atomics (`ucp_atomic_*`) have **partial**
  support.
- **Zero-copy GPU RDMA (`dmabuf`):** requires a peer-memory driver or `dmabuf`
  (**UCX >= 1.14.0**, **Linux kernel >= 5.12**, **CUDA >= 11.7** installed with
  `-m=kernel-open`; UCX assumes uniform `dmabuf` support across all GPUs).
  Cross-NUMA NIC-to-GPU zero-copy can be inefficient.
- **GPU pointer segfaults:** usually indicate UCX failed to detect a GPU
  pointer (missing `cuda`/`rocm` module or stale memtype cache). Check
  `ucx_info -d | grep cuda` and test disabling the cache with
  `UCX_MEMTYPE_CACHE=n`.

## 4. OpenMPI and Docker container rules (`running.md:43, 105-115, 159-174`)

- **Release build (`running.md:43`):** configure UCX with
  `../contrib/configure-release` rather than plain `../configure` to strip
  debugging/profiling overhead.
- **OpenMPI `btl/uct` data-corruption hazard (`running.md:105-115`):** disable
  `btl/uct` either at build time (`--enable-mca-no-build=btl-uct`) or runtime
  (`-mca pml ucx -mca btl ^uct`) to avoid OPAL/UCM `malloc` hook conflicts;
  optionally disable unused BTLs (`--mca btl ^vader,tcp,openib,uct`) to reduce
  progress overhead.
- **Docker containers (`running.md:159-174`) — scope privileges to the active
  transport (`ucx_info -d`, effective `UCX_TLS`):**
  - **TCP-only:** requires no extra Linux capability, no `--ipc host`, and no
    RDMA device passthrough.
  - **Intra-container shared memory (`running.md:165`):**
    `--cap-add CAP_SYS_PTRACE --shm-size="8g"` (8 GB recommended).
  - **Inter-container shared memory (`running.md:167`):**
    `--cap-add CAP_SYS_PTRACE --ipc host`.
  - **RDMA (`running.md:169-174`):** install `rdma-core`/`libibverbs`/`MLNX_OFED`,
    expose `--device=/dev/infiniband/rdma_cm --device=/dev/infiniband/uverbsX`,
    and set `ulimit -l` high enough for transport resources and send/receive
    buffers (`128MB` is recommended; higher may be needed for large working
    sets).

## 5. Refusal points

- Refuse to set explicit `UCX_TLS` for GPU workloads without including `cuda`
  or `rocm`, or to restrict to `rc_mlx5`/`rc_verbs` without bootstrap UD.
- Refuse to run OpenMPI `pml/ucx` with `btl/uct` enabled.
- Refuse to assume `ucp_put`/`ucp_get` or `ucp_atomic` have full GPU memory
  support.
- Refuse to expect `dmabuf` GPU zero-copy without UCX >= 1.14.0, Linux >= 5.12,
  and CUDA >= 11.7 with `-m=kernel-open`.
