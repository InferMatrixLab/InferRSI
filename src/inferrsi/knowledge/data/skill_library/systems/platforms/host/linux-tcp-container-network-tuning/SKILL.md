---
name: linux-tcp-container-network-tuning
description: "Configure, diagnose, and verify Linux TCP socket buffer autotuning (tcp_rmem/tcp_wmem), congestion control, listen backlog (somaxconn), TIME-WAIT reuse, TCP Fast Open, and NIC Receive Side Scaling (RSS) for inference serving and container networking. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "GPL-2.0",
      "tags": [
        "linux-tcp",
        "sysctl",
        "tcp-rmem",
        "tcp-wmem",
        "somaxconn",
        "rss",
        "network-tuning",
        "container-networking"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "c912c0c963de8cfd561de2f7711a06eb3a623f6c",
          "paths": [
            "COPYING",
            "Documentation/networking/ip-sysctl.rst",
            "Documentation/networking/scaling.rst"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux kernel ip-sysctl.rst (somaxconn, tcp_abort_on_overflow, tcp_congestion_control, tcp_rmem, tcp_wmem, tcp_slow_start_after_idle, tcp_fastopen, tcp_tw_reuse) and scaling.rst (RSS multi-queue indirection table) directly inspected; no network benchmark executed."
        }
      ],
      "applicability": {
        "scope": "Linux TCP/IP sysctl tuning (socket buffers, listen backlogs, congestion control, TIME-WAIT reuse, TFO) and NIC Receive Side Scaling (RSS) for serving gateways, RPC, and containerized inference.",
        "hardware": "Linux hosts and containers with multi-queue NICs",
        "workload": "High-concurrency HTTP/gRPC/TCP inference serving, disaggregated RPC, or container-to-container tensor/control traffic",
        "prerequisites": [
          "Record current sysctl values (net.core.somaxconn, net.ipv4.tcp_rmem, net.ipv4.tcp_wmem, net.ipv4.tcp_congestion_control, net.ipv4.tcp_slow_start_after_idle, net.ipv4.tcp_tw_reuse) before tuning",
          "Check whether the application calls setsockopt(SO_RCVBUF/SO_SNDBUF), which disables kernel TCP buffer autotuning",
          "Verify NIC RX queue count and RSS indirection table distribution before adding software steering"
        ],
        "refusal_point": "Refuse to set SO_RCVBUF/SO_SNDBUF on sockets while expecting tcp_rmem/tcp_wmem autotuning to remain active, enable tcp_abort_on_overflow=1 as a default fix for listen bursts, or flip tcp_tw_reuse=1 globally without checking NAT/protocol safety.",
        "excluded_mechanisms": [
          "RDMA/RoCE/InfiniBand PFC, ECN, GID, and perftest tuning (covered by rdma-roce-ib-fabric-tuning)",
          "UCX transport selection, multi-rail, and OpenMPI btl/uct rules (covered by ucx-transport-tuning)",
          "Linux CPU scheduler, IRQ affinity, and DVFS tuning (covered by linux-scheduler-irq-dvfs-tuning)"
        ]
      },
      "recommendations": [
        "Preserve kernel TCP buffer autotuning by sizing net.ipv4.tcp_rmem and net.ipv4.tcp_wmem (noting tcp_wmem max does not override net.core.wmem_max) and avoiding explicit setsockopt(SO_RCVBUF/SO_SNDBUF), which disables autotuning and causes the kernel to ignore tcp_rmem/tcp_wmem max (ip-sysctl.rst:858-877, 1224-1243).",
        "Keep tcp_abort_on_overflow=0 (default) so bursty listen-queue overflows recover instead of resetting clients, and tune net.core.somaxconn (default 4096 since Linux 5.4) together with tcp_max_syn_backlog and application accept loops (ip-sysctl.rst:351-362).",
        "Disable tcp_slow_start_after_idle (set to 0) for bursty persistent inference RPC connections so the congestion window does not decay after an RTO idle period, and keep tcp_tw_reuse at its safe default 2 (loopback only) unless protocol safety is verified for global reuse (ip-sysctl.rst:932-943, 1170-1181).",
        "Use hardware Receive Side Scaling (RSS) 4-tuple hashing and indirection tables to spread RX flows evenly across NIC queues and CPUs (including non-power-of-two queue counts) before introducing software steering (scaling.rst:24-47)."
      ],
      "validation_plan": [
        "Inspect sysctl net.core.somaxconn, net.ipv4.tcp_rmem, net.ipv4.tcp_wmem, net.ipv4.tcp_slow_start_after_idle, and net.ipv4.tcp_congestion_control inside the target network namespace.",
        "Under the target connection burst, measure before/after deltas of TcpExtListenOverflows and TcpExtListenDrops in the target netns together with client connect/reset outcomes to verify absence of accept-queue overflow; use ss -ti only for established-flow state (congestion control, cwnd, rcv_space) and do not infer absence of listen overflow from it.",
        "Verify RSS RX queue distribution across CPUs via ethtool -x and per-queue counters under concurrent connections."
      ],
      "provenance_readsets": [
        "references/linux-tcp-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../rdma-roce-ib-fabric-tuning/SKILL.md",
        "../ucx-transport-tuning/SKILL.md",
        "../linux-scheduler-irq-dvfs-tuning/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no iperf3, netperf, or container CNI benchmark was executed.",
        "Container CNI datapath specifics (Cilium eBPF, Calico BGP, Flannel VXLAN) are external to the pinned Linux kernel documentation."
      ]
    }
---

# Linux TCP and Container Network Tuning

Use this candidate skill to configure, diagnose, and verify Linux TCP sysctls
(`tcp_rmem`, `tcp_wmem`, `somaxconn`, `tcp_congestion_control`,
`tcp_slow_start_after_idle`, `tcp_fastopen`, `tcp_tw_reuse`) and NIC Receive
Side Scaling (RSS). Contracts are **source-derived** from `torvalds/linux`
(`c912c0c963de8cfd561de2f7711a06eb3a623f6c`, GPL-2.0); `empirical_validation`
is **not_run**.

See [Linux TCP and RSS contracts](references/linux-tcp-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
sysctl defaults, line citations, and caveats.

## 1. Socket buffer autotuning (`ip-sysctl.rst:858-877, 1224-1243`)

- **`tcp_rmem` (`min default max`):** defaults `4K`, `131072` (overrides
  `net.core.rmem_default`), and `131072..32MB` depending on RAM. Values cannot
  be below `4096`.
- **`tcp_wmem` (`min default max`):** defaults `4K`, `16K` (overrides
  `net.core.wmem_default`), and `64K..4MB`. `tcp_wmem` max **does not
  override** `net.core.wmem_max`.
- **Autotuning trap:** calling `setsockopt()` with `SO_RCVBUF` or `SO_SNDBUF`
  disables kernel autotuning for that socket and causes `tcp_rmem` / `tcp_wmem`
  max to be ignored.

## 2. Listen backlog, congestion control, and connection reuse (`ip-sysctl.rst`)

- **`somaxconn` (`L351-354`) & `tcp_abort_on_overflow` (`L356-362`):**
  `somaxconn` defaults to `4096` (was `128` before Linux 5.4); pair with
  `tcp_max_syn_backlog`. Keep `tcp_abort_on_overflow=0` (default) so bursty
  overflows recover rather than resetting clients.
- **`tcp_congestion_control` (`L430-438`) & `tcp_slow_start_after_idle` (`L932-943`):**
  `reno` is always available; passive connections inherit the listener's
  congestion control (`TCP_CONGESTION`). Setting `tcp_slow_start_after_idle=0`
  prevents RFC2861 congestion-window decay after an RTO idle period on
  persistent RPC connections.
- **`tcp_fastopen` (`L1019-1038`) & `tcp_tw_reuse` (`L1170-1181`):** TFO bitmap
  enables client (`0x1`, default on) and server (`0x2`, default off); `0x400`
  enables TFO for all listeners only when server support (`0x2`) is also
  enabled. `tcp_tw_reuse` defaults to `2` (loopback only); do not
  set `1` (global) without verifying protocol/NAT safety.

## 3. NIC Receive Side Scaling (`scaling.rst:24-47`)

- RSS hashes packet headers (typically a 4-tuple Toeplitz hash over IP
  addresses and TCP ports) and indexes an indirection table to steer flows to
  separate RX queues and CPUs.
- The indirection table evens out traffic distribution even when the NIC queue
  count is not a power of two.

## 4. Refusal points

- Refuse to call `setsockopt(SO_RCVBUF/SO_SNDBUF)` while expecting kernel
  `tcp_rmem`/`tcp_wmem` autotuning to remain active.
- Refuse to enable `tcp_abort_on_overflow=1` by default for bursty serving
  endpoints.
- Refuse to set `tcp_tw_reuse=1` globally without verifying protocol safety.
