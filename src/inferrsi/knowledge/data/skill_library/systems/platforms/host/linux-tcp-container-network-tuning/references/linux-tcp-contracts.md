# Linux TCP and RSS Contracts

Source-derived contracts from `torvalds/linux@c912c0c963de8cfd561de2f7711a06eb3a623f6c`
(GPL-2.0). `empirical_validation: not_run`.

## 1. TCP/IP sysctls (`Documentation/networking/ip-sysctl.rst`)

| Sysctl | Pinned Contract | Line Reference |
| --- | --- | --- |
| `somaxconn` | Limit of `listen()` backlog; defaults to `4096` (was `128` before Linux 5.4); pair with `tcp_max_syn_backlog`. | `ip-sysctl.rst:351-354` |
| `tcp_abort_on_overflow` | Default `FALSE` (`0`); enabling resets clients on burst overflow and can harm clients. | `ip-sysctl.rst:356-362` |
| `tcp_congestion_control` | `reno` always available; passive connections inherit listener choice (`TCP_CONGESTION`). | `ip-sysctl.rst:430-438` |
| `tcp_early_retrans` | Tail loss probe (TLP) converts tail-loss RTOs to fast recovery; requires RACK. | `ip-sysctl.rst:450-453` |
| `tcp_rmem` | `min=4K`, `default=131072` (overrides `rmem_default`), `max=131072..32MB`; `SO_RCVBUF` disables autotuning and ignores `max`. | `ip-sysctl.rst:858-877` |
| `tcp_slow_start_after_idle` | Default `1` (RFC2861 cwnd timeout after RTO idle); set `0` to preserve cwnd across idle gaps. | `ip-sysctl.rst:932-943` |
| `tcp_fastopen` | Bitmap: `0x1` client (default on), `0x2` server (default off); `0x400` enables all listeners only when `0x2` is also set. | `ip-sysctl.rst:1019-1038` |
| `tcp_tw_reuse` | `0` disable, `1` global, `2` loopback only (default `2`); do not change without protocol review. | `ip-sysctl.rst:1170-1181` |
| `tcp_wmem` | `min=4K`, `default=16K` (overrides `wmem_default`), `max=64K..4MB` (does not override `wmem_max`); `SO_SNDBUF` disables autotuning. | `ip-sysctl.rst:1224-1243` |

## 2. Receive Side Scaling (`Documentation/networking/scaling.rst`)

| Mechanism | Pinned Contract | Line Reference |
| --- | --- | --- |
| RSS flow steering | 4-tuple hash (IP + TCP ports, usually Toeplitz) indexes an indirection table to map flows to separate RX queues and CPUs; balances non-power-of-two queue counts. | `scaling.rst:24-47` |
