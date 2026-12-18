# Linux v6.12 Scheduler, IRQ Isolation, and DVFS Contracts

Verified directly against `torvalds/linux` `v6.12`
(`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0),
`util-linux/util-linux` (`a9ddc8be6bb4a4da6c5fa47d717526c3cdf3c9fa`, GPL-2.0),
and `Irqbalance/irqbalance` (`eba3d627fc332c3902ebf937cc6a32939f3b42b2`,
GPL-2.0) on 2026-12-18. Empirical validation is `not_run`.

## 1. Core isolation contracts (`torvalds/linux` @ `adc21867`)

| Control | Verified v6.12 Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `cpuset.cpus.partition=isolated` | Creates an exclusive cgroup v2 partition root without scheduler load balancing and excluded from unbound workqueues; reversible at runtime (`member`/`root`/`isolated`). | Parent owns flag (not delegatable); degrades to `isolated invalid (<reason>)` behaving like `member` if exclusive CPUs become empty or invalid; threads inside must be pinned individually. | `Documentation/admin-guide/cgroup-v2.rst:2442-2530` |
| `isolcpus=[flags,]<cpus>` | Default flag `domain` removes CPUs from SMP balancing; `nohz` disables single-task ticks; `managed_irq` steers mixed-mask managed interrupts to housekeeping CPUs. | Marked deprecated in favor of cpusets; `domain` isolation is irreversible until reboot; `nohz` offloads a residual 1 Hz tick to workqueues whose default `/sys/devices/virtual/workqueue/cpumask` spans all CPUs; `managed_irq` cannot override queues whose mask contains only isolated CPUs. | `Documentation/admin-guide/kernel-parameters.txt:2419-2478` |
| `nohz_full=<cpus>` | Under `CONFIG_NO_HZ_FULL=y`, stops scheduling-clock ticks on idle or single-runnable-task CPUs and automatically enables `rcu_nocbs=` for those CPUs. | Boot CPU is always kept outside range for timekeeping (requires >=2 CPUs); implies `CONFIG_NO_HZ_IDLE` overhead, heavier user/kernel transitions, defeated by POSIX CPU timers, and may prevent `perf` event round-robining. | `Documentation/admin-guide/kernel-parameters.txt:3963-3975`; `Documentation/timers/no_hz.rst:112-186` |
| `rcu_nocb_poll` | Makes `rcuoN` kthreads poll for offloaded RCU callbacks instead of requiring explicit wakeup from isolated CPUs. | Improves real-time isolation at the cost of extra housekeeping CPU / energy overhead. | `Documentation/admin-guide/kernel-parameters.txt:4994-5002` |

## 2. Scheduler and I/O priority contracts (`util-linux` @ `a9ddc8be`, `linux` @ `adc21867`)

| Control | Verified Semantics | Caveats / Limits | Source |
| --- | --- | --- | --- |
| `chrt` policies (`-o`, `-f`, `-r`, `-b`, `-i`, `-d`, `-e`) | Sets/queries `SCHED_OTHER`, `SCHED_FIFO`, `SCHED_RR` (default when no policy option given), `SCHED_BATCH`, `SCHED_IDLE`, `SCHED_DEADLINE` (`runtime <= deadline <= period`, min period 100 us), `SCHED_EXT` (Linux >=6.12). Supports `-R` (`SCHED_RESET_ON_FORK`), `-a` (`--all-tasks`), `-U`/`-X` (util-clamp 0..1024), `-O` (`SCHED_FLAG_DL_OVERRUN` -> `SIGXCPU`). | Changing attributes requires `CAP_SYS_NICE` (reading does not). Custom slice length `-T` for `SCHED_OTHER`/`SCHED_BATCH` requires Linux >=6.12. | `schedutils/chrt.1.adoc:45-164` |
| `sched_rt_period_us` / `sched_rt_runtime_us` | Global RT bandwidth defaults to `1000000` us (1 s) period and `950000` us (0.95 s) runtime, reserving 5% CPU for non-RT `SCHED_OTHER` tasks. Range: `s32` microseconds (`period >= 1`, `runtime` in `-1..period`). | Setting `sched_rt_runtime_us=-1` disables RT throttling (runaway RT tasks can lock up the host); overly small values destabilize `migration`/`kstopmachine` threads; new RT cgroups default to runtime `0`. | `Documentation/scheduler/sched-rt-group.rst:24-32, 87-119` |
| `ionice` (`-c 0\|1\|2\|3`, `-n 0..7`) | Sets/queries I/O scheduling class: `1` realtime (root only, levels 0–7, can starve other tasks), `2` best-effort (default, levels 0–7, default 4, lower is higher priority), `3` idle (unprivileged since Linux 2.6.25, no `-n` level). | Documented for I/O schedulers supporting `ioprio` (historically CFQ); ineffective under multi-queue `none` scheduler. | `schedutils/ionice.1.adoc:22-71` |

## 3. IRQ affinity and `irqbalance` contracts (`linux` @ `adc21867`, `irqbalance` @ `eba3d627`)

- **Procfs controls (`Documentation/core-api/irq/irq-affinity.rst`):**
  `/proc/irq/<IRQ>/smp_affinity_list` (preferred over hex `smp_affinity`
  bitmasks on large CPU counts) limits permitted CPUs for unmanaged IRQs;
  `/proc/irq/default_smp_affinity` (default `0xffffffff`) sets the mask for
  newly activated IRQs. Turning off all CPUs is disallowed; controllers without
  affinity support leave the value unchanged.
- **Boot-time default (`kernel-parameters.txt:2382-2383`):** `irqaffinity=<cpu-list>`
  sets the default IRQ affinity mask at boot.
- **`irqbalance` banned CPU resolution (`irqbalance.1:167-188`, `cputree.c:111-165`):**
  1. `IRQBALANCE_BANNED_CPUS` (hex mask) is deprecated and logs a warning to
     switch to `IRQBALANCE_BANNED_CPULIST`.
  2. When `IRQBALANCE_BANNED_CPULIST` is **unset**, `setup_banned_cpus()` reads
     `/sys/devices/system/cpu/isolated` and `/sys/devices/system/cpu/nohz_full`
     and ORs them into `banned_cpus`.
  3. When `IRQBALANCE_BANNED_CPULIST=` is set to an **empty string**, `env` is
     non-NULL and returns early with an empty banned mask, permitting IRQ
     placement on isolated CPUs.
  4. Use `--banirq=<n>` or `--banmod=<mod>` to exempt specific IRQs/drivers so
     manual `/proc/irq/*` pinning persists.

## 4. CPUFreq, P-state drivers, CPUIdle, and PM QoS (`linux` @ `adc21867`)

| Subsystem / Path | Verified v6.12 Semantics | Source |
| --- | --- | --- |
| `/sys/devices/system/cpu/cpufreq/policy*/{scaling_driver,scaling_governor,scaling_min_freq,scaling_max_freq}` | `performance` requests highest frequency within `scaling_max_freq`; `powersave` requests lowest within `scaling_min_freq`; `schedutil` tracks scheduler CPU utilization. Global `/sys/devices/system/cpu/cpufreq/boost` toggles boost (preferred over deprecated per-policy `cpb`). | `Documentation/admin-guide/pm/cpufreq.rst:51-83, 301-392, 623-703` |
| `intel_pstate` (`active` vs `passive`) | `active` (`scaling_driver=intel_pstate`) exposes internal `performance`/`powersave` algorithms (with HWP hardware control); `passive` (`scaling_driver=intel_cpufreq`) delegates to generic CPUFreq governors. Global `max_perf_pct`/`min_perf_pct` (absent under `intel_pstate=per_cpu_perf_limits`) intersect with per-policy limits; `no_turbo=1` caps `scaling_max_freq` at `base_frequency`. Hyper-threading siblings or shared P-state domains can raise effective frequency above one CPU's policy cap. | `Documentation/admin-guide/pm/intel_pstate.rst:57-225, 387-545` |
| `amd_pstate` (`active` / `guided` / `passive`) | Controlled by boot parameter `amd_pstate={active,guided,passive}` and reported in `amd_pstate/status`; exposes `energy_performance_preference` and per-CPU `/sys/devices/system/cpu/cpuX/cpufreq/boost` (`0`/`1`). | `Documentation/admin-guide/pm/amd-pstate.rst:281-312, 335-448` |
| `/sys/devices/system/cpu/cpu*/cpuidle/state*/{name,latency,residency,disable,usage,time}` | Reports exit `latency` (us), target `residency` (us), `disable` state, entry `usage` count, and cumulative `time` (us). Hardware threads on an SMT core only enter shared core/package C-states when all sibling threads request idle. | `Documentation/admin-guide/pm/cpuidle.rst:33-72, 430-458` |
| `/dev/cpu_dma_latency` & `power/pm_qos_resume_latency_us` | Opening `/dev/cpu_dma_latency` and writing an `s32` (or 10-char hex e.g. `"0x12345678"`) registers a CPU latency QoS constraint for **only as long as the file descriptor stays open**; closing the fd removes the request. Per-device sysfs `pm_qos_resume_latency_us` persists without holding an fd. | `Documentation/power/pm_qos_interface.rst:63-85, 146-155` |
