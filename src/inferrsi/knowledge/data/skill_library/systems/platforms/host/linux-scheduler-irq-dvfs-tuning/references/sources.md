# Source Qualification and Readset Boundaries (`linux-scheduler-irq-dvfs-tuning`)

All technical claims in `linux-scheduler-irq-dvfs-tuning` were verified directly
via GitHub API against the three pinned upstream commits below on 2026-12-18.
No host scheduler, IRQ affinity, CPUFreq, or CPUIdle benchmark was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`torvalds/linux`** (`https://github.com/torvalds/linux`)
   - **Commit:** `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, 2024-11-17)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`,
     `Documentation/admin-guide/kernel-parameters.txt`,
     `Documentation/timers/no_hz.rst`,
     `Documentation/scheduler/sched-rt-group.rst`,
     `Documentation/core-api/irq/irq-affinity.rst`,
     `kernel/irq/proc.c`,
     `Documentation/admin-guide/pm/cpufreq.rst`,
     `Documentation/admin-guide/pm/intel_pstate.rst`,
     `Documentation/admin-guide/pm/amd-pstate.rst`,
     `Documentation/admin-guide/pm/cpuidle.rst`,
     `Documentation/power/pm_qos_interface.rst`,
     `Documentation/admin-guide/cgroup-v2.rst`.
2. **`util-linux/util-linux`** (`https://github.com/util-linux/util-linux`)
   - **Commit:** `a9ddc8be6bb4a4da6c5fa47d717526c3cdf3c9fa` (2026-12-15)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `schedutils/chrt.1.adoc`,
     `schedutils/ionice.1.adoc`.
3. **`Irqbalance/irqbalance`** (`https://github.com/Irqbalance/irqbalance`)
   - **Commit:** `eba3d627fc332c3902ebf937cc6a32939f3b42b2` (2026-09-29)
   - **License:** GPL-2.0 (`COPYING`)
   - **Inspected paths:** `COPYING`, `irqbalance.1`, `cputree.c`.

## Overlap and external boundaries

1. **Overlap boundaries:** `os-process-placement` owns NUMA pinning, thread
   environment variables, and container flags/ulimits; `cgroup-resource-controls`
   owns cgroup v2 CPU/memory/IO quotas and PSI triage. This skill
   owns core/IRQ isolation (`isolcpus`, `nohz_full`, `cpuset.cpus.partition=isolated`,
   `smp_affinity_list`, `irqbalance`), RT/IO priorities (`chrt`, `ionice`,
   `sched_rt_runtime_us`), and CPU DVFS/C-state latency controls.
2. **External boundaries:** BIOS/UEFI firmware C-state locks, CPU thermal
   throttling behavior, and GPU/NPU device clock locking are outside these
   pinned repositories.
