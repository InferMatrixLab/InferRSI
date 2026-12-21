---
name: linux-scheduler-irq-dvfs-tuning
description: "Configure, optimize, and verify Linux CPU core/IRQ isolation, real-time and I/O scheduling priorities, and CPU DVFS/C-state latency controls for inference servers: cgroup v2 isolated cpuset partitions vs isolcpus/nohz_full/rcu_nocbs, SCHED_FIFO/SCHED_RR and sched_rt_runtime_us starvation guards (chrt), ionice classes, SMP IRQ affinity and irqbalance IRQBALANCE_BANNED_CPULIST, cpufreq/intel_pstate/amd-pstate governors and boost, and cpuidle /dev/cpu_dma_latency PM QoS. Source-derived candidate guidance with empirical_validation not_run."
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
        "os",
        "linux",
        "scheduler",
        "isolcpus",
        "nohz-full",
        "rt-priority",
        "chrt",
        "ionice",
        "irq-affinity",
        "irqbalance",
        "dvfs",
        "cpufreq",
        "cpuidle",
        "pm-qos"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "COPYING",
            "Documentation/admin-guide/kernel-parameters.txt",
            "Documentation/timers/no_hz.rst",
            "Documentation/scheduler/sched-rt-group.rst",
            "Documentation/core-api/irq/irq-affinity.rst",
            "kernel/irq/proc.c",
            "Documentation/admin-guide/pm/cpufreq.rst",
            "Documentation/admin-guide/pm/intel_pstate.rst",
            "Documentation/admin-guide/pm/amd-pstate.rst",
            "Documentation/admin-guide/pm/cpuidle.rst",
            "Documentation/power/pm_qos_interface.rst",
            "Documentation/admin-guide/cgroup-v2.rst"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 kernel documentation and kernel/irq/proc.c (default_affinity_write) for isolcpus/nohz_full/rcu_nocbs/irqaffinity boot parameters, cgroup v2 cpuset.cpus.partition=isolated, sched_rt_period_us/sched_rt_runtime_us throttling, SMP IRQ affinity sysfs/procfs, cpufreq/intel_pstate/amd-pstate scaling controls, cpuidle state controls, and /dev/cpu_dma_latency PM QoS directly inspected; no host kernel tuning or benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/util-linux/util-linux",
          "commit": "a9ddc8be6bb4a4da6c5fa47d717526c3cdf3c9fa",
          "paths": [
            "COPYING",
            "schedutils/chrt.1.adoc",
            "schedutils/ionice.1.adoc"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "util-linux chrt(1) scheduling policies (SCHED_OTHER, SCHED_FIFO, SCHED_RR, SCHED_BATCH, SCHED_IDLE, SCHED_DEADLINE, SCHED_EXT, SCHED_RESET_ON_FORK, util-clamp) and ionice(1) I/O classes (idle, best-effort, realtime) directly inspected; no process priority benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/Irqbalance/irqbalance",
          "commit": "eba3d627fc332c3902ebf937cc6a32939f3b42b2",
          "paths": [
            "COPYING",
            "irqbalance.1",
            "cputree.c"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "irqbalance manual and cputree.c setup_banned_cpus() implementation covering IRQBALANCE_BANNED_CPULIST, deprecated IRQBALANCE_BANNED_CPUS, and automatic banning of /sys/devices/system/cpu/{isolated,nohz_full} directly inspected; no daemon change executed."
        }
      ],
      "applicability": {
        "scope": "Linux host CPU/IRQ isolation, RT/IO scheduling priority controls, and CPU DVFS/C-state wake-latency tuning for latency-sensitive inference serving and background I/O isolation.",
        "hardware": "Dedicated or operator-authorized Linux GPU/NPU inference and training hosts",
        "workload": "Latency-sensitive decode/control loops, collective/RDMA proxy threads, and concurrent background checkpoint/offload workers",
        "prerequisites": [
          "Operator approval and rollback plan before changing kernel boot parameters, RT priorities, IRQ affinity, or power states",
          "CAP_SYS_NICE for chrt/RT scheduling and root/sysfs write permissions for IRQ, cpufreq, cpuidle, or /dev/cpu_dma_latency changes",
          "Baseline tail-latency and host scheduler/IRQ observation"
        ],
        "refusal_point": "Refuse to disable RT throttling (sched_rt_runtime_us=-1), bind all CPUs into nohz_full/isolcpus, apply unmanaged SCHED_FIFO without housekeeping cores, or modify host boot/power controls on shared or multi-tenant machines without explicit operator authorization and rollback.",
        "excluded_mechanisms": [
          "NUMA process pinning, thread-count env vars, and container ulimits (covered by os-process-placement)",
          "cgroup v2 CPU/memory/IO quotas and PSI diagnosis (covered by cgroup-resource-controls)",
          "perf/bpftrace host observation workflows (covered by dedicated host profiling skills)",
          "GPU/NPU device clock locking or power capping (external to Linux CPUFreq/CPUIdle pins)"
        ]
      },
      "recommendations": [
        "Prefer dynamic cgroup v2 cpuset.cpus.partition=isolated over deprecated boot-time isolcpus=domain whenever workload layouts change; if boot-time isolcpus=nohz or nohz_full= is used, reserve housekeeping CPUs (boot CPU stays outside nohz_full) and steer /sys/devices/virtual/workqueue/cpumask off isolated cores.",
        "Protect interactive inference/proxy threads conservatively with chrt (-r/-f plus --reset-on-fork) only after verifying housekeeping capacity, and keep default sched_rt_period_us=1000000 / sched_rt_runtime_us=950000 (5% non-RT recovery headroom) unless an audited single-tenant RT budget requires changing it; use ionice -c 3 (idle) or low best-effort (-c 2 -n 7) only on block-scheduler paths that enforce I/O priorities.",
        "Separate hardware IRQs from isolated worker cores via /proc/irq/<IRQ>/smp_affinity_list (CPU list) and /proc/irq/default_smp_affinity (hex bitmap), and configure irqbalance with IRQBALANCE_BANNED_CPULIST after unsetting any legacy non-empty IRQBALANCE_BANNED_CPUS (which takes precedence and returns early before checking IRQBALANCE_BANNED_CPULIST or /sys/devices/system/cpu/{isolated,nohz_full}); never set an empty IRQBALANCE_BANNED_CPULIST= which clears the banned mask; remember managed_irq affinity is kernel-owned and cannot be written via /proc/irq/*.",
        "Eliminate CPU frequency ramp and deep C-state wake jitter by verifying scaling_driver (intel_pstate active vs passive, amd_pstate active/guided/passive), setting scaling_governor=performance or matching EPP/boost limits, and clamping deep C-state latency via per-CPU pm_qos_resume_latency_us or an open /dev/cpu_dma_latency file descriptor (closing the fd immediately removes the QoS request)."
      ],
      "validation_plan": [
        "Record baseline /proc/cmdline, /sys/devices/system/cpu/{isolated,nohz_full}, /proc/sys/kernel/sched_rt_{period,runtime}_us, /proc/interrupts, scaling_driver/scaling_governor/boost, and cpuidle state usage/time before any change.",
        "After isolation or IRQ changes, verify effective /sys/fs/cgroup/.../cpuset.cpus.partition (must read 'isolated', not 'isolated invalid (...)'), confirm /proc/interrupts counts stop advancing on isolated CPUs during load, and verify irqbalance honors banned CPUs.",
        "After DVFS/C-state changes, confirm stable scaling_cur_freq and reduced deep-state cpuidle usage/time under matched before/after latency windows, and verify rollback restores original values."
      ],
      "provenance_readsets": [
        "references/scheduler-irq-dvfs-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../os-process-placement/SKILL.md",
        "../cgroup-resource-controls/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no host scheduler, IRQ affinity, cpufreq, or cpuidle benchmark was executed.",
        "ionice priority enforcement depends on the active block I/O scheduler (documented historically with CFQ; multi-queue NVMe defaulting to 'none' does not schedule per-process I/O priority classes without an I/O scheduler supporting ioprio).",
        "CPU thermal throttling, BIOS/UEFI C-state firmware overrides, and GPU/NPU DVFS are outside the pinned Linux/util-linux/irqbalance sources."
      ]
    }
---

# Linux Scheduler, IRQ Isolation, and DVFS Tuning

Use this candidate skill to configure, optimize, and verify Linux CPU core
isolation, real-time and I/O scheduling priorities, hardware IRQ placement, and
CPU DVFS/C-state wake-latency controls on inference and training hosts.
Contracts are **source-derived** from `torvalds/linux` `v6.12`
(`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0),
`util-linux/util-linux` (`a9ddc8be6bb4a4da6c5fa47d717526c3cdf3c9fa`, GPL-2.0),
and `Irqbalance/irqbalance` (`eba3d627fc332c3902ebf937cc6a32939f3b42b2`,
GPL-2.0); `empirical_validation` is **not_run**.

See [scheduler, IRQ, and DVFS contracts](references/scheduler-irq-dvfs-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact kernel parameters, sysfs paths, and caveats.

## 1. Preflight: snapshot current isolation, scheduling, IRQ, and power state

Before changing any host-wide control (requires operator approval on shared
hosts), record a rollback snapshot:

1. **Isolation & workqueues:** `cat /proc/cmdline`,
   `/sys/devices/system/cpu/{isolated,nohz_full}`,
   `/sys/devices/virtual/workqueue/cpumask`, and
   `/sys/fs/cgroup/cpuset.cpus.isolated`.
2. **Scheduler & RT guardrails:** `cat /proc/sys/kernel/sched_rt_period_us`
   (default `1000000`), `/proc/sys/kernel/sched_rt_runtime_us` (default
   `950000`), and `chrt -p <pid>` / `ionice -p <pid>` on key server processes.
3. **IRQs:** capture `/proc/interrupts` for NIC/NVMe/GPU IRQs,
   `/proc/irq/<IRQ>/smp_affinity_list`, and active `irqbalance` environment
   (`IRQBALANCE_BANNED_CPULIST`, `--banirq`, `--banmod`).
4. **DVFS & C-states:** read
   `/sys/devices/system/cpu/cpufreq/policy*/{scaling_driver,scaling_governor,scaling_min_freq,scaling_max_freq,energy_performance_preference}`,
   `/sys/devices/system/cpu/cpufreq/boost` (or `intel_pstate/{status,no_turbo}`
   / `amd_pstate/status`), and
   `/sys/devices/system/cpu/cpu*/cpuidle/state*/{name,latency,residency,disable,usage,time}`.

## 2. Configure core isolation: cgroup v2 isolated partitions vs boot flags

1. **Dynamic isolation (preferred when layout may change):** create a cgroup v2
   cpuset partition with `cpuset.cpus.partition=isolated` (`cgroup-v2.rst`).
   An `isolated` partition disables scheduler load balancing and excludes those
   CPUs from unbound workqueues while remaining reversible at runtime. Read
   back `cpuset.cpus.partition` to confirm it reports `isolated` (not
   `isolated invalid (<reason>)`, which degrades to `member`). Because load
   balancing is disabled inside an isolated partition, bind each latency-critical
   thread explicitly to its own CPU (`os-process-placement`).
2. **Boot-time isolation (`kernel-parameters.txt`, `no_hz.rst`):**
   - `isolcpus=[flag-list,]<cpu-list>` (default flag `domain`) is marked
     **deprecated** for `domain` isolation because CPUs cannot be returned to
     scheduling domains without rebooting.
   - `nohz_full=<cpus>` (requires `CONFIG_NO_HZ_FULL=y`) stops scheduling-clock
     ticks when a CPU is idle or has a single runnable task, automatically
     offloads RCU callbacks (equivalent to `rcu_nocbs=`), and always keeps at
     least the boot CPU outside the range for timekeeping. `isolcpus=nohz,<cpus>`
     disables the single-task tick and offloads a residual 1 Hz tick to unbound
     workqueues.
   - **Residual 1 Hz tick & workqueue trap:** `isolcpus=nohz` offloads a
     residual 1 Hz tick to unbound workqueues, whose default
     `/sys/devices/virtual/workqueue/cpumask` spans all CPUs; restrict
     `workqueue/cpumask` to housekeeping CPUs (or pair with `domain` /
     `cpuset.cpus.partition=isolated`).
   - **`nohz_full` tradeoffs (`no_hz.rst`):** increases user/kernel transition
     overhead, is defeated by POSIX CPU timers, and can inhibit `perf` event
     multiplexing on isolated CPUs.

## 3. Tune scheduler and I/O priorities safely (`chrt`, `ionice`)

1. **Real-time control/proxy threads (`chrt`):** requires `CAP_SYS_NICE`.
   `chrt` defaults to `SCHED_RR` (`-r`) when no policy flag is given; `-f` sets
   `SCHED_FIFO`, `-o` sets `SCHED_OTHER`, `-b` `SCHED_BATCH`, `-i` `SCHED_IDLE`,
   `-d` `SCHED_DEADLINE` (`runtime <= deadline <= period`, min period 100 us).
   Pass `-R` (`--reset-on-fork`) so child helper processes do not inherit RT
   priority, and `-a` (`--all-tasks`) only when all threads of a PID should
   change together.
2. **RT starvation guard (`sched-rt-group.rst`):** keep default
   `sched_rt_period_us=1000000` and `sched_rt_runtime_us=950000` (reserves 5%
   CPU for `SCHED_OTHER` recovery). Setting `sched_rt_runtime_us=-1` removes
   the throttle completely and lets a runaway RT spin-loop lock up the host.
3. **Background checkpoint/offload throttling (`ionice`):** `ionice -c 3`
   (`idle`, allowed for unprivileged users) or `-c 2 -n 7` (lowest
   `best-effort`, `0` highest to `7` lowest) deprioritizes background I/O
   against foreground reads; `-c 1` (`realtime`) requires root and can starve
   other I/O. Verify the block device uses an I/O scheduler that honors ioprio
   (NVMe devices defaulting to `none` ignore CFQ-style priority classes unless
   configured with a scheduler that enforces them).

## 4. Isolate hardware IRQs (`smp_affinity_list`, `irqbalance`)

1. **Unmanaged IRQs (`irq-affinity.rst`, `kernel/irq/proc.c`):** write
   housekeeping CPU lists (e.g., `0-3`) to `/proc/irq/<IRQ>/smp_affinity_list`
   (preferred over hex bitmasks on large core-count hosts), and write a **hex
   bitmap** (not a CPU list; parsed via `cpumask_parse_user` in
   `default_affinity_write` at `kernel/irq/proc.c:233-245`) to
   `/proc/irq/default_smp_affinity` for newly allocated IRQs. Read back both
   files after writing to confirm the effective CPU mask. Turning off all CPUs
   is rejected (`-EINVAL`), and IRQ controllers without affinity support ignore
   writes.
2. **Managed IRQs (`kernel-parameters.txt` `isolcpus=managed_irq`):** managed
   interrupts (common on multi-queue NVMe and modern NICs) are kernel-owned and
   **cannot** be reassigned through `/proc/irq/*`. Booting with
   `isolcpus=managed_irq,<cpus>` steers queues whose affinity mask contains both
   isolated and housekeeping CPUs onto housekeeping CPUs; queues whose mask
   contains only isolated CPUs remain bound to those CPUs and fire only when
   tasks on those CPUs submit I/O.
3. **`irqbalance` coordination (`irqbalance.1`, `cputree.c:136-165`):**
   `setup_banned_cpus()` checks deprecated `IRQBALANCE_BANNED_CPUS` **first**;
   if non-empty, it parses that hex mask and returns early, overriding both
   `IRQBALANCE_BANNED_CPULIST` and automatic `/sys/devices/system/cpu/{isolated,nohz_full}`
   detection. Always clear/unset legacy `IRQBALANCE_BANNED_CPUS` before relying
   on `IRQBALANCE_BANNED_CPULIST=<cpulist>` or automatic banning, and verify the
   effective banned mask (`irqbalance` `setup` socket query or daemon logs). Use
   `--banirq` / `--banmod` for device-specific exemptions. **Trap:** setting an
   empty `IRQBALANCE_BANNED_CPULIST=` clears the banned mask and allows
   `irqbalance` to place IRQs onto isolated CPUs (`irqbalance.1:186-187`).

## 5. Stabilize CPU frequency (DVFS) and C-state wake latency

1. **Check scaling driver and mode first (`cpufreq.rst`, `intel_pstate.rst`,
   `amd-pstate.rst`):**
   - `intel_pstate` operates in `active` (`scaling_driver=intel_pstate`,
     internal `performance`/`powersave` algorithms with HWP) or `passive`
     (`scaling_driver=intel_cpufreq`, generic governors such as `schedutil` /
     `performance`). Global `max_perf_pct`/`min_perf_pct` and per-policy
     `scaling_{min,max}_freq` both constrain requests (unless
     `intel_pstate=per_cpu_perf_limits` hides global pct files); setting
     `intel_pstate/no_turbo=1` caps `scaling_max_freq` at `base_frequency`.
   - `amd_pstate` operates in `active` (autonomous), `guided`, or `passive`
     mode (`/sys/devices/system/cpu/amd_pstate/status`), exposing
     `energy_performance_preference` and per-CPU `cpufreq/boost` (`0`/`1`).
   - Generic drivers expose `/sys/devices/system/cpu/cpufreq/boost` (prefer
     over deprecated per-policy `cpb`).
2. **Clamp deep C-state wake latency (`cpuidle.rst`, `pm_qos_interface.rst`):**
   - Inspect per-state exit `latency` and `residency` (us) under
     `/sys/devices/system/cpu/cpu*/cpuidle/state*/`.
   - Prefer latency bounds over blindly disabling all idle states: write a
     microsecond cap to per-CPU `power/pm_qos_resume_latency_us`, or hold
     `/dev/cpu_dma_latency` open in a helper process and write a binary `s32`
     (or 10-char hex string e.g. `"0x00000000"`) microsecond limit. **Lifetime
     trap:** closing `/dev/cpu_dma_latency` immediately releases the PM QoS
     request (a one-shot shell `echo > /dev/cpu_dma_latency` has zero lasting
     effect).

## 6. Verify and refusal points

- **Matched verification:** confirm `cpuset.cpus.partition` reads `isolated`,
  `/proc/interrupts` stays flat on isolated cores during active load,
  `scaling_cur_freq` and `cpuidle/state*/time` match the target policy, and
  tail latency is compared across matched before/after windows with rollback
  tested.
- **Refusal points:**
  - Refuse to set `sched_rt_runtime_us=-1` or assign `SCHED_FIFO` to
    unbounded busy-wait workers without dedicated housekeeping CPUs and
    explicit operator approval.
  - Refuse to pass an empty `IRQBALANCE_BANNED_CPULIST=` or rely on one-shot
    writes to `/dev/cpu_dma_latency` that close the file descriptor.
  - Refuse to treat `isolcpus=domain` as reversible at runtime or claim
    `ionice` isolates NVMe queues running under `scheduler=none`.
