---
name: linux-host-system-profiling
description: "Observe, profile, diagnose, and verify Linux host CPU, scheduler, syscall, lock, and cacheline bottlenecks in inference servers using bpftrace and Linux v6.12 perf: perf stat/record/report/sched/c2c/lock/trace/mem, bpftrace runqlat/runqlen/cpuwalk/syscount/biolatency/biosnoop/biostacks/threadsnoop, call-graph unwinding (fp vs dwarf vs lbr), permission controls (CAP_PERFMON, CAP_BPF, perf_event_paranoid, unprivileged_bpf_disabled), and tracing-overhead guards. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "Apache-2.0; GPL-2.0",
      "tags": [
        "os",
        "ram",
        "linux",
        "perf",
        "bpftrace",
        "ebpf",
        "profiling",
        "scheduler",
        "runqlat",
        "c2c",
        "syscall",
        "lock-contention"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/bpftrace/bpftrace",
          "commit": "6caa91603190975f0dfa733c4f2906a9bea1b750",
          "paths": [
            "tools/runqlat.bt",
            "tools/runqlen.bt",
            "tools/cpuwalk.bt",
            "tools/syscount.bt",
            "tools/biolatency.bt",
            "tools/biolatency-kp.bt",
            "tools/biosnoop.bt",
            "tools/biostacks.bt",
            "tools/naptime.bt",
            "tools/threadsnoop.bt",
            "man/adoc/bpftrace.adoc",
            "docs/language.md",
            "docs/stdlib.md",
            "docs/tutorial_one_liners.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "bpftrace probe semantics, bundled tools, CLI flags, ring-buffer and ustack/uretprobe caveats directly inspected; no host tracing executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "tools/perf/Documentation/perf-record.txt",
            "tools/perf/Documentation/perf-stat.txt",
            "tools/perf/Documentation/perf-sched.txt",
            "tools/perf/Documentation/perf-c2c.txt",
            "tools/perf/Documentation/perf-report.txt",
            "tools/perf/Documentation/perf-lock.txt",
            "tools/perf/Documentation/perf-trace.txt",
            "tools/perf/Documentation/perf-top.txt",
            "tools/perf/Documentation/perf-list.txt",
            "tools/perf/Documentation/perf-mem.txt",
            "tools/perf/Documentation/callchain-overhead-calculation.txt",
            "tools/perf/util/evsel.c",
            "Documentation/admin-guide/perf-security.rst",
            "Documentation/admin-guide/sysctl/kernel.rst",
            "include/linux/capability.h",
            "include/trace/events/sched.h",
            "include/trace/events/irq.h",
            "include/trace/events/block.h",
            "include/trace/events/syscalls.h"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 perf subcommands, unwinding modes, kernel tracepoint headers, and CAP_PERFMON/CAP_BPF/sysctl access controls directly inspected; no host perf run executed."
        }
      ],
      "applicability": {
        "scope": "Linux host CPU, scheduler, syscall, kernel lock, and cacheline-contention profiling with perf and bpftrace to attribute host-side inference jitter.",
        "hardware": "Linux servers hosting CPU/GPU/NPU inference processes",
        "workload": "Host-side jitter triage, spin-wait vs useful-CPU separation, and scheduler/syscall/cacheline diagnosis",
        "excluded_mechanisms": [
          "CPython interpreter perf-trampoline and Python-frame unwinding (unpinned external runtime)",
          "GPU/NPU device-side kernel profiling (requires device profiler evidence)",
          "IRQ affinity and CPU isolation tuning recipes (observation tracepoints only in these pins)"
        ]
      },
      "recommendations": [
        "Start with perf stat and perf sched latency/timehist before heavy tracing so low task-clock and flat run-queue delay rule out host CPU contention without perturbing latency.",
        "Verify user-space unwinding before attributing hot frames: perf --call-graph defaults to fp (which yields bogus stacks under -fomit-frame-pointer; switch to dwarf), avoid uretprobe on runtimes with custom stack discipline, and treat CPython frame resolution as external to these pins.",
        "Keep sampling rates non-harmonic and overhead-checked (99 Hz via profile:hz:99 or perf record -F 99 with --strict-freq, avoid sub-100 ms perf stat -I, and baseline tool overhead with perf stat --null).",
        "Use stack attribution or scheduler wait/delay distributions before calling high CPU utilization useful work; spinning threads accumulate run time with zero wait time and a single repeating stack."
      ],
      "provenance_readsets": [
        "references/bpftrace-and-perf-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../os-process-placement/SKILL.md",
        "../cgroup-resource-controls/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no live host perf or bpftrace capture was executed.",
        "Python GIL, CPython perf trampoline, ZMQ, and HTTP server internals are outside the pinned Linux and bpftrace repositories.",
        "perf c2c is hardware-specific (Intel load-latency/precise-store, AMD IBS op excluding Zen3, Arm64 SPE) and reports shared-cacheline HITM rather than general LLC misses."
      ]
    }
---

# Linux Host System Profiling

Use this candidate skill to observe, profile, diagnose, and verify Linux
host-side CPU, scheduler, syscall, lock, and cacheline bottlenecks in inference
servers. Contracts are **source-derived** from `bpftrace/bpftrace` @
`6caa91603190975f0dfa733c4f2906a9bea1b750` (Apache-2.0) and `torvalds/linux`
`v6.12` (`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0);
`empirical_validation` is **not_run**.

See [bpftrace and Linux perf contracts](references/bpftrace-and-perf-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact flags, tracepoint fields, and permission controls.

## 1. Preflight permissions and overhead discipline

1. **Access prerequisites:** check `/proc/sys/kernel/perf_event_paranoid`
   (default `2`: blocks kernel profiling without `CAP_PERFMON`),
   `/proc/sys/kernel/unprivileged_bpf_disabled` (`1` permanently returns
   `-EPERM` for unprivileged `bpf()`; `2` disables by default), and process
   capabilities (`perfmon_capable()` checks `CAP_PERFMON || CAP_SYS_ADMIN`;
   `bpf_capable()` checks `CAP_BPF || CAP_SYS_ADMIN`). Because bpftrace
   `profile` probes use `perf_events`, perf access control applies to them too.
2. **Non-harmonic low-overhead sampling:** prefer `99 Hz` (`-F 99` or
   `profile:hz:99`) instead of `100 Hz` to avoid lockstep with periodic timers;
   use `--strict-freq` on `perf record` so kernel throttling via
   `perf_cpu_time_max_percent` fails loudly rather than distorting samples.
3. **Tool overhead baseline:** measure `perf stat --null -r 5 -- <cmd>` and
   avoid sub-100 ms `perf stat -I` intervals on latency-sensitive workloads.
   Check `ulimit -n` (`RLIMIT_NOFILE`) on large servers because `perf` opens
   roughly `events x CPUs` file descriptors.

## 2. Observe: establish whether host CPU is the limiter

1. **Process counters:** run
   `perf stat -p <pid> -e task-clock,cycles,instructions,context-switches,cpu-migrations,page-faults,LLC-loads,LLC-load-misses,dTLB-load-misses -- sleep 30`.
2. **Per-core view:** run
   `perf stat -a --per-core -e cycles,instructions,context-switches,cpu-migrations -I 1000 -- sleep 30`.
3. **Exit gate:** if `CPUs utilized` / `task-clock` is low and run-queue delay
   is flat while threads accumulate off-CPU `wait time`, host CPU is not the
   primary bottleneck; move to device-side profiling (external to these pins).

## 3. Profile: capture verified on-CPU and off-CPU stacks

1. **Native on-CPU stacks:** run
   `perf record -F 99 -g --call-graph dwarf -p <pid> -- sleep 30` and inspect
   `perf report --stdio --no-children` (self cost) versus `--children`
   (inclusive cost, which sums child periods and can exceed 100%). Default
   `--call-graph` is `fp`, which produces bogus stacks for binaries built with
   `-fomit-frame-pointer`.
2. **Kernel + user sampling with bpftrace:**
   `bpftrace -e 'profile:hz:99 /pid/ { @[kstack, ustack] = count(); }'`. Note
   that DWARF user unwinding in bpftrace is unstable (`unstable_dw_ustack`) and
   `uretprobe` rewrites return addresses, breaking runtimes with custom stack
   discipline.
3. **Off-CPU blocking stacks:**
   `bpftrace -e 'tracepoint:sched:sched_switch { @[kstack] = count(); }'` runs
   in the leaving thread's context; `tools/naptime.bt` covers only `nanosleep`
   / `clock_nanosleep`.

## 4. Diagnose: targeted discriminators by suspected class

- **Scheduler wakeup delay:** run `tools/runqlat.bt` (microsecond histogram
  from `sched_wakeup`/`sched_wakeup_new` or preempted `TASK_RUNNING` to
  `sched_switch`), `tools/runqlen.bt` (CFS-specific `se.cfs_rq->nr_queued`),
  `perf sched latency` (`-p` to avoid merging same-name tasks), and
  `perf sched timehist -w -M` (distinguishes `wait time`, `sch delay`, and
  `run time`).
- **Syscall & futex volume / latency:** run `tools/syscount.bt -- --sysname`
  (counts `raw_syscalls:sys_enter` including `futex`, `epoll_pwait`, `recvmsg`),
  `perf trace -s -p <pid>` (per-thread syscall summary; ignore pagefault
  durations which are always 0), or key `raw_syscalls:sys_enter`/`sys_exit` by
  `tid` with `nsecs` and `/@start[tid]/` guard.
- **Kernel lock contention:** run `perf lock contention -b` with `-k`, `-Y`
  (kernel lock classes only — no `futex`), `-S`, `-t`, `--max-stack`.
- **IRQ / softirq on isolated cores:** run `tools/cpuwalk.bt`,
  `perf sched timehist -I`, and trace `irq:irq_handler_entry` / `irq:softirq_entry`
  grouped by `[cpu, args.irq]` or `[cpu, args.vec]`.
- **Multi-socket cacheline contention (HITM):** run `perf c2c record -- -g -a`
  and `perf c2c report --stdio -N` (pass `--show-all` to bypass the 0.0005%
  HITM cutoff; unsupported on AMD Zen3).
- **Block I/O latency:** use `tools/biolatency.bt` (tracepoint-based; do not
  use `biolatency-kp.bt` on kernels `>= 6.4`), `tools/biosnoop.bt` (keyed by
  `(args.dev, args.sector)` for per-device attribution), and `tools/biostacks.bt`.

## 5. Verify and refusal points

- **Matched before/after verification:** re-run the identical Diagnose command
  at the same `-F`/probe rate and load, confirming zero `--strict-freq`
  throttling and no ring-buffer drops (`perf_rb_pages`).
- **Refusal points:**
  - Refuse to report a tail-latency delta if the tracing configuration itself
    perturbed production traffic (e.g., sub-100 ms `perf stat -I`, unsafe
    `system()` actions, or unmeasured high-rate per-event probes).
  - Refuse to attribute CPU cost when user stacks show raw hex addresses or
    broken frame chains; fix unwinding first, and never claim CPython frame
    attribution from these Linux/bpftrace pins alone.
  - Refuse to label high `perf stat` utilization or `task-clock` as useful
    inference work without stack attribution separating spin-wait loops.
  - Refuse to silently substitute events when a counter fails to open (`-v`),
    or recommend `perf_event_paranoid=-1` on shared hosts without explicit
    operator approval.
