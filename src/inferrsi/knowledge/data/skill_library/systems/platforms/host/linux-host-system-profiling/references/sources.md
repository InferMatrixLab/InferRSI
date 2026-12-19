# Source Qualification and Readset Boundaries (`linux-host-system-profiling`)

Read-only source verification performed via GitHub API on 2026-12-17. No live `perf` recording, eBPF program load, or host benchmark was executed (`empirical_validation: not_run`).

## Pinned Repositories

1. **`bpftrace/bpftrace`** — commit `6caa91603190975f0dfa733c4f2906a9bea1b750` (2026-12-16, Apache-2.0)
   - Verified paths: `tools/runqlat.bt`, `tools/runqlen.bt`, `tools/cpuwalk.bt`, `tools/syscount.bt`, `tools/biolatency.bt`, `tools/biolatency-kp.bt`, `tools/biosnoop.bt`, `tools/biostacks.bt`, `tools/naptime.bt`, `tools/threadsnoop.bt`, `man/adoc/bpftrace.adoc`, `docs/language.md`, `docs/stdlib.md`, `docs/tutorial_one_liners.md`.
2. **`torvalds/linux`** — commit `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, GPL-2.0)
   - Verified paths: `tools/perf/Documentation/perf-{record,stat,sched,c2c,report,lock,trace,top,list,mem,intel-pt}.txt`, `tools/perf/Documentation/callchain-overhead-calculation.txt`, `tools/perf/util/evsel.c`, `Documentation/admin-guide/perf-security.rst`, `Documentation/admin-guide/sysctl/kernel.rst`, `include/linux/capability.h`, `include/trace/events/{sched,irq,block,syscalls}.h`.
   - Verified absent at pin: `include/trace/events/futex.h` (not present in `include/trace/events/`); `perf_event_max_sample_rate` is referenced by `perf-record.txt` / `perf-top.txt` but not documented in `sysctl/kernel.rst`.

## Exclusions and Qualification Boundaries

- CPython GIL, perf-trampoline unwinding, ZMQ, and HTTP server internals are outside both pinned repositories.
- GPU/NPU device-side profiling and IRQ affinity/isolation configuration are external; these pins support host-side observation and exclusion only.
- Workflow staging in `SKILL.md` is derived synthesis over verified CLI/probe primitives and has not been validated on a live server.
