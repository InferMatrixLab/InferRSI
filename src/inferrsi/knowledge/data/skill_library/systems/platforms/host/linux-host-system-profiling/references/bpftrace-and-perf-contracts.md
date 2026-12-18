# bpftrace and Linux v6.12 `perf` Contracts

All contracts below are source-derived from `bpftrace/bpftrace` @ `6caa91603190975f0dfa733c4f2906a9bea1b750` (Apache-2.0) and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0). Items outside those pins are marked **Derived** or **External**.

## 1. bpftrace Probes, Tools, and Caveats (`6caa9160`)

- **Probe stability & safety (`docs/language.md:1438-1867`):**
  - `tracepoint:subsys:event` is more stable than `kprobe`/`kretprobe`; inspect fields with `bpftrace -lv "tracepoint:*"`.
  - `profile:hz:rate` fires on every CPU via `perf_events` (subject to perf access control); `interval` fires on one CPU at a time.
  - `uretprobe` overwrites the user return address and breaks runtimes with custom stack discipline (documented Go `fatal error: unknown caller pc`).
  - DWARF user-space unwinding in `ustack()` is unstable (`unstable_dw_ustack`, `docs/language.md:383-425`).
- **Bundled tools:**
  - `tools/runqlat.bt:164-201`: tracks `sched_wakeup`/`sched_wakeup_new` and preempted `TASK_RUNNING` tasks in `sched_switch` to emit a microsecond `hist()`. Without BTF it reads `<linux/sched.h>`; with BTF it defines `TASK_RUNNING=0` (noted as non-stable API).
  - `tools/runqlen.bt:29-55`: CFS-specific (`se.cfs_rq->nr_queued` at `profile:hz:99`); manual `struct cfs_rq` fallback needs kernel-version maintenance without BTF.
  - `tools/cpuwalk.bt:93-97`: `profile:hz:99 /pid/ { @cpu = lhist(cpu, 0, 1000, 1); }`.
  - `tools/syscount.bt:42-51, 88-97`: counts `raw_syscalls:sys_enter` by `syscall_name(args.id)` (`--sysname`); count-only (pinned way to observe `futex` syscall volume because no `futex.h` trace-event header exists in `include/trace/events/` at v6.12).
  - `tools/biolatency.bt:16-27` vs `biolatency-kp.bt:5-8` vs `biosnoop.bt:45-70` vs `biostacks.bt:73-80`: `biolatency-kp.bt` fails on kernels `>= 6.4` (inlined kprobes); `biolatency.bt` keys by `args.sector` only (no per-device split), whereas `biosnoop.bt` keys by `(args.dev, args.sector)`.
  - `tools/naptime.bt:43-60`: traces `nanosleep`/`clock_nanosleep` only; `tools/threadsnoop.bt:42-46`: uprobes `pthread_create` and prints `usym(arg2)`.
- **CLI / config (`man/adoc/bpftrace.adoc`, `docs/language.md:330-369`, `docs/stdlib.md`):** `-p PID` attaches directly for uprobe/profile/hw/sw/interval and filters by pid otherwise; `--dry-run` verifies parse/load/attach; `perf_rb_pages` (max 4096) controls ring-buffer drain capacity; `system()` requires `--unsafe` and blocks processing threads, risking missed events.

## 2. Linux v6.12 `perf` Subcommands and Traps (`adc21867`)

| Subcommand | Verified Behavior / Options | Known Traps / Limits | Source |
|---|---|---|---|
| `perf stat` | `-e` hw/sw/cache/tracepoint/pmu (`LLC-load-misses`, `dTLB-load-misses`, etc. via `evsel.c:650-710`), `-d/-dd/-ddd`, `--per-core/--per-socket/--per-node` (with `-a`), `-r N` (max 100), `--null`, `-I msecs`, `--topdown` | Sub-100 ms `-I` can add high overhead; `--metric-only` unsupported with `--per-thread`; `--topdown` valid only when CPU-bound and recommends `nmi_watchdog=0` | `perf-stat.txt`, `evsel.c` |
| `perf record` / `report` | `-F freq`, `--strict-freq`, `-g`, `--call-graph fp\|dwarf\|lbr`, `--switch-events`, `--overwrite`, `--switch-output` | Default user unwinder is `fp` (bogus under `-fomit-frame-pointer`); `dwarf` dumps 8192 B/sample; `lbr` user-only on newer Intel; `--per-thread` ignored with `-a`/`-C`; `--children` sums child periods (>100%) | `perf-record.txt`, `perf-report.txt`, `callchain-overhead-calculation.txt` |
| `perf sched` | `latency` (`Runtime`, `Count`, `Avg/Max delay`), `timehist` (`wait time`, `sch delay`, `run time`, `-w -M -I -g`) | Same-name tasks merge in `latency` unless `-p`; spin-wait loops show high `run time` and zero `wait time` | `perf-sched.txt` |
| `perf c2c` | Shared-cacheline HITM analyzer (`-W -d --phys-data --sample-cpu`), `-N`, `--double-cl`, `--show-all` | Hardware-specific (Intel load-latency/precise-store, AMD IBS op **excluding Zen3**, Arm64 SPE); hides HITM `< 0.0005%` unless `--show-all` | `perf-c2c.txt` |
| `perf lock contention` | `-b` (BPF), `-k` (`wait_total`, `contended`, `wait_max`), `-Y`, `-S`, `-t`, `-o` (requires `-b`), `--max-stack` | `-Y` covers kernel lock classes (`mutex`, `spinlock`, `rwsem`, etc.) only — **no `futex`** | `perf-lock.txt` |
| `perf trace` | Live/recorded syscall tracing, `-s`/`-S` summary, `--duration`, `--failure`, `--sched`, `--sort-events` | Pagefault duration is always `0` (`perf-trace.txt:261-262`) — not a latency signal | `perf-trace.txt` |
| `perf mem` | Samples memory loads/stores (`-t load\|store`), sort keys `tlb,snoop,mem,dcacheline,blocked` | Intel reports use-latency, not pure load/store latency | `perf-mem.txt` |

## 3. Kernel Tracepoints and Access Control (`v6.12`)

- **Verified tracepoint headers:** `include/trace/events/sched.h` (`sched_wakeup`, `sched_waking`, `sched_wakeup_new`, `sched_switch`, `sched_migrate_task`), `irq.h` (`irq_handler_entry`/`exit`, `softirq_entry`/`exit`/`raise`), `block.h` (`block_bio_queue`, `block_rq_complete`, `block_bio_complete`, `block_io_start`, `block_io_done`, `block_rq_issue`), `syscalls.h` (`raw_syscalls:sys_enter`/`sys_exit`).
- **Sysctls & capabilities (`perf-security.rst`, `sysctl/kernel.rst`, `include/linux/capability.h:195-203`):**
  - `perf_event_paranoid` (default `2`): `-1` allows nearly all events and ignores mlock; `>= 0` allows per-process and system-wide CPU/system monitoring (user+kernel) but blocks raw/ftrace tracepoints without `CAP_PERFMON`; `>= 1` restricts to per-process CPU/system events (user+kernel) and blocks system-wide monitoring; `>= 2` restricts to per-process user-space events only (blocks kernel profiling).
  - `unprivileged_bpf_disabled`: `1` permanently denies unprivileged `bpf()` (`-EPERM`); `2` disables by default (`BPF_UNPRIV_DEFAULT_OFF`).
  - `perf_cpu_time_max_percent`: caps CPU share of NMI sampling and throttles frequency when exceeded; `perf_event_max_stack` defaults to `127`; `perf_event_mlock_kb` defaults to `512 + 1 page`.
