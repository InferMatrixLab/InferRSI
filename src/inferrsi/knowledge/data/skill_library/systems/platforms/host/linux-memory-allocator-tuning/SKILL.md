---
name: linux-memory-allocator-tuning
description: "Observe, profile, diagnose, configure, optimize, and verify Linux host memory allocators and virtual memory controls for inference servers using jemalloc and Linux v6.12: MALLOC_CONF (narenas, dirty_decay_ms, muzzy_decay_ms, background_thread, metadata_thp, percpu_arena, oversize_threshold, tcache_max, retain, thp, experimental HPA), THP enabled/defrag/khugepaged controls, vm.* sysctls, RLIMIT_MEMLOCK for pinned RDMA/GPU buffers, and NUMA balancing. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "BSD-2-Clause; GPL-2.0",
      "tags": [
        "os",
        "ram",
        "linux",
        "jemalloc",
        "allocator",
        "thp",
        "khugepaged",
        "sysctl",
        "numa",
        "memlock"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/jemalloc/jemalloc",
          "commit": "af5732a3ae760179f01fa3e560b9b82ede4b6c2d",
          "paths": [
            "COPYING",
            "TUNING.md",
            "doc/jemalloc.xml.in",
            "src/arena.c",
            "src/hpa.c",
            "src/pa.c",
            "src/hpa_hooks.c",
            "src/background_thread.c",
            "src/ctl.c",
            "src/jemalloc.c",
            "src/conf.c",
            "src/pages.c",
            "src/base.c",
            "include/jemalloc/internal/hpa_opts.h",
            "include/jemalloc/internal/arena.h",
            "include/jemalloc/internal/background_thread.h",
            "include/jemalloc/internal/percpu_arena.h"
          ],
          "readset": "references/sources.md",
          "license": "BSD-2-Clause",
          "scope": "jemalloc MALLOC_CONF defaults, decay/purge/background-thread/metadata_thp/percpu_arena/oversize_threshold semantics, and experimental HPA shard options directly inspected; no host allocator benchmark executed."
        },
        {
          "type": "git",
          "url": "https://github.com/torvalds/linux",
          "commit": "adc218676eef25575469234709c2d87185ca223a",
          "paths": [
            "Documentation/admin-guide/mm/transhuge.rst",
            "Documentation/admin-guide/sysctl/vm.rst",
            "Documentation/admin-guide/mm/numaperf.rst",
            "Documentation/admin-guide/mm/hugetlbpage.rst",
            "Documentation/admin-guide/sysctl/kernel.rst",
            "Documentation/filesystems/proc.rst",
            "Documentation/admin-guide/numastat.rst",
            "Documentation/infiniband/user_verbs.rst",
            "mm/khugepaged.c",
            "mm/mlock.c"
          ],
          "readset": "references/sources.md",
          "license": "GPL-2.0",
          "scope": "Linux v6.12 THP/mTHP modes, defrag, khugepaged, vm.* sysctls, RLIMIT_MEMLOCK accounting, procfs smaps_rollup/status/numa_maps, and numa_balancing directly inspected; no kernel tuning benchmark executed."
        }
      ],
      "applicability": {
        "scope": "Linux host allocator (jemalloc) and virtual memory (THP, khugepaged, vm.* sysctls, RLIMIT_MEMLOCK, NUMA balancing) tuning for inference servers.",
        "hardware": "Linux hosts running multi-threaded CPU/GPU/NPU inference workers",
        "workload": "Steady-state host RSS management, tail-latency stabilization, and pinned RDMA/GPU host buffer allocation",
        "excluded_mechanisms": [
          "glibc MALLOC_ARENA_MAX and mallopt internals (unpinned external context; verify loaded allocator via /proc/<pid>/maps first)",
          "Device HBM allocators (CUDA/CANN memory pools)",
          "Windows/macOS virtual memory subsystems"
        ]
      },
      "recommendations": [
        "Confirm the active allocator via /proc/<pid>/maps before applying MALLOC_CONF vs glibc MALLOC_ARENA_MAX; jemalloc ignores MALLOC_ARENA_MAX and reads --with-malloc-conf, malloc_conf, /etc/malloc.conf, and MALLOC_CONF left-to-right.",
        "For multi-threaded inference servers using jemalloc, enable background_thread (via dynamic mallctl if startup initialization risks deadlock) so dirty/muzzy purging leaves request threads, and avoid dirty_decay_ms:0 on active allocation paths.",
        "Avoid THP defrag=always on latency-critical hosts because allocation failures stall the faulting thread in direct reclaim and compaction (compact_stall); prefer defrag=madvise (default) or defer/defer+madvise, and restart processes after changing THP enabled.",
        "Leave vm.zone_reclaim_mode=0 unless workload partitions strictly fit inside one NUMA node, disable kernel.numa_balancing when workers are explicitly NUMA-bound, and verify RLIMIT_MEMLOCK (ulimit -l) against VmPin/VmLck for pinned RDMA/GPU buffers."
      ],
      "provenance_readsets": [
        "references/allocator-and-vm-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../host-memory-management/SKILL.md",
        "../os-process-placement/SKILL.md",
        "../cgroup-resource-controls/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no host RSS or p99 latency measurement was executed.",
        "Pinned jemalloc commit (af5732a3, 2026-12-17) is newer than TUNING.md (5.3.0), and HPA options are explicitly marked experimental in include/jemalloc/internal/hpa_opts.h.",
        "glibc MALLOC_ARENA_MAX behavior and numeric THP compaction millisecond figures are external/field context not verified in the two pinned repositories."
      ]
    }
---

# Linux Memory Allocator and VM Tuning

Use this candidate skill to observe, profile, diagnose, configure, optimize, and
verify host memory allocation and Linux virtual memory behavior for inference
serving processes. Contracts are **source-derived** from `jemalloc/jemalloc` @
`af5732a3ae760179f01fa3e560b9b82ede4b6c2d` (BSD-2-Clause) and `torvalds/linux`
`v6.12` (`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0);
`empirical_validation` is **not_run**.

See [allocator and VM contracts](references/allocator-and-vm-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
defaults, experimental HPA preconditions, and kernel documentation citations.

## 1. Observe: establish allocator, THP, VM, NUMA, and memlock baselines

1. **Loaded allocator:** inspect `/proc/<pid>/maps` to confirm whether
   `libjemalloc` is loaded before touching `MALLOC_CONF` or glibc knobs.
2. **Process memory split:** read `/proc/<pid>/status` (`VmRSS`, `RssAnon`,
   `RssFile`, `VmHWM`, `VmLck`, `VmPin`, `HugetlbPages`, `THP_enabled`) and
   `/proc/<pid>/smaps_rollup` (`Rss`, `Pss`, `Anonymous`, `AnonHugePages`,
   `LazyFree`, `Locked`) for process-level totals. Read `THPeligible` only
   on demand from per-VMA `/proc/<pid>/smaps` (`smaps_rollup` does not emit
   `THPeligible`, so its absence there does not mean VMAs are THP-ineligible;
   `transhuge.rst` warns full `smaps` scans are expensive).
3. **THP and khugepaged state:** read
   `/sys/kernel/mm/transparent_hugepage/{enabled,defrag,hpage_pmd_size,shmem_enabled}`
   and `khugepaged/{defrag,pages_to_scan,scan_sleep_millisecs,alloc_sleep_millisecs,max_ptes_none,max_ptes_swap,max_ptes_shared,pages_collapsed,full_scans}`.
4. **System pressure and VM sysctls:** sample `/proc/meminfo`, `/proc/vmstat`
   (`thp_fault_alloc`, `thp_fault_fallback`, `thp_collapse_alloc_failed`,
   `thp_split_page`, `thp_underused_split_page`, `compact_stall`, `compact_fail`),
   and `sysctl vm.swappiness vm.zone_reclaim_mode vm.overcommit_memory vm.overcommit_ratio vm.max_map_count vm.min_free_kbytes vm.watermark_scale_factor vm.nr_hugepages vm.nr_overcommit_hugepages kernel.numa_balancing`.
5. **NUMA and memlock limits:** read `/sys/devices/system/node/node*/numastat`,
   `/proc/<pid>/numa_maps`, `ulimit -l`, and `grep 'locked memory' /proc/<pid>/limits`.

## 2. Profile and diagnose host memory symptoms

1. **jemalloc stats:** prefer in-process `malloc_stats_print()` or `mallctl`
   `stats.*` over exit-time `opt.stats_print:true` in multi-threaded servers
   (`doc/jemalloc.xml.in` warns `opt.stats_print` can deadlock at exit under
   `--enable-stats`). Inspect `stats.retained`, `stats.metadata_thp`,
   `stats.background_thread.num_threads`, and per-arena
   `dirty_nmadvise`/`muzzy_nmadvise`.
2. **Compaction stalls:** correlate request-thread tail latency spikes against
   `/proc/vmstat` `compact_stall` deltas; `transhuge.rst` recommends ftrace on
   `__alloc_pages()` and the `mm_page_alloc` tracepoint for stall attribution.
3. **Symptom-to-mechanism triage:**
   - **High stable RSS above live heap:** check `dirty_decay_ms` (default
     `10000` ms), `muzzy_decay_ms` (default `0` ms), `narenas` (default `4x CPUs`),
     `tcache_max` (default `32 KiB`), and `opt.retain` (default enabled on
     64-bit Linux).
   - **Kernel CPU / soft-fault churn on `madvise`:** check for
     `dirty_decay_ms:0` (immediate `MADV_DONTNEED` purge) or oversize arena
     eager purge when `background_thread` is off (`src/arena.c`).
   - **First-touch allocation latency spikes:** check `THP defrag=always` or
     HPA `hugify_style=lazy` on kernels performing direct compaction.
   - **`mlock` / RDMA MR registration failures:** compare `VmPin`/`VmLck` against
     `RLIMIT_MEMLOCK` (remember RDMA `user_verbs` counts multiply-pinned pages
     each time in `pinned_vm`).
   - **`mmap` failures under high churn:** check VMA count against
     `vm.max_map_count` (default `65530`).

## 3. Configure and optimize (one dimension at a time)

1. **jemalloc baselines (`TUNING.md` patterns, verify with `abort_conf:true`):**
   - **CPU/latency priority:** `background_thread:true,metadata_thp:auto,dirty_decay_ms:30000,muzzy_decay_ms:30000`.
   - **RSS priority:** `background_thread:true,tcache_max:4096,dirty_decay_ms:5000,muzzy_decay_ms:5000` plus lower `narenas` (e.g., CPU count).
   - **Dynamic startup safety:** if `opt.background_thread:true` risks init
     deadlock in your runtime, enable via `mallctl("background_thread")` after
     startup; after `fork()`, background threads are disabled in the child.
   - **Experimental HPA (`opt.hpa`, default `false`):** requires 64-bit Linux,
     default extent hooks, arena index `!= 0`, and non-shard-set arenas
     (`src/arena.c`). Verify HPA stats rather than assuming activation.
2. **THP and khugepaged:**
   - Prefer `enabled=madvise` (with selective `MADV_HUGEPAGE` or jemalloc
     `thp:always`) or `never` for strict latency predictability. Restart the
     process after changing `enabled` (`transhuge.rst`).
   - Remember `metadata_thp` only issues `madvise` when system THP is `madvise`
     (`src/base.c`).
   - Avoid `defrag=always`; use `madvise` (default), `defer`, or `defer+madvise`,
     and check `khugepaged/defrag` (`1` switches `khugepaged` to direct
     reclaim/compaction in `mm/khugepaged.c`).
3. **NUMA and VM sysctls:**
   - Keep `vm.zone_reclaim_mode=0` unless partitions fit within one NUMA node.
   - Set `kernel.numa_balancing=0` when serving workers are already pinned to
     NUMA nodes (`sysctl/kernel.rst`).
   - Keep `vm.swappiness` deliberate (`0` suppresses swap only until
     free+file-backed pages drop below the high watermark) and never raise
     `vm.min_free_kbytes` aggressively (`sysctl/vm.rst` warns it can OOM the
     host immediately).

## 4. Verify and refusal points

- **Matched A/B verification:** hold workload, inputs, and warmup constant;
  wait at least one full decay window (default `10 s`, or `30 s` if relaxed)
  before comparing RSS because jemalloc decay follows a sigmoidal curve.
- **Confirm path execution:** check `stats.background_thread.num_threads > 0`,
  `stats.arenas.i.dirty_nmadvise > 0`, `stats.metadata_thp > 0`, or
  `thp_fault_alloc`/`AnonHugePages` deltas alongside p50/p99/p999 latency and
  sys-CPU time.
- **Refusal points:**
  - Refuse to prescribe `MALLOC_CONF` without checking whether `libjemalloc` is
    actually loaded, or mix glibc `MALLOC_ARENA_MAX` and `LD_PRELOAD=libjemalloc.so`
    as if both took effect.
  - Refuse to claim THP `enabled` tuning took effect on an already-running
    process without a restart.
  - Refuse to claim RSS savings as a net serving win if `compact_stall`, soft
    page faults, or request-thread sys CPU regressed p99 latency.
