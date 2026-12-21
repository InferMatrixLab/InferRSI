# Source Qualification and Readset Boundaries (`linux-memory-allocator-tuning`)

Read-only source verification performed via GitHub API on 2026-12-17. No local allocator microbenchmark or kernel sysfs mutation was executed (`empirical_validation: not_run`).

## Pinned Repositories

1. **`jemalloc/jemalloc`** — commit `af5732a3ae760179f01fa3e560b9b82ede4b6c2d` (2026-12-17, BSD-2-Clause, `COPYING`)
   - Verified paths: `COPYING`, `TUNING.md` (notes written as of 5.3.0; code at pin takes precedence), `doc/jemalloc.xml.in`, `src/arena.c`, `src/hpa.c`, `src/pa.c`, `src/hpa_hooks.c`, `src/background_thread.c`, `src/ctl.c`, `src/jemalloc.c`, `src/conf.c`, `src/pages.c`, `src/base.c`, `include/jemalloc/internal/hpa_opts.h`, `include/jemalloc/internal/arena.h`, `include/jemalloc/internal/background_thread.h`, `include/jemalloc/internal/percpu_arena.h`.
   - Verified absent at pin: `src/pa_shard.c` (404; actual file is `src/pa.c`).
2. **`torvalds/linux`** — commit `adc218676eef25575469234709c2d87185ca223a` (`v6.12`, GPL-2.0)
   - Verified paths: `Documentation/admin-guide/mm/transhuge.rst`, `Documentation/admin-guide/sysctl/vm.rst`, `Documentation/admin-guide/mm/numaperf.rst`, `Documentation/admin-guide/mm/hugetlbpage.rst`, `Documentation/admin-guide/sysctl/kernel.rst`, `Documentation/filesystems/proc.rst`, `Documentation/admin-guide/numastat.rst`, `Documentation/infiniband/user_verbs.rst`, `mm/khugepaged.c`, `mm/mlock.c`.

## Exclusions and Qualification Boundaries

- `glibc` (`MALLOC_ARENA_MAX`, `mallopt`) is outside both pins and is cited only as an external boundary check (`/proc/<pid>/maps` allocator identification).
- `opt.hpa` and `hpa_*` are undocumented in `doc/jemalloc.xml.in` at `af5732a3` and marked experimental in `include/jemalloc/internal/hpa_opts.h`.
- No host-measured RSS, page-fault, or compaction-latency numbers are claimed by this skill.
