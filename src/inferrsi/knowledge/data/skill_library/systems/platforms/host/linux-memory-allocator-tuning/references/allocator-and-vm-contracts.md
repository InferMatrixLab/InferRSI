# Allocator and Linux v6.12 VM Contracts

All contracts below are source-derived from `jemalloc/jemalloc` @ `af5732a3ae760179f01fa3e560b9b82ede4b6c2d` (BSD-2-Clause) and `torvalds/linux` `v6.12` (`adc218676eef25575469234709c2d87185ca223a`, GPL-2.0). Items outside those pins are explicitly marked **External** or **Inference**.

## 1. jemalloc `MALLOC_CONF` Verified Defaults & Code Anchors

Option precedence (left to right): `--with-malloc-conf`, global `malloc_conf`, `/etc/malloc.conf`, `MALLOC_CONF` (`doc/jemalloc.xml.in:503-516`). `abort_conf:true` turns invalid options fatal (`doc/jemalloc.xml.in:1006-1019`; `TUNING.md:95-96`).

| Knob | Default | Verified Anchor | Key Behavior / Caveat |
|---|---|---|---|
| `narenas` | `0` (`4x CPUs`, or `1` on 1 CPU) | `src/jemalloc.c:189`, `doc/jemalloc.xml.in:1110-1119` | More arenas reduce lock contention but raise fragmentation; substantially above default hurts cache locality (`doc/jemalloc.xml.in:552-556`). |
| `dirty_decay_ms` | `10000` ms | `include/jemalloc/internal/arena.h:31`, `src/arena.c:32-33` | Sigmoidal decay to muzzy (`MADV_FREE`) or clean (`MADV_DONTNEED`). `0` purges immediately; `-1` disables (`doc/jemalloc.xml.in:1184-1210`). |
| `muzzy_decay_ms` | `0` ms | `include/jemalloc/internal/arena.h:32`, `doc/jemalloc.xml.in:1212-1234` | Disabled by default (`0`). Controls lazy `MADV_FREE` (`LazyFree` in `proc.rst:517-522`) to clean purge. |
| `background_thread` | `false` (`max_background_threads=4`) | `src/background_thread.c:25-27`, `doc/jemalloc.xml.in:1158-1182` | Shifts purging to background threads (min sleep `100 ms`, `include/jemalloc/internal/background_thread.h:14-16`). `opt.background_thread` may crash/deadlock at init; prefer dynamic `mallctl("background_thread")`; disabled in child after `fork()` (`doc/jemalloc.xml.in:796-799, 1164-1170`). |
| `metadata_thp` | `disabled` (`disabled`/`auto`/`always`) | `include/jemalloc/internal/base.h:25`, `src/base.c:48, 53-56, 415-435` | Only calls `madvise` when system THP is `madvise`. |
| `percpu_arena` | `disabled` (`percpu`/`phycpu`) | `include/jemalloc/internal/percpu_arena.h:39`, `doc/jemalloc.xml.in:1139-1156` | Binds threads dynamically to CPU/core arena; helpful when threads rarely migrate (`TUNING.md:60-67`). |
| `oversize_threshold` | `8 MiB` (`8 << 20`) | `include/jemalloc/internal/arena.h:40`, `src/arena.c:51, 1642-1675` | Dedicated arena above threshold; purges eagerly (`decay=0`) only when `background_thread` is off. |
| `tcache_max` | `32 KiB` (`2^15`, max `8 MiB`) | `doc/jemalloc.xml.in:1456-1468` | Per-thread cache reduces synchronization but raises fragmentation; `TUNING.md:77-88` lowers to `4096`/`1024` for RSS targets. |
| `retain` | enabled on 64-bit Linux | `doc/jemalloc.xml.in:1062-1086, 2901-2931` | Retains virtual address space instead of `munmap`; counted in `stats.retained`, excluded from mapped stats. |
| `thp` | `default` (`default`/`always`/`never`) | `src/pages.c:34-38, 375-465`, `doc/jemalloc.xml.in:1470-1490` | Reads `/sys/kernel/mm/transparent_hugepage/enabled` at startup; skips redundant `madvise` calls. |
| `hpa` (experimental) | `false` (`hpa_shard_sets=false`) | `src/conf.c:868, 947-956`, `src/jemalloc.c:199-202`, `src/arena.c:1602-1618` | Undocumented in `doc/jemalloc.xml.in` at this pin; skipped for arena 0, custom extent hooks, or shard sets. Requires `hpa_supported()` (`src/hpa.c:33-57`). |

### Experimental HPA Shard Defaults (`include/jemalloc/internal/hpa_opts.h:13-50, 140-165`)

- `hpa_slab_max_alloc`: `64 KiB`; `hpa_hugification_threshold`: `95%` of hugepage; `hpa_dirty_mult`: `25%` (`-1` disables purging); `hpa_hugify_delay_ms`: `10000`; `hpa_hugify_sync`: `false`; `hpa_min_purge_interval_ms`: `5000`; `hpa_purge_threshold`: `PAGE`; `hpa_hugify_style`: `lazy` (`auto` resolves to `lazy` under THP `madvise`, `none` otherwise in `src/pages.c:446-452`).
- `hpa_opts.h:41-50` warns that `lazy` style may incur allocation latency if the kernel performs direct compaction. Background threads enable `deferral_allowed = true` (`src/arena.c:1612-1613`, `src/background_thread.c:305-365`).
- Forced purge uses `madvise(addr, size, MADV_DONTNEED)` (`src/pages.c:174-197`); lazy purge uses `MADV_FREE` (`src/pages.c:155-172`).

## 2. Linux v6.12 THP, mTHP, and `khugepaged`

- Per-size controls `/sys/kernel/mm/transparent_hugepage/hugepages-<size>kB/enabled` (`always`/`madvise`/`never`/`inherit`); PMD-sized defaults to `inherit` (from top-level `enabled`), all other mTHP sizes default to `never` (`Documentation/admin-guide/mm/transhuge.rst:110-145`). Boot param `thp_anon=<size>:<state>;...` defaults unlisted sizes (including PMD) to `never` (`transhuge.rst:297-327`).
- Changing `enabled` affects only future allocations; running processes require restart (`transhuge.rst:393-400`).
- `/sys/kernel/mm/transparent_hugepage/defrag` modes (`transhuge.rst:147-190`):
  - `always`: faulting process stalls for direct reclaim and compaction (`compact_stall` increments).
  - `defer`: wakes `kswapd`/`kcompactd` asynchronously; `khugepaged` collapses later.
  - `defer+madvise`: direct reclaim/compaction for `MADV_HUGEPAGE`, background for others.
  - `madvise` (**default**): direct reclaim/compaction only for `MADV_HUGEPAGE`.
  - `never`: no defrag attempt.
- `khugepaged` (`transhuge.rst:215-295`, `mm/khugepaged.c:75-77, 392-395, 877-881`): collapses only PMD-sized THP; defaults `pages_to_scan=4096` (`HPAGE_PMD_NR * 8`), `scan_sleep_millisecs=10000`, `alloc_sleep_millisecs=60000`, `max_ptes_none=511`, `max_ptes_swap=64`, `max_ptes_shared=256`. Setting `khugepaged/defrag=1` switches its GFP mask from `GFP_TRANSHUGE_LIGHT` to `GFP_TRANSHUGE` (direct reclaim/compaction).
- `madvise_collapse()` (`mm/khugepaged.c:2706+`) runs synchronous collapse on `MADV_COLLAPSE` (**Inference:** executes on the calling thread under mmap lock).

## 3. Linux v6.12 `vm.*`, `RLIMIT_MEMLOCK`, and NUMA Controls

- `vm.swappiness` (default `60`, range `0-200`, `sysctl/vm.rst:943-967`): at `0`, kernel avoids swap until free+file-backed pages fall below the zone high watermark.
- `vm.zone_reclaim_mode` (default `0`, `sysctl/vm.rst:1066-1100`): bitmask `1` (reclaim), `2` (write dirty), `4` (swap). `0` satisfies allocations from remote nodes; enabling swap (`4`) effectively restricts allocations to the local node (**Inference:** can trigger local-node reclaim/OOM while remote memory is free if workload exceeds one node).
- `vm.overcommit_memory` (`0` heuristic / `1` always / `2` never overcommit beyond swap + `overcommit_ratio`% RAM, `sysctl/vm.rst:794-824`).
- `vm.max_map_count` (default `65530`, `sysctl/vm.rst:452-467`); `vm.min_free_kbytes` (setting too high OOMs instantly, `sysctl/vm.rst:520-535`); `vm.watermark_scale_factor` (default `10`, `sysctl/vm.rst:1045-1062`); `vm.nr_hugepages` / `vm.nr_overcommit_hugepages` (`hugetlbpage.rst:27-65, 199-230`).
- `RLIMIT_MEMLOCK` (`mm/mlock.c:40-48, 612-652, 791-815`; `Documentation/infiniband/user_verbs.rst:53-59`): enforces locked/pinned page caps unless `CAP_IPC_LOCK` is held; RDMA `user_verbs` accounts `get_user_pages()` in `pinned_vm` (`VmPin` in `/proc/<pid>/status`) and double-counts multiply-pinned pages.
- `kernel.numa_balancing` (`sysctl/kernel.rst:681-720`): `0` disabled, `1` normal, `2` memory tiering; docs state to disable it when the workload is already NUMA-bound.
- `numaperf` sysfs (`Documentation/admin-guide/mm/numaperf.rst:44-97`): `/sys/devices/system/node/nodeY/access0/initiators/` exposes HMAT `read_bandwidth`, `read_latency`, `write_bandwidth`, `write_latency`.

## 4. External Context and Unverified Boundaries

- **External (not pinned):** glibc `MALLOC_ARENA_MAX` caps glibc arenas; `LD_PRELOAD=libjemalloc.so` replaces glibc malloc so `MALLOC_ARENA_MAX` has no effect.
- **Field-reported / Inference:** numeric 100 ms+ THP compaction latency spikes, `MADV_DONTNEED` refault CPU overhead, and `zone_reclaim_mode` OOM under multi-node heaps are mechanism-based inferences not quantified in the pinned files.
