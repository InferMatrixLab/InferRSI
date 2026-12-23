# KV cache precheck

This opt-in task runs the real vLLM V1 scheduler and KV manager with a fixed
token tape. **Synthetic contract data, not a hardware result.** The tested
domain is one model, one cache group and one isolation domain. No device or
inference behavior is inferred from the replay.

## Choose the task baseline

Prepare the [isolated CPU inputs](README.md#prepare-an-isolated-environment)
once. Install this checkout in the control interpreter. The checked-in profile
reproduces the scheduler example. To use another compatible vLLM revision,
place the task owner's trusted archive at `<inputs>/vllm.tar.gz` and run the
following command before starting the session. The archive root should be
`vllm-<revision>/`.

```sh
python trace/stream_pool_cpu/prepare_kv.py "$output" "$inputs/vllm.tar.gz" "$revision"
```

Use the generated `protocol/` as the trusted task and `project/` as the initial
KV project. The protocol records the archive and original file digests, the
CPU environment and the observer inputs. Run a reference replay to establish
compatibility with the adapter. Keep that protocol separate from the candidate
throughout the session. A new task may choose a different baseline. The original
ordering example retains its own patch and revision checks.

## Change the implementation

- For managed L1 checks, use a dedicated project containing only
  `kv_cache/single_type_kv_cache_manager.py`. The preparation command copies
  `vllm/v1/core/single_type_kv_cache_manager.py` from the selected archive.
  Retain the entire project and freeze `--kv-overlay` in the task command.
  This layout matches the existing scheduler route. Every other file in the
  worker comes from the verified archive.
- For direct CPU checks, retain the complete unpacked `vllm/` package and
  omit `--kv-overlay`. The upstream filename alone falls outside the current
  L1 scheduler patterns. An unclassified route stops before task execution.

The controller reconstructs the selected archive and compares the complete
retained file set with the task layout. [The host policy](kv_scope.py) allows
changes inside the listed allocation, sharing and release methods of
`SingleTypeKVCacheManager`. It compares the rest of the Python syntax tree,
including signatures and decorators, and checks names, calls and attributes in
changed methods against the host operations. Approved global names must retain
their global binding, including inside comprehensions. The policy checks
assignment targets as well as lexical scopes because Python 3.12 can inline
a comprehension and expose only the outer name in the symbol table.
Each method call must match its reference receiver or an allowed operation
on a known collection.
For example, `pool = self.block_pool` preserves the pool's operations, while
`pool = blocks[0]` does not establish a pool. A second binding anywhere in
the method invalidates that alias. Local variables, branches, loops, comments
and formatting can change without registering candidate digests.
New imports, dynamic calls, device access and changes to other files or
interfaces stop admission. Unclassified changes remain
`INCONCLUSIVE`. The worker receives the verified snapshot. Its file digests
bind observations to the actual candidate.

## Cross-module host plans

Add `--multi` to prepare a host project. The default modules are the scheduler,
KV manager, single-type manager, block pool and KV utilities. A task owner
can replace this set before starting a campaign. For example, prepare a
two-module task with the following command.

```sh
python trace/stream_pool_cpu/prepare_kv.py "$output" "$inputs/vllm.tar.gz" "$revision" \
  --multi --host-module vllm/v1/core/sched/scheduler.py \
  --host-module vllm/v1/core/block_pool.py
```

Each path must identify an existing Python module under `vllm/v1/core/` in
the trusted archive, with a unique basename in the flat `kv_cache/` project.
Retain this complete directory even when a candidate changes only a subset.
The task freezes the module list in `profile.host_modules`. Inspect
`S0.modules` and `S0.changed` in `kv-observations.json` to distinguish the
allowed scope from the actual edit. A module absent from the loaded worker
cannot supply evidence for a task.

The controller reads each regular file once and checks the exact project
membership before opening the worker. Additional files, links, missing modules,
mixed device changes, altered interfaces or uncertain call targets stop S0.
The task reuses the L0 scheduler routing and changed-line analysis in memory.
The [source policy](kv_scope.py) compares the actual function bodies with
the archive. A candidate may edit multiple functions and extract ordinary
helpers, including methods called across modules with a known receiver.
For a new call, S0 follows the target and its callees, even when their
implementations are unchanged. Unknown receivers and external effects such
as a connector reset stop admission before CPU replay. A local alias or
direct argument-preserving helper can retain an existing call under the
original branch conditions. S0 tracks direct conditional exits before the
call and checks the bindings of names used in retained guards, including
the iteration sources of loops and comprehensions. It compares writes in
source order for each name, their enclosing branches, their positions
relative to guard reads and the origins of local aliases. Unpacking,
chained assignments, loop targets and assignment expressions contribute
to the same history. For a collection that controls a retained call, S0
also tracks in-place mutations through local aliases and the order of
those mutations relative to guard reads. A direct alias observes writes
through either name. For a derived condition such as `ready = any(rows)`,
S0 checks the collection at the point where the expression reads it.
An earlier mutation can change the result, whereas a later append leaves
an existing `list(rows)` snapshot unchanged. Removing a mutation from
the original also changes the history. A change to an independent copy or a
read such as `count` does not mutate the source. The same alias analysis
applies to augmented assignments and to stores and deletions through
attributes, indices and slices. For a new single-argument helper that
directly returns its argument, a list copy or a slice, S0 traces that
result back to the caller. Shallow copies can still share mutable elements.
A later write cannot change a completed top-level condition or loop.
Deferred generator expressions retain the longer observation interval.
Rebinding or deleting a local name alone
leaves the object intact. For an alias of a field, the history distinguishes
the field from unrelated attributes on its owner.
Each comprehension filter guards later filters, iterators and the result.
For deferred generators, the consumer controls whether the calls in the
generator run. Earlier comparisons in a chain can suppress later operands.
Nested returns, exceptions and jumps can suppress a later call or limit
its repetitions. S0 records these conditions, including breaks that prevent
the loop's else suite from running. An assertion reads the values available
at its own position. A subsequent assignment cannot change that observation.
Removing a guard requires a new check.
Imports, module initialization, class structure and existing signatures
remain fixed. No candidate registration or separate screening command is
needed. Existing L0 blocks, when enabled, still precede this command.

Freeze the following `commands.precheck` in the service plan. Allow enough
stage time for both replays, the inventory and isolation checks.

```json
["{python}", "-I", "-B", "{protocol}/host_kv.py", "{candidate}", "<inputs>", "{result}", "--seconds", "120", "--continue-on-coverage"]
```

Both workers use the same archive, prompt lengths, priorities and token
tapes. The unmodified reference must exercise all eleven cases. Only then
does the controller apply the previously checked bytes to the private
source tree and start the candidate worker. The observer checks the union
of baseline and declared module paths against independent file-open events.
The default inputs bound each case to 12 scheduler steps and one cache
group with 16-token blocks. At most three requests participate in a case.

| Cases | Observations |
| --- | --- |
| `chunk`, `mixed` | Prefill progress and block boundaries, a decode and prefill sharing one token budget |
| `shared`, `release`, `cancel` | Prefix identity, disjoint writes, release with a live reader and cancellation |
| `priority`, `arrival` | First admission under priority and arrival-time changes |
| `reuse`, `eviction` | A cached prefix hit and reuse of an evicted block for different tokens |
| `serial`, `pressure` | Identical token tapes with one slot or with two slots and two usable blocks |

Each snapshot reconciles physical IDs, live references and remaining capacity.
The observer walks the free queue in both link directions to detect duplicate
release, broken links or lost blocks. On resumption the ledger checks the
prompt, previous outputs, runner cursor and reconstructed block ownership.
The final outputs must agree across serial and preempted schedules and
with the reference. The token tape exercises scheduler state transitions
without executing a model.

## Coverage continuation

With the opt-in argument above, an audited candidate replay may return
the following exact receipt after a coverage gap.

```json
{"status": "completed", "screening": "INCONCLUSIVE", "dispatch": "continue", "reason": "untriggered"}
```

The other eligible reasons are `insufficient_coverage` (missing runner rows
or computed counts with verified block ownership, or a batch limit reached
after the last verified output) and
`stage_timeout` (the inner budget
expired at a scheduler boundary). The worker must exit cleanly with verified
isolation. Before classifying a gap the ledger checks physical references,
logical prefixes and writable ranges. A missing computed count requires
an independent start from the previous cursor or the runner offset. A
confirmed alias still fails. Missing evidence for a resumed request,
an unknown write extent, missing identity or
block evidence, an incomplete audit, a hard
timeout or uncertain cleanup stops dispatch. A verified violation retains
the regular `passed: false` result and consumes one round.

Harness checks the outer deadline and client cleanup, then reserves one
continuation in the attempt's exclusive `coverage-dispatch.json`. The next
applicable step and the service retain their own checks. Count screening
verdicts by `S2` in `kv-observations.json`, independently of the service
assessment. A continuation never supplies required passing pool evidence.
Omitting the flag keeps coverage gaps pending. The single-file command
below and existing frozen plans retain their original behavior.

Run the [isolated controls](../../tests/apps/test_stream_pool_host_kv.py)
with the prepared CPU environment.

```sh
INFERRSI_KV_CPU_INPUTS="<inputs>" python -m pytest tests/apps/test_stream_pool_host_kv.py tests/harness/test_service_coverage.py
```

## Attach the original single-file check to a service

Use this argv for `commands.precheck`, substituting the absolute CPU input
directory before freezing. Run the installed control interpreter with `-I` to
exclude candidate modules from the parent process.

```json
["{python}", "-I", "-B", "{protocol}/kv_precheck.py", "{candidate}", "<inputs>", "{result}", "--kv-overlay"]
```

The ordinary session deadline and `sampling.stage_timeout_seconds` bound the
whole command, including the isolation controls, inventory and replay. The
opt-in test uses a 600-second outer limit. The existing L0/L1 route stays
intact. A static-only result skips L1 device calls but still reaches this
task command once. No separate submission or round is created.

The worker receives no lease, model weights or service session. An independent
ledger checks prefix identity, writes and release while another reader is live.
The task records the S2 verdict and its reason in `kv-observations.json`.
The [service executor](../../src/inferrsi/harness/executor/serving/_attempt.py)
uses `passed` in `result.json` to decide whether the current round may continue.

| KV observation | S2 | Command receipt | Next step |
| --- | --- | --- | --- |
| Checks exercised successfully | `PASS` | Exit 0, `passed: true` | Continue to the remaining checks. |
| Confirmed violation | `FAIL` | Exit 0, `passed: false` | Reject the candidate before service startup or measurement. |
| Missing runner rows or computed counts, or an incomplete scenario sequence | `INCONCLUSIVE` | Exit 2, no receipt | Inspect the last observation and the remaining cases. |
| All cases drained but a required trigger was absent | `INCONCLUSIVE` | Exit 2, no receipt | Review the workload coverage. |
| Admission, isolation, audit or execution failed | `INCONCLUSIVE` | Nonzero exit, no receipt | Diagnose the failed check. |

The ledger records `drained: true` only after checking the final outputs,
request lifecycle and restored cache inventory. If a case drains without
exercising its trigger, its record retains `trigger not exercised`. When this
stops the replay before the next case, S2 reports `incomplete KV replay`.
A clean worker exit alone cannot establish coverage.

Every inconclusive result leaves the current round open for diagnosis.
The service stays stopped and no performance samples are collected.
None of these paths allocates a second round.
If the outer deadline kills the command, use the Harness execution record
alongside the interruption marker.

## Reproduce the controls

```sh
INFERRSI_KV_CPU_INPUTS="<inputs>" python -m pytest tests/apps/test_stream_pool_kv_precheck.py
```

The command test checks normal shared reads, distinct writable suffixes and
retention after the first owner finishes. Separate disposable copies alias a
different prefix, overwrite a shared block or free a live reader's block. Each
must fail for its specific reason. A single-slot replay prevents concurrent
sharing and must retain `INCONCLUSIVE` without producing a boolean receipt.
Fault copies pass through the same source admission as ordinary candidates.
The managed-service tests feed synthetic worker events into the ledger.
They remove runner rows or computed counts and suppress sharing in either
scenario, then check the receipt, service lifecycle, sampling and round counts.
