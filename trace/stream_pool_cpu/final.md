# Rehearse a CPU Final

**Synthetic contract data, not a hardware result.** This opt-in
[Slice 2.3 exercise](https://github.com/InferMatrixLab/InferRSI/issues/1687)
runs the [single CPU round](settlement.md) and at most one native retest in the
same session. Only slot A has a session. Slot B is an empty directory used by
the [existing replay](../../src/inferrsi/harness/manager/stream_pool/controller.py).
No scheduler installation, model, device lease or publication is involved.

## Run and inspect

Use Python 3.10 or later, Git, the project dependencies and local loopback
access. Run from the repository root. Each case creates its own directory.
Choose a parent outside existing pools, worktrees and session roots.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1"
runs=$(mktemp -d)
for name in normal lost-reply blocked no-candidate no-holder wrong-generation \
            l3-fail l4-missing unconfirmed-return
do
    python trace/stream_pool_cpu/rehearse.py "$runs/$name" --case "$name"
done
python trace/stream_pool_cpu/rehearse.py "$runs/lost-reply" --reconcile
```

If other roots already exist in the exercise, repeat `--exclude-root PATH`
for each 1A fixture, 2.1 registration, 2.2 submission, working copy and
session. Pass the same list in the same order on readback. The driver
adds all roots created inside the case automatically. The 2.2 operation
registers the Final pool as an exclusion before submitting its round.
An independently created 2.2 case lacks this binding. Start a fresh case
through [rehearse.py](rehearse.py) to include Final.

| Case | Requests | Executions | Expected evidence |
| --- | ---: | ---: | --- |
| `normal` | 1 | 1 | `matched`, all five checks pass, slot released |
| `lost-reply` | 1 | 1 | The same ID moves from pending to settled and incurs one charge |
| `blocked` | 1 | 0 | Explicit terminal response, `not_performed` |
| `no-candidate` | 0 | 0 | Native precheck rejects the round, projection returns `no_candidate` |
| `no-holder` | 0 | 0 | No active holder, projection returns `no_candidate` |
| `wrong-generation` | 1 | 1 | `reselect`, cost retained, slot isolated |
| `l3-fail` | 1 | 1 | `matched`, independent L3 fails, overall `FAIL` |
| `l4-missing` | 1 | 1 | Missing hidden evidence, overall `INCONCLUSIVE` |
| `unconfirmed-return` | 1 | 1 | Native cleanup passed, slot remains isolated |

Each control checks the specific projection, request and execution counts,
individual verdicts and slot disposition. An unrelated inconclusive outcome
fails the control.

The lost-reply adapter dispatches the native request on a worker thread,
drops its response and polls public status until it observes an in-flight
attempt. The exercise fails if that observation is missing. The blocked case
injects a terminal `deadline_exhausted` response and matching readback at
the public adapter boundary. It sends zero Final requests to the runtime.
Check `injected_direct_return` and `calls.forwarded` in the report. This
control does not demonstrate a native staged-session timeout.

## Evidence and accounting

- `plan.json` fixes the search ID and synthetic manifests before the CPU search.
  The independent L3 and hidden L4 inputs live in `holdout/`. They enter no
  search request. L4 binds the initial, acceptance-parent and candidate
  revisions to one synthetic workload. This single round uses the baseline
  as its acceptance parent. The exercise writes `holdout/receipts.json` after
  the native attempt becomes known. Standalone readback can only consume
  existing receipts. It never generates substitute holdout results.
- The adapter reads the slot, generation, logical protocol, search ID and
  source operation ID from the 2.2 input. It combines these fields with the
  selected target and native execution binding to construct the simulated
  L3, L4 and return receipts. Only the public native status and execution
  records attest the actual CPU retest.
- `settlement/` contains the complete source run. The example retains its
  S0, S2 and same-window canary gaps. Only the replay receives synthetic
  pool qualification. The native CPU candidate revision comes from the
  service project. The scheduler source revision is solely provenance.
- `final-pool/control/final/<search_id>/operation.json` is the durable
  [record](../../src/inferrsi/harness/records/stream_pool/final.py).
  Inspect `before`, `selection`, `pre_call`, any `reply`, `pending` and `after`.
  Compare the source attempt with the new native Final attempt. The pool
  operation ID appears in the native reason. The runtime assigns the attempt ID.
  The `script` covers selection. Append `final_event` to its events when
  present and call `replay(script)` to reproduce `projection` in memory.
  An empty `final-pool/.final-reserved/` directory marks the consumed right
  independently of the journal. Losing the journal or moving the control
  tree after dispatch blocks further delivery. Keep the entire pool intact.
- `report.json` captures the end of the example. Check `result.checks` for
  the native assessment, L3, L4, cleanup and return independently.
  `result.check_reasons` records failed or unverified checks. Only the
  identity projection can report `matched`. A passing rehearsal preserves
  `promotion_allowed=false` and `publications=0`.
- In `lost-reply/in-flight.json`, compare `after.pending.attempt_id` with
  the eventual `after.final_attempts[0].attempt_id` in the journal. The former
  has no settled attempt. The latter binds the charge to that same ID.
  `known_seconds` records native elapsed time. `budget_delta_seconds` records
  the change in session time remaining and includes overhead. Never sum the
  two. An unresolved operation retains the available Final window in
  `reserved_seconds`. A null count denotes uncertainty. A native session
  can also be blocked after an inconclusive execution. A unique settled
  attempt with service execution evidence incurs its charge in that state.
- This unprofiled exercise has a fixed deadline. Each remaining budget must
  be no greater than the previous observation. An increase blocks dispatch
  before Final. After dispatch, `budget_increased` isolates the slot and
  retains the reservation, known costs and `conflicting_remaining_seconds`
  for inspection. A later read cannot clear the conflict or repeat Final.

## Recover an existing case

Use `--reconcile` with the original root and exclusions. Read the returned
result and the journal for current status. The original report remains a
snapshot. Readback never opens another session, reselects a target or sends
another Final. A missing reservation fails closed. An active writer owns a
nonblocking lock. Wait for it to finish before reading back.

The [Manager](../../src/inferrsi/harness/manager/stream_pool/final.py)
persists the selection before dispatch. An interruption immediately after
that write can leave the request count unknown. Empty attempt lists, a lost
reply or a disabled Final action alone cannot establish zero execution.
Keep the reservation and slot isolated pending reconciliation. Conflicting
IDs or incompatible receipts require manual investigation. Never delete the
journal or issue a second Final to resolve uncertainty.

If the whole receipt file is initially unavailable, `awaiting_receipts`
preserves the charge and isolates the slot. Explicit readback can then
consume a matching file. A role missing from an observed envelope remains
inconclusive. An unconfirmed return can be supplemented by a matching return receipt
through explicit reconciliation. An earlier failure cannot be upgraded.
A contradictory failure accompanying a return prevents a passing verdict.
The `unconfirmed-return` example deliberately keeps supplying the
unconfirmed fixture. Unknown native cleanup keeps the slot isolated.

Run the [fault tests](../../tests/harness/test_stream_pool_final.py) and
[loopback integration tests](../../tests/apps/test_stream_pool_cpu_final.py)
with the same environment.

```bash
python -m pytest tests/harness/test_stream_pool_final.py tests/apps/test_stream_pool_cpu_final.py
```
