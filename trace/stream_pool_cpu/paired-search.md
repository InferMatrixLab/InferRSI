# Select a candidate across two CPU sessions

Run the [search tests](../../tests/harness/test_stream_pool_search.py) and
[parallel driver tests](../../tests/harness/test_stream_pool_parallel.py)
from a checkout with the development dependencies installed. The service fixture
uses loopback sockets, real service processes and synthetic metrics and S2
reports. This exercise makes no device or performance claim.

```sh
python -m pytest -q tests/harness/test_stream_pool_search.py tests/harness/test_stream_pool_parallel.py
python -m pytest -q tests/apps/test_stream_pool_search.py
```

## Submit candidates from the CLI

The [CLI test](../../tests/apps/test_stream_pool_search.py) creates two
multistage sessions with the same baseline, then edits only
`scheduler/policy.py` in six candidate checkouts. The synthetic protocol
supplies the task-side quality check. Each submission and status query runs
in a fresh process. Run the six-candidate case alone from the checkout with

```sh
python -m pytest -q tests/apps/test_stream_pool_search.py -k across_processes
```

The commands below show the same sequence from the fixture directory.
The two limits of 1 apply only to these synthetic measurements. For a project,
use the [task's limits and real device groups](../../docs/guides/operations.md#search-across-two-local-sessions).

```sh
export INFERRSI_POOL_ROOT="$PWD/pool"
inferrsi stream-pool search \
  --slot A A/campaign cpu-a --slot B B/campaign cpu-b --lease-dir leases \
  --calibration-limit a 1 1 --calibration-limit b 1 1
inferrsi stream-pool search --candidate c1 --hypothesis "Policy 1" \
  --candidate c2 --hypothesis "Policy 2"
inferrsi stream-pool search --candidate c3 --hypothesis "Policy 3" \
  --candidate c4 --hypothesis "Policy 4"
inferrsi stream-pool status
inferrsi stream-pool search --candidate c5 --hypothesis "Policy 5" \
  --candidate c6 --hypothesis "Policy 6" --finish
```

Both synthetic latency metrics use the sequence 80, 90, 75, 60, 65, 70.
After two batches, check that `phase` is `open`, `best` points to B's second
round and `final` is null. Once closed, `final.source_attempt_id` matches
that round's `attempt_id`. Repeating `--finish` returns the same receipt.
Submitting all six groups together selects the same winner.

For interrupted submissions, look up the ID under `operations` and repeat
the corresponding group with `--operation-id ID`. A native `--retry-of`
starts another attempt on the same session. Replaying an already settled
operation checks its identity without taking a place in the next batch.
When one session reaches its round limit, new candidates use the other
comparable session. The pool stores its bindings in
the existing `control/operation.json` journal. Status reads the last published
record, including results awaiting batch settlement, without taking a lease.

## Search lifecycle

[PairedSearch](../../src/inferrsi/harness/manager/stream_pool/search.py)
takes a dedicated pool directory, an ordered mapping of two slot names to
native session directories, and a host runner for typed Manager requests.
Use the same runner as the [CPU rehearsal](rehearse.py). Start after both
sessions have established their baselines and before submitting any rounds.
The host resolves relative session paths and symbolic links when creating
the search. Each slot keeps its original directory identity.

### Run the two slots together

The [parallel driver](../../src/inferrsi/harness/manager/stream_pool/parallel.py)
accepts an iterable of batches. Each maps the participating slots to
`submit` arguments. Use the host's shared lease directory outside the pool
and both session roots. The host supplies the task's per-metric bias and
interference limits.

```python
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.manager.stream_pool.parallel import run_search
from inferrsi.harness.manager.stream_pool.search import PairedSearch

search = PairedSearch(pool, sessions, run=run)
batches = [
    {
        "A": dict(operation_id="a1", candidate=first, hypothesis="Reduce copies"),
        "B": dict(operation_id="b1", candidate=second, hypothesis="Fuse operations"),
    },
    {"B": dict(operation_id="b2", candidate=third, hypothesis="Reuse buffers")},
]
closed = run_search(search, batches, devices={"A": "cpu-a", "B": "cpu-b"},
                    lease=DeviceLease(lease_dir), limits=limits)
```

With `limits`, the driver runs the original revision as a calibration
control. It reuses serial baseline launches bound to the same groups when
available. Otherwise it measures the groups in sequence. It then repeats the
control concurrently. Each replay uses the native two-launch baseline in
`calibration/attempt-*` under the session, outside the round history.
The pool records run IDs, service lifetimes and measurement windows in the
frozen plan. Concurrent controls need overlapping measurement windows.
The interval between cold launches gives no evidence of interference.
Supply `calibration=...` to reuse an existing set of observations.
Without comparable evidence the driver runs the inputs serially on the
first available slot in the declared order.

When reopening a search, `run_search` checks a sequence of explicit batches
in full before recovery. In comparable mode, each operation ID must keep
the same slot and round options, including across batches. In single-slot
fallback, an existing ID follows its recorded slot regardless of the batch
key. Older journals can verify only the fields they recorded.

Generators can build the next batch from earlier results. On an open search
the driver checks the first yield before recovery. It checks each later
batch before admitting any of its requests. A conflict in a later yield
leaves earlier batches in place. A closed search never advances the generator.

The Manager admits one candidate at a time under the pool lock. It saves
the actual retained snapshot, attempt and device group before the next
admission. The two sessions then continue their admitted attempts outside
the pool lock via `RecoverSession`. Each service receives its own
`INFERRSI_SERVICE_DEVICES` and local workspace. The group must fit the
host's visibility mask for that runtime. Native cold services and Box
residents retain their own device locks. The driver retires idle residents
after each round and before probing a reopened slot with no pending attempt.
Box cold fallback and independent Final take the group lease for their
execution. The CPU fixture simulates the idle owner's lock, assigns ports
at launch and checks both service processes' measurement intervals.

Each completed batch updates the search incumbent. An interrupted batch
keeps the previous incumbent while accepted results are recorded. Replay
the batch with the same operation IDs to finish it. A replay may include
completed batches. Their operation IDs are saved with the incumbent so
replaying them cannot promote a result from a later partial batch.
By default, exhausting the iterable stops submissions and drains the search.
Pass `end_search=False` to keep accepting batches across calls. To finish
later, call `run_search` with the remaining batches or an empty iterable
and the default `end_search=True`.
Only the winner's original session may run Final. The driver releases
the losing group before Final and the winning group after cleanup.
With no eligible winner it releases both and skips Final.
Cancellation leaves the search resumable. Reopen the same pool with the same
sessions, device groups and lease directory. The driver reconciles pending
attempts on their original groups before new work. For a reserved Final it
reads the original receipt or recovers the matching native attempt. It
never dispatches a second Final. An unconfirmed cleanup keeps the affected
group quarantined. Before each calibration launch can spawn a process,
the Manager saves its attempt, service and run IDs in `calibration/pending.json`.
For `cold_device_lease`, the Manager reserves the declared device once in
`INFERRSI_BOX_LEASE_DIR`. Each launch uses that lock, records its identity
in the quarantine owner and must confirm cleanup before the next launch.
Box calibration uses the session's `box_round.lease_dir`, even when the pool
lease directory differs.

Each calibration attempt keeps a copy of the group and launch IDs in
`control.json`. Its `binding` field marks the next launch while the Manager
updates `pending.json` and the cold owner. The Manager removes that field
before the precheck can start. Recovery checks all earlier launches even
when interrupted during this update. Once a launch can start, recovery
requires its matching request, execution, process owner and stop receipts.

Cleanup can finish before the Manager removes `pending.json`. On retry the
Manager locks the whole original group, reacquiring already returned devices
and checking the owner of each remaining reservation. A busy device, a
different owner or missing cleanup evidence blocks recovery and leaves
the remaining reservations in place. Older records with launches but no
lease directory still require the original owner on every device. An empty
iterable requests completion after recovery.

### Drive the synchronous interface manually

```python
from inferrsi.harness.manager.stream_pool.search import PairedSearch

search = PairedSearch(pool, sessions, run=run)
search.start(devices=devices, calibration=calibration)
for batch in batches:
    for slot, operation_id, candidate, hypothesis in batch:
        search.submit(slot, operation_id, candidate=candidate, hypothesis=hypothesis)
    search.settle()
closed = search.settle(end_search=True)
if closed["best"]:
    search.finalize(closed["best"]["slot_id"])
```

At startup the Manager binds both sessions to one search ID and one locked
journal in `control/operation.json`. This journal holds the frozen plan,
attempt bindings, incumbent and Final reservation. A second pool cannot
claim either session. For a bound session the Manager checks each round
and Final against the active dispatch in that journal. Standalone sessions
retain their usual entry points. Direct `submit()` calls remain synchronous.
The manual host retains control of device assignment and leases.

Before any submission, call `search.abandon()` to retire the pool and
release its sessions. If binding was interrupted, reopen the same pool
and retry `start()` or call `abandon()`. Both operations can resume after
a partial write. If the journal was lost, use
`manager.unbind_service_sessions(sessions.values(), search_id, journal)`
with the original ID and journal path from the session's `service_controller`.
The Manager leaves other owners alone and keeps sessions with pending work,
rounds or Final attempts bound to their original search.

Reuse the operation ID after a lost reply. Recovery matches the dispatch ID
and original session before waiting for that attempt. A failed deferred
submission can be retried when native status confirms no pending attempt
and an unchanged session history. An uncertain dispatch without a matching
native record blocks fresh submissions on both slots.

An in-flight attempt reserves its snapshot for this search. Both an accepted
result and a measured `FAIL` keep that reservation after settlement. The
Manager compares the retained candidate files against the journal before
publishing a new round. Reusing those files under a new operation ID on
either slot raises `snapshot_already_measured` without spending a round.
A rejection before measurement releases the reservation. An inconclusive
attempt can still use the native `retry_of` path. The
serial and parallel calibration controls are separate from candidate rounds.

Settlement uses the native acceptance chain, current reference epoch, formal
measurement and quality receipts, and multi-stage replay including applicable
S0 and S2 checks. Replay verifies the retained snapshot against the screening
receipts and the pool checks its identity against the original operation.
Losing evidence can disqualify a result without freeing its snapshot for
another score. Settlement considers every eligible acceptance in the current
epoch, including earlier candidates displaced in local ranking. The
original single-round audit index retains its own gap reporting.

Closing first stops submissions, then drains the last batch. An interrupted
drain can resume with `settle()`. A temporary idle period leaves the search
open. An early close under an unfinished native `exact` round policy
returns the search to the open state. With no eligible candidate the
journal records a skipped Final. Otherwise the pool rechecks the frozen
winner and saves its reservation before dispatch. The original session
uses that attempt's retained candidate and parent for Final. Its local
`best` remains unchanged. If the local selection is missing, the pool
reports a conflict before reserving Final. A retry after dispatch reads
back the original Final. The three-round
test loses the winner's reply and checks the actual Manager calls across
reopening the search. The losing session receives zero Final requests and
the session holding the second-round winner receives one.

## Calibration and selection

The [calibration fixture](../../tests/harness/test_stream_pool_search.py)
shows the input shape. Supply a device group per slot and designate the
two serial baseline sessions explicitly. The initial sessions may serve both
purposes. Reusing a previous pair also requires a valid `valid_until` Unix
timestamp, matching devices, original revision, task, workload, quality and
scoring protocol. Live sessions and reused baselines must agree on the
interpreter, evaluation prefix and command templates for precheck, service
launch, readiness, warmup, measurement, quality and any screening checks.
Because `{protocol}` expands inside each session, the pool compares the
relative file names and bytes of both live protocols and both serial baseline
attempts. Missing, unsafe or different inputs force single-slot fallback.
The journal stores neither protocol contents nor file fingerprints. Settlement
checks the live protocols again and compares any repaired inputs with the
original reference, even when both slots made the same repair.
Keep slot bindings in `devices`. Session paths expand locally from the same
templates. The display label `conditions.id` may differ. Reopening an active search
with changed devices disables cross-slot ranking in `comparison`. The
original calibration stays in `plan` for inspection.

| Measurement | Use |
| --- | --- |
| Two cold launches in each native baseline | Each slot's spread on the common scale. The larger spread sets the tie band per metric. |
| Same original revision measured serially on both slots | Slot bias and one common reference. |
| Same control revision measured serially and concurrently on both slots | Per-slot interference relative to that slot's serial control. The host supplies values and start and end times for each run. |

Device groups must be disjoint. Serial measurements cannot overlap work
on the other slot. The parallel pair must overlap each other and run
outside the serial measurements. If a serial or parallel control supplies
`windows`, each window must have finite timestamps and satisfy
`service_start <= start < end <= service_end`. An empty list or invalid
window forces fallback. If either parallel control supplies windows, both
must supply them and at least one pair must overlap. Distinct run IDs can disambiguate
concurrent observations with identical timestamps and values.

Supply task-calibrated bias and interference limits per ranked metric.
Changes use percentage points relative to the common reference for ranking
and bias, or the serial control for interference. Absolute objectives at a
zero reference retain native units. Missing controls, incompatible calibration
or an exceeded limit yield `INCONCLUSIVE` for cross-slot comparison. Use
the first available slot in the declared order. Once work starts on that
slot, fallback stays there even if an earlier slot becomes available.
Native metric priorities select among its eligible candidates. An unused
slot can go offline without blocking settlement. No cross-slot gains are reported.

The plan freezes metric order, directions and the largest cold-launch
spread in native units (`tie_native`, an exact fraction). A shared reference
gives all candidates the same scale, so comparing their original values
against this spread preserves normalized gain order. The pool uses the
decimal observations for inclusive tie, bias and interference comparisons.
For ordinary metrics, both slot means and their common reference stay exact
from the cold-launch readings through the bias check. S4 rates still use
the native paired reducer to merge bucket latencies before computing the rate.
Rounded percentages are for reporting. Ties keep the eligible search
incumbent across slots, then follow the declared slot order. Local parent
changes and refreshes never replace the common reference.
