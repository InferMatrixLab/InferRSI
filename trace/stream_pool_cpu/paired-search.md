# Select a candidate across two CPU sessions

Run the [paired search tests](../../tests/harness/test_stream_pool_search.py)
from a checkout with the development dependencies installed. The service fixture
uses loopback sockets. S2 probe reports and interference observations are
synthetic. This exercise makes no device or performance claim.

```sh
python -m pytest -q tests/harness/test_stream_pool_search.py
```

## Search lifecycle

[PairedSearch](../../src/inferrsi/harness/manager/stream_pool/search.py)
takes a dedicated pool directory, an ordered mapping of two slot names to
native session directories, and a host runner for typed Manager requests.
Use the same runner as the [CPU rehearsal](rehearse.py). Start after both
sessions have established their baselines and before submitting any rounds.
The host resolves relative session paths and symbolic links when creating
the search. Each slot keeps its original directory identity.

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
retain their usual entry points. The CPU driver runs submissions synchronously.

Before any submission, call `search.abandon()` to retire the pool and
release its sessions. If binding was interrupted, reopen the same pool
and retry `start()` or call `abandon()`. Both operations can resume after
a partial write. If the journal was lost, use
`manager.unbind_service_sessions(sessions.values(), search_id, journal)`
with the original ID and journal path from the session's `service_controller`.
The Manager leaves other owners alone and keeps sessions with pending work,
rounds or Final attempts bound to their original search.

Reuse the operation ID after a lost reply. Recovery matches the dispatch ID
and original session before waiting for that attempt. An uncertain dispatch
without a matching native record blocks fresh submissions on both slots.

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
| Same original revision measured serially on both slots | Slot bias and one common reference. The native paired reducer merges bucket latencies before computing S4 rates. |
| Same control revision measured serially and concurrently on both slots | Per-slot interference relative to that slot's serial control. The host supplies values and start and end times for each run. |

Device groups must be disjoint. Serial measurements cannot overlap work
on the other slot. The parallel pair must overlap each other and run
outside the serial measurements. Distinct run IDs can disambiguate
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
Rounded percentages are for reporting. Ties keep the eligible search
incumbent across slots, then follow the declared slot order. Local parent
changes and refreshes never replace the common reference.
