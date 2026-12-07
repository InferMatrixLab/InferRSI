# H01 RunStore re-entry verification

This pilot checks the [D021 re-entry table](../../docs/contracts/isolation-errors-and-cli.md#3-request-re-entry-and-crash-result-table-digest-first-then-state-a-free-lock-is-never-treated-as-not-started)
for one local RunStore, one attempt, two callers and up to two committed record
versions. [Issue #403](https://github.com/InferMatrixLab/InferRSI/issues/403)
records the accepted scope and historical revisions.

## Model and observed behavior

The model assumes atomic SQLite commits, serialization of write transactions,
and automatic release of POSIX file locks when the owning process exits. A
lock probe can report held, free or unknown independently of a stored owner
identity. The model retains that identity after a committed registration.
The enumerated state graph checks safety across the bounded orderings.

| Model actions | Source boundary | CPU observation |
| --- | --- | --- |
| Begin and commit registration, return Claim | `RunStore.claim` acquires the owner lock before inserting the row and returns the Claim after commit | Child exits before or after the registration commit. The retry and subsequent read-only SQLite snapshot show whether an owner was registered. |
| Begin and commit append, read back, issue Ref | `Claim.commit` calls `RunStore._append`, then reads the committed record and returns it | Child exits before append commits, after append commits, or after the Ref has returned inside the child. The parent compares the fixed version, Ref and payload bytes on retry. |
| Exit, release and probe lock | `Claim.release` drops the lock and `_lock_held` probes it | A child holds the lock until signaled or exits at the fixture boundary. One controlled probe returns unknown while a real owner holds the lock. |
| Retry | `RunStore._reenter` applies the digest and durable-state rules | The parent records the returned Claim, RecordRef or public error, the latest Ref on errors, and the owner identity and recorded bytes before and after each call. |

The [runtime methods](../../src/inferrsi/harness/records/_run_store.py) run in
a temporary local store using the existing
[child fixture](../../tests/harness/run_store_child.py). The crash hooks select
schedule boundaries. Interrupted internal transitions, including SQLite's
uncommitted writes and readback before Ref issuance, are inferred from the
hook location. The trace projection uses the checkpoint, lock observation,
request digest relationship, returned outcome and committed state. Record
identity and exact bytes are checked separately before projecting versions.

## Run locally

Use an editable InferRSI checkout with its development dependencies, Java and
the [TLA+ v1.7.4 release jar](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).
On a local POSIX filesystem, from the repository root run:

```bash
python -m tools.check_run_store_reentry \
  --tlc-jar /path/to/tla2tools.jar \
  --output /path/to/runstore-reentry.json
python -m pytest tests/harness/test_harness_run_store.py
```

The JSON receipt includes input digests and versions, the search bounds and
state counts, the model counterexample actions, and the actual observations
with record versions and hashes. The command fails if TLC rejects the
reference model, a control misses its expected invariant, or a trace
projection is absent from the legal model observations. TLC runs offline as
an optional development check.

## Reproduce the controls

| Case | Call sequence | Expected observation |
| --- | --- | --- |
| Model mutation `MutReclaimFreeLock` | A commits registration and exits. B retries the same digest with a free lock. | A second Claim violates `OneRegistration`. The reference implementation returns `RecoveryRequired`. |
| Historical ordering `BugLockBeforeUnknown` | A appends a running record with `side_effect_unknown=true` and keeps holding the lock. B retries the same digest. | `AttemptInProgress` violates `UnknownBeforeLock`. The fixed implementation returns `RecoveryRequired` with the original latest Ref. |

Create worktrees at the two historical H01 revisions from the accepted
decision on #403. The fixed historical revision, `12ade596`, supplies the
test at `tests/test_harness_run_store.py`. Run that test twice from the
`12ade596` worktree and switch the imported `src` through `PYTHONPATH`.
The empty pytest config keeps the fixed worktree from overriding that choice.

```bash
before=25e30ac0fa69ff6dd4c3bb7f55c3d99f2b02f666
after=12ade59689e568bd8f577420d0fa38ebdde285a2
git fetch https://github.com/InferMatrixLab/InferRSI.git "$before" "$after"
git worktree add --detach /path/to/before "$before"
git worktree add --detach /path/to/after "$after"
cd /path/to/after

historical_test=tests/test_harness_run_store.py::test_reentry_of_unknown_side_effect_is_recovery_required_even_with_owner_lock
PYTHONPATH=/path/to/before/src python -m pytest -c /dev/null -q "$historical_test"
PYTHONPATH=/path/to/after/src python -m pytest -c /dev/null -q "$historical_test"
```

The historical test expects to fail with `AttemptInProgress` on the before
revision and pass on the after revision. The free-lock mutation is a model
control. The corresponding CPU trace uses the current runtime.

The pilot leaves H02 execution, cross-system effects, power-loss durability,
network filesystems and Windows lock behavior outside its bounds. The CPU
probe samples selected schedules. TLC explores the finite model.
