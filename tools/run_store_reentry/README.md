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

Each child fixture runs against an isolated local store. The checker follows
one model path for the ordered calls in each fixture, with internal steps
between visible responses. The live two-version fixture observes the running
record, the finished record under the same owner, and replay after release.
It checks that the append preserved the first record and owner.

Crash hooks identify the boundary for internal transitions such as uncommitted
SQLite writes and readback before Ref issuance. The calls project the
checkpoint, lock observation, digest relationship, outcome and committed
state. The observer also checks the original Ref and the stored bytes.

## Run locally

Use an editable InferRSI checkout, development dependencies, Java and the
[TLA+ v1.7.4 release jar](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).
Run from the repository root on a local POSIX filesystem so both processes
load RunStore from the fixture checkout.

```bash
python -m tools.check_run_store_reentry \
  --tlc-jar /path/to/tla2tools.jar \
  --output /path/to/runstore-reentry.json
python -m pytest tests/harness/test_harness_run_store.py tests/harness/test_run_store_reentry_tool.py
```

The v2 receipt records the checkout revision, source and input digests, search
bounds, ordered traces, observed versions and hashes, and counterexamples.
TLC runs offline as an optional development check.

Each invocation that acquires the receipt lock atomically publishes a fresh
`run_id` with `status: running` before evaluating. It then replaces that
record with the result of the same invocation. A handled error publishes
`status: error` and an invalid receipt. An interrupted process can leave a
`running` receipt. The sibling `.lock` file serializes writers by refusing a
competing invocation while a run is active.

Check the exit code, schema and `run_id` when using the receipt. In v2,
`receipt_valid` describes evidence collection, and `property_result`
describes the outcome. A completed search with an unmatched trace produces a
valid `FAIL` receipt. The previous v1 flag combined these meanings.

| Exit code | v2 result |
| --- | --- |
| 0 | `PASS`. Every observed trace has a model path and all controls behaved as expected. |
| 1 | `FAIL`. The completed search found no path for one or more observed traces. |
| 2 | `INCONCLUSIVE`. The run could not complete evidence collection or validate a control. |

## Reproduce the controls

| Case | Call sequence | Expected observation |
| --- | --- | --- |
| Model mutation `MutReclaimFreeLock` | A commits registration and exits. B retries the same digest with a free lock. | A second Claim violates `OneRegistration`. The reference implementation returns `RecoveryRequired`. |
| Historical ordering `BugLockBeforeUnknown` | A appends a running record with `side_effect_unknown=true` and keeps holding the lock. B retries the same digest. | `AttemptInProgress` violates `UnknownBeforeLock`. The fixed implementation returns `RecoveryRequired` with the original latest Ref. |
| Reversed release | Reorder the observed calls of the finished fixture so the released response precedes the held responses. | Both endpoints may be reachable, but TLC finds no path that visits them in this order for the same attempt. |

Create worktrees at the two historical H01 revisions from the accepted
decision on #403. The fixed historical revision, `12ade596`, supplies the
test at `tests/test_harness_run_store.py`. Run that test twice from the
`12ade596` worktree and switch the imported `src` through `PYTHONPATH`.
The empty pytest config keeps the fixed worktree from overriding that choice.
The wrapper verifies the imported file after pytest collects the test.

```bash
before=25e30ac0fa69ff6dd4c3bb7f55c3d99f2b02f666
after=12ade59689e568bd8f577420d0fa38ebdde285a2
git fetch https://github.com/InferMatrixLab/InferRSI.git "$before" "$after"
git worktree add --detach /path/to/before "$before"
git worktree add --detach /path/to/after "$after"
cd /path/to/after

historical_test=tests/test_harness_run_store.py::test_reentry_of_unknown_side_effect_is_recovery_required_even_with_owner_lock
run_historical() {
  PYTHONPATH="$1/src" python - "$1/src" "$historical_test" <<'PY'
from pathlib import Path
import sys

import pytest

class SourceCheck:
    def pytest_collection_finish(self, session):
        actual = Path(sys.modules["inferrsi.harness.run_store"].__file__).resolve()
        expected = (Path(sys.argv[1]) / "inferrsi/harness/run_store.py").resolve()
        if actual != expected:
            pytest.exit("the test imported a different RunStore source", returncode=2)

raise SystemExit(pytest.main(["-c", "/dev/null", "-q", sys.argv[2]], plugins=[SourceCheck()]))
PY
}
run_historical /path/to/before
run_historical /path/to/after
```

The historical test expects to fail with `AttemptInProgress` on the before
revision and pass on the after revision. The free-lock mutation is a model
control. The corresponding CPU trace uses the current runtime.

The pilot leaves H02 execution, cross-system effects, power-loss durability,
network filesystems and Windows lock behavior outside its bounds. The CPU
probe samples selected schedules. TLC explores the finite model.
