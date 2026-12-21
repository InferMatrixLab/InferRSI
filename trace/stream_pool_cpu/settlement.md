# Settle one synchronous CPU round

This opt-in [Slice 2.2 example](https://github.com/InferMatrixLab/InferRSI/issues/1687)
uses the [external CPU service](../external_service_cpu/README.md). It submits
one change from an integer loop (A) to its exact closed form (B). The
[host fixture](profile.json) supplies the order candidate ID, source revision
and manifest identity for traceability. The CPU service executes its own two
Git revisions. It does not load the scheduler change.

**Synthetic contract data, not a hardware result.** This exercise checks
identity, settlement, accounting and cleanup. It grants no promotion and
does not run a Final, request a device or publish a result.

For the [Slice 2.3 Final rehearsal](final.md), start with its own entry point.
It reserves a separate Final pool before starting this same CPU search.

Both command-line examples measure the local CPU during preparation. The
integration tests supply fixed calibration samples for the target review so
that concurrent workloads cannot change the planning inputs. The Manager
still checks the revision, protocol and gain target. Both paths run the
loopback service and measure the actual attempts.

## Reproduce

Run from the checkout with Git, Python 3.10 or later, the project dependencies
and a working loopback interface. Use an isolated local directory. No external
engine, weight files or scheduler replay inputs are needed.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1"
runs=$(mktemp -d)
python trace/stream_pool_cpu/settle.py "$runs/normal"
python trace/stream_pool_cpu/settle.py "$runs/lost" --case lost-reply
python trace/stream_pool_cpu/settle.py "$runs/rejected" --case rejected
```

Each invocation requires a new directory. Where other pools or workspaces
exist, pass `--exclude-root PATH` for **each** existing 1A replay root,
2.1 candidate root, other worktree and session. Paths must be disjoint
existing directories. The example includes its own worktree and session
automatically. The caller must prevent other writers from accessing this
session. The pool lock only coordinates users of this pool.

| Case | Native and pool observations |
| --- | --- |
| `normal` | One committed round and one targeted readback. The selected native attempt remains ineligible for pool promotion. |
| `lost-reply` | The adapter drops the synchronous response after saving it as external evidence. Public status identifies the operation, with no second submission. |
| `rejected` | The candidate fails precheck. The service is skipped, the native verdict is `FAIL` and the collector reports `cleanup.service = "not_performed"`. |

The example repeats delivery of the identical reservation. It compares both
the report and the public call counts. A nonzero example exit signals an
unexpected outcome. The negative control's CLI exit code of 2 is expected.

## Inspect the evidence

- `pool/control/operation.json` binds the operation, physical roots, slot
  generation, revisions, protocol, reference epoch, diagnosis, original
  search budget and a unique hypothesis before submission. A conflicting
  delivery is retained separately and cannot displace the original.
- `evidence/` retains the public request responses. Compare
  `EvaluateSessionRound-1.json`, `SessionStatus-2.json` and `WaitSession-1.json`.
  The single new round must match the registered hypothesis, candidate
  revision and attempt. The wait explicitly targets that attempt. Its
  top-level, observation and execution binding IDs must agree. The
  `wait_target` echo has no evidentiary value.
- `report.json` separates native verdict, selected identity, slot disposition
  and pool eligibility. `known_seconds` is the native attempt duration.
  Remaining search time also reflects elapsed wall time. The single
  `charge_attempt` identifies the settled debit. Do not deduct it again
  from the native budget. `charge_pending` preserves the reservation when
  execution is unresolved. A reported duration must agree with the bound
  wait and the final public status. An increase in the remaining search
  budget or a duration conflict keeps the slot isolated.
- `native_cleanup_verified` records the service evidence independently of
  slot release. `cleanup_verified` also requires the targeted v1 record to
  agree on cleanup and the stop or precheck outcome. The native candidate
  ID must match across these records and the selected native best. The host
  candidate has a separate identity.
- `evidence/bound.*` and, for the successful paths, `evidence/missing.*`
  retain the [v1 requests and outputs](../../docs/guides/operations.md#collect-settled-service-records),
  command lines, stderr and exit codes. Raw local evidence includes absolute
  paths and process metadata. Review and redact it before sharing.

After the writer stops, independently replay the two read-only checks.

```bash
python -m inferrsi stream-pool collect --request "$runs/normal/evidence/bound.request.json"
python -m inferrsi stream-pool collect --request "$runs/normal/evidence/missing.request.json" || test "$?" -eq 2
```

The bound CLI returns 0 and `observed`. The second returns 2 and `pending`.
The native wait raises `ValueError` for the same unknown attempt. Preserve
the session and record gaps and all three pool gaps (S0, S2 and the
same-window canary), even when the native attempt was selected.

## Recovery and isolation

The [driver](../../src/inferrsi/harness/manager/stream_pool/synchronous.py)
uses public Manager requests. It never reads private session files. A
surviving reservation permits reconciliation only. A known pending attempt
can enter `RecoverSession` only when native status explicitly requests
recovery without relaunch. Supply an independently verified cleanup receipt
to `run_one` if required. Never assert an empty process domain to force
recovery. Leave an unresolved slot isolated with its known consumption and
outstanding reservation. Reusing the same directory for a new run or
deleting the reservation destroys the evidence required for reconciliation.

An ordinary duplicate returns the cached result. If `reconcilable` is true
after a timeout, a live worker or an unsettled exit, resume with the original
roots, identity and request adapters. Reconciliation refuses a missing
reservation and cannot clear conflicting evidence or repeat submission.

```python
result = run_one(
    pool, session, project, identity, other_roots=excluded,
    run=run, collect=collect, reconcile_only=True,
)
```

When `recovery_required` is true, pass `cleanup_receipt=proof_path` to the
same call if native recovery requires proof. The driver checks the current
pending attempt before requesting recovery. The latest observation can
still describe the baseline at that point. After a process interruption,
only the published `operation.json` determines ownership. Temporary files
left by the atomic writer never participate in settlement or accounting.

### Decide when to reconcile

- **`awaiting_revision`**. A pending row may identify an attempt before
  native checks bind its source. Keep the slot isolated. The driver pins the
  attempt and neither waits nor requests recovery until the public revision
  and repository match the reservation. This example leaves static checks
  disabled and cannot attest a different repository sealed by a worker.
- **`unreadable_collection`**. Keep the original CLI request, raw stdout,
  stderr and exit code. Use a fresh capture name for the explicit retry,
  such as `reconciled`. The original charge remains attached to the attempt.
  A decoded v1 record with conflicting evidence remains isolated.
- **`round_not_visible`**. When `operator_action` is `inspect_submission`,
  stop polling. Compare the registered operation, hypothesis and diagnosis
  with the adapter's delivery log and the public `SessionStatus`. The
  journal records the submission exception class when available. A rejection
  exception and an empty round list alone cannot prove zero execution.
  If a matching attempt becomes visible, reconcile the original operation.
  Otherwise end the exercise as `INCONCLUSIVE`, retain the reservation and
  evidence for manual accounting, and leave the slot isolated. Never delete
  the journal, resubmit the candidate or refund the budget on that basis.

The [fault tests](../../tests/harness/test_stream_pool_synchronous.py)
exercise mismatched attempts, uncertain delivery, stale generations,
recovery and missing cleanup. The [integration tests](../../tests/apps/test_stream_pool_cpu_session.py)
also interrupt the real candidate between measurement and quality checks
and truncate a successful CLI response before decoding.
The pool must neither resubmit nor invoke collection on a blocked result.
