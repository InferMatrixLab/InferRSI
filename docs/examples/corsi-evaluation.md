# Evaluate a CPU answer with CO-RSI

Use an installed InferRSI wheel and the **corsi** bundle in the same Linux
x86-64 CPython 3.11 environment. This example uses the pinned
[CO-RSI 0.0.1 revision](https://github.com/openJiuwen-ai/co-rsi/tree/2b6556770586e130d79762999679bf1f0e49e21b).
A **base** installation can verify existing receipts. No credentials, model,
GPU or NPU are needed. Execution and verification are offline.

## Run from an empty directory

Follow the [bundle installation](verified-wheels.md#user-installation) with
`profile=corsi`. Keep the virtual environment on PATH for the following blocks.
Create one **new absolute state path per candidate and context** under a
trusted local directory. Keep it at the original location on disk.

```sh
set -eu
unset PYTHONPATH
work=$(mktemp -d)
printf '2921\n' > "$work/pass"
printf '0\n' > "$work/fail"
inferrsi corsi evaluate --state "$work/a" --answer "$work/pass" --context first > "$work/a.json"
inferrsi corsi evaluate --state "$work/b" --answer "$work/fail" --context first > "$work/b.json"
inferrsi corsi evaluate --state "$work/c" --answer "$work/pass" --context other > "$work/c.json"
cat "$work/a.json" "$work/b.json"
```

CO-RSI captures the answer and a context note. Only `answer.txt` reaches
the trusted CPU worker. The Target calls InferRSI `prepare`, `execute` and
`assess`. The Evaluator passes the receipt to `Benchmark.grade`, which
checks the installed module paths, versions and original records before
consuming `p1/C`. The JSON score comes from the upstream report. It checks
this one integration and has no standing as a benchmark or performance claim.

| File | Answer | Context | execute_exit | assess_exit | C | Eligibility | Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a.json | `2921\n` | first | 0 | 0 | PASS | eligible | 1 |
| b.json | `0\n` | first | 0 | 8 | FAIL, `response_mismatch` | ineligible | 0 |
| c.json | `2921\n` | other | 0 | 0 | PASS | eligible | 1 |

All three return outer exit 0, `status=completed`, and exactly one successful
`execute` and `grade` in `stages`. `runtime` reports the modules seen in the
grader. Compare `output` in a and c. They share a candidate SHA-256, but
their snapshot, attempt and execution record differ. Mixing their receipts
must fail even when the answers match.

## Verify after losing stdout

Use your independently retained state location and original frozen inputs.
`expected.json` is saved **before** execution from the selected snapshot,
task, content, repetition, context and candidate bytes. `receipt.json` is
the v1 `output` object saved before the CLI prints. Preserve both files as
canonical inferrsi-json-v1 bytes. The full CLI response is a different
document. Treat the state, store and expected identity as trusted inputs.
A matching receipt establishes consistency within that boundary. Save
copies outside the state directory while the producer is trusted. Use
those same copies later, even if stdout has been lost.

```sh
mkdir "$work/consumer"
cp "$work/a/expected.json" "$work/a/receipt.json" "$work/consumer/"
cd "$work/consumer"
inferrsi corsi verify --state "$work/a" \
    --expected expected.json --receipt receipt.json
```

This opens the original store read-only. It returns `verified` with the
verified output and no score. It needs neither CO-RSI nor a working directory
from the producer. It checks the namespace, original request bytes, bound
request digest, prepared, record and assessment references, attempt and
candidate against the committed execution and archived assessment. Outcomes,
exit codes, reasons and eligibility must match in full. A missing field,
unknown schema version or incoherent reference gives `rejected`.

## Interpret failures and recover

Read the JSON on stdout and diagnostic on stderr. The outer exit describes
the caller. The inner exits describe execution and independent assessment.

| Outer exit | Status | Next step |
| --- | --- | --- |
| 0 | `completed` or `verified` | Check the verdict. A completed FAIL has score 0. Verification issues no score. |
| 2 | `not_run` or `rejected` | Fix the input or use a fresh verified installation. Missing or mismatched packages and unsupported platforms fail before a new state or attempt. |
| 3 | `failed` | Keep the receipt. A missing controller input (3) or failed worker (7) yields assessment 9, INCONCLUSIVE, no score. |
| 4 | `unconfirmed` | Keep this state and its references. Inspect the original attempt before recovery. No score. |

An unreadable answer or an empty context returns 2 before inspecting any
existing attempt. A readable answer or context that disagrees with the
original request returns 4. Keep the original state in both cases.

If only stdout was lost, use `verify`. If a publication was interrupted
before `receipt.json` was saved, preserve `host/execute.json` and
`host/binding.json`. Repeat the **identical** `evaluate` command for that
state, candidate and context. The reader first checks the original store.
Only `phase=finished`, `side_effect_unknown=false` and a fully matching
binding allow the original request with a fresh output ID. This includes
failed terminal records. The attempt and `record_ref` stay unchanged.
An existing complete receipt is rechecked and reused. An unreadable,
in-flight, unknown or mismatched attempt stays unresolved. Never submit a
fresh attempt as recovery.

## Migration and regression checks

The [old checkout module](../../tools/experiments/corsi_evaluation.py)
prints a migration notice and exits 2. Its multi-candidate directories use
different identities. Keep that checkout with existing runs for recovery.
Apps can retire the notice after one release cycle without regressions.

[CPU and real Evaluator tests](../../tests/examples/test_corsi_evaluation.py)
retain the two original answers, invalid bytes, missing input, worker exit
17, contradictory evidence, swapped contexts and a lost execution reply.
[CLI tests](../../tests/examples/test_corsi_cli.py) check missing dependencies,
cross-process verification, changed fields and recovery.

For this optional regression, use a fresh **corsi** environment. The
runtime bundle excludes pytest. Supply a separate trusted test wheel
directory (`TEST_WHEELS`) with a hash-pinned `pytest.txt` for pytest and
its dependencies on Python 3.11. Copy both test files into an empty
directory outside any checkout and run there:

```sh
unset PYTHONPATH
python -Im pip install --no-index --only-binary=:all: --find-links "$TEST_WHEELS" \
    --require-hashes -r "$TEST_WHEELS/pytest.txt"
python -Im pip check
RUN_CORSI=1 python -Im pytest -q test_corsi*.py
```

Without `RUN_CORSI=1` the optional cases skip. See also the
[evaluation CLI](../guides/apps-evaluate-cli.md).
