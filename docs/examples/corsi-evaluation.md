# CO-RSI reads a CPU correctness decision

A CO-RSI `SnapshotTarget` selects only `answer.txt`. The trusted caller supplies a
fixed `p1-cpu-smoke@1` worker, evaluates those bytes with InferRSI, and checks
the execution and the independent `p1/C` assessment. CO-RSI's `Evaluator` passes
that receipt to `Benchmark.grade`. The local score is 1 for PASS and 0 for FAIL
on a completed execution. An uncertain execution or inconclusive assessment
provides no score. The score is only a check that the caller consumed the result.

## Reproduce on Linux

Use an isolated Python 3.11 environment from the root of this InferRSI checkout.
The example starts each `python -m inferrsi` child from the checkout's `src/`
directory. A child can therefore load the same CLI without inheriting pytest's
import path.
This example was exercised on Linux x86-64, Python 3.11.2, with InferRSI based on
`b7d286cce89440395487bea5a7313c5337552a87` plus the
[caller](../../tools/experiments/corsi_evaluation.py) and
[CO-RSI at 2b655677](https://github.com/openJiuwen-ai/co-rsi/tree/2b6556770586e130d79762999679bf1f0e49e21b).
Use a trusted checkout of each. Only the CO-RSI modules used here need to be on
the import path. No model service or credentials are needed. The checkout and
package installation need network access or an equivalent local cache.

```sh
set -eu
work=$(mktemp -d)
git clone --no-checkout https://github.com/openJiuwen-ai/co-rsi.git "$work/co-rsi"
git -C "$work/co-rsi" checkout --detach 2b6556770586e130d79762999679bf1f0e49e21b
python -m pip install 'PyYAML>=6,<7' 'filelock==3.32.7' 'python-dotenv==1.2.4' pytest
export PYTHONPATH="$PWD/src:$work/co-rsi/src:$PWD"
python -m tools.experiments.corsi_evaluation --help
printf '2921\n' > "$work/pass"
printf '0\n' > "$work/fail"
example() {
    python -m tools.experiments.corsi_evaluation "$work/state" --answer "$work/$1" --context "$2"
}
example pass first > "$work/pass.json"
example fail first > "$work/fail.json"
example pass other > "$work/other.json"
example pass first > "$work/repeat.json"
RUN_CORSI=1 python -m pytest -q tests/examples/test_corsi_evaluation.py
```

Execution is offline. Keep CO-RSI's process-scope preflight enabled. It must
observe, terminate and reap its probe. Native Windows can run the InferRSI
tests without `RUN_CORSI`. It cannot run this pinned CO-RSI preflight.

## Retained inputs and output

Both files end in one LF. The caller captures the file and a context note,
changes the source and removes it before evaluation. The second passing
snapshot differs only in its note. These prefixes are from one Linux run.
Compare full fields locally since attempts and artifact locations vary.

| Input | Snapshot | Answer SHA-256 | Attempt | Record SHA-256 | Assessment ID | C | Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2921\n` | `d88e86b2f796` | `b6899661828d` | `att-d499bfc3` | `531b2add24a0` | `bcd26d2371bf` | PASS | 1 |
| `0\n` | `1f0a6747353b` | `9a271f2a916b` | `att-dff17fa2` | `8cf34cdcee81` | `e10695c62f45` | FAIL | 0 |
| `2921\n`, other | `0da2ad562a8c` | `b6899661828d` | `att-610099c4` | `f3a2ff1647d7` | `c69bf3e1205f` | PASS | 1 |
| `2921\n`, repeat | `d88e86b2f796` | `b6899661828d` | `att-d499bfc3` | `531b2add24a0` | `bcd26d2371bf` | PASS | 1 |

Check the two successful CO-RSI calls and their payloads in the same shell.

```sh
python - "$work" <<'PY'
import json, pathlib, sys

root = pathlib.Path(sys.argv[1])
def read(name):
    result = json.loads((root / f"{name}.json").read_bytes())
    assert result["stages"] == ["execute", "grade"] and result["status"] == "completed"
    out = result["output"]
    assert out["execute_exit"] == 0 and out["record_ref"]["attempt_id"] == out["attempt_id"]
    print(name, out["claims"]["C"]["reasons"], out["eligibility"], result["score"])
    return out
a, b, c, d = map(read, ("pass", "fail", "other", "repeat"))
assert (a["claims"]["C"]["verdict"], a["assess_exit"]) == ("PASS", 0)
assert (b["claims"]["C"]["verdict"], b["assess_exit"]) == ("FAIL", 8)
assert a["candidate_sha256"] == c["candidate_sha256"] and a["snapshot_id"] != c["snapshot_id"]
assert a["attempt_id"] != c["attempt_id"] and a["record_ref"] == d["record_ref"]
PY
```

## Failure and recovery

Use one private, durable local directory and a single writer. The caller owns
that directory, the task, the worker and all configuration. Candidate bytes
are data. The example does not execute a supplied program. Keep the checkout
and the workspace trusted. Anyone who can rewrite the entire store and its
bindings could replace the evidence.

1. `evaluate prepare` freezes the protocol. Before `evaluate execute --capture-evidence`
   the caller saves the full request and a binding under `state/host/c-*/`.
   It includes snapshot, task, content, repetition, candidate SHA-256, full
   `prepared_ref`, attempt, namespace and the bound execution request digest.
2. A lost reply requires inspecting that original directory. Re-run the same
   command with the same inputs and state. `RunStoreReader` must confirm the
   original attempt, `phase=finished`, known effects and matching binding.
   Only then can the original request and a new output ID recover the receipt.
   A missing, running, uncertain or unreadable attempt stays unresolved.
   Keep its files for investigation. Do not start a new attempt to recover it.
   If setup stopped before `execute.json` was saved, a retry reports the
   missing file and never reconstructs the request. Exit 2 signals rejection:
   inspect the arguments, configuration and references before acting. It
   supplies no usable receipt, so the caller still withholds a score.
3. `evaluate assess` reads that record. Before grading `p1/C` the caller
   rebuilds the receipt from the committed record and archived assessment
   with `execution_result` and `assessment_result`. The entire canonical
   payload must match, including both exit codes and outcomes, process
   outcome, reasons and eligibility. Reusing valid references with a changed
   outcome or substituting `false` for zero cannot reach scoring. A CLI exit
   8 or 9 below is the **assess** exit, independent of the outer process.

The [offline tests](../../tests/examples/test_corsi_evaluation.py) retain these
counterexamples. The last row is a synthetic adapter input. The worker fault
uses a test-only trusted worker. The tests also inject a lost publication
(exit 6) after a real commit and swap equal-answer receipts in both directions.

| Case | Execute | Assess | C and reason | Eligibility |
| --- | --- | --- | --- | --- |
| `2921\n` | 0 | 0 | PASS | eligible |
| `0\n`, `wrong\n`, `\xff\n` | 0 | 8 | FAIL, `response_mismatch` | ineligible |
| Controller input missing | 3 | 9 | INCONCLUSIVE, `required_evidence_missing` | unknown |
| Worker exits 17 | 7 | 9 | INCONCLUSIVE, missing evidence | unknown |
| Contradictory proofs | 0 | 9 | INCONCLUSIVE, `conflicting_evidence` | ineligible |

Apps maintains this checkout example. Retain these inputs and rejection cases
when replacing the entry point. Run both paths against them before retiring
the old caller. No optimizer loop, official score, hardware result or automatic
retry is implied. See the [evaluation CLI](../guides/apps-evaluate-cli.md).
