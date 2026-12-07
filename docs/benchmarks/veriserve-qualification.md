# Offline veriserve descriptor evidence

The adapter runs the pinned CPU descriptor observer on an existing PD trace and
writes a separate receipt. It does not launch inference, download models, access
RDMA devices, or execute candidate-supplied Python. The existing external
benchmark runner and evaluator own process-level trial execution and campaign
verdicts.

## Supported source and scope

Input contract: veriserve
[`8345c9c9da1e45b4988599e488c8566130a2fc19`](https://github.com/hao-ai-lab/veriserve/tree/8345c9c9da1e45b4988599e488c8566130a2fc19).
The vendored observer contains `check_descriptor.py`, `check_ddesc.py`,
`observe.py`, and `kargs_check.py`, with package-relative imports as the only
local source changes. The upstream MIT license and source notice are retained.

Only the fixed PD trace descriptor-consistency property is supported:

| Observer result | `property_result` | `evidence.closed` |
| --- | --- | --- |
| `CLOSED` | `PASS` | `true` |
| `REJECT_OBSERVED` | `FAIL` | `false` |
| Missing or unsupported capture | `INCONCLUSIVE` | `false` |

`CLOSED` covers captured descriptors and ordered argument arrays. It does not
prove RDMA visibility, model correctness, service quality, TLC conformance, or
end-to-end performance. `receipt_valid` records whether the observation and its
identity checks completed; it is not a property PASS.

## Observer and receipt identity

Each receipt records the upstream revision, SHA-256 for every observer file and
adapter/worker file, Python implementation/version, input bytes and SHA-256,
`require_engine` scope, expected and actual results, and the observed reason.
The observer runs in a separate Python process in isolated mode, using the
trusted package root derived from the adapter. Both source-tree and installed
runs work without site-packages. Candidate working directories, same-named
Python packages, and external `PYTHONPATH` cannot supply the observer
implementation. The default timeout is 30 seconds. Input is limited to 16 MiB;
stdout and stderr are monitored while the worker runs and checked again after it
exits. Exceeding 1 MiB terminates the dedicated POSIX process group or Windows
Job Object; descendants are cleaned even after the leader exits. The execution
record retains `domain_empty`, and unconfirmed cleanup invalidates the receipt.
Malformed traces produce an inconclusive observation rather than an uncaught
parser exception. Launch and input failures use fixed public reasons rather than
retaining private executable or input paths.

Verification repeats the observation independently and compares the retained
identity and result. Changing the input, `require_engine`, a transitive observer
dependency, or the adapter invalidates the old receipt. A candidate-supplied
`closed=true` field is not an observation input and cannot set `evidence.closed`.

```text
python -m inferrsi.benchmark.validators.veriserve observe \
  --trace <trace.pdt> --output <receipt.json>

python -m inferrsi.benchmark.validators.veriserve observe \
  --trace <trace.pdt> --require-engine --output <receipt.json>

python -m inferrsi.benchmark.validators.veriserve validate-pair \
  --baseline <baseline.pdt> --candidate <candidate.pdt> \
  --baseline-receipt <baseline.json> --candidate-receipt <candidate.json> \
  --output <pair.json>
```

`observe` returns zero when a valid observation was retained, including an
observed property rejection or missing capture. Execution failures return 2.
`validate-pair` returns 2 for an unreadable, stale, or substituted receipt. Both
arms must use the same `require_engine` scope and the same expected verdict and
error code. Mixed settings set `scope_matched=false` or `expected_matched=false`
and are not a valid pair even if each receipt is valid independently. The pair
document keeps `property_results` separate from the campaign verdict.

## Existing runner integration

Use `required_trial_checks=("evidence.closed",)` in the RunSpec. The current
external evaluator requires literal `true` before publishing a gain. False or
missing evidence suppresses the gain and produces `INCONCLUSIVE`; a separately
recorded property `FAIL` does not replace the existing campaign precedence.

The adapter intentionally exports no performance metric. A real task must supply
its separately frozen measurement command and quality gates. The synthetic test
fixture adds an explicitly labelled metric only to exercise the existing
baseline/candidate runner:

```python
fixture = (python, "tests/fixtures/veriserve_campaign.py")
baseline_command = fixture + (
    "trial", "--trace", baseline_trace, "--metric", "100", "--output", "{result}",
)
candidate_command = fixture + (
    "trial", "--trace", candidate_trace, "--metric", "80", "--output", "{result}",
)
validation_command = fixture + (
    "validate-run", "--baseline", baseline_trace, "--candidate", candidate_trace,
    "--output", "{result}",
)
```

The validation fixture locates the two retained trial receipts from the current
run directory and independently observes both original traces. Tests cover a
qualified pair, an observed contradiction, and missing capture. Synthetic metric
values are test inputs, not measured performance.

## Calibration fixtures

`tests/fixtures/veriserve/` retains the six cases generated by the pinned
upstream `check.py`: one `CLOSED`, three `REJECT_OBSERVED`, and two
`INCONCLUSIVE_MISSING_CAPTURE`. Their source revision, SHA-256 values, license,
and independent expected results are recorded beside them. `require_engine.pdt`
is intentionally identical to `baseline.pdt`; engine capture is required through
observer scope.

Run the focused checks with:

```text
pytest -q tests/benchmark/test_veriserve_adapter.py tests/apps/test_trial_checks.py
```
