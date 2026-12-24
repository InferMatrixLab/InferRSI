# Optional MindIE screening for Ascend services

Use a new [multistage service campaign](../../docs/guides/candidate-static-check.md#multistage-screening-for-new-sessions).
Leaving the evaluation file unchanged disables both stages. S1 uses a CPU
cost table. S3 requires S1 and a single [Ascend hotspot](../stream_pool_operator/ascend.md).
S1 and S3 have no vote in selection. A performance observation cannot stop S4.
Only the S4 precision rule can trigger an early stop.

## Before the baseline

Use the [MindIE environment](../../docs/examples/mindie-diagnosis.md) with
the full simulator installed. Choose the deployment first. The example
`window.json` describes one decode window and its retained baseline decisions.
Use actual workload shapes in descending order of expected use. Replace the
illustrative counts and noise fraction with values for the task.

```json
{
  "model": "qwen3-8b",
  "sku": "Ascend910_9362",
  "tp": 1,
  "reuse": 20,
  "noise": 0.03,
  "steps": [
    {"phase": "decode", "lengths": [1024, 1024]},
    {"phase": "decode", "lengths": [1024]}
  ],
  "window": {
    "entry": "scheduler.py",
    "phase": "decode",
    "requests": [{"length": 1024}, {"length": 1024, "arrival_ms": 1}],
    "parent_batches": [[0], [1]]
  }
}
```

```sh
python -I trace/mindie_screening/prepare.py evaluation.json window.json prepared.json
```

Use `prepared.json` as the evaluation config with
`--candidate-pre-check=multistage`. The task freezes the resulting
`mindie_screening` settings. The harness imports no MindIE package and makes
no SDK or profiler calls during a round. Keep the inputs outside candidate
sources.

* Set `reuse` to the expected number of cold and warm consumers. Optionally
  supply `history` with `cold` and `warm` arrays of previous complete S4 wall
  times in seconds on this task, protocol and deployment. With history,
  `estimate_seconds` can prevent starting a prediction that would exceed the
  preparation allowance. An in-flight SDK prediction can finish past that
  estimate. Without history the tool prepares the supplied steps and the
  harness waits for a normal full-run reference before spending online time.
* Pass `--reuse previous.json` to reuse matching rows from an earlier prepared
  evaluation. Matching covers the SDK version, deployment conditions, protocol,
  model, SKU, TP, phase, ordered lengths and optional `prefix`. One SDK scenario
  supplies missing rows. Reuse never copies a previous device authorization.
* The optional scheduler window supports a standalone Python candidate file
  exposing `evaluate(requests, table)`. It returns batches of request indices
  such as `[[0, 1]]`. The existing bubblewrap sandbox exposes system Python
  without device access. Each request must appear once. The virtual clock
  advances by arrival times and matching prefill or decode costs. Missing
  shapes, isolation, decisions or comparable parents give no direction. This
  adapter cannot import a full vLLM runtime.
* For a kernel, omit `window` and put the representative step first. A rewrite
  with unchanged shape has unknown benefit in S1.

## Optional short measurement

For `ascend-hotspot-cold-v2`, use the existing operator evaluation file and
a previously authorized MindIE Profiler reconciliation JSON from
`mindie sim reconcile`. The frozen trace URI, SKU and selected operator must
identify one matched occurrence. Keep capture and calibration offline.

```sh
python -I trace/mindie_screening/prepare.py evaluation.json window.json prepared.json \
  --report reconciliation.json --short-measurement
```

Include the short measurement in the original task's real-device execution
authorization. The switch declares the requested scope. It cannot acquire a
device. S3 only runs after the existing precheck has verified the live lease,
physical mapping, SoC, AscendCL version, loaded image and mandatory outputs.
It reuses that handle for three independent launches with reset inputs and
readback, then follows the same cleanup path. S2 samples never enter the
median. Comparison uses the parent's matching launch-to-sync `compute` time.
The profiler's kernel duration and the simulator's step duration have
different boundaries and remain separate.

## Inspect cost and advice

Hot switches skip both stages. Cold and warm starts use their own full-run
median including startup, warmup, measurement, quality and cleanup. Diagnostic
capture is excluded. With only the other start mode available, the harness
uses the measured post-ready interval. With no usable timing it skips both.
S1 and S3 share 10% after deducting the estimated preparation share. The
outer deadline still applies. Unknown or noisy results never trigger a retry.

Read `.private/mindie/<attempt_id>/s1.json` and `s3.json` under the session.
A completed formal run can also write `reference.json`. Replay uses existing
evidence and never launches either stage. To check the effect of stopping a
campaign earlier than planned, run

```sh
python -I trace/mindie_screening/account.py SESSION_DIRECTORY
```

The report divides preparation time by actual consumers of each stage and
protocol, excluding hot and skipped attempts. It shows measured stage costs
and flags budget overruns. A paired on-device comparison with screening
disabled is still needed to measure total dispatch, persistence and cleanup
overhead. Timing alone cannot certify a tenfold speed difference.
