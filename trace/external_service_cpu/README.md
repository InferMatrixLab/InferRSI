# CPU external-service integration example

This walkthrough exercises InferRSI's existing public Manager and Executor with a
foreground Python standard-library service on loopback. It needs Git and an
installed InferRSI core package. It needs no model, GPU, credentials, external
endpoint or API account. The integer workload demonstrates integration, not a
model benchmark or a statistically supported performance result.

The scripts contain no InferRSI private imports. `prepare.py` only creates a new
example project, its initial Git commit and a protocol. It never runs a campaign.
`protocol.py` implements the existing service/client protocol. Manager owns the
session, stage order, process domain, recovery and cleanup; there is no new runner.

## Run with an installed package outside the checkout

Use the examples and check script from the same InferRSI source revision as the
installed package. Examples are source files, not files bundled in the core wheel.
Copy this directory and `tests/repository/check_external_service_example.py` to a
scratch directory, then change to that directory. Use a new output path:

```text
python -I check_external_service_example.py external_service_cpu example-output
```

The check calls public `inferrsi.harness.manager` requests. It prepares temporary
Git projects, moves a protocol before starting a session, moves it again after
Manager retains it, evaluates A and B, rejects a separate attempt before service
start, then interrupts an owned service and calls `recover` and `status` without
relaunching it. Successful verification prints a JSON summary and retains
`example-output/verification.json` plus the actual session records. The checker
is an integration test driver, not an alternate campaign implementation.

To prepare the files without executing an attempt:

```text
python external_service_cpu/prepare.py another-new-directory
```

Use `prepare.py --fixed-requests another-new-directory` to select the separate
v2 fixed-request protocol. Baseline, candidate and final runs must use the same
number of repetitions so each round has a matching reference.
The prepared evaluation configuration freezes each
scenario's request IDs, groups, timing unit and nearest-rank P95 rule. Each
measured repetition returns an outcome, duration and actual driver group for
every planned ID. The calibration and driver manifests must agree with the
evaluated plan; object key order does not affect mapping equality.
Warmup output does not enter the calculation.

Before using P95 to judge a candidate or final, InferRSI verifies the reported
counts, actual request groups and latency against the individual outcomes and
checks the exact success
IDs against the applicable references in the same scenario and repetition.
Invalid evidence or a changed success set yields `INCONCLUSIVE` with a reason
and the group completion rates for outcomes attributable to the planned groups.
A missing or different group is invalid evidence, not a comparable result.
Online evaluation and retained replay
use the same rule. Runners that only support service evaluation schema v1
reject v2 plans. The original preparation command still creates a v1 plan.

Preparation times both integer algorithms with the thread CPU clock, which excludes time spent waiting to be scheduled on a shared runner. This projects compute time on a dedicated core. The service still measures elapsed wall time. Preparation saves the repeated baseline samples, formula timings and protocol snapshot under `calibration/`. The example proposes a 50% reduction in compute time. The ordinary target-review gate checks that proposal against the local measurements before launch.

If the gate reports `indistinguishable_from_baseline`, inspect `baseline_samples` in
`calibration/measurements.json`. Their spread reached the proposed gain. Keep the
receipt and repeat preparation in a new directory under stable CPU conditions before
starting another campaign.

The example Git commits use a synthetic identity only inside these new disposable
projects; no user or repository Git identity is changed. A project must retain
its Git commits while a session runs because the service independently compares
its loaded configuration with `git show <bound-revision>:config.json`.

## Public session entry

A host can start the prepared example directly using the following public APIs.
Replace `example-root` with the prepared directory. Keep campaign output outside
the project and protocol. The commands use the default sequential reference
protocol; they do not request AB/BA or establish paired performance evidence.

```python
import sys
from pathlib import Path

from inferrsi.harness.manager import BaselineSession, StartProjectSession, run_session
from inferrsi.knowledge.ranking_policy import managed_ranking_policy

root = Path("example-root").resolve()
ports = {"ranking_policy_for": managed_ranking_policy, "assess_packaged": None}
# Windows virtual-environment redirectors can introduce a different foreground PID.
# This stdlib-only service can use the base interpreter directly.
service_python = getattr(sys, "_base_executable", sys.executable)
run_session(StartProjectSession(
    session=root / "session", repo=root / "project", include=["config.json"],
    protocol=root / "protocol", instructions=root / "TASK.md",
    target_review=root / "calibration/target.json",
    evaluation_config=root / "evaluation.json", rounds=2, max_minutes=3,
    evaluation_timeout_seconds=30, final_reserve_seconds=15,
    condition="CPU example integration only", knowledge="off", python=service_python,
), **ports)
run_session(BaselineSession(session=root / "session"), **ports)
```

The installed CLI uses these same lifecycle components. For interactive project
work use the existing [Intake and CLI workflow](../../docs/guides/task-intake.md),
including its actual task approval; this example does not fabricate an Intake
approval. Do not transplant the checker's disposable project identity or toy
thresholds into a real campaign.

## What the records mean

The baseline commits `label=A, algorithm=loop`; the candidate commits
`label=B, algorithm=formula`. Both compute the exact sum of integer squares for
10,000 terms. `observed_config` in each client result comes from the actual loaded
`config.json`, checked against the bound Git revision. Readiness reports the real
foreground PID and resolved execution workspace. A changed source config or
workload fails the check instead of echoing an expected path as proof.

The `seconds` objective is server-side compute wall time only. Its receipt states
that startup, HTTP, loading, warmup and quality are excluded.
`client_roundtrip_seconds` is a separate observation and is not substituted for
that objective. InferRSI retains startup/stage/cleanup records independently.
Quality checks exact integer equality on this toy workload only. One repetition
and no warmup are deliberate integration-test choices, not recommended benchmark
sampling. Ignore any toy PASS as evidence about H3, GPU capacity or real service
performance.

`allow=false` is a toy functional precheck rejection. The checker requires
`FAIL` / `functional_check_rejected` and a service stage marked
`skipped` / `precheck_rejected`, with no startup PID, start marker or service
receipt, plus verified cleanup. A crashed precheck or a different prelaunch
failure does not qualify as this rejection. GPU admission and account policy
remain adapter/host responsibilities.

## Interruptions and host limits

On Windows, launch the stdlib service with its base Python executable to avoid
virtual-environment launcher/owner-PID ambiguity. This example does not weaken
readiness verification or change the Executor. Target interpreters requiring
additional packages need their own qualified foreground launcher.

The check injects Python's Ctrl+C equivalent after the service publishes its
endpoint, then requires `INCONCLUSIVE` and verified owned cleanup. An operation
can return normally while recording an interrupted assessment; inspect the
assessment, not just a process exit code. The check verifies `recover` and
`status` create no new attempt requests. It does not test a killed controller,
manual cleanup attestation or cross-version resume. Those remain the existing
[#693 recovery contract](https://github.com/InferMatrixLab/InferRSI/pull/693)
and its own regressions. In current ordinary service sessions, the Manager's
`cancellation` argument is not a general substitute for Ctrl+C; its search-mode
use must not be advertised as broader support.

For the full protocol, source binding, reference policy and cleanup budget, see
[service-reuse campaigns](../../docs/guides/service-reuse-campaigns.md) and the
[public Harness entry points](../../src/inferrsi/harness/README.md).

## Source regression

```text
python -m pytest tests/apps/test_external_service_example.py -q
ruff check trace/external_service_cpu tests/apps/test_external_service_example.py tests/repository/check_external_service_example.py
```

Loopback sockets and Windows Job/process-group access must be available. A host
that denies them cannot establish this integration result; do not replace those
checks with mocked cleanup or claim compatibility for an untested host.
