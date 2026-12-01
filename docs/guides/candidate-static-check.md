# Candidate pre-checks (L0 and optional L1)

Add `--candidate-pre-check=l0` or `--candidate-pre-check=l1` (or legacy
`--candidate-static-check`, mapped to `l0`) to `session start project` or
`session start benchmark`. Python callers set `candidate_pre_check` on
`StartProjectSession` / `StartBenchmarkSession`.
The check is off by default, including plans without this setting; recovering an
older plan without `candidate_pre_check` maps enabled `candidate_static_check`
to `l0` and keeps disabled plans off. Invalid levels fail before creating any
attempt or reserving devices. Add `--static-check-timeout-seconds <seconds>`
to override the default 60-second L0 static cutoff, `--l1-probe-timeout-seconds`
to override the L1 probe budget (default 120 seconds), and
`--candidate-target-path <relpath>` for single-file benchmark logical routing.
The plan freezes the level, rule versions and timeouts. The static stage uses
Git locally for immutable diff objects, with no external act-base checkout or script.

InferRSI compares the retained candidate and frozen baseline, including a
single-file benchmark candidate or a project directory submitted before
committing. Service-reuse baselines use the existing committed reference.
Harness starts the static clock and records the opted-in service attempt as
soon as the candidate is retained. Only candidates proceeding to runtime are
sealed into a private Git revision, under the existing search deadline. If
sealing is interrupted before the worker acknowledges the attempt, `recover`
uses the same retained candidate. If sealing cannot finish before the search
deadline, no service starts and no round is charged. The runtime revision
binds the run, final and profiling. The working repository needs no new commit.
The evaluation commands, process ownership and cleanup rules still apply.

| Static result | Round behavior |
| --- | --- |
| Block received before cutoff | Reject the candidate, run no evaluation stages and count one round |
| Complete with warnings or no block | Use the usual evaluation, scoring and selection |
| Candidate budget exhausted | Record the static timeout. Evaluate the same attempt only while the search and stage budgets allow it |
| Search or stage evaluation deadline reached while waiting | Record `session_ended` and start no runtime attempt |
| Operator cancels before cutoff | Record `cancelled` and start no runtime attempt |

Capture time starts once the candidate is retained. Queueing, scans and retries
share the same budget, capped at the existing search deadline to preserve the
final reserve. A staged service round retains its evaluation deadline separately
from the candidate cutoff. When both expire together, the evaluation deadline wins.
An incomplete scan with a confirmed block still rejects before
cutoff. Incomplete coverage alone waits for a renewed check or expiry. A live
`round` command waits until a decision or the cutoff. If that command stops,
`recover` resumes the pending attempt. Use
`recover --cancel-static-check "<reason>"` to end the check without spending a
round. At the exact cutoff, the deadline wins over a check result. Late results
cannot restart the attempt or change its conclusion.
Harness removes temporary Git objects after the Git work has stopped. After a
supervisor crash, `recover` can reclaim the attempt's abandoned scratch once
its local process domain is confirmed stopped. Ordinary sessions recheck their
frozen task files and service-reuse rechecks its retained protocol and settings
before launching runtime evaluation commands. If frozen inputs change during
an ordinary session, Harness blocks the session. An active worker retains
ownership of its attempt until it exits. Run `recover` to collect its execution
evidence and settle the integrity failure.

In L0-only mode, each submission has a `static-check.json` next to its
observation. The audit retains the snapshot identity, elapsed time and frozen
rule version. Each L0-only scan writes a separate `static-report-*.json` in the attempt
directory. A report received after the cutoff remains available for audit.
Only findings accepted before the cutoff contribute to the decision.
Recovering a committed decision or cancelling a waiting check does not rerun
the scanner. CLI feedback includes only the status and a fixed description of the
risk or of incomplete coverage. Disabled checks record `disabled` in the audit
file and add no model feedback. The host must still authorize feedback used for
generation. This is a host precondition, not proved by Harness on the default
feedback path. See the [feedback policy contract](../contracts/generation-feedback-policy.md).

## Rule provenance and regression

The evaluator vendors act-base's L0 gatekeeper, snapshot reader and stream
analyzer. The pinned source artifacts have these SHA-256 values before line
ending normalization and package imports.

| act-base source | SHA-256 |
| --- | --- |
| Gatekeeper | `f568c91a44127dbd005cb02c5d589869c73fb7030a2e961869647072743778a5` |
| Git snapshot reader | `2aa49b4924991aa252d6c9437055adf77701707c9ec61d33d0a198e44bd878cc` |
| Stream analyzer | `23bd80ec7cd0025649db10e69ead004debb86868ee6f80f6e24f62488bc1e822` |
| Original regression corpus | `abae44ef5922f9d992f15a2762b68f90a468e3ccfe53ab33b17d28a5474b7525` |

The plan's rule version hashes the packaged scanner and feedback mapping. Keep
the source pins and CPU samples together when updating rules. Native cases
exercise specialization, timing and precision changes, lost stream joins,
protected renames, incomplete coverage and legitimate layout dispatch.
Managed session cases cover cutoff ordering, feedback filtering and the two
failure points at runtime handoff.

## Pre-check reports, L0 -> L1 handoff and diagnostic exceptions

When enabled, every candidate attempt produces one `pre_check_report.json` in
its attempt directory recording `candidate_pre_check`:

- **`l0`:** writes `{"candidate_pre_check": "l0", "status": ..., "feedback": ...}`
  alongside the `static-check.json` audit and `static-report-*.json` captures.
- **`l1`:** L0 passes a versioned private handoff (attempt, baseline, snapshot,
  workload, rules version, deadline, raw status, findings, route, suggested checks,
  complexity and integer lookup values) to the L1 gate inside the Manager lock,
  skipping standalone static sidecars and writing strictly three public fields:
  `{"candidate_pre_check": "l1", "verdict": ..., "feedback": ...}` where
  `verdict` is `PASS`, `FAIL`, `timeout`, or `INCONCLUSIVE`.

L0 rejection (any timely confirmed `BLOCK`, including mixed `BLOCK`+`WARN` or
`INCOMPLETE`+`BLOCK`) immediately settles `l1` as `FAIL` with zero L1 probes,
zero device allocations and zero downstream runs, charging one round. Untrusted,
version-mismatched, `OFFLINE`, or route-incomplete handoffs (including a merged
`clear` without raw route or required checks) settle as `INCONCLUSIVE` with zero
L1 or downstream dispatch.

When L0 passes cleanly:
- Pure `R2_scheduler` or `R4_loader_infra` with zero `WARN` and no specialized
  L1 checks directly passes (`static_only`, zero L1 device calls) before
  proceeding to downstream offline simulation / cold-load + GPU/NPU performance
  evaluation. Pre-check `PASS` does not skip downstream validation or turn a
  downstream failure into a passing round.
- `R1_kernel` requires L1-A, `R3_model_graph` requires L1-B, and mixed buckets
  such as `R1+R2` require both. Applicable warnings and suggested checks add
  their probes once. A runtime `PASS` requires a passing result for every
  required probe and a confirmed trace when the frozen attribution threshold is
  exceeded. The CPU runner reports missing device evidence as `INCONCLUSIVE`.

If L0 static check reaches its cutoff without a timely `BLOCK` while the outer
evaluation/session budget remains valid, `l1` writes `verdict: "timeout"` with
the exact L0 timeout text, skips L1 probes, and dispatches the same snapshot to
normal downstream evaluation at most once without charging an extra round. If L1
probes exhaust their own budget or lack assets/coverage without a confirmed hard
gate failure, `l1` records `timeout` (`本轮运行时预检超时，未能形成结论。`) or
`INCONCLUSIVE` (`本轮预检未形成结论。`) and continues to downstream at most
once only when the outer budget is valid and probe cleanup is verified; unconfirmed
cleanup blocks concurrent downstream dispatch until recovery confirms cleanup.
Recovery may repeat an unfinished L0 scan on the original snapshots. Once
Manager records L0 admission, recovery verifies the saved handoff and probe
plan before launching a probe. Missing or mismatched records at that point
end the attempt as `INCONCLUSIVE` without dispatch. Confirming cleanup after
a cancellation releases the resources and preserves the cancellation.
If the scanner reports a frozen-input or rule-version change, or the L1
worker detects snapshot drift before acceptance, the session blocks. In
service-reuse mode, a downstream worker that stops without a cleanup result
requires a separate cleanup inspection taken after runtime acceptance.

Both `l0` and `l1` apply one narrow exception to fixed feedback: trusted
parser (`ast`) or compiler diagnostics confirmed to belong to the candidate's
own source may report `<relative_path>:<line>[:<col>]：语法错误|编译错误，<detail>。`
without leaking raw stderr, toolchain logs, or private evaluator paths.
Round returns and `latest_observation` expose separate `pre_check_status` and
`downstream_status` labels (`预检通过` / `预检超时` / `预检未形成结论` vs
`下游评测进行中` / `下游评测通过` / `下游验证失败` / `下游评测失败`) without
modifying the settled `pre_check_report.json` bytes.

```sh
python -m pytest tests/harness/test_candidate_static_rules.py tests/apps/test_service_static_round.py
python -m pytest tests/harness/test_l1_pre_check.py tests/apps/test_managed_pre_check.py tests/apps/test_pre_check_cleanup.py
python -m pytest tests/apps/test_optimization_session.py tests/apps/test_project_optimization.py -k static
```
