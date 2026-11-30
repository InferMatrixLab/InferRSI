# Candidate static checks

Add `--candidate-static-check` to `session start project` or `session start benchmark`.
The check is off by default, including plans without this setting. Add
`--static-check-timeout-seconds <seconds>` to override the default 60 seconds.
The plan freezes the rule version and timeout. The check uses Git locally
for immutable diff objects, with no external act-base checkout or script.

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

Each submission has a `static-check.json` next to its observation. Enabled
observations also retain the snapshot identity, elapsed time and frozen rule
version. Each scan writes a separate `static-report-*.json` in the attempt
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

```sh
python -m pytest tests/harness/test_candidate_static_rules.py tests/apps/test_service_static_round.py
python -m pytest tests/apps/test_optimization_session.py tests/apps/test_project_optimization.py -k static
```
