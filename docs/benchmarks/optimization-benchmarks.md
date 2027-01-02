# Optimize a task through RSI in its execution Agent session

The final report starts with [Benchmark metrics](benchmark-metrics.md): final
speedup, accepted/assessed optimization steps and token consumption/coverage.
Comparison-only ratios appear in paired reports rather than single-run reports.

The CLI `final` operation automatically publishes a [result delivery](../guides/result-delivery.md)
under `delivery/<export-id>/`: lead the response with the conclusion and `report.md`,
then `report.html` (**Open in a browser**), `campaign-result.json`, and retained code.
Execution and export outcomes are separate. Use `inferrsi export --input <session>
--output <new-directory>` for progress or a delivery retry without remeasurement.

An optimization benchmark covers the Agent's complete search under a frozen
task and budget. The execution Agent proposes changes, uses permitted knowledge,
submits candidates, reads independent feedback and completes the declared rounds.
The session controller retains each attempt, selects the best valid candidate
and independently retests it before emitting the final optimization result.

This path and ordinary `session start project/round/final` now use the same Harness
controller and dashboard read model. See the
[shared workflow and sequence diagram](../guides/optimization-workflow-unification.md).
Ordinary projects default to the current conversation; a benchmark task defaults
to a fresh conversation on the same host. The initiator resolves the task and
sends a self-contained request through the generic native handoff. The execution
Agent owns the complete start/knowledge/round/final lifecycle below; the initiator
only observes and collects its results. Benchmark supplies task resources and
task-specific rules. Harness freezes those inputs, runs the checks, assesses
retained outputs and manages the lifecycle; it does not invent project acceptance.

## Search execution by package

Run `inferrsi benchmarks list --iterative` to discover installed protocols.
Use `inferrsi benchmarks show <task>` to inspect each package's
`round_execution` declaration. The following defaults apply to new sessions.
The session keeps its frozen policy through recovery.

| Task | Box scope during search | Box default | Async overlap default |
| --- | --- | --- | --- |
| [`minimax-h3-t2va`](minimax-h3-t2va-benchmark.md) | Host preparation of edited Python modules | off | off |
| [`moe-forward-npu`](moe-forward-benchmark.md) | Host preparation of `candidate.py` | off | off |
| [`omni-http-e2e`](../../src/inferrsi/benchmark/tasks/omni-http-e2e/TASK.md) | Host preparation of edited Python modules | off | off |
| [`qwen21-denoise-npu`](qwen21-denoise-benchmark.md) | Host preparation of `candidate.py` | off | off |
| [`qwen3-tts-npu`](../../src/inferrsi/benchmark/tasks/qwen3-tts-npu/TASK.md) | Host preparation of edited Python modules | off | off |
| [`qwen4-35b-pd-decode-npu`](qwen4-35b-pd-decode-benchmark.md) | Host preparation of edited Python modules | off | off |
| [`qwen4-35b-ttft-npu`](qwen4-35b-ttft-benchmark.md) | Managed Ascend service, subject to admission | auto | on |
| [`vllm-gr-onerec-npu`](../../src/inferrsi/benchmark/tasks/vllm-gr-onerec-npu/TASK.md) | Host preparation of edited Python modules | off | off |
| [`vllm-omni-minicpmo-duplex-npu`](engineering-benchmarks.md#minicpm-o-45-full-duplex-speech) | Host preparation of edited Python modules | off | off |
| [`vllm-omni-qwen-image-npu`](engineering-benchmarks.md#qwen-image-21-turbo-http) | Host preparation of edited Python modules | off | off |

All tasks above support [search profiling](../guides/profiler.md#search-diagnostics).
Only `benchmarks compare --focus inferrsi` opts in by default. Standalone
benchmark sessions can select `--profiling auto` or `--profiling each` at start.
Diagnostics run separately from formal timing and never replace Final.

Pass overrides directly to `session start benchmark` or `benchmarks compare`
when preparing the experiment. In a new
[`--focus inferrsi` comparison](benchmark-comparison.md#compare-the-same-agent-with-and-without-inferrsi)
the Box, Zygote and async overrides apply only to the InferRSI arm.
Both arms use the same profiling mode. The plain host
uses synchronous cold evaluations. Keep task inputs inside `--evaluation-args`.

- `--box auto` prefers the adapter when available. `--box on` requires the
  adapter. A particular edit may still require a restart. `--box off` disables
  reuse independently of the async setting.
- `--async-overlap on` allows work on a separate draft while the sealed
  candidate is evaluated. `--async-overlap off` waits for the round to settle
  before returning. Use `off` with standalone L0 or L1 candidate pre-checks.
- `--box-zygote auto` prefers managed Ascend preloading where supported.
  `--box-zygote on` requires the enabled Qwen4 TTFT service adapter and an
  eligible setup. `--box-zygote off` disables Zygote. For a fully synchronous,
  cold search use `--box off --async-overlap off`.

On Qwen4 TTFT, use a compatible prepared profile and shared host device
lease directory. A safe refusal before measurement tries an eligible warm
restart first. A cold restart requires verified cleanup. An unresolved
transaction or unconfirmed cleanup blocks the next launch. The ordinary
launcher for a managed fallback or Final also acquires the physical devices
as a group. Both remain protected until the launcher confirms cleanup.
A fallback stays
inside the same attempt. Retain every measured failure and its original score.

For a managed Ascend round, retain the complete per-rank graph and execution
evidence in both Box reports. The grader compares each successful install,
reset, execution check and uninstall against the worker response digests in
`box-transactions/`. The supervising process binds the boot workers and
measurement instrumentation in `box-witness.json` before sampling. For a
restart the same witness binds the service PID, loaded tree, launcher
decision and Zygote generation when present. Keep these files together
with the attempt for replay.

For the other nine tasks the session owns an isolated Python interpreter on
the host. The worker checks the effective source and live callable identities,
reverses the edit and verifies reset. A safe reload can reuse the interpreter
when an edit requires a fresh module. Unsupported imports or initialization
can require cold execution. Device processes, external services and all
quality checks still follow the original task protocol. A receipt with
`scope=host_source_preparation` and `device_hot_update=false` establishes
only host preparation. Inspect the attempt's `box-execution.json` for the
actual mode, reason, candidate identity and cleanup. Keep
`box-source-witness.json` for every such attempt, including cold execution.
The worker writes this file before its final reply, even if it rejects the
source. If the launcher skips acquisition, it records `worker_acquired=false`
and the reason in that file before measurement. The evaluator checks the
decision, attempt identity and any worker, module and response digests before
measuring and again at replay. A missing witness invalidates either path.
Record service startup cost separately from request latency.

The baseline and independent Final stay cold. Each Final retests the selected
candidate outside the search budget after retiring any resident worker.

For paired knowledge on/off experiments over the default MoE and denoising tasks, use the Apps
[`benchmarks compare` workflow](benchmark-comparison.md). It reuses this session
lifecycle and collects complete optimization traces and independent finals.
For a plain agent versus the same agent using InferRSI, use
[`benchmarks compare --focus inferrsi`](benchmark-comparison.md#compare-the-same-agent-with-and-without-inferrsi).

## Start the complete workflow

In the execution conversation, run in the prepared NPU environment. The example declares eight optimization
rounds and a three-hour total budget, including the final measurement. The
allocator obtains one available NPU for each measurement. The current Agent
continues its analysis and edits between measurements.

```bash
inferrsi session start benchmark qwen21-denoise-npu \
  --session ./outputs/qwen-rsi \
  --rounds 8 --max-minutes 180 --evaluation-timeout-seconds 1200 \
  --condition current-agent-with-rsi \
  --evaluation-prefix 'npu run --gpus 1 --timeout 18m --wait 1m --' \
  --evaluation-args '--pairs 2 --samples 3 --warmups 1'
```

The command returns the frozen task instructions, editable candidate path,
remaining budget and next action. Read the returned `frozen/TASK.md` and begin
with `work/candidate.py`, which starts as the original baseline.
Keep allocator wait plus run time below the evaluation timeout, including
cleanup margin; increase all related budgets together when longer queues are expected.
Final evaluation reserves one evaluation timeout from the total budget by
default; `--final-reserve-seconds` changes that explicit reservation. Use
`--knowledge off` for a condition that disables managed knowledge retrieval.
A packaged session runs `exact` rounds unless `--round-mode up_to` lets `final`
run before the round budget with an explicit stop reason; a
[direction policy](../guides/optimization-direction-policy.md) requires `up_to`.

## Diagnose the bottleneck and propose a change

Use profile data or existing measurements for the same workload and environment.
Record the bottleneck and a UTF-8 summary of its measured evidence before
the first candidate round. When the condition allows knowledge retrieval, use
search after diagnosis for a specific implementation question. Run a selected
hit's scoped read command to receive the body and its delivery reference.

```bash
inferrsi session diagnose --session ./outputs/qwen-rsi \
  --bottleneck '<measured-bottleneck>' --evidence ./measurement-summary.txt
inferrsi find 'Ascend denoising conditioning reuse normalization fusion' --session ./outputs/qwen-rsi
# Execute the returned read command for the chosen hit.
```

The search records the hits. Each scoped read records the body it returns.
Use the read receipt when material informs a candidate change. A benchmark
comparison can require a named card in round one. Follow its supplied Find
request and read that hit before submitting the first candidate. The plan
sets the experiment allowance. The report checks the bytes the round received.

### Include external knowledge in a session

At `session start benchmark` or AB/BA `session start project`, select one
external source with `--external-source cannbot-knowledge --cannbot-platform <platform>`
or `--external-source mindie-agent`. Start a benchmark session from an
[approved Git project](../guides/knowledge/external-channels.md). A project
session uses the Git project of its `--repo` target. The session freezes the
checkout identity and current grant. Each search and read verifies both,
including when invoked from a different working directory. Use the original
frozen InferRSI release to resume sessions created with an earlier runtime.

`find QUERY --session DIR` returns local hits and a separate `external` result
for the selected source. The external result has its own channel state and
`reference.path`. A timeout or unverifiable binding still allows local
retrieval. Find and Read can run after the candidate-round limit while the
session is active. External calls fit within the time available before the
final reserve. InferRSI redacts the query before searching and retaining it.

Execute the chosen hit's `read_args` with `inferrsi`. The source checks the
revision and digest in the search record before delivering the native card
page. The authorized CLI caller receives the card text. The session records
the source, locator, revision, digest, page and search reference. If the
response includes `next_read_args`, execute them to read the next page.

At candidate submission, repeat `--knowledge-ref` for each delivery you used.
Pass the read's `reference.path` for an external card page, or
`<local-reference.path>#<item-ref>` for a local item with delivered resources.
A local capture path alone cites the whole delivery. You can cite an earlier
delivery from the same session. Search result paths are ineligible for citation.
Pass `--no-knowledge-ref` instead to declare that no delivered receipt was
selected; it cannot be combined with `--knowledge-ref`. Passing neither leaves
the selection unknown. A record without that declaration, including rounds
submitted by older drivers, is reported as unknown rather than as used or
unused. A citation records an explicit selection and is not proof of benefit.

Open **Round decisions** to see the queries and channel states before
submitting a candidate. Completed attempts show the
agent's explicit citations alongside the candidate ID, verdict and measured
score. A search hit or read receipt alone does not record a citation.
[Dashboard](../dashboard.md)

## Submit a round and use its feedback

```bash
inferrsi session round --session ./outputs/qwen-rsi \
  --candidate ./outputs/qwen-rsi/work/candidate.py \
  --hypothesis 'Reuse request-invariant conditioning across denoising steps'
```

The controller freezes the candidate and hypothesis before executing the
task-owned evaluator through the existing Harness executor. The task protocol
checks candidate binding, complete case coverage, source identities, raw timing
samples and aggregation. Synchronous execution returns the assessment,
previous and best candidates, and next action.

With `--async-overlap on`, the same `session round` command returns
`status=submitted` and an `attempt_id` after sealing the submission.
Use the returned ID to wait for the authoritative result.

```bash
inferrsi session wait --session ./outputs/qwen-rsi \
  --attempt "$attempt_id" --until settled
```

While waiting, work in a separate draft using earlier feedback. Keep the
submitted bytes fixed and avoid additional device work. A session admits one
evaluation at a time. A timeout or `--until measured` gives a provisional
observation. Continue waiting for the same attempt, inspect the settled
selection and reconcile the draft with the selected parent before the next
submission or Final. To establish actual overlap, retain the draft's work
interval and the evaluation interval for that attempt. A submitted
acknowledgement alone shows only that evaluation was accepted.

Incorrect candidates consume a round and remain in the history. Only valid
performance scores can select a successor. Infrastructure failure blocks the
session. Concurrent submissions are rejected by an OS lock. A persisted pending
attempt prevents a second launch after an interrupted coordinator.

Repeat this operation until the declared round budget is consumed. Use
`session status --session ./outputs/qwen-rsi` to inspect progress. Each call
evaluates a newly retained candidate snapshot and records independent feedback at settlement.
Refresh the diagnosis when new measurements identify a different bottleneck.

### Hand later rounds to a direction policy

After the search has plateaued under a frozen rule, an optional direction policy
chooses which declared mechanism each later round tests. Start with
`--direction-policy <policy.json>` and `--round-mode up_to`. While the policy is
`armed`, rounds proceed as above. Once `session status` reports it `active`, each
`session round` must cite the current decision with `--direction-receipt` and
declare the mechanism it implements with `--mechanism-id`. If the direction is
infeasible, pass both flags and a supporting `--reason` to
`session exclude-mechanism`. The policy then reselects without spending an
attempt. After the declared attempt cap only
`final` remains. See the
[direction policy guide](../guides/optimization-direction-policy.md).

### A failed experiment can leave a usable best candidate

A normally finished evaluation may explicitly reject a candidate. Harness keeps
that round and its evidence, assigns no score to it, and preserves the selected
best snapshot. The Agent can repair the candidate or, when the frozen round and
time rules permit, run `final` on the retained best without repairing the working
copy. Final still executes the full frozen protocol in a new process.

For Qwen, a missing optional `tbe` module is a candidate dependency rejection only
when it is raised inside the candidate function and the same case's baseline
has already passed. This includes CANN's specific EC0010 TBE import failure at
`AclSetCompileopt`, which wraps the missing dependency in a `RuntimeError`.
Before rejecting the candidate, the worker reruns the same case's baseline
against the independent reference using pristine inputs and baseline parameters;
execution, synchronization and quality must all pass again. That check produces
no optimization score. A failed recheck remains an infrastructure failure and
retains both errors. Setup/import failures, failed baselines, other missing
modules and unknown device errors remain infrastructure failures. The task
assessor binds rejected results to the evaluated source snapshots and requires
the worker's normal rejection exit. A written rejection cannot override a
timeout, cancellation, signal or unknown execution state in the shared controller.

This prevents a known candidate dependency failure from unnecessarily blocking
the campaign. It does not unlock existing `blocked` campaigns, bypass a failed
final or waive `exact` rounds. `recover` still only settles an existing attempt;
it is not an environment repair operation. Normal process exit does not certify
remote allocation release. Interruptions and unknown resource state remain
blocked and require external investigation. Historical frozen experiments and
their verdicts must not be rewritten with the new task protocol.

## Independently retest and report

```bash
inferrsi session final --session ./outputs/qwen-rsi
```

The controller selects the best valid retained source and evaluates it in a
fresh process and output directory. In `exact` mode it rejects finalization before
the planned rounds are complete. In `up_to` mode, at least one round and an explicit
stop reason are required. Both reject additional search rounds beyond the budget.
The final result remains tied to the selected source. A failed final leaves the
session `blocked`, without a successful final result. When the original baseline remains
selected, the report records baseline selection and an optimization speedup of
1.0 only after its final evaluation completes. The independent raw A/A ratio
remains available in the final assessment.

`summary.json` records the final assessment, selected candidate, full wall time,
per-round hypotheses, failed results, best-score curve, cumulative token exports
and delivered knowledge references. Round snapshots, execution records and raw
task measurements remain under `rounds/` and `final/`.
`dashboard --input <session-directory> --output <report.html>` reads the same
state and renders the objective and cumulative observed-token curves. Missing
usage remains unknown. Final acceptance is displayed separately from search
rounds; reopening a completed campaign does not increase its recorded duration.

## Tokens and interruption recovery

The current conversation's Agent runs outside the InferRSI process. Import
actual per-round token exports with `session round --usage-export usage.json`.
The JSON contains `input_tokens`, `output_tokens` and optionally
`cached_input_tokens`. Missing observations remain unknown. Cached input is a
subset of input. A whole-session export can be supplied to `session final` and
is retained separately from the per-round cumulative series. These are labelled
caller exports. Monetary cost remains unknown.

For an interrupted coordinator, run `session recover --session <directory>`.
Recovery uses the existing execution receipt and task output to settle the same
attempt. An interrupted round without a complete result retains its candidate and
launch evidence, uses one planned round, and records `INCONCLUSIVE`. If final
evaluation is interrupted, inspect the retained attempt before explicitly running
`final` again within the original deadline.

When a launch has no cleanup receipt, Linux recovery can check its recorded process
group from the same boot and PID namespace. A live or unconfirmed launch blocks
further execution. After inspecting and cleaning up every unconfirmed process and
resource, use `recover --confirm-domain-empty` to record that confirmation. Recovery
refuses confirmation while it can observe a live group. A settled session can also
regenerate its summary with `recover`.

## Ownership and future automatic Agent launch

Benchmark owns task definitions and task-specific assessment scripts. Harness
owns resource freezing, protocol loading, execution, retained-result assessment,
session budget, attempts, records and final. The CLI resolves a task directory
only at start and injects KnowledgeReader when requested. Later operations use
the frozen task without consulting the registry. Ordinary projects enter the
same Harness directly, without importing Benchmark. The current Agent drives
the change and feedback cycle. A complete result requires the prescribed rounds
and final.

The [native Agent handoff](../guides/native-agent-sessions.md) prepares the task request
before an optimization campaign exists. Harness records one creation attempt
and the native identity; the initiator calls the actual host tool, observes it,
and retains delivered artifacts. The child creates the campaign and completes
its independent final before returning. Generic `agents prepare/dispatch` does
not itself create a conversation. DSH native launch and automatic Agent CLI
drivers remain follow-up work. InferRSI's existing SkillEval CodexClient is not
used by this native host path.

AMD AgentKernelArena follows a similar separation. The task contract stays
independent of Agent configuration, and `agents/codex/launch_agent.py` builds the
`codex exec --json` command with model, effort, workspace and budget settings.
Its backend utilities retain terminal events and process lifecycle records.
This reference was inspected at revision
`50bf68d8d53fbd579f494d07192b9aad468b1bce`.

- [AgentKernelArena overview](https://github.com/AMD-AGI/AgentKernelArena/blob/50bf68d8d53fbd579f494d07192b9aad468b1bce/README.md)
- [Codex Agent adapter](https://github.com/AMD-AGI/AgentKernelArena/blob/50bf68d8d53fbd579f494d07192b9aad468b1bce/agents/codex/launch_agent.py)
- [Backend process and event handling](https://github.com/AMD-AGI/AgentKernelArena/blob/50bf68d8d53fbd579f494d07192b9aad468b1bce/agents/backend_cli.py)
