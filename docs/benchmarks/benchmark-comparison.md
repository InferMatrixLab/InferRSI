# Compare RSI optimization efficiency

Use the self-describing Apps entry when asked to use benchmarks to determine
whether RSI knowledge improves optimization efficiency. No extra skill is needed.

```bash
inferrsi benchmarks compare --help
inferrsi benchmarks compare
```

Knowledge is the default focus. Its default task set is
`qwen21-denoise-npu` and `moe-forward-npu`, each with knowledge **on/off**.
One repeat means four independent Agent optimizations, not four measurements
of a prewritten candidate. Repeated `--task` replaces the default task set.
Each execution Agent chooses changes from feedback, completes the exact round
budget, and independently retests its selected code with `session final`.

To compare two frozen Indexer ranking policies instead (`candidate` vs
`baseline`, with Knowledge enabled in both arms), pass `--focus indexer` with
`--candidate-ranking-policy` or `--candidate-ranking-policy-file`, optional
`--baseline-ranking-policy` / `--baseline-ranking-policy-file` (default
`default`), and optional `--evolution-report` to record Evolver search overhead
separately. Every selected task must declare `knowledge_delivery` in its
manifest (for packaged tasks, pass `--task qwen21-denoise-npu`;
`moe-forward-npu` and `qwen3-tts-npu` are refused at `prepare`). See the
[Indexer evolution guide](../guides/indexer-evolution.md#paired-end-to-end-comparison-benchmarks-compare---focus-indexer)
for schemas, CLI examples, and integrity checks.

## Compare the same agent with and without InferRSI

Use `--focus inferrsi` for a plain Codex vs Codex with InferRSI request.
Both arms use the same host model, effort, task, evaluator, environment and
budget. The default is one pair with two candidate submissions per arm.
`--rounds` sets submissions per arm and `--repeats` sets independent pairs.
Each repeat starts from the original baseline and reverses the previous order.

For new `--focus inferrsi` comparisons, only the InferRSI arm uses the
[task defaults](optimization-benchmarks.md#search-execution-by-package)
and any project or CLI overrides for `--box`, `--box-zygote` and
`--async-overlap`. Qwen4 TTFT defaults to Box `auto` and overlap `on`.
The plain host grades synchronously with all three options off, even when
the managed arm explicitly requests them. Other focuses keep a shared policy.
Check each trial's frozen `round_execution` in status and the JSON report.
Use the evaluation receipts to check actual reuse and trace timings to check overlap.

Campaign time compares the full workflows, including search execution.
Both arms keep the same candidate limits and selection rule. Independent
cold finals measure the selected candidates separately from search time.
The plain agent works from its own inputs and feedback without InferRSI's
retrieval or optimization workflow.
Keep the two workspaces, sessions, logs, drafts and measurement records
isolated. Concurrent device measurements require disjoint allocations.

For the [Qwen HTTP task](engineering-benchmarks.md#qwen-image-21-turbo-http),
prepare the clean reference and open the container shell as described there.
Run the coordinator in that environment so both arms resolve the same paths.
The following example requests the task maximum of eight submissions per arm.
Allow time per arm for eight formal evaluations, the independent Final and
separate diagnostic replays. With `--profiling each` this adds eight cold
replays when the collector is available.

```bash
pair=/work/result/compare
task=vllm-omni-qwen-image-npu
compare=(python -B -m inferrsi benchmarks compare --output "$pair")
"${compare[@]}" --focus inferrsi --task "$task" --rounds 8 --repeats 1 \
    --environment-id ascend-a2 --max-minutes 840 --job-max-minutes 870 \
    --evaluation-timeout-seconds 4950 --final-reserve-seconds 4950 \
    --evaluation-prefix "$QWEN_EVAL_PREFIX" \
    --evaluation-args "$task=--repo /opt/source --model /weights --reference /input/baseline" \
    --execution-instructions 'Read /input/baseline. Clone /opt/source with --no-local into your own workspace, detach at the task revision and submit the staged vllm_omni diff as a Python string literal.'
"${compare[@]}" --action status
```

Follow the [native handoff](#drive-the-host-handoff) for each trial. The host
must support fresh sessions, exchanging messages with the same running agent
and access to the prepared workspaces. Preparation alone launches no agents.
Use separate clean checkouts. Only supply shared setup instructions in
`--execution-instructions`. Never include optimization advice or prior results.

* **inferrsi** runs the regular benchmark session with explicit `--knowledge on`,
  measured diagnosis, session Find and a linked, nonempty Read before the
  first submission. A declared task-specific Record still takes precedence.
  This verifies delivery of knowledge. It cannot prove which ideas the agent used.
* **plain** receives only `TASK.md`, `baseline.py` and `candidate.py` in its
  workspace. The initiating host binds the session with `compare --action bind`
  before work starts. This starts the grading clock. The host keeps the
  Harness ledger outside the agent workspace and runs the same frozen task
  evaluator. The ledger pins the host grader in addition to the shared session
  runtime. Grading requires a running job bound to that ledger.
  The plain agent has no managed diagnosis, retrieval or strategy prompts.

All ten built-in tasks use the [Harness search profiler](../guides/profiler.md#search-diagnostics)
in this focus. Both arms freeze the same mode and use their own retained
candidate and history. The default is `--profiling auto`. Select
`--profiling each` at preparation to replay before every proposal, `first`
for the baseline, or `off` for no diagnostic replay. The same field is
available as `profiling` in the comparison JSON for this focus only.

The managed agent receives evidence at session start and settlement. For
plain, relay only that job's `profiling` field from bind and subsequent
`feedback` from grade. The grading host can handle a plain agent's request
for an on-demand replay before submission N with the following command.

```bash
"${compare[@]}" --action profile --trial "$task-r001-plain" --step "$N"
```

The same profiling policy applies when the managed search overlaps work
and plain uses synchronous cold grading. A submission acknowledgement carries
no diagnostics. Wait for settlement before requesting another replay. On
Qwen4 TTFT a managed resident service and Zygote must retire before the cold
diagnostic, which can increase startup cost on the next round. The host keeps
separate evidence under each campaign
and exposes receipts on the corresponding comparison trace rows. At shared
capture boundaries, differing collector availability or backends make the
pair ineligible for aggregate comparison. Individual formal scores remain
available. Independent Finals run without profiling.

For each plain submission, leave the candidate unchanged until grading returns.
The host supplies the one-based step and the agent's own description.
During grading and the independent retest, the host reserves that attempt.
Other trials on separate devices can grade, record and collect in parallel.
Wait for the in-flight grade before recording the same attempt. If a command
reports a busy lock, check the original job before resubmitting.

```bash
"${compare[@]}" --action grade --trial "$task-r001-plain" \
    --step "$step" --description "$description"
```

Wait for `grade` to return feedback before the plain agent drafts its next
candidate. When the managed arm receives `submitted`, it may work on a
separate draft. Run `session wait --attempt ID --until settled` with the
corresponding `--session` before using the next candidate.

Earlier experiments retain their shared policy on resume and retry.
Only for a frozen asynchronous plain arm, keep the original `grade` running
and poll `--action grade-status --trial "$task-r001-plain" --step "$step"`
from another shell. Acknowledge only `submitted` to allow a separate draft.
The original call owns settlement and any final retest.

Relay only that agent's `feedback` after grading. Both arms retain the best eligible
candidate under the frozen selection rule. The last submission triggers
the plain arm's independent retest of that selection, even if an earlier
step won. If no candidate improves on the baseline, the host retests the
baseline. Record the terminal observation afterwards.
Include the observed `benchmark_observation.optimizer` (`inferrsi` or `plain`)
in both terminal receipts. Missing or conflicting observations exclude the pair.
Collect both trials and run `"${compare[@]}" --action report` before leaving
the shell. The container runner exports the comparison directory with the
rest of `/work/result`.

A verified independent final that meets quality requirements contributes its
measured speedup even if the task verdict is `FAIL` for missing its target.
The report retains that verdict. Missing or invalid evidence excludes the pair.
An independent retest that fails quality excludes the pair even if it
includes a numeric speedup. The host cannot substitute an earlier score.
The performance ratio divides InferRSI final speedup by plain final speedup.
Baseline fallback counts as 1×. These measurements concern the selected agent
and runtime. They do not certify a marketplace plugin installation.

If the connection drops during plain grading, check the original job and
its receipts before taking action. A completed measurement must be retained.
The grading ledger is bound to its host job, so ordinary `session recover`
cannot resume a pending grade or final. If the attempt cannot finish, record
the terminal failure and collect the incomplete attempt. Follow the
[host retry procedure](#drive-the-host-handoff) for a fresh attempt with a
new session and workspace. Keep the interrupted attempt as evidence.

Across all focuses, the trace shows `quality_passed` when available and
falls back to the task verdict for older assessments. The final table
separates the task verdict from quality, target attainment and any reported
latency or image metrics. Only `--focus inferrsi` uses verified final speedup
to admit a quality-passing target miss. The other focuses still require
an accepted delivery for pair eligibility.

## Resolve and freeze configuration

CLI values override `.inferrsi/benchmarks.json` in the current workspace, then
built-ins. `--config` selects another non-secret JSON file. The resolved values
and their sources are frozen in `experiment.json`; each job references its
digest. Resume with the returned `--output`, never by preparing over that path.

Built-in budgets are eight rounds (two for `--focus inferrsi`), one repeat,
60 campaign minutes, 1,200 seconds
per evaluation/final reserve, and 90 minutes per Agent job. These are bounded
run settings, not universal performance gates. Select a prepared execution
environment before dispatch. An unconfigured entry returns
`configuration_required` with an actionable request; it does not fabricate an
NPU host. Read task requirements with `benchmarks show`. A private profile can be:

```json
{
  "schema_version": 1,
  "environment_id": "prepared-ascend-pool",
  "evaluation_prefix": "npu run --gpus {devices} --timeout 18m --wait 1m --",
  "execution_instructions": "Use the existing authorized target. Return each complete campaign tree to its declared local workspace.",
  "rounds": 8,
  "repeats": 1,
  "policy": {
    "metrics": ["speedup", "wall_seconds"],
    "tolerances": {"speedup": 0.0, "wall_seconds": 0.0, "tokens": 0.0},
    "minimum_pairs": 1
  }
}
```

`{devices}` comes from each task: Qwen needs one NPU, MoE needs two. Default task
arguments are Qwen `--pairs 2 --samples 3 --warmups 1` and MoE
`--pairs 2 --timeout-seconds 900`. Override one with
`--evaluation-args 'TASK=ARGUMENTS'`. Keep allocator wait/run/cleanup within the
outer evaluation timeout. Optional `model` and `effort` are requests, not proof
of actual host settings. Credentials never belong in this configuration.

## Drive the host handoff

The command manages experiment records. The initiating Agent calls its actual
host tools for fresh-session creation and observation, following `next_action`.
This is the same native handoff as [Agent sessions](../guides/native-agent-sessions.md).
The CLI neither starts a hidden Agent CLI nor invents a conversation identity.

1. Prepare: `benchmarks compare --config <profile.json> --output <new-directory>`.
2. Read `next_action`; call `compare --action dispatch --output <directory>
   --trial <id>`. Only `may_create: true` permits one native creation call.
3. Send the exact returned prompt with the declared workspace, and supported
   requested model/effort. Bind the confirmed native ID using `--action bind`,
   `--host`, `--session-id`, optional `--host-id`, and `--receipt <host.json>`.
   Each trial needs a distinct session ID within the host, including across
   repeats. Report verification excludes trials that share a binding.
4. Observe that same session. Retain actual host observations with
   `--action record --observation <observation.json>`. Uncertain creation stays
   `dispatching`; inspecting the original call takes precedence over relaunch.
5. After termination and artifact return, call `--action collect --trial <id>`.
   Keep failed/incomplete results. Each attempt is collected once. Repeating
   collect for that attempt returns its first record with `already_collected:
   true`; it writes no new snapshot and changes neither its classification nor
   retry eligibility. Use `--action report` to re-verify current evidence.
   By default, trials run in declared order, with arm order alternating
   between repeats. With sufficient devices, pass `--parallel` on dispatch for
   each trial you want to start while others are active. Keep each allocation
   separate and note concurrent execution when interpreting campaign wall time.
6. To retry an arm, call `--action retry --trial <id>` after collecting its
   terminal attempt. Retry is an explicit initiator decision. It is never
   automatic, and `next_action` never suggests it. It is refused while the
   current attempt is uncollected or not terminal, and when the collected
   attempt is an eligible completed result, so a valid result cannot be re-rolled.
   It is also refused while another trial is active, unless you pass `--parallel`.
   The retry keeps the collected attempt as evidence. It opens a fresh attempt
   with its own native job (`jobs/<id>-attempt-NNN`) and workspace
   (`<workspace>-attempt-NNN`) and the same frozen runtime. Use the retry's
   new start command, including its exact `--condition`.
   Dispatch, bind, record and collect that attempt as in steps 2-5, with a new
   native session ID. Never rename, move or edit an earlier campaign to retry.
   Retry does not change how Harness classifies a failure.
7. Generate a progress or final comparison with `--action report`. Read
   `--action status` to resume. It shows each trial's current `attempt` and its
   `previous_attempts`. Reporting never executes missing rounds/finals.

### Returning a campaign to the right attempt

New plans freeze a distinct `campaign_binding` (`attempt-v1` and a random ID)
even when two comparisons use identical settings. The managed start command
includes the trial ID, attempt number and comparison plan digest in the frozen
session condition. Keep this value unchanged when running remotely. Copy the
complete returned tree to that attempt's `campaign/` directory. The public
`--trial` ID and arm name stay the same across retries.

For new plans, Apps checks the native request and returned campaign at
collection and on every report, including archives. Read `campaign_ownership` in
each JSON attempt or the Case Trace comparison history for the live check.

| Value | What the evidence supports |
| --- | --- |
| `attempt` | The managed campaign matches this dispatch. |
| `grading_job` | The plain grader ledger matches its native job in a new plan. |
| `legacy_trial_only` | An older managed plan identifies the trial. Its original rules still apply and cannot distinguish retries by condition. |
| `request_mismatch` | The native job belongs to another attempt or lacks its expected reference. Its receipts cannot supply this attempt's observations. |
| `campaign_mismatch` | The returned campaign does not match the dispatch or changed between reads. Its rounds, final and measurements are withheld. |
| `null` | No ownership label is available, for example before a campaign returns or for an older plain trial. |

Plain trials prepared without `campaign_binding` still check `grading_job`.
The label stays `null` whether the job matches or differs. Check the trial's
`gaps` and the attempt's `reverification` for the result of the live check.

If a late return replaces a retry's campaign, the planned pair remains in the
report with an evidence gap. A verified native session can still supply its own
time window and observed counters. The campaign wall and costs that require
campaign coverage stay unknown. Restore the original tree and run `--action
report` again. A fresh check uses the restored evidence. The first collection
still determines retry eligibility. This check detects a misdirected return
and does not attest what ran on an external host.

All managed optimization arms require a diagnosis. Before
search, each such session profiles the frozen baseline or uses measurements from the
same workload and environment. It records the measured bottleneck with
`session diagnose --session <campaign> --bottleneck '<observed-bottleneck>'
--evidence <measurement-summary.txt>`. The UTF-8 input should contain the
measured values and scope. Knowledge retrieval follows the diagnosis. It is optional unless the task or
comparison focus requires delivery. The comparison JSON includes diagnosis IDs for each round.
Collection verifies the retained summaries and the round-to-diagnosis links
against the original round observations.

All non-prepare actions require `--output`. Dispatch/bind/grade/record/collect also
require `--trial`. Jobs are created just before dispatch so waiting for earlier
trials does not consume their host deadlines. Native deadline cancellation
still belongs to the initiating Agent and its supported host tools.

Native observation JSON uses the existing `agents record` format, plus:

```json
{
  "host": "<HOST>",
  "host_id": null,
  "session_id": "<NATIVE_SESSION_ID>",
  "state": "completed",
  "native_receipt": {"replace_with": "actual native tool response"},
  "benchmark_observation": {
    "model": "<ACTUALLY_OBSERVED_MODEL>",
    "effort": "<ACTUALLY_OBSERVED_EFFORT>",
    "environment_id": "prepared-ascend-pool",
    "environment_fingerprint": "<DIGEST_OF_NON_PRIVATE_RUNTIME_AND_DEVICE_PROFILE>",
    "knowledge_policy_violation": false
  }
}
```

These remain caller-exported observations, not authenticated host attestations.
Retain their underlying receipts. Include actual `usage_scope: session_total`
and `usage` counters when available; cached input is a subset of input. Final
host usage is never added to session round subtotals. Missing usage stays null.
Do not replace missing final counters with an earlier partial observation.

When the host reports when the native session started and ended, add that
interval to the terminal observation. It is the attempt's start and end for
attempt accounting:

```json
"native_session_window": {
  "session_id": "<NATIVE_SESSION_ID>",
  "started_at": 0,
  "ended_at": 0
}
```

Use Unix seconds from the host's own record of that session. The window must
name the bound session, must not end before it starts, and must contain the
campaign's start and end. Do not fill it from campaign timestamps or from the
time you recorded the receipt. Omit it when the host does not report it; the
attempt time then stays unknown, with a reason.

### Optional device allocation receipts

When the allocator exports the full session's reservations, the caller can
include this field in the same terminal observation as `native_session_window`.
Use the bound host and session, the trial ID and Unix seconds on that window's
clock. Each alias identifies one device within this attempt. Use opaque aliases
and keep the underlying receipts private.

```json
{
  "benchmark_device_allocations": {
    "trial_id": "<TRIAL_ID>",
    "session_id": "<NATIVE_SESSION_ID>",
    "scope": "trial_agent_session",
    "unit": "seconds",
    "complete": true,
    "intervals": [
      {"device": "a", "started_at": 100, "ended_at": 103},
      {"device": "b", "started_at": 100, "ended_at": 104},
      {"device": "a", "started_at": 102, "ended_at": 104}
    ]
  }
}
```

These caller-reported reservations total eight device-seconds. The report
merges overlapping half-open intervals per device, then adds the durations
across devices. A retry starts a fresh set of aliases. Each interval must have
positive duration and fit wholly inside the native window. An invalid interval
or more than 4,096 intervals makes the attempt's allocation time unknown.
Omit the field when unavailable or when adding it would exceed the existing
2 MiB observation limit. Never truncate the list or omit the base receipt.
No in-tree host collects allocations automatically.

**Allocated device-seconds** counts failed attempts too. Only a complete empty
export means zero. Missing or incomplete exports, unverifiable jobs, invalid
windows and shared sessions yield unknown with a reason. The JSON report
stores `attempts[].device_seconds` on each trial. Its `attempt_accounting`
shows `observed_device_seconds` for attempts with complete exports and
`device_coverage` (`complete`, `partial` or `unknown`). Only complete coverage
gives a `device_seconds` total. Aliases and intervals stay out of the report.
This measures reported allocation time independently of utilization, wall time
and task outcomes. It has no effect on eligibility or scoring.

## Isolation and evidence

Every trial has a separate workspace and frozen runtime. Shared code and task
bytes match. The on runtime receives the pinned package corpus. The off runtime
omits `knowledge/data`, authored atoms and compositions, the installed `_atomic`
generation and its pin. Managed session retrieval is disabled there. Both prompts exclude other skill
libraries, external knowledge tools, web research and prior trial solutions.
Public task/CLI instructions and ordinary target APIs remain available to both.
This is runtime-corpus isolation plus an instruction boundary; it is **not an OS
filesystem/network sandbox**. Report observed violations and bound conclusions
to this managed-knowledge treatment. Do not claim all latent or external
knowledge was removed. Remote trials return the exact full campaign tree;
arbitrary summaries cannot substitute for retained evidence.

Collection verifies the frozen task/protocol, budget, knowledge condition,
runtime identity, raw evidence and independent final candidate binding. Paired
actual model, effort and environment must match. For `--focus inferrsi`, both arms also use the
same configured interpreter path. Compute the environment fingerprint from the observed Python
implementation and version, framework and runtime versions, device model and
allocator profile. `python` selects the executable in the launch command.
Report generation verifies the campaign again to detect changes after collection.

A task can require a Record in each arm with Knowledge enabled. Its
`knowledge_delivery` declares a `query`, `scenario`, package `ref`, and
`decision` with a `purpose` and `target`. The
[Qwen task](../../src/inferrsi/benchmark/tasks/qwen21-denoise-npu/task.json)
asks only about a mechanism in the reference implementation. Those conditions
do not establish the trial's actual software, hardware or performance.

Preparation requires an installed generation that permits retention of the
selected items. It freezes the revision, decision receipt and content digest.
It also writes the target to a checked file in each enabled workspace.
Follow the prompt's session `find` command, select the required `ref`, then
execute its `read_args` before submitting the first candidate. Read rechecks
eligibility at delivery. The report verifies both receipts, including the
generation, purpose, target, sources and item identities. The evaluation time
can change. A change to the selected content disqualifies the delivery.

`context_bytes` sets the allowance per matching search (default 65,536).
The report counts the actual UTF-8 bytes of every delivered view, including
repeated reads. Missing or late delivery and an exceeded allowance exclude the
pair. A later retry cannot erase an overrun. Historical plans keep their
original whole-card, page and requested-budget checks. A new scoped request
cannot fall back to a whole card. For tasks without a required Record, only the InferRSI arm of
`--focus inferrsi` requires a linked Read.

Each round can supply `--strategy <description>` and repeated
`--knowledge-ref <delivered-context-path>` in addition to `--hypothesis`.
Harness accepts citations only to contexts already delivered in that campaign.
The trace labels these as Agent declarations; delivery does not prove use.
Unrecorded citations remain unknown, rather than treating every previous search
as knowledge used by every round.

## Review a comparison in the Case Trace Dashboard

For an existing experiment, request the two extra views when generating a
progress or final report. Use the comparison directory containing
`experiment.json` and `state.json`.

```bash
inferrsi benchmarks compare --action report --output "$comparison" --case-trace
```

Open `reports.dashboard` (`dashboard.html`) offline. The **Case** selector lists
every planned trial by task, arm and repeat, including pending trials. Compare
the status at collection with the current recheck. Earlier attempts have only
summaries. The rounds and separate final belong to the current attempt. A
missing final remains unknown even when a round was adopted.

`reports.trace` (`trace.json`) holds the same data embedded in the Dashboard.
Each [Case Trace v1](../../trace/case_trace.schema.json) is reconstructed from
one trial. Its ID contains the SHA-256 of the exact `comparison-result.json`
bytes and the one-based trial position. Use the zero-based JSON Pointers in
`extensions.comparison.ref`, the attempt summaries and the measurement rows
to inspect that file. Only the comparison report determines eligibility and
paired conclusions. Keep the views private and use them only for review.

The option requires `--action report` and `--output` alone. The report uses
the frozen focus and includes all trials. Without `--case-trace`, the usual
JSON, Markdown and HTML outputs are unchanged.

### Inspect paired final measurements offline

Use the two files from the same authorized report directory. The Python
reader works on the exported bytes alone. It never opens a session or starts
an evaluation.

```python
from pathlib import Path
from inferrsi.apps.views.comparison_findings import comparison_findings

directory = Path("reports") / "<export-id>"
review = comparison_findings(
    (directory / "comparison-result.json").read_bytes(),
    (directory / "trace.json").read_bytes(),
)
for finding in review["findings"]:
    print(finding["task"], finding["repeat"], finding["gaps"])
    for metric in finding["metrics"]:
        print(metric["name"], metric["delta"], metric["unit"], metric["gaps"])
```

Each delta subtracts the reference from the treatment in that repeat.
For MiniCPM-o duplex, a negative first-packet delta means an earlier response.
Check sustained RTF separately. A later first packet can shorten its measurement
window while the last packet arrives at the same time. Packet timings and
per-round RTF are unavailable in a comparison summary. Inspect the original
authorized packet evidence before attributing a change to buffering.

Follow the JSON pointers in each finding back to the report. The round index
pairs submission numbers for navigation only. Consecutive completed rounds
without adoption can flag a useful review interval. A rejected candidate
may still have improved a local metric. Never infer parentage from row order.

A missing or incompatible binding leaves the affected delta null. Older
reports without explicit attempt ownership can still supply individual
observations. A matching digest checks consistency, not the authenticity of
the experiment. Keep the output private and use the Benchmark report for
formal decisions, including eligibility and cost comparisons.

For a single managed session, read its automatic trace directly. Its
selection reason can be generic even when the assessor identifies a missed
RTF gate. Keep both reasons next to the exact attempt.

```python
from pathlib import Path
from inferrsi.apps.views.comparison_findings import managed_round_findings

trace = Path("<session>/trace/trace.json").read_bytes()
for row in managed_round_findings(trace)["rounds"]:
    print(row["attempt_ref"], row["task_score"], row["verdict"],
          row["selection_reason"], row["assessment_reason"])
```

A task score alone does not establish eligibility. A null reason means the
reader lacks a recognized diagnostic for that observation. Use the returned
pointers to inspect the private source. A single session cannot supply a
paired difference.

### Try a two-repeat CPU example

From a development checkout, run the synthetic comparison with a fresh
temporary directory. It uses local subprocesses and synthetic host receipts.

```bash
demo=$(mktemp -d)
python -m pytest --basetemp "$demo" \
  tests/benchmark/test_benchmark_compare.py::test_comparison_case_trace_round_trip
find "$demo" -path '*/two-repeats/reports/*/dashboard.html'
```

Open either page and select **test-work · on · repeat 1**. The first attempt
failed. The retry recorded a round score of 2 and an independent final of
1.75×. The test removes the first job's evidence before the second export.
Only the later page shows that job's failed recheck. Both pages preserve the
original failure, and repeat 2 has no measurements. The test validates all
four cases against the schema and checks the embedded JSON and file digest.

## Read the report

The report leads with [Benchmark metrics](benchmark-metrics.md): each arm's
independent final speedup, accepted/assessed steps and token coverage, followed
by paired performance benefit and token consumption ratios. This versioned
summary and the efficiency assessment use opposite token ratio directions.

**Session tokens.** Newly prepared comparisons freeze
`"token_coverage_rule": "terminal-session-v1"` in `experiment.json`. Both
collection and reporting check the selected attempt's
[terminal declaration](benchmark-metrics.md#token-scope-and-producer).
For example, two hosts exporting 10 and 100 tokens without coverage
declarations provide two observations. Both the consumption ratio and the
efficiency factor stay unknown. A policy selecting tokens reports
`insufficient_evidence`. A speedup-only policy can still compare the finals.
With complete declarations the ratios are 0.1 and 10 respectively. Two
verified zeros give a neutral efficiency factor and an undefined consumption ratio.

On a historical plan without the rule, the attempt table can show `complete`
for a host export while the versioned metric shows `partial`. The table replays
the original counting rule. The versioned metric requires a coverage declaration.

**Final performance** describes how each task's independently retested speedups
compare. Read `final_performance.tasks[]` in the command output or JSON report.
Its `value` is the task's complete `performance_benefit_ratio.value` from
`benchmark_metrics`. The numerator is the treatment arm and the denominator
is the reference arm. The report names both arms.

| `direction` | Meaning for the treatment arm |
| --- | --- |
| `1` | Higher final speedup than the reference, beyond the frozen tolerance |
| `0` | Within the inclusive reciprocal band from `1 / (1 + tolerance)` to `1 + tolerance` |
| `-1` | Lower final speedup than the reference, beyond the frozen tolerance |
| `null` | Insufficient evidence. Check `eligible_pairs`, `planned_pairs` and `missing_reasons` |

Every planned pair must have comparable finals. Missing verification, mismatched
environments or an unsupported metrics policy leave the direction unknown.
If all finals are present but the planned count falls below `minimum_pairs`,
the ratio stays visible with `minimum_pairs_not_met`. Neither `observed_only`
nor the cross-task average supplies a direction.

The performance ratio follows the versioned metric's `metrics_comparable` gate.
For example, in a Knowledge comparison a host can report failure after a
verified final. The final measurement can still be comparable while the
trial is ineligible for efficiency. In `--focus inferrsi`, a trial gap
also clears `metrics_comparable`. Check the trial gaps in either case.

**Efficiency** uses pairs with every selected metric available. For example,
two final ratios of 2 and 0.25 give a performance ratio of about 0.707 across
both pairs. If tokens are selected and the second pair lacks usage, the speed
factor in `assessment` is 2 from the one remaining joint pair. Its direction
describes that subset only. Efficiency remains `insufficient_evidence`.
The complete final result cannot establish a same-budget win or explain which
search method caused the difference.

**Campaign window overlap** shows whether the two selected attempts for each
task and repeat have overlapping recorded campaign windows. The report uses the
campaign start and settlement times. Touching windows are disjoint with zero
overlap. Missing or invalid times are unknown. In the JSON report,
`assessment.pairs[].campaign_overlap` records the status and overlap seconds.
Use this observation when interpreting campaign wall times. Measuring contention
requires separate device evidence.

**Attempts and wall time** lists every retained attempt of each arm: the
attempt count, failed attempts with their statuses, the successful campaign wall
(the selected attempt's campaign wall, when that campaign completed) and the
total wall. Total wall runs from the first attempt's `native_session_window`
start to the last attempt's `native_session_window` end. It therefore includes
native start-up before a campaign exists, failed attempts, retries, wrap-up
after the last campaign and the gaps between them. Campaign start/end and receipt
arrival times are never used as attempt boundaries. When a needed boundary is
missing, invalid or unverifiable, total wall stays unknown. The **Unknown
reasons** column then names the attempt and the reason. Failed attempts are
terminal attempts without an eligible completed result; a pending or running
attempt is not counted as failed. Trials with more than one attempt also get
a per-attempt table.

**Observed tokens** sums attributable counters once per attempt. **Tokens
across attempts** requires every attempt to have complete coverage under
the frozen rule. If a failed attempt exports 24 tokens without a declaration
and a covered retry uses 100, the selected attempt contributes 100 to the
assessment. The arm reports `observed_tokens: 124`, `token_coverage: partial`
and `tokens: null`. Unreadable or shared sessions contribute to neither sum.
With no attributable observations, coverage is `unknown`.

A collected attempt keeps the status, eligibility and gaps it was collected
with. Failed attempts count only this recorded classification. A lost or changed
job therefore cannot turn a recorded failure into "not run", or a recorded
eligible completion into a failure. Report still re-reads every attempt. The
re-read is kept apart under `reverification`, with its own status, eligibility
and new gaps, and is shown as *current evidence not re-verified*. Current
evidence that does not re-verify withholds the successful campaign wall, and
the selected attempt's verdict is still re-verified live. Costs (tokens, attempt
window, campaign wall) come only from evidence that re-reads now. An attempt
whose evidence cannot be re-read has unknown cost, not its recorded cost.
Every operation strictly checks the frozen plan, the retained collection digests
of every attempt and each trial's current runtime copy before it acts. Before
any record is read, every collection reference, current or archived, must name
its own regular file directly under this experiment's `collections/`. Each
record's `id` must be the trial that holds the reference and its `attempt`
the attempt the reference stands for, so two valid references exchanged between
trials, or between attempts of one trial, are refused rather than misattributed.
A record written before retries existed carries no `attempt` and is attempt 1. At
most 2 MiB are read from a record. A
changed, lost, linked, foreign or exchanged collection record therefore stops
retry, dispatch (also with `--parallel`) and every other operation before a
workspace is published or state is written. Report checks an earlier attempt's own
runtime copy only for that attempt. A missing or changed copy is a re-read gap
of that attempt, and its cost is unknown. Its recorded classification and the
other results stay in the report. This
accounting is descriptive. The frozen verdict still uses each arm's selected
(latest) attempt, re-verified live, including its campaign `wall_seconds`, and
is unchanged.

Apps writes a new JSON/Markdown/offline-HTML report snapshot under `reports/`.
Start with the conclusion and per-task comparison, then inspect complete traces
(strategy, hypothesis, knowledge citations, round/best speedup, correctness and
selection), independent finals and evidence gaps. JSON digest links the two
readable documents to the same snapshot. Original campaign evidence is retained.

Benchmark rules compare paired on/off benefit factors: on/off speedup, off/on
wall time or tokens. The default efficiency basis is final optimization speedup
and actual campaign wall time; token usage is displayed separately. Add tokens
to policy.metrics only with comparable whole-session observations. Tolerances
are frozen relative neutral bands, not statistical significance tests.

Efficiency and final performance use the same arithmetic on their respective
pairs. For an odd count, the middle ratio supplies the factor. For an even
count, the factor is the geometric mean of the two middle ratios. Benchmark
retains their original operands through multiplication, so swapping the same
two measurements between repeats gives exactly 1. The reported factor is
neutral at both ends of the reciprocal band. For example, 2.1 versus 2 is
neutral at a 5% tolerance in either arm order. No extra margin is added.
Recomputing older reports can change the last digits of a ratio and correct
a direction at a boundary. Historical reports remain unchanged.

Conclusions distinguish observed improvement, no gain, regression, tradeoff and
insufficient evidence. Missing/invalid declared pairs stay in denominators and
make the overall comparison insufficient. Statistics are per-task medians of
paired log ratios; unrelated task latencies are never pooled. Results are
descriptive within the declared tasks, budgets and repeats, never a general
knowledge-efficacy or model/service E2E claim. Set campaign-specific minimum
repeats and neutral tolerances before search when stronger evidence is needed.

Apps owns configuration, composition and presentation; Benchmark owns task and
comparison rules; Harness owns optimization execution and retained facts;
Knowledge owns the delivered material. No new core-to-core imports are added.
