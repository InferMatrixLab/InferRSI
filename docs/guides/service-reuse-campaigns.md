# Evaluation with a per-attempt service instance

Start this evaluation with `--evaluation-config`. It uses the default
reference-then-candidate comparison. By default, one instance handles the warmup,
measurement, quality checks, and optional profiling within a single attempt.
A retry on this path starts a new attempt and a new instance in the same logical
search round. Approved [native Box rounds](#native-managed-rounds) can reuse a
resident process across rounds.
One-shot command evaluation can use the same comparison order or select `--comparison abba`.
Packaged `benchmarks session` tasks keep their existing protocol. Before search,
supply the model, workload, quality task and numerical acceptance thresholds.
Include a profiler in the protocol if you need supplementary profiling evidence.

The CLI sends typed operations to `inferrsi.harness.manager.run_session`.
Manager owns the campaign lock, frozen plan and session state. Apps reads these
records to present progress and results.

For a model-free, relocatable CPU walkthrough using an installed core wheel, see
the [external-service example](../../trace/external_service_cpu/README.md). It
checks actual configurations, measurement boundaries, precheck refusal and owned
interruption/cleanup without adding another runner.

## Prepare the protocol

Use the Git checkout root and commit the declared project inputs first. The
controller records the source repository and commit, and rebuilds each execution
workspace from that commit's Git objects, including baseline, reference refresh
and final. It reads declared tree members and raw blobs directly, preserving their
executable modes while making copies read-only; archive export attributes cannot
omit or rewrite inputs. Keep those repositories and commits available throughout
the campaign.
Replacing a retained directory does not replace the executed version; an unavailable
source commit makes execution INCONCLUSIVE. Older records without a source repository
cannot establish that binding and must start a new campaign.
With [candidate pre-checks](candidate-static-check.md) (`--candidate-pre-check=l0|l1`
or legacy `--candidate-static-check`) or `--multistage` enabled, a round can
submit uncommitted files. For a candidate continuing to runtime, Harness seals
the retained files into a private Git revision for execution, profiling and final.

The protocol directory contains the caller's scripts and
any declared inputs. Campaign output must be outside the project and protocol.

Supply a JSON file with these fields; every threshold and workload is explicit:

| Field | Contract |
| --- | --- |
| `schema_version`, `protocol_id` | Integer 1 and a nonempty caller-owned protocol ID |
| `conditions` | `id`, `workload`, `model`, `precision`, `topology`, `runtime`, `timing_scope`, and an `effective_config` object |
| `commands` | Argv arrays for `precheck`, `service`, `ready`, `warmup`, `measure`, `quality` and `stop`, each using a retained `{protocol}` script. Add `profile` to enable capture |
| `sampling` | Positive `stage_timeout_seconds` and optional positive `profile_timeout_seconds`. Each of `baseline`, `candidate` and `final` declares positive integer `repetitions` and nonnegative integer `warmups`. Zero warmups require `warmup_reason` |
| `sampling.adaptive` | Multistage only. Explicit boolean, default `false`. See [paired baseline](#paired-multistage-baseline) |
| `sampling.ci_half_width_pct` | Positive target for adaptive sampling, default 4 percent |
| `sampling.isolated_mixed` | Optional [homogeneous mixed streams](#isolated-mixed-load) and on-demand profiling |
| `sampling.request_profile` | Optional [task request evidence](#task-request-evidence) for a trusted task client |
| `sampling.kl_limits` | Optional preapproved `mean` and `max` in nats for a task with `request_profile`. Otherwise A1 calibrates them |
| `sampling.s4` | [Request matrix](#s4-request-matrix) for multistage fixed-length greedy generation |
| `sampling.s4_mode` | Multistage services default to `matrix`. Use `task` for a dedicated task client without a matrix |
| `scenarios` | Objects declaring unique string `id`, `workload`, positive integer `requests`, and positive integer `required_successes` no greater than requests |
| `objectives` | Objects described below; at least one participates in gain assessment |
| `ranking` | Unique objective IDs in priority order |
| `quality` | `mode`, `dataset`, `scorer`, `key`, `unit`, `direction`, positive integer `samples`, plus the corresponding quality gate |
| `stagnation` | `{"disabled": true}`, or positive integer `rounds` and `action` equal to `advisory` or `pause` |
| `reference_guard` | Positive `max_age_seconds`, positive integer `max_rounds_without_refresh`, or both. Optional `short_check`. Disabling requires Intake approval and a nonempty `reason` |
| `screening` | Optional argv `command` and positive `estimated_gain`; the estimate never replaces a formal gate |
| `cold_device_lease` | Optional device identity for a supervised, independent probe and service. Requires explicit `box_resident.enabled: false` and `box_zygote.enabled: false`. See the [compiled operator example](../../trace/stream_pool_operator/README.md). |

An objective declares `id`, `scenario`, dotted JSON `key`, `unit`, finite inclusive
`domain: {"min": ..., "max": ...}`, `direction` (`minimize`/`maximize`),
`aggregate` (`median`/`mean`), `threshold_type`, boolean `gain`, `gain_threshold`,
`parent_regression_limit`, and `cumulative_regression_limit`. Gates must be
finite and nonnegative. Threshold types are `relative_percent`, `absolute`,
and `percentage_point`; the last uses percent values and unit `%`. Use absolute
thresholds for negative-valued domains.

An objective may also set `final_min_improvement_pct` to a finite nonnegative
percentage. For example, set it on each latency scenario when every workload
must improve. If a gain or regression check fails before target evaluation,
the final performance receipt records that failure and omits `final_targets`.
Otherwise, each objective with a minimum must improve by at least that
percentage over its final reference, in its declared direction. The receipt
records each configured minimum and its outcome in `final_targets`.

A primary Intake target, when configured, must also pass. Without a primary
target, the per-objective minima are the only additional performance targets.
Search rounds continue to use their existing gain and regression limits.

For quality, `absolute` requires `threshold`. `baseline_comparison` requires
nonnegative `tolerance` and compares with the compatible retained baseline score.
The approved `quality.unit` is the scale for the threshold and the additive
tolerance. Each scored receipt, including an external baseline reference, reports
its own `unit`. The harness converts `fraction` / `ratio` and `%` / `percent`
to the approved scale before storing the score. Other units must match exactly.
Unknown or incompatible units produce `INCONCLUSIVE`. A baseline tolerance in
`%` specifies percentage points. By default the baseline service collects the
reference after its performance.
An optional `reference_path` points inside the retained protocol to a compatible
existing baseline quality result. In addition to the quality-result fields,
that result declares `revision`, `conditions`, `service_id`, and `run_id`.
Missing or incompatible reference evidence is INCONCLUSIVE.

Commands are argv, not shell fragments. Put environment setup and pipelines in
reviewed project scripts. Available replacements are `{python}`, `{protocol}`,
`{candidate}`, `{baseline}`, `{attempt_dir}`, `{effective_config}`,
`{service_receipt}`, and, for finite client commands, `{result}`. Scripts also
receive `INFERRSI_ATTEMPT_REQUEST`, identifying the retained request document.
Use runtime secret injection; do not put credentials into these records.

An optional `reference_guard.short_check` declares its argv `command`, dotted
`metric_key`, `unit`, nonnegative `max_drift_pct` and
`check_point: "before_comparison"`. Include `{protocol}` and `{result}` in its
command. Supply `timeout_seconds` if it needs a different limit from
`sampling.stage_timeout_seconds`. The probe writes a completed result with the
declared finite metric, exact unit and attempt binding. It runs against the
frozen A workspace, outside the candidate service. Baseline and refresh retain
an anchor for later probes. Missing probe evidence or excessive drift blocks
comparison before launching the candidate service.

### Candidate gain and the final performance target

Review each stage’s candidate gates and the independent final target before
approving the executable brief.

| Gate | Input | Reference and stage |
| --- | --- | --- |
| Per-round gain | `objectives[].gain_threshold` in `--evaluation-config` | Each designated gain objective compares the candidate with the current `comparison_parent`. For a `relative_percent` initial primary objective, set intake’s `acceptance.min_improvement_pct` to its per-round percentage. |
| Additional candidate prefilter | For a non-percent initial primary objective, intake freezes `acceptance.min_improvement_pct` as `candidate_min_improvement_pct`. | Before quality evaluation, the first ranked metric of the active stage must also improve by this percentage. A single-protocol plan compares with `initial_reference`. A staged plan using the final-baseline refresh policy compares with the current `comparison_parent`. |
| Campaign target | Intake’s `protocol.target_kind` and `protocol.target_value`, frozen as `performance_target` | The independent final retest evaluates the first ranked objective under the final protocol. An absolute target uses that objective’s unit and direction. A relative target uses the frozen `initial_reference` in a single-protocol plan or the baseline remeasured for the final retest under the stage refresh policy. |

A candidate that clears the round’s performance gates can proceed to quality
while it is still short of the final target. If quality passes and it outranks
the incumbent, it becomes the next comparison parent. Existing frozen
plans use their recorded gates and reference policy on replay.

## Service and result interfaces

The `service` command stays in the foreground. Harness owns its process group
or Windows Job through the complete attempt. A short-lived launcher that leaves
an unowned server behind is unsupported. `--evaluation-prefix`, when supplied,
wraps this foreground service. Remote resource ownership needs its own project
adapter; a bare pre-existing endpoint is insufficient.

`precheck` normally writes `status: completed` and boolean `passed`. A new
plan can opt into [coverage continuation](../../trace/stream_pool_cpu/kv-precheck.md#coverage-continuation)
by freezing `--continue-on-coverage` as the last argument of the trusted
precheck command. Only this plan accepts a coverage receipt without `passed`.
The service assessment remains independent of the screening result.

All other clients
write an object with `status: completed` and `binding` equal to the attempt's
request document. The adapter must derive the binding from the actual service,
loaded code and configuration, rather than simply echoing supplied paths.

`ready` additionally returns `ready: true`, `ownership: local_process_domain`,
`owner_pid` equal to the foreground owner PID, `loaded_root` equal to the actual
execution copy, and `loaded_revision` equal to the retained revision. The caller's
startup script can write its endpoint into `{service_receipt}` for clients.
Harness checks service liveness and binding between stages.

Each measurement result contains `scenarios[scenario_id]` with `workload`, actual
`requests`, `successes`, the declared metric fields, and `units[objective_id]`.
Every repetition covers every required scenario. Warmup results are separate.
Quality results contain `dataset`, `scorer`, `samples`, `unit`, and the declared numeric
score field. An explicit `status: candidate_failure` from precheck/quality is a
rejection; crashes, absent evidence and incompatible results are INCONCLUSIVE.

A candidate profile returns `validated: true`, nonempty attempt-relative
`artifacts`, and numeric host-clock `capture_started_at`/`capture_ended_at` within
the profile stage. Its project script owns actual profiling and validation.
Harness retains the full receipt in `execution/profile/result.json` and checks
that the listed artifacts exist and are nonempty. Round records store the receipt
path, binding, capture interval and artifact locations. Collector-specific payloads
stay in the receipt. The capture interval and artifact locations share a 32 KiB
limit on their encoded JSON size. Exceeding it reports a profiling error and the
evaluation keeps its performance and quality verdict.
Performance samples exclude profiling requests and time. `stop` returns `cleanup_complete: true`;
Harness also stops and verifies its owned process domain. Unknown cleanup blocks
further execution until investigated.

Cleanup has a separate bounded window of `sampling.stage_timeout_seconds`, starting
when `stop` is invoked even if the evaluation deadline was exhausted. This window
is additional to the evaluation/campaign budget and is recorded as
`cleanup_timeout_seconds` with `cleanup_budget_scope: separate_from_evaluation`.
It applies per service, including each service in a reference refresh. Owned process
termination still runs afterward. A successful cleanup does not change a timed-out
evaluation's INCONCLUSIVE verdict.

### Select the deployment before the run

Service rounds and multistage S4 can use the same task hardware profile.
At protocol preparation time, select one entry from the task's
`hardware_profiles` using its `default_profile` or an explicit name.
The [NPU TTFT task](../../src/inferrsi/benchmark/tasks/qwen4-35b-ttft-npu/task.json)
declares one service. The [NPU PD task](../../src/inferrsi/benchmark/tasks/qwen4-35b-pd-decode-npu/task.json)
declares separate prefill and decode services.

```python
import json
from pathlib import Path
from inferrsi.harness.executor.serving.hardware import configure_hardware

task = json.loads(Path("task.json").read_text())
configure_hardware(settings, task)  # Use profile="a2" to select that entry explicitly.
```

Run this before writing the evaluation config and preparing the target review.
The helper sets the model, precision and topology in `conditions` and copies the
selected entry into `conditions.effective_config.hardware_profile`. Existing
unrelated effective settings and task commands are preserved. A profile marked
`reserved_unverified` requires explicit experimental opt-in via
`allow_unverified_profile=True`. Its qualification status stays in the record.

Each service declares `devices`, `parallelism` (`tp`, `dp`, `pp`, `expert_parallel`),
`serve_args` and environment overrides. Device counts follow TP × DP × PP
per service. EP uses the assigned ranks. The launcher reads the selected
profile from `{effective_config}`, including any scheduler, cache, graph,
quantization and batching options. Keep the original task's device ownership,
model checks and ready protocol. A qualified native Box adapter retains its
own launch path and must agree on parallelism. Selection grants no new Box
topology support.

### Paired multistage baseline

New service sessions started with `--evaluation-config` and `--multistage`
freeze `baseline_rule="paired-service/v4"`. The legacy `--evaluation-mode
service_reuse` entry point uses the same rule. Like v3, these sessions do not measure,
record or gate on stable output prefixes. Existing v1 and v2 plans keep their prefix
checks for both execution and replay. Only v1 uses 95% for all roles.
Ordinary managed and one-shot sessions keep
their original lifecycle. The rule supersedes the previous automatic choice of
adaptive sampling for large matrix budgets. The client and workload are separate
choices. A mixed workload can run under either client.

Use fixed sampling by default. To enable adaptive sampling for a matrix or a
task, include these fields in the existing `sampling` object.

```json
{
  "adaptive": true,
  "ci_half_width_pct": 4,
  "baseline": {"warmups": 1, "repetitions": 12},
  "candidate": {"warmups": 1, "repetitions": 9},
  "final": {"warmups": 1, "repetitions": 12}
}
```

Each role needs an explicit cap. The two baseline launches, reference refreshes
and final each need at least seven waves for a 95% interval. A candidate needs
at least five for a 90% interval. A larger scenario `minimum_waves` raises the
corresponding minimum. Each wave
must cover every scenario, including its required successes and any private
strata. The primary gain metric must use a median of positive wave values.
Incompatible budgets and estimators fail at start. Fixed three- and five-wave
measurements use all their waves, without a separate pilot search.

`session baseline` runs two independent cold activations under one attempt
deadline. Each gets its own precheck, warmup, full measurement budget, quality
evidence and cleanup. A1 must release the service before A2 starts. Each launch,
reference refresh, candidate and final counts from its first measured wave,
including slow waves. Adaptive sampling stops at the first qualifying
time-uniform median interval. An exhausted interval cannot supply a score.
The larger distance from the median to either endpoint, divided by the median,
must be at most `ci_half_width_pct` percent. Interval coverage assumes independent
waves with a common median. Subclass windows never count as independent waves.

Candidates use the following one-based order statistics from both ends.

| Waves | Lower and upper endpoints |
| --- | --- |
| 5–8 | Minimum and maximum |
| 9–12 | Second smallest and second largest |
| 13–15 | Third smallest and third largest |
| 16 | Fourth smallest and fourth largest |

Through wave 16 the boundaries cover 59,280 of 65,536 fair sign paths
simultaneously. Later looks retain at least the fourth rank and spend at most
0.004 additional crossing probability using exact binomial tails.
Baseline and final keep the original beta-mixture sign sequence.

A low initial rate never settles a candidate. Complete the required waves
for every scenario and reach convergence before applying the performance gate.

A1 establishes the reference output. With Top-5 evidence, budget at least two
baseline waves. Compare later waves against the first on common histories,
including the first divergence. The threshold is 0.965 times the average
agreement across those waves. A2, candidates and final runs use the frozen
threshold. A Top-5 alert means at least half of the waves fell below it.
For task profiles, an alert triggers KL review as described below. For a
matrix with Top-5 evidence, an alert still counts as a built-in quality
violation. Token-only matrices keep their per-request precision checks
without a cross-wave output gate. Missing business evidence cannot be
replaced by a consistency score.

The target declaration, calibration method, evidence and `attainable_value`
are required at start. Omit `baseline_samples` for this rule. The plan records
`pending_baseline`. The baseline review uses the two real launch aggregates,
even if the input supplied older samples. Each launch has equal weight. For a balanced rate,
average corresponding bucket latencies across launches before recomputing the
rate. Frozen v1 task plans keep the arithmetic mean of the two launch rates.
Bucket comparisons use inclusive decimal limits in v2. Earlier plans replay
the original floating-point calculation at the boundary.
The merged matrix reference retains `values`, `s4_e2e_ms` and `s4_groups`
for scoring, bucket comparisons and online observation.
The absolute difference of the two aggregates gives noise in the objective's
gain units, including for media. A relative gain uses the merged reference
as denominator. In v4, at least one gain threshold must strictly exceed its
own measured noise. The comparison uses the recorded decimal values for
relative, absolute and percentage-point gains. Equality fails the check.
All other baseline checks still apply.

For each gain objective, `target_review` records `attainable_gain` and the
calibration `decision`. If the estimated gain exceeds the finite float range,
v4 preserves it as an exact integer or fraction in a string.
A nonpositive estimate or a threshold above the estimate
produces `outside_attainable_range`. In v4 this warns about the proposed goal.
The independent `exceeds_noise` flag controls admission even when that warning
is present. Candidate selection and final evaluation keep the frozen targets.
Frozen v1–v3 sessions still require at least one `supported` decision and
retain their original record format during execution and replay.

Read the committed result at
`baseline/attempt-<id>/baseline.json` relative to the session root. It records
both bindings, `measurements`, per-objective `target_review` and the assessment.
The raw launches are `execution/a1.json` and `a2/execution/execution.json`
relative to that attempt. Private output evidence lives under
`.private/s4/<attempt-path>/execution/review.json` and the corresponding
`a2/execution/review.json`. Settlement checks both launches against their
request and process receipts. Only a passing pair establishes the initial
reference and first comparison parent. A retained business reference keeps its
original source. Otherwise A1 supplies the measured quality reference.

A missing or invalid launch, failed A2 check, unusable calibration or failure
of the frozen target rule makes the baseline `INCONCLUSIVE`. Inspect the attempt
receipts. After confirming cleanup, explicitly retry with `session baseline
--retry-of <id> --repair-reason <reason>` under the original protocol and
remaining campaign budget. The retry starts from A1. No candidate can use
a partial pair.

### Task request evidence

Ordinary task clients can use fixed or adaptive sampling with their existing
scenarios, measurements and quality checks. For a task that additionally
returns request-level Top-5 data, use a trusted client with a declared
`short`, `mixed`, `long` or `media` request profile.

```python
from inferrsi.harness.executor.serving.s4 import configure_task

configure_task(settings, "mixed")
```

This sets `sampling.s4_mode="task"` and `sampling.request_profile`. It preserves
the task's own quality contract when present. For consistency-only tasks it
installs the built-in quality command. Use one complete profile per wave.
A balanced rate needs an explicit latency cap for each bucket.

The trusted client reads the JSON file named by `INFERRSI_S4_CONTEXT`.
Send the same `top_k=5` on all requests, including those outside `selected`.
Never send selection information to the service. Include ordered physical
`request_ids` in the measurement result. At the private `ledger` path write
`binding`, one-based `repetition`, matching `scenarios` and an ordered
`requests` list. Each row has `request_id`, `ordinal`, `kind`, `input_tokens`,
`output_tokens` and `top_k`. Only selected rows retain a `sample` of
`[chosen_id, [[token_id, logprob], ...]]` per output position. See the
[CPU example](../../tests/fixtures/s4_task_client.py). The same private
isolation requirements apply as for the matrix.

The private context supplies `anchor_ids` from A1's first measured wave.
It is null for that wave. Later waves get a map from request ordinal to
the five baseline IDs at each position. When an ID leaves the current
Top-5, append a third list of `[token_id, logprob]` pairs to the retained
step using the actual probabilities from the same forward pass. Keep the
visible request format identical for all requests. Never resubmit a request
to fill a gap.

A Top-5 alert, a changed choice, changed or missing baseline log probabilities,
or excess probability mass triggers truncated forward KL over the full window.
Compare the five baseline IDs plus the remaining mass on common histories,
including the first divergence. Average steps within requests, requests within
waves and waves within the window. Also check the largest single-step KL.
A1 freezes the largest later-wave mean and peak against the first wave,
unless the task already supplied `sampling.kl_limits`. Each limit must be
finite and `0 <= mean <= max`. A2 cannot revise either limit.

The built-in task check requires complete calibration and a passing KL review
when triggered. A passing review resolves the alert even if the chosen token
changed. An incomplete or over-limit KL review is `INCONCLUSIVE` and blocks
selection. A task-owned business scorer remains authoritative. Inspect
`execution.s4_review.kl` for the review result, or `null` when no review was needed.

### Adaptive mixed baseline for S4 tasks

Historical `sampling.mixed_review` plans retain their recorded calibration,
quality rules and evidence paths. Frozen v1 and v2 plans keep their prefix
checks, including the historical v2 default of 16 waves. Frozen v3 plans
keep their Top-5 and truncated KL rules. Use the recorded runtime to resume
execution. New sessions reject `mixed_review`, including in later stages.
Migrate the workload using [task request evidence](#task-request-evidence)
and choose sampling independently. The complete mixed procedure that previously
needed four or five starts now uses two. The default matrix goes from one
in-session baseline start to two to measure cross-launch variation.

### Isolated mixed load

Enable this option on a new mixed text matrix, a mixed request-profile task,
or a plain `s4_mode="task"` protocol with its own quality command. Private
matrix and request-profile clients still require Landlock. Plain tasks keep
their public performance receipts and supply their own quality evidence.
Use one scenario with 32 required logical requests and a single median
`geomean_e2e_rate` objective in `1/s`. Matrix clients require zero arrival
spacing. Set the per-role budgets before intake.

```python
from inferrsi.harness.executor.serving import s4

for role in ("baseline", "candidate", "final"):
    settings["sampling"][role]["repetitions"] = 16
s4.configure_isolated(settings, concurrency=4, window_requests=8,
                      profile_after_failures=3)
s4.prepare_inputs(protocol, measurement_token_ids, diagnostic_token_ids)
```

The helper enables adaptive sampling. It expands a scalar
`bucket_regression_pct` into a map and defaults missing limits to 5% for
every kind. A supplied map must cover all seven kinds. The default window
size is `max(6, 2 × concurrency)`. Each window must hold at least six requests
and at least one request per slot. Use two separate tokenized texts. Each
needs at least `16384 + 7 × (3 × window_requests + 16 × concurrency)` tokens.
Before freezing, the harness checks the input lengths and rejects duplicate
leading 16-token blocks across both corpora. For P the shared prefix is
checked once, then the first block of each suffix must be unique. Keep
warmup inputs separate.

Call `s4.measure(result_path, send, prepare=prepare)` in the retained client.
Implement these two callbacks.

* `prepare(kind, prefix)` runs after the previous class drains. Reset cache
  and scheduler state, prime exactly the supplied 1024-token prefix for P
  and return `binding`, `reset: true` and `primed_tokens` (zero for other
  classes). For P also return the physical priming `request_id` and any
  `box_request` receipt. Wait for priming to finish before returning.
* The [trusted client](#trusted-client) callback sends `request.token_ids`
  with the declared output budget. Report `cached_tokens` for every response,
  plus X chunk, D overlap and H context evidence. For a request-profile task,
  `emit(token, top, extra)` accepts the supplementary log probabilities for
  KL review. Validate each projection before discarding unselected output.
  For an unselected request, store only an error marker on the physical row.
  For a selected request, record the chosen token and `"nonfinite"` in place
  of the affected projection. Skip comparisons that require the missing scores.
  Live review and replay count each affected request once. The built-in
  scorer counts nonfinite responses as violations and rejects malformed evidence.
  A business scorer retains its own quality gate. Plain task clients receive
  `top_k=0`. Keep local ordinals and sample selection off the wire.

One wave runs S, M, P, X, D, H1 and H2 sequentially. Each slot must finish
a fill request before the class starts scoring. A completed slot immediately
takes another request of the same kind. The dispatcher assigns score windows
at submission and replenishes with unscored traffic while stragglers finish.
It drains all workers before the next reset. Guard traffic is bounded at
16 requests per slot per class in total. Exhaustion invalidates the wave.

Measure E2E from entry into the send callback through its return. Record
slot reservation and release separately to audit refills without charging
scheduling delays to the request. For each kind take two window means. When
`100 × abs(a − b) / mean(a, b)` strictly exceeds that kind's regression
limit, take one more window in the same stream. Use the mean of two or
median of three, then compute the equally weighted balanced rate. Check
`windows_ms` and `physical_requests` for the actual cost. The original
32 logical rows are distributed across the first two windows for output
review. Every extra inference, fill, prefix prime and guard counts toward
the physical workload. Replay verifies the dispatch sequence, intervals,
request identities, cache boundaries and stopping point. In this mode
matrix precision stops take effect at the end of a complete wave.

#### Profiling on repeated performance failures

With an inline collector configured, `profile_after_failures` defaults to
three settled performance failures in the same stage and reference epoch.
Retries and inconclusive attempts add no votes. A successful round, another
settled verdict or a completed block of failures resets the count.
Only the triggering candidate is profiled, after measurement and quality.
The harness compares its per-kind E2E medians with the current parent and
selects the largest relative increase and largest relative decrease. It skips
absent directions and resolves ties in class order.

Inside `commands.profile` or the configured `profile_workload` command, run
`receipt["s4_diagnostic"] = s4.diagnostic_load(prepare, send_diagnostic)`
inside the capture window. The single-argument `send_diagnostic(request)`
must wait for completion and verify the same execution facts as measurement,
including the P cache hit and D decode overlap. Raise on failure. The helper
runs selected classes serially on `s4-diagnostic.json` with the same worker
limit and returns only class names and counts.

* Each request-count phase reserves one prime for P, then divides the rest
  between classes. Allow at least two requests for D and one for each other
  class. A class cannot exceed its frozen pool of unique inputs.
* Seconds windows split time equally and repeat full windows until each
  class reaches its duration. Reset before reusing a pool.

The diagnostic client gets no private sample selection or output references.
Replay checks successful captures against the frozen workload and each
phase receipt. Check `execution.profile_decision` and the profile receipt
or `profiling_error`. An absent collector produces no trace. Independent
manual backfills and pre-existing non-isolated protocols retain their own
profiling settings.

### S4 request matrix

Start a service campaign with `session start project --multistage`. S0 and S2
admit a candidate to S4 once. New sessions require the
[S2 CPU check](candidate-static-check.md#s2-routing) on every route.
Only device coverage gaps confirmed at session creation can be skipped
without affecting selection. Missing mandatory evidence still blocks selection.
S4 supplies the formal measurements and quality
decision for that attempt. The campaign records one observation, compares the
candidate with its parent and initial reference, and applies the usual
selection, retry, profiling and final verification policies.

The default requires a reviewed `sampling.s4` matrix and a compatible trusted
client. Start fails if the matrix is missing. For a dedicated workload set
`sampling.s4_mode="task"` and omit `sampling.s4`. Verified cold operator protocols
already select their own task clients. Planned and
appended stages must preserve the cold operator S2 verification requirement
and its protocol ID. Ordinary service rounds and search-only
batches cannot run this matrix. The baseline, refreshed references, candidate
and independent final follow the same frozen policy.

For a formal `service_reuse` Box round, `session round --async` seals the
snapshot first. S0–S3 finish or skip under their usual rules before the
command returns an S4 submission receipt. An earlier rejection returns the
result directly. During the scan and device probes, `status` and `wait`
report `precheck` while the attempt is active. On `submitted`, prepare a
separate draft while S4 runs.
Use `session wait --attempt ID --until settled` before submitting
again. A `measured` hint cannot establish selection. L0/L1 rounds stay synchronous.

The S4 `profile` selects the input workload. The deployment stays fixed across
the matrix. Set client concurrency or arrival spacing once for the task.
The counts below are per service endpoint across all replicas. S4 never
multiplies them by DP, sweeps TP or changes engine arguments between cohorts.
For a single-stream task or a task with a dedicated PD workload, keep its
original measurement commands in task mode.

Prepare the matrix in a **new** service protocol. Use a single scenario with
`requests` and `required_successes` both set to 32 for text or 18 for media.
Keep warmups separate. A1 uses the formal repetitions for calibration.
The trusted measurement client must support streaming token IDs and
actual execution evidence. The [local vLLM V1 client](../../trace/s4_vllm/README.md)
uses streamed completions and engine counters for text. The CPU
[client fixture](../../tests/fixtures/s4_client.py)
and [campaign tests](../../tests/harness/test_s4.py) demonstrate the contract
with synthetic responses.

For a new matrix, use `geomean_e2e_rate` as the primary and sole gain
objective. Other objectives such as `ttft`, `tpot` or `H2.ttft` can constrain
regressions with `gain=false`. The following calibration values are illustrative.
Measure noise in each cohort over independent baseline repetitions. Check
probability overhead, dispatch lag and false precision alarms in observation
mode before authorizing precision stops.

```python
from inferrsi.harness.executor.serving.s4 import configure

settings["scenarios"] = [
    {"id": "text", "workload": "mixed-16k", "requests": 32, "required_successes": 32}
]
settings["objectives"] = [{
    "id": "balanced", "scenario": "text", "key": "geomean_e2e_rate",
    "unit": "1/s", "direction": "maximize", "aggregate": "median",
    "domain": {"min": 0, "max": 10000}, "threshold_type": "relative_percent",
    "gain": True, "gain_threshold": 3,
    "parent_regression_limit": 3, "cumulative_regression_limit": 5,
    "bucket_regression_pct": {"S": 5, "M": 5, "P": 5, "X": 5, "D": 5, "H1": 8, "H2": 8},
}]
settings["ranking"] = ["balanced"]
for role in ("baseline", "candidate", "final"):
    settings["sampling"][role]["repetitions"] = 16
settings["commands"]["measure"] = [
    "{python}", "{protocol}/client.py", "{service_receipt}", "{result}"
]
configure(settings, {
    "profile": "mixed", "interval_ms": 375, "burst_gap_ms": 2, "max_lag_ms": 25,
    "phase": "A", "stop": "observe", "regression_pct": 5, "noise_pct": [2, 2, 2, 2],
    "slo_ms": {"ttft": 500, "tpot": 40, "e2e": 3000},
    "top_k": 5, "max_divergences": 0,
    "max_tv": 0.02, "mean_tv": 0.005, "max_mass_delta": 0.01,
})
```

Set every objective's `scenario` to `text` in this example. For fixed concurrency
set both spacings to zero, remove `max_lag_ms` and set `concurrency`. Text needs
at least two slots for overlapping decode. Replay checks the in-flight count
and requires a possible concurrent peer for every D request. Open-loop
dispatch allows the whole matrix in flight. A late send beyond the configured
tolerance invalidates the measurement. An empty `slo_ms` omits goodput and
miss counts from the measurements.
The measured duration includes the full scheduled period and any drain time.
`throughput` and `goodput` use requests/s (`req/s`), `tokens_per_second` uses
committed output tokens/s and `misses` counts requests missing any declared SLO.

| Profile | S, M/P, D, X input tokens | H1, H2 input tokens | Retained / measured |
| --- | --- | --- | --- |
| `short` | 128, 512, 256, 1025 | 2048, 2048 | 21 / 32 |
| `mixed` | 256, 2048, 1024, 4097 | 8192, 16384 | 21 / 32 |
| `long` | 256, 2048, 1024, 4097 | 8192, 32768 | 21 / 32 |
| `media` | 64 text tokens plus one attachment | Separate normal and heavy inputs | 9 / 18 |

Prepare actual inputs under the retained protocol. Include output headroom
in the context limit. Text starts with four groups of `M S P S`. M and P
share exactly the first half of the input and use distinct suffixes. Each
group uses a different prefix. Groups B and C both issue `H1 X H2 D D X S S`
on distinct inputs. C compresses the arrival spacing. S generates 16 tokens,
M/P and X generate 24, H generates 48 and D generates 64. Use separate warmup
inputs to preserve the planned cache state.

The media profile sends two `I U V` groups followed by two `I+ U+ V+ I U V`
groups, each request generating 24 tokens. The last group uses two bursts.
Image sides are 448 or 896 pixels, mono 16 kHz audio lasts 2 or 6 seconds
and two-second video uses 4 or 8 square frames of side 336. Freeze
`noise_pct` as an empty list. This matrix has no three comparable groups.

#### Comparing complete matrices

All new profiles follow the [paired baseline sampling policy](#paired-multistage-baseline).
Plans, status and summaries expose `s4_policy` for each stage. Replay recomputes
the first qualifying prefix and `measurements.median_ci` from the retained
waves when adaptive sampling is enabled. The two baseline intervals are in
the respective launch records. A confirmed built-in precision violation can
still fail a candidate even if its interval does not converge. A task-owned
quality script remains authoritative.

For each repetition, average end-to-end latency within each request kind.
Reduce each kind across repetitions using the declared mean or median to
obtain its latency in milliseconds, recorded in `measurements.s4_e2e_ms`.
Every kind has equal weight. For text, the twelve S requests and the two
H2 requests each account for one seventh of the score as groups. For media,
declare one cap each for `I`, `I+`, `U`, `U+`, `V` and `V+`.

The rate is `1000 / geometric_mean(latencies_ms)`, in inverse seconds. Apply
this formula within each adaptive wave or to reduced latencies for fixed counts.
For fixed counts the speedup equals the geometric mean of the per-kind ratios
`reference_ms / candidate_ms`. Adaptive trials score the median of the wave rates. The initial
reference always uses the merged bucket latencies of the two launches. The per-kind latency limits apply in both cases.
Actual throughput and SLO goodput remain separate metrics.
Use the same rate and unit when preparing target calibration. An improvement
of 3% requires at least 1.03 times the reference rate.

The performance assessment reports `parent_speedup`, `initial_speedup` and
`buckets` for the available references. For each kind, the latency increase
against each applicable reference must be at most its `bucket_regression_pct`.
A breach fails the performance gate even when the aggregate gain is sufficient.
Missing or nonpositive latencies cannot yield a score. A matrix using another
explicit primary objective retains that objective's units and ranking.

#### Trusted client

Call `measure(result_path, send)` from `inferrsi.harness.executor.serving.s4`
once per measurement command. The client runs in the retained protocol
directory. Its thread-safe `send(request, top_k, emit)` function makes one
physical request and verifies its response identity. Use `request.ordinal`
(one-based), `group`, `kind`, `input_tokens`, `prefix_tokens`, `output_tokens`
and `media` to select the frozen input and generation budget. Keep selection
private. Never transmit the ledger, context or sample membership to the model.

* Call `emit(token_id, top)` for every committed step. Supply the same K (5 or
  20) on **every** request. Each `top` is a list of K distinct
  `[token_id, natural_log_probability]` pairs from a full-vocabulary normalized
  distribution with no rank-changing processors. A task that cannot afford
  this can freeze `top_k=0` with a nonempty `token_only_reason`, omit all TV
  and mass options and call `emit(token_id)`.
  Structure and numerical validity are checked on every request. An unselected
  request retains only an anomaly marker if needed. The built-in gate treats
  nonfinite probabilities as violations and malformed projections as invalid
  evidence. Under a business quality command, missing projections are diagnostic
  and the business score remains authoritative.
* Return the verified service `binding`, unique physical `request_id`,
  measured `input_tokens` and actual `top_k`. Supply `cached_tokens` for M/P,
  `chunks` for X (at least two), `kv_tokens` for H and `overlap_steps` for D
  (at least four concurrent decode steps). Media requires the consumed
  `media` descriptor, positive `media_tokens` and matched `media_owner` ordinal.
  Return the ordinary `box_request` receipt when the Box protocol requires it.
  Obtain these facts from trusted telemetry. Planned shapes alone cannot
  establish execution.
* Each `.private/s4/<attempt-path>/execution/measure-NNN/s4.json` binds
  a repetition to the service run,
  reference and policy. It retains output only for the private stratified set
  chosen during the initial measurement. Repetitions and candidates reuse that
  set within the reference epoch. Treat these files as private task evidence.
  Settlement replays them against the reported summary and metrics. Completed
  raw measurements remain available when the probability bounds are inconclusive.

Matrix clients run from the retained protocol with a private context. Local
candidate commands and their descendants, including Box service processes,
require Linux Landlock ABI 2 or later on x86-64 or AArch64. The kernel and
container must permit the Landlock calls. A missing private directory binding,
unavailable launcher or failed isolation check blocks dispatch and sampling
without switching to task mode. Keep the protocol under task-owner control.
The file restriction protects the private measurement directory. Running
untrusted workloads may require additional isolation.

#### Decisions and replay

`configure` creates an explicit read-only quality command only when both the
quality definition and command are absent. Each repetition must meet coverage
and have zero violations. Existing business quality commands retain their
authority. Their independent S4 diagnostics run even if the normal performance
gate skips the business score. The built-in gate issues zero inference requests.

The built-in gate also scores a completed matrix when the performance gate
fails. This preserves evidence of a separately confirmed quality violation.
Each sequence contributes at most one first divergence. Compare probabilities
through that position and keep checking greedy self-consistency thereafter.
A first difference on the final token preserves full history coverage.
For each missing ID, bound its probability by the smaller of remaining mass
and the Kth probability. Sum positive excesses in each direction and take the
larger sum as the lower bound on total variation. The upper bound is one minus
the shared visible mass. Test the pointwise lower bound, the difference in
visible mass and per-bucket means for first and subsequent steps separately.
Allow four units in the last place at 1.0 for rounding in these comparisons.
`require_full_tv=true` also requires the upper bound to certify the point cap.
Unresolved intervals without a confirmed failure yield `INCONCLUSIVE`.

Performance signals are observation-only under both stop settings. The
first qualifying bound is retained in `s4.performance_observation`. It cannot
interrupt dispatch, skip a repetition, settle the round or influence ranking.
Only a complete formal measurement can fail the performance gate. The
observation remains available if a later precision violation interrupts the run.

Performance checks wait for all planned terminal IDs 1–12 or 1–16, in any arrival order.
Only `phase="A"` permits three comparable text cohorts. Use B or C for later
effects. Each of the last three groups must regress strictly beyond its noise
allowance plus `regression_pct` on mean E2E or fixed-period goodput.
For the geometric mean rate, unobserved kinds have no positive latency floor.
Record an observation only when a per-kind latency cap against the parent
would still be exceeded with all remaining work assigned zero latency.
For direct E2E or goodput objectives, every gain must be unreachable after
including previous repetitions, the optimistic bound for this one and ideal
future repetitions under the declared mean or median. Unsupported bounds
produce no observation.

For precision, `stop="observe"` records a trigger and continues. With
`stop="enforce"`, only a confirmed precision violation can stop dispatch
during generation in standalone candidates and audited hot Box rounds using
the built-in gate. Mean violations use the largest possible final sample
denominator. Business quality scripts, reference runs, staged evaluations,
resident cold enrollment and finals retain their full schedules.

On interruption the client drains dispatched work. Harness checks the stop
acknowledgement and each measurement client's working directory, result path,
exit status and cleanup. It records `s4_early_stop` and omits formal
performance and quality scores. The attempt cannot become a parent or
advance the stagnation counter. A fully completed last repetition settles
normally. Deadlines remain infrastructure limits and never count as receipts.

For hot Box rounds the stop applies only to the measurement client. The
executor closes the stage after draining the requests already sent. Managed
Box checks their identities. Native HTTP Box requires the admitted and
completed counts and any available metrics delta to equal the drained count
exactly, with zero failed or in-flight requests. A mismatch leaves the
attempt inconclusive. The usual Box handoff restores the parent
and keeps the service available for the next candidate. Replay checks the
removed patch, restored stack, service identity and owner PID. The read-only
quality command needs no Box request window.

When mandatory S0 or S2 evidence is outstanding, a failed performance gate
alone leaves the logical round open for retry. A confirmed quality violation can
reject the candidate. See [task checks](candidate-static-check.md#s2-routing)
for mixed changes.

## Lifecycle

Use `session start project --help` for shared budget/input arguments. In service mode
supply `--evaluation-config <protocol.json>` and omit the AB/BA single-metric,
quality-command and sampling flags. Mixing both parameter sets is an error.

Prepare the executable brief and confirm the final card using the [campaign hand-off](task-intake.md#campaign-hand-off).

```text
inferrsi session start project --intake <approved-record.json> --evaluation-config <protocol.json> --target-review <review.json> ...
inferrsi session baseline --session <campaign>
inferrsi session diagnose --session <campaign> --bottleneck <description> --evidence <summary.txt>
inferrsi find "<question>" --session <campaign> --purpose mechanism --conditions <target.json> --kinds record
# Run the scoped read command returned for the selected hit.
inferrsi session round --session <campaign> --candidate <committed-project> --hypothesis <text>
inferrsi session profile --session <campaign> --round <round-number>
inferrsi session status --session <campaign>
inferrsi session final --session <campaign> --reason <stop-reason>
```

`start` prepares the campaign records. The baseline establishes reference
measurements. Record measured bottleneck evidence before knowledge retrieval
or candidate search, and again after a reference refresh. This summary can use
existing measurements. Managed profiling remains optional.

A candidate first passes functional checks and service readiness,
then completes its warmup. While that service remains usable and evaluation time
remains, the harness runs all formal scenarios and repetitions, including after
a screening rejection or screening command error. Only formal performance
samples enter the aggregates.

| Formal performance | Quality | Candidate verdict | Inline capture on the same service |
| --- | --- | --- | --- |
| Failed | Skipped | FAIL | Attempt when configured |
| Passed | Passed | PASS | Attempt when configured |
| Passed | Failed | FAIL | Skipped |
| Failed on the complete S4 matrix | Built-in check completed | FAIL | Subject to quality and profile policy |
| Interrupted by a verified S4 precision violation | Confirmed violation | FAIL | Skipped |
| Missing, invalid or interrupted | Skipped | INCONCLUSIVE | Skipped |
| Passed | Missing, invalid or interrupted | INCONCLUSIVE | Skipped |

In the default single-protocol mode, every constrained metric must satisfy both
parent-relative and initial-baseline cumulative regression limits. At least one
designated metric must improve strictly and reach its formal gain threshold. Values are ranked lexicographically
in their own units, with exact ties retaining the incumbent. A passing candidate
can remain unselected; acceptance and selection are recorded separately.
Relative zero-to-zero change is zero, never a gain; zero-to-nonzero relative
change is undefined and INCONCLUSIVE. Declare absolute/percentage-point gates
before search when zero-capable metrics need those transitions.

## Managed candidate search

Supply one or more committed checkouts in screening order. Candidate screening
uses the campaign search budget and records diagnostics under `search/`.

```text
inferrsi session screen-candidates --session <campaign> --candidate <first-checkout> [--candidate <second-checkout> ...]
```

The default runs independent service attempts. A host can supply enrolled Box
search profiles and a shared host-local device lease either via CLI
(`--box-profile <profile.json>` with an absolute `INFERRSI_BOX_LEASE_DIR` set,
plus an optional matching `--box-lease-dir <dir>`) or directly to the typed
session operation. CLI Box search fails closed when `INFERRSI_BOX_LEASE_DIR` is
unset; when `INFERRSI_BOX_LEASE_DIR` is set, it must be an absolute path so
callers in different working directories cannot split the namespace, and both
CLI and typed session callers share that lock and quarantine namespace while
rejecting any mismatched lease directory.
The frozen evaluation settings identify the enrollment
through `box_search_profile`. Admission matches the enrolled conditions,
launcher and collectors, and the frozen sequential comparison and attempt
lifetime. Candidates at the parent revision run independently. Each hot
candidate must change only the enrolled module. [Box search profile](../../src/inferrsi/harness/executor/serving/box_search.py)

Harness checks the frozen reference age and round limits before screening.
Use `session round` when the campaign enables a candidate pre-check or an
independent reference short-check. The formal round verifies that frozen check
before launching the candidate service.

On the Box path, the Executor owns one parent service and lease for the batch.
Each candidate records its artifact, activation, and requests alongside the
actual loaded parent root and revision. Clients receive `INFERRSI_BOX_STAGE`
for sampled stages and return the live request lineage as `box_requests`.
The Executor verifies the requests against the private frontend ledger before
passing the stage data to the normal Evaluator. It then uninstalls the candidate,
resets the registered state, and verifies that the parent bindings are restored.
Retained attempt verdicts stay provisional until the batch verifies cleanup.
A supervisor receipt showing that the launcher was rejected before starting
a service allows retry after any client processes have been cleared.
An unverified process domain or external cleanup leaves the campaign terminal.
Use `service-search-owner.json` to locate the batch and its retained owner
and cleanup receipts. Have the resource owner verify retirement and reconcile
any device quarantine before starting another campaign.

Search records carry `qualification: search_only`. Submit a selected checkout
to `session round` for independent confirmation. `session final` starts a
separate service from the selected frozen revision.

On hosts whose runtime provides fork/UDS/flock capabilities
(`zygote_platform_capabilities()`) with `native_serve.backend == "vllm_ascend"`,
both Box `session round` (`plan["box_round"]`) and `session screen-candidates`
enable a session-scoped Ascend Zygote (`<session>/zygote/`) by default
(`evaluation_settings["box_zygote"]["enabled"]` defaults to `true`) across
single- and multi-rank topologies (`TP >= 1`, `PP >= 1`, `DP >= 1`,
`world_size = TP * PP * DP`) when the built-in `npu-smi` HBM probe covers every
physical device (`len(physical_devices) >= world_size`). Safe env-only
`launch["prefix"]` wrappers (`env [-u KEY] [KEY=VAL]...`) are applied directly
to the forked child; incompatible external wrapper binaries (such as `numactl`
or profilers) and hosts lacking fork capabilities fail closed to cold launch.
The session Zygote keeps `torch.npu.is_initialized() == False` before `fork()`
so all ranks inherit pre-imported modules cleanly and initialize independent
CANN/HCCL contexts after fork. It records both a pre-campaign HBM baseline
(`baseline_hbm_mb`, used for full teardown) and a post-ready resident HBM
baseline (`resident_baseline_hbm_mb`, used to verify each consumer exit while
the Zygote remains warm). Idle timeout self-exit (`idle_timeout_seconds`,
default `600s`) executes only when `live_children == 0` under `recovery.lock`
to prevent attach-vs-exit races. Set `"box_zygote": {"enabled": false}` to opt
out unconditionally, or set `"box_zygote": {"enabled": true}` to fail closed
whenever required capabilities or full-topology HBM probing are unavailable.
`session final` always retires and verifies every reserved NPU against the
pre-campaign baseline (`hbm_baseline_kind == "pre_campaign"`) before running on
an independent cold service. vLLM-Omni is not part of this Zygote path. Zygote
cleanup receipts (`zygote/cleanup-receipt.json`) gate `DeviceLease` quarantine
release on teardown, retirement, and `session recover`.

### Single-node prefill and decode screening

Use this experimental path only for a dedicated pair of Ascend services on
one host. It runs one prefill (P) and one decode (D) instance, both eager,
with DP, PP and context parallelism set to one. Each role owns its own
tensor-parallel workers. The result is **search_only**. Keep formal
`round` qualification separate and run `final` from a fresh cold start.

The runtime needs the [Mooncake pull receipt interface](https://github.com/vllm-project/vllm-ascend/pull/26592)
on both roles, including the scheduler cache-manager binding. Check the
runtime source in the image before starting. A model-compatible image alone
does not establish this capability. A missing capability, an ambiguous
worker binding or a failed preflight rejects the pair. The normal single
service continues to reject KV transfer.

Before freezing the evaluation settings, enroll the **complete** set of
editable worker modules and explicit Python targets. Replace the illustrative
module, device IDs, ports, model and prompt below with the authorized values.
Use a prompt long enough to transfer at least one real block, deterministic
sampling and a stage timeout that covers both service launches. The local
profile is part of the existing service configuration.

```json
{
  "box_enrollment_mode": "ad_hoc_local_search_only",
  "box_local_spec": {
    "device": "local-pair",
    "participant": "pd",
    "adapter": "native_vllm_serve",
    "modules": [
      {
        "module": "vllm_ascend.example",
        "module_path": "vllm_ascend/example.py",
        "role": "worker",
        "targets": ["forward"]
      }
    ],
    "reset_items": ["requests", "prefix_cache", "connector"],
    "workload": "generate",
    "workload_input": {
      "prompt": "<fixed-probe-prompt>",
      "sampling_params": {"temperature": 0, "max_tokens": 2},
      "witness_policy": "all_ranks"
    },
    "warmup_requests": 1,
    "native_serve": {
      "backend": "vllm_ascend",
      "model": "<local-model-directory>",
      "engine_args": {"enforce_eager": true, "enable_expert_parallel": true},
      "pd": {
        "kv_lease_duration": 120,
        "prefill": {"devices": [0, 1], "kv_port": 33610},
        "decode": {"devices": [2, 3], "kv_port": 33630, "prefix_caching": false}
      }
    }
  }
}
```

The device lists must be disjoint and together match the host allocation
after mapping runtime indices to physical devices. Set
`INFERRSI_BOX_LEASE_DIR` to the shared absolute lease directory. The executor
locks each device before launching either process, derives each role's TP
from its list and supplies the Mooncake pull configuration. Each role may
specify its own `env` entries beginning with `HCCL_`, for example separate
socket port ranges. Leave visibility to the allocator. Disable decode
prefix caching for repeated prompts that would otherwise skip the READ.
Do not use graph recapture, speculative decode, persistent services,
Zygote or a registered round profile for this path.

By default each device must return to its pre-launch HBM reading. If idle
driver memory fluctuates, sample `npu-smi info` repeatedly on the initialized
host with no running device processes. Record the observed upper bound per
device in the acceptance issue before the run. The optional
`pd.idle_hbm_mb` maps every physical device ID (as a string) to that fixed
integer bound in MB. In this mode, both before launch and after cleanup,
each device must be within its bound and the same snapshot must explicitly
report no running processes on it. A missing process table blocks reuse.
Keep the bounds fixed across cold and hot runs. Inspect `baseline_hbm_mb`,
`limit_hbm_mb`, `last_hbm_mb` and `idle_verified` in each role's resource receipt.

After the independent baseline and diagnosis, run the
`session screen-candidates` command above. Only the loopback proxy receives
inference traffic. Use one completion or chat completion per request and
let the proxy assign request IDs and transfer parameters. The private
service sockets and development routes stay under executor control.

- The full checkout diff and worker bindings determine which roles prepare
  the edit. Shared bindings require both roles. An unchanged role reattests
  its original bindings. Check `install.details.participants` for
  `<side>/workers/rank<dp>:<tp>`, activation and `abstain`.
- Admission closes before a mutation. An already admitted request retains
  both legs through the end of its response. The controller waits for D,
  then P, with `clear_cache=false` and an explicit
  `/reset_prefix_cache?reset_external=true`. Every reset needs a fresh
  scheduler receipt, including release of the producer blocks. A successful
  HTTP response alone cannot authorize a commit.
- Both commit receipts must arrive before finalization. Inspect
  `pd_processes`, `pd_group`, `drain`, `phase_seconds` and the probe's
  `kv_handoff_witness`. A probe needs a matching transfer and positive
  READ bytes on each decode rank, successful consumption and execution of
  the changed code. A failed probe gets no score. The parent must recover
  its original bindings and output before the next candidate.
- An expired lease, missing commit receipt or uncertain restoration isolates
  the pair. A failed cleanup leaves the entire device set quarantined.
  Inspect `pd_cleanup` for both process domains, sockets, port release and
  HBM recovery. Follow [failure and recovery](#failure-and-recovery)
  before reusing any device.

For device qualification, record the exact image, driver, connector and
source revisions, weights, topology, inputs and sampling in the authorized
acceptance record. Compare each hot P-only, D-only and shared change
against its own cold pair, and each restored parent against its cold
parent. Retain token IDs, execution and transfer witnesses, process
continuity, phase times and failure cleanup. Missing evidence leaves device
qualification `INCONCLUSIVE`.

## Native managed rounds

`protocol.hot_reload_box=on` uses local runtime admission by default, as in
local screening. No `box_adapter`, `box_local_spec`, `--box-profile` or
prior qualification is required. Formal rounds can promote a candidate
directly. Screening results remain `search_only`.

Harness uses the frozen model, eager engine options, serving arguments,
environment and candidate Python sources. It reads serving arguments from
`conditions.effective_config.hardware_profile` or directly from
`conditions.effective_config`. Native vLLM-Ascend supplies its worker extension.
Other native vLLM deployments can supply their existing Box-capable worker
through `engine_args.worker_extension_cls` or `--worker-extension-cls` in
`serve_args`. Conflicting engine settings prevent hot reload.

The host provides the shared absolute `INFERRSI_BOX_LEASE_DIR`. Hot and cold
rounds lock the same physical devices. A launch prefix can narrow the host's
visible devices. If hot setup fails, including in graph mode, `session round`
and `session final` can run cold without an assigned group when the frozen
device count and effective visibility identify the exact physical devices.
If the session could not freeze a shared lease directory,
that directory changes, or physical devices cannot be identified, both
`session round` and `session final` return `INCONCLUSIVE` without launching.

Explicit `box_adapter` and `--box-profile` configurations retain their existing
qualification checks and device names. Cold launches lock the declared device
or PD devices together with any assigned group keys. For single-service vLLM
deployments, local residents and cold launches also lock the launcher indices
alongside the physical devices. For example, container index `0` mapped to
NPU 2 uses both `0` and `npu-2`. This applies even when the profile already
names `npu-2`. For each cold launch, Harness checks the effective visibility
against the frozen device count and allocation, then starts the service with
that same environment. Without an assigned group, the host or deployment
must identify the exact devices. Missing, wider or conflicting visibility
blocks the launch.

The round checks the complete Git diff against the approved source scope and
verifies each changed callable on every participating rank. A hot transaction
owns any bindings it first registers. A selected round keeps them with its
patch. Rollback removes the round's registrations and restores the hot parent.
An inadmissible round uses the submitted revision after verified retirement.

Use the same performance and quality collectors on both paths. Native hot
rounds check the owned inference proxy's completed request counts for each
evaluation stage, and check the server's success counter when vLLM reports it.
After the execution check, a runtime-bound round verifies that every worker
has disabled its witness hooks before warmup and scoring. The hot service
re-enables them for the next candidate's check.

HTTP profiling runs on the live candidate through the same request window. A
`commands.profile` adapter can send `INFERRSI_BOX_PROFILER_TOKEN` as the
`X-Inferrsi-Box-Profiler` header to `/start_profile` and `/stop_profile`.
The proxy accepts these calls during the authorized capture window. The HTTP
profiler driver supplies the header itself and uses the frozen diagnostic
request counts from `profiler.window`.

## Failure and recovery

Before inline capture, the harness saves the candidate's formal evidence, quality
result or skip, gate assessment and attempt binding. A failed capture returns a
diagnostic to the agent with its stage, available error details and log location
when recorded. Round acceptance, ranking, progression and final eligibility
follow the required evaluation evidence.

```text
inferrsi session recover --session <campaign>
inferrsi session round --session <campaign> --candidate <committed-project> \
  --hypothesis <text> --retry-of <attempt-id> --repair-reason <investigation>
```

`recover` collects existing records. After verified cleanup, it settles a
checkpointed PASS or FAIL without rerunning performance or quality. A crash
during capture makes the recorded diagnostic available on recovery. An explicit
retry of an inconclusive round starts a fresh evaluation in the same logical
round. Use optional `--repair-protocol <directory>` on that retry to retain
repaired execution scripts. Later rounds use the retained repair, while final
uses its selected attempt's scripts, revision and effective configuration.
The reference short check always uses the original frozen probe scripts.
Changes to the numeric gates or quality declaration require a new protocol.

Inline capture has its own `sampling.profile_timeout_seconds`, which defaults
to `sampling.stage_timeout_seconds`. The campaign lock remains held during
capture. The campaign clock credits proven profiling-only time once per capture,
and uses the adjusted time for status, evaluation deadlines, admission and
final. The configured final reserve stays fixed. If capture was interrupted,
a durable end or progress record establishes the credit. A start record alone
earns zero seconds, and downtime before recovery counts against the campaign.
Round `elapsed_seconds` and campaign `wall_elapsed_seconds` show actual wall
time. External job and agent deadlines still apply.

After an interrupted process with unverified cleanup, `recover`, `resume` or an
explicit retry can take `--cleanup-receipt <inspection.json>`. The receipt names
`attempt_id`, positive numeric `observed_at`, `reason`, `cleanup_complete: true`,
and `services`, covering each recorded owner with `service_id`, `pid`, and
`domain_empty: true`. Harness checks recorded POSIX groups are empty as well.
For a pending candidate with static checks enabled, the runtime worker must
have accepted the attempt and stopped before Harness accepts an inspection.
Recovery checks that the inspection still covers the current owners.
An interrupted short check also requires its own launch record or local
observation to prove the process domain is empty. An inspection that covers
only service owners cannot replace this proof.
This is explicit investigation evidence; no automatic cleanup or measurement
retry is inferred. `resume --reason <text>` records an advisory-pause or explicit
abandonment decision; it does not make an incomplete attempt pass or satisfy an
exact-round policy.

A new service campaign requires the [performance target review](optimization-workflow-unification.md#performance-target-review).
Use `context.conditions` for the complete effective conditions and `context.baseline_revision`
for the baseline Git commit. Copy the protocol’s full scenario list into `context.scenarios` so
a reused scenario ID cannot substitute another workload or request count. Include the
matching `protocol_id`, `commands`, `sampling` and `quality` in the calibration context.
Record the interpreter used for `{python}` as `context.python` and the evaluation prefix as
an argument list in `context.evaluation_prefix` (use `[]` for an unprefixed command).
Both must match the execution settings at freeze and when refreshing with new calibration.
At calibration time, save a separate copy of the protocol directory beside the calibration
JSON, appending `.protocol` to its full filename (for example, `calibration.json.protocol/`).
Freeze and reference refresh compare its relative filenames, executable bits and file bytes
to the retained measurement protocol. Key each gain objective by its ID in both files and include
its scenario, aggregate, metric key, unit, direction and threshold type in calibration.
The target declaration carries its exact gain threshold.
For a [paired multistage baseline](#paired-multistage-baseline), freeze the proposal
and attainable value at start and supply samples through the two launches.
Other campaigns and reviews for new reference conditions still require
repeated calibration samples and at least one supported gain objective.
Baseline samples and the attainable value use the metric's units and domain. The review
uses the configured mean or median and the same relative-percent, absolute or percentage-point
change as the evaluator. It records every decision. All runtime regression guards still apply.

If conditions change, supply a new review with
`refresh-references --conditions <json> --target-review <review.json> --reason <text>`.
Supply the target stage's review when switching with `--next-stage` or `--stage-config`.
An explicit retry reuses the failed attempt's review.
To refresh stale or drifted references under unchanged conditions, use
`refresh-references --drift --reason <text>`. `resume` and `round --retry-of`
cannot bypass stale references. Retry is available for an unavailable probe
after cleanup is verified. If the refresh fails, retry that attempt with
`--retry-of`. After a stagnation pause, record your analysis with `resume`
before refreshing. If search cannot continue, use
`final --end-search --reason <text>` to close without a new final measurement
and retain any earlier final evidence. The close records a structured
`terminal_inconclusive` code and preserves the caller's text in `stop_reason`.
This requires room for a new candidate round; when the round budget is exhausted,
the command rejects the refresh before changing conditions or starting a service.
It measures the original baseline and comparison parent under the new conditions
(one run when they are the same version), retains both old/new records, and does
not collect another parent profile. The remeasured parent is also the new
incumbent, not an empty selection. This restores comparison references only.
The original baseline uses or collects compatible quality evidence as declared
by the quality protocol. A distinct parent's refresh runs performance only; it
does not consume the baseline quality cache or require another quality test.
Final requires a new candidate to pass performance and quality and strictly beat
the incumbent in the current reference epoch. A tie leaves the incumbent in
place. This also applies when returning to earlier conditions. Captures from
earlier rounds remain associated with their original conditions.

Final selects only from current-condition acceptances after a condition change.
Without them it records INCONCLUSIVE and the missing-acceptance reason without
starting a final service or collecting a profile. Otherwise it independently
retests the retained selection against its acceptance parent and initial baseline,
not against itself. If baseline remains selected without a condition change,
it validates baseline evidence without requiring a gain over itself. Final
rechecks the selected revision and effective configuration. It verifies the
required warmup and measurement receipts for the selection and its reference
runs under the applicable conditions, then collects performance and quality on
its own service.

### Continue after an independent FAIL

For a service-instance evaluation using `--round-mode up_to`, add `--allow-final-continuation`
when starting the campaign to allow one explicit continuation. After a completed
independent FAIL with verified cleanup, `session status` reports
`can_continue: true` when the retained references are valid and a search round
and search time remain. If continuation is unavailable, read
`continuation_block_reason`. Use the failed final's `attempt_id` and submit a
committed candidate.

```text
inferrsi session round --session <campaign> --candidate <committed-project> \
  --hypothesis <candidate-change> --continue-after-final <attempt-id> \
  --continuation-reason <why-search-should-continue>
inferrsi session final --session <campaign> --reason <why-search-stopped>
```

The first continued round records the prior final and continuation reason in
the same locked admission that allocates the round. The original round cap,
deadline and final reserve apply. If admission is interrupted, use
`session recover` to settle the retained attempt under the usual cleanup
rules. An explicit retry of an inconclusive round uses its existing round slot.

Status and the summary list each final attempt with its candidate, verdict and
observation path. The dashboard and result bundle identify the current final
alongside the history. The latest conclusive final is current. A later
INCONCLUSIVE or interrupted attempt leaves the preceding conclusive result
available with its own observation and previously published bundle.

## Profiling a settled round

Run `inferrsi session profile --session <campaign> --round <round-number>` to
capture the last settled PASS or FAIL attempt of that round. This also works
after the evaluation deadline or a completed final. The retained revision,
protocol, effective configuration and conditions must be reproducible, the
protocol must include a profiler, and prior cleanup must be verified. A busy
campaign lock makes the command return immediately.

The command starts a fresh service with its own service ID and run ID. Startup,
readiness, required warmup and capture share the profiling timeout. Cleanup
uses its separate bounded window. Each capture has its own directory linked
to the original attempt. After validation and verified cleanup, the harness
publishes the new paths through the attempt's backfill index. Earlier evidence,
including the inline receipt, remains available. A failed backfill keeps the
previous usable capture in the round summary. The campaign credits time spent
validating and publishing the backfill as well as time spent collecting it.
Recovery credits recorded progress and the work performed during recovery
under the same capture ID. Time spent offline remains on the campaign clock.

The command exits with 0 for a newly published capture, 2 for ineligible input,
busy or unresolved cleanup, or capture failure (including timeout), and 130 for
operator interruption after cleanup is attempted. Failure details appear in the
command diagnostic and capture logs. An interruption before index publication
preserves the previous capture. Once the new index entry is durable it remains
available, including if the caller is interrupted before receiving the result.
Large errors have a bounded summary.
When available, `details_path` locates the full error or stage receipt relative
to the campaign directory.

The `rounds` list in `session status` shows the latest recorded attempt of every
round, including after finalization. The CLI and dashboard show `"profiling": {"available": false}` for a round
without a usable capture. When available, `result` and `artifacts` contain
campaign-relative paths. The latest usable backfill takes precedence over inline
evidence in this field. Selection records identify the original attempt.
The CLI's `best.profile` and the summary's `selected_candidate.profile` show
the inline profile recorded at selection time. Older records use the same
availability validation at read time and retain their original verdict.
For previously settled rounds with oversized embedded profiler
output, the reader verifies the observation against the campaign control record.
New snapshots of these attempts display the old capture's receipt path.
Oversized collector errors display a short diagnostic.
A different runtime can display these records in read-only mode. The status
includes `can_finalize: false` and names the mismatch in
`final_block_reason`. Restore the recorded version and build before resuming.

## Records, compatibility and validation

The deprecated `--evaluation-mode service_reuse` still selects this protocol.
When an old call omits the guard it keeps its old unguarded behavior and emits
a warning to stderr. Use this flag to launch an already approved legacy Intake
without rewriting it. To switch to the new default, add the guard to Intake and
obtain fresh approval. New campaigns should use `--evaluation-config` without
the deprecated flag.

The separate intake receipt in `plan/` identifies the approved brief.
New records use plan schema 5 and state schema 2. The plan and campaign manifest
agree on `comparison.protocol = "reference_then_candidate"` and
`service_lifetime.scope = "attempt"`. Older schema 3 records require the legacy
`evaluation_mode: "service_reuse"` in the plan and manifest. Status, summaries,
Dashboard snapshots, and version 1 delivery keep that value in their output for
existing consumers.

New plans retain the package version and a digest of the installed session
code. A same-version build with different session code opens records read-only.
When an older plan lacks that digest, recover in the verified original
deployment. Use its retained install or an artifact matched against that
deployment's recorded checksum. When neither is available, use read-only
inspection.

Frozen plans marked `stage_parent_only` are read-only in this runtime. To continue searching, start a new campaign with dual
references. Existing observations remain readable as recorded; they do not
become dual-reference evidence.

The runtime digest covers installed session code. Service workloads, outputs
and profiling evidence continue to use commit records, configuration values
and ownership/run IDs without content fingerprints.

`dashboard --input <campaign>` displays separate objective units, stage results,
selection, repair history, reference epoch, reminders and final prerequisites.
There is no summed multi-objective speedup.

On a sealed release, service Find requires an explicit Record `--purpose`.
Choose `mechanism` for an explanation or `action` for a recommendation.
Pass known facts in `--conditions` and run the returned `read_args`. A search
without a purpose stops before touching the legacy catalog or saving a receipt.

On an unsealed checkout, legacy knowledge capture retains
source text and existing commit attribution without the old content-identity
reader. Find ranks the package catalog and retains the selected source files
before publishing its receipt. Read and its page continuations use that source
snapshot, so later package changes cannot replace the searched material.
Only requested pages are delivered; retained attachments are not automatically
sent to the Agent. Existing source commits remain attribution, without new
fingerprint fields. A historical search without retained source files must be
repeated to supply new reads; its saved deliveries remain readable.
Checkout and store sources require content identity
and are unavailable in this mode.

For [scoped Record decisions](../knowledge-operations.md#ask-which-record-items-apply),
Knowledge verifies the original sealed generation and its permissions.
Read compares the retained sources with those authorized values, rechecks
eligibility and verifies the prepared text by value. Service records contain
the approved view and source attribution without adding content fingerprints
to service data or embedding an ordinary receipt in text. A source commit
alone cannot establish that the text is unchanged.

After cleanup, saved deliveries remain visible. A detached observation reports
that it cannot recheck the source. It does not prove model consumption.
If the original authorization, generation or retained inputs are unavailable,
start a new Find. A later installation cannot complete the earlier search.
Captured material proves preparation, not model consumption.

`summary.usage` covers caller-supplied round-attempt exports, including explicit
repair attempts; `other_attempt_usage` is separate. Unknown usage stays unknown,
and recovering a settled attempt never imports or counts the same usage twice.

Consecutive complete rejections may trigger the declared system-wide analysis
reminder. Every accepted gain resets the streak, even when ranking leaves the
candidate unselected. A new reference epoch resets the streak and notification
flag while retaining earlier events. Infrastructure/cancelled/incomplete attempts
do not count; recovery does not double-count. Advisory does not pause execution;
explicit pause is resumed with a reason.

The synthetic CPU controls are `tests/harness/test_project_objectives.py`,
`tests/apps/test_project_service_reuse.py` and `tests/harness/test_service_backfill_recovery.py`.
The service tests use temporary loopback services and guard fingerprint helpers
from before campaign creation. Run them where loopback sockets are available.
They require only CPU resources. In a workspace forbidding fingerprints, run
explicit AB/BA and packaged-task regressions in a separately authorized
environment. CPU controls cannot establish real-model quality or service gains.

## Staged evaluation

To run quick iterations followed by formal acceptance, add the following member
to the complete initial `--evaluation-config`. The example numbers describe a
synthetic five-round campaign. Omit the member for a single-protocol campaign.

```json
{
  "staged_evaluation": {
    "initial_stage_id": "quick",
    "formal_stage_id": "formal",
    "transitions": [{
      "stage_id": "formal",
      "after_completed_rounds": 3,
      "evaluation_config": "formal.json",
      "switch_timeout_seconds": 120,
      "first_round_timeout_seconds": 60
    }]
  }
}
```

Put `formal.json` and its scripts and datasets in the declared `--protocol`
directory. Each target is a complete service configuration in the schema above.
The controller retains that directory at start. Stage IDs must be unique.
Trigger counts are positive integers, strictly increasing and below the round
limit. The last target is the formal stage. Each settled candidate PASS or FAIL
advances the count once. Repair attempts retain their original round number.

| Example stage | Performance checks | Quality check |
| --- | --- | --- |
| quick | One concurrency, four requests, one TTFT objective | Eight examples, seven correct |
| formal | Two concurrencies, 32 requests each, TTFT and TPOT | 100 examples, 95 correct |
| extra | Retain formal checks, add a concurrency and a tail-latency regression bound | Same 100 examples and gate |

At the boundary, inspect `session status` and run the switch before another
round. If stagnation paused search, record the analysis with `resume` first.

```sh
inferrsi session refresh-references --session "$session" --next-stage --reason "Enter formal acceptance"
```

Admission reserves search time to remeasure the original baseline and the
selected comparison parent and run one new logical round, in addition to the
frozen final reserve. The stage deadlines also apply to explicit retries.
Cleanup retains its independent timeout. All stages use committed Git sources,
and clients can read the active frozen JSON from `INFERRSI_EVALUATION_CONFIG`.
Both references collect live performance and quality under the new protocol.
Identical source and conditions can share one run. A valid low score is still
usable as a reference, but a missing or unverified reference blocks the switch.

Candidate gains and step regression limits are relative to the comparison parent.
Every objective declares a cumulative regression limit relative to the original
baseline. Absolute quality uses the stage threshold; `baseline_comparison`
uses the original baseline's verified score in the same stage. Selection advances
only the comparison parent, not the original baseline.

The switch commits the active protocol, epoch and both references only after
their receipts and cleanup verify. Earlier stage results remain in history. After
interruption, `recover` reconciles existing receipts. Inspect cleanup and supply
`--cleanup-receipt` when needed. Use
`--next-stage --retry-of <attempt-id> --repair-reason <reason> --reason <reason>`
to retry the frozen switch. After verified cleanup, `resume --reason <reason>`
can cancel the failed execution. The mandatory stage remains due. Record a new
diagnosis and submit a candidate in the new epoch before requesting final.

After a selected formal candidate passes, an optional third stage can extend
the formal protocol before an independent final, or after a completed PASS.
A completed FAIL requires the explicit failed-final continuation workflow to
resume search. Include `extra.json` in the declared `--protocol` directory at
`session start project`. At append time, `evaluation_config` resolves relative to the
campaign's frozen copy of that directory. The descriptor itself can live elsewhere.

```json
{
  "stage_id": "extra",
  "evaluation_config": "extra.json",
  "switch_timeout_seconds": 120,
  "first_round_timeout_seconds": 60
}
```

```sh
inferrsi session refresh-references --session "$session" --stage-config append.json --reason "Add tail-latency guard"
```

The extra config uses the retained protocol scripts and inputs. Preserve the
existing workloads, objectives, ranking order, sampling, quality and gates.
Add at least one new scenario or guard objective. New guard objectives have
`gain: false`. The controller checks time and the remaining candidate slot
before freezing the extra target. After a candidate is selected in the last
stage, `session final` first starts the original baseline commit under the final
stage's performance protocol and records its measurements and cleanup. It then
starts the selected candidate independently, rechecks the parent and cumulative
gates and the stage quality gate, and uses the fresh baseline for the frozen relative final
target. Both runs share the final deadline. Missing baseline evidence yields
INCONCLUSIVE. Each final attempt retains its own baseline receipt. With an
appended stage, a PASS establishes acceptance under the additional constraints. Independent generalization claims
require separate held-out inputs.

Status reports the active stage, due transition, budget and current-stage
final separately from the retained final history. Each final records its own
stage, protocol path and epoch. Without a new selected PASS, a final request
records INCONCLUSIVE. While budget remains, search can continue. To explicitly
close such a search, use `session final --end-search --reason <reason>`. The existing
opt-in continuation after a completed failed final still uses the original
round limit, deadline and final reserve.

Changes to protocol scripts or scorer inputs require a new frozen campaign.
A staged candidate with a completed performance measurement also runs its
quality check when the performance gate rejects it. The CPU regression in
`tests/apps/test_staged_evaluation.py` covers a selected parent distinct from the initial commit, a
score below the formal threshold, missing quality evidence, pause and recovery,
deadline refusal, appended constraints and interrupted final continuation
against a real local HTTP service.
