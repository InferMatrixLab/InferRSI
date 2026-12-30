# GPU S1 screening

GPU S1 estimates the cost of a candidate on the CPU before service evaluation.
It is advisory. The evaluator still decides which checks run, whether a round
passes, and which candidate becomes the comparison parent.

## Activation

Start the service campaign with `--multistage` to enable GPU S1. Default,
L0 and L1 campaigns never dispatch GPU S1 or write its calibration, predictions
or feedback, even when the task includes a `gpu_screening` block.
GPU S1 uses the optional `GenZ-LLM-Analyzer` (`genz-llm`) physics model
with InferRSI calibration.

```sh
pip install 'inferrsi[gpu-s1]'
```

If Python cannot locate the extra, S1 reports `skipped / missing_gpu_s1_extra`.
If a required module or native dependency fails to load, including on first use,
S1 reports `skipped / unavailable_gpu_s1_backend`. Both outcomes allow the
service attempt and its settlement to continue. Deployment validation checks
known GPU names and aliases without loading GenZ performance tables.

C2 policy and scheduler replay also require Linux, bubblewrap (`bwrap` on
`PATH`) and permission to create the isolated namespaces. If the preflight
fails, S1 returns `inconclusive` with `cpu_isolation_unavailable`. The host
never executes the scheduling policy directly.

Within a multistage campaign, supported vLLM deployments need no additional
configuration. The estimator reads the active stage's conditions, hardware profile and
`serve_args`. A disaggregated deployment uses separate prefill and decode
parallel groups. A plain CUDA runtime without a vLLM profile requires opt-in.

Model dimensions come from `effective_config.model_path/config.json` when
available, or from a built-in preset. If the SKU is missing, the report labels
the hardware `generic` and uses median rates from the built-in devices. This
mode makes no VRAM capacity prediction. Specify the SKU for hardware-specific
estimates. Unknown models need a local configuration.

Set `"gpu_screening": {"enabled": false}` to disable S1. A partial override in
`evaluation.json` can supply a SKU, a relative noise threshold and trusted
absolute paths to local hardware or model specifications.

```json
{
  "gpu_screening": {
    "sku": "H100 PCIe",
    "noise": 0.03,
    "hf_config_path": "/models/my-model/config.json"
  }
}
```

The optional `custom_hw_path` and `hf_config_path` inputs must be regular files
without symlink components and at most 1 MiB each. Candidate entries below are
relative to the retained candidate trees.

## What a round compares

| Input | Behavior |
| --- | --- |
| C1 · `deployment.entry` | Compare JSON settings for block size, memory utilization, KV dtype, CUDA graphs, eager execution, capture sizes, scheduler limits and quantization. Candidate JSON cannot select host paths or commands. |
| C2 · `window.entry` | An explicit policy takes precedence over the vLLM source driver. Read static `limits() -> (step_budget, seq_slice)` once per endpoint (Mode 1A) or run `decide_step(state)` at each scheduling step (Mode 1B). Legacy `evaluate()` windows are labeled `single_phase`. |
| C2 · `vllm_driver.site_packages` | Run the retained parent and candidate copies of `vllm/v1/core/sched/scheduler.py` in isolated V1 CPU schedulers (Mode 2). |
| C3 · Python sources | Compare changed methods in the retained parent and candidate, including files reverted to the original baseline. Use `graph.entry`, `graph.entries` and optional `graph.entrypoint` to narrow the comparison. |
| C4 · `kernel.entry` or a changed `.ptxas` file | Compare registers and spills and bound the possible speedup of a mapped hotspot. |

The host never imports candidate model code or compiles a kernel. Python sources
are limited to 2 MiB per file and standalone policies to 64 KiB. Missing
evidence, a failed sandbox preflight or an exhausted budget cannot reject a
candidate. Hot switches always skip S1, including when legacy settings specify
`skip_hot_switch: false`. A cold retry replaces the hot record and charges its elapsed time.

Online rounds match the committed admission and L0 snapshot to the attempt and
its retained parent. Both manifests contribute paths. When the retained parent
lacks a manifest, S1 scans both trees within the same deadline. An added or
deleted graph file is recorded as `one_sided_source`. A missing snapshot or a
changed reference scope prevents a round estimate. Offline replay can still
supply two explicit roots.

For a legacy `evaluate(requests, table)` window, the baseline uses the frozen
`parent_batches`. A promoted policy runs in its own sandbox with the same
requests as the candidate. Each deployment supplies its own cost table.
Window errors identify the failing side in `failure_side`.

## C3 control flow and optional FakeTensor tracing

The private `graph_diff.files` record includes changed symbols, call sites,
predicates and unresolved calls. A changed constant or branch can change a
call's guard even when operation counts agree. If a numerical estimate covers
only recognized operations, S1 records `scope="recognized_ops"` and
`modeled_relative_change`, withholds the round prediction and leaves advice
unknown. The accounting report keeps this value separate from forecast scores.
S1 compares call arguments and guards before redacting unsupported values.
If the full receipt exceeds the JSON read limit, S1 marks files with omitted
symbols as `truncated` and withholds the round prediction and feedback update.

L0 can assign `R3_model_graph` to a deployment JSON file. A matrix round with
only deployment changes uses Mode 0 and the M0 physical forecast. A changed
Python model takes precedence over an unchanged scheduler window. C3 uses
the step estimator, including any simultaneous deployment changes. The S4
receipt and lineage advance on promotion. DES excludes graph edits from
shared calibration because deployment replay cannot reconstruct those edits.

Static analysis reports `analysis_mode="static_ast"`. An added host read,
synchronization or graph break on a required path produces `tier_a_cliff`.
For a change confined to conditional paths, `tier_a_risk` carries
`advice="unknown"` and the affected `conditional_ops`. Unknown branch frequency
prevents assigning a per-step cost to these sites.
Removing an old risk leaves other edits eligible for pricing. An infeasible
deployment takes priority over a graph warning. A confirmed cliff or unresolved
risk skips step pricing, and expired predictions carry no point estimate.

To test one concrete layout, configure a trusted PyTorch dependency tree
compatible with the sandbox's Python. For example, use this `gpu_screening`
section for a method accepting a tensor and a flag.

```json
{
  "graph": {
    "entry": "model.py",
    "entrypoint": "Decoder.forward",
    "fake_tensor": {
      "site_packages": "/opt/torch/lib/python3.12/site-packages",
      "inputs": [{"shape": [4, 8], "stride": [8, 1], "dtype": "float16"}, true]
    }
  }
}
```

The static pass selects a changed function with a synchronization, graph break
or layout call. If several functions qualify, set `entrypoint` to select one.
Without a unique target present on both sides the analysis remains static.
Each side runs in its own CPU-only bubblewrap namespace with read-only
dependencies. Only the selected function is compiled. The worker supplies
`torch` and `F`, skips decorators and uses a placeholder method receiver.
Omit `inputs` for one contiguous tensor with shape `[num_tokens, hidden_size]`.
Omitting a tensor's `dtype` uses the deployment activation precision, including
BF16. Explicit input dtypes use PyTorch names such as `bfloat16` and `int64`.
Fake CUDA tensors expose shapes and strides without allocating GPU storage.
A `contiguous()` call costs nothing when it returns the same tensor or a
completed trace skips it. The first observed synchronization freezes the
evidence, including inside exception handlers. Unvisited
branches retain their static risk. On success the report records
`analysis_mode="fake_tensor"`. CUDA availability queries, missing dependencies,
unsupported model state,
isolation failures and timeouts leave static results with a per-file
`fallback_reason`. An exhausted round budget still ends screening.

## C4 compiler evidence

S1 compares the current parent and candidate PTXAS summaries on the CPU.
A file already present in a promoted parent only counts if its contents
changed again. A reversion to the initial baseline also counts as a change.
A Python source assigned only to `R1_kernel` can accompany its PTXAS
summary without invalidating the bound. An inherited scheduler remains
active on deployment-only edits. The following policy maps one retained
summary to its device operator family.

```json
{
  "gpu_screening": {
    "kernel": {
      "entry": "csrc/linear.ptxas",
      "hotspot_family": "gemm"
    }
  }
}
```

The ideal Amdahl speedup bound is `1 / (1 - p)`, where `p` is the family's
fraction of the parent's device time. S1 aggregates device operators before
the Kineto display limit. For baseline calibration, `prepare.py --kineto`
accepts a raw trace or a complete summary. Malformed traces and truncated
summaries supply no shares. S1 rebuilds an unreadable hotspot cache from
the retained capture. A promotion without a fresh profile clears the mapping.

The private `s1.json` and the accounting report expose `s1_only_prediction`.
It includes compiler resource deltas, spill diagnostics, the hotspot share
and the ideal bound. Missing or ambiguous mappings and shares of one have
no finite bound. Compiler counts alone always yield `advice="unknown"`.
Kernel promotions never supply deployment calibration samples.

## Step-level scheduling on synchronous S4 text matrices

Modes 1B and 2 require an L0 `R2_scheduler` route for the relevant source
file. A promoted parent's Python edits remain in scope when the candidate
reverts them against the same baseline. A parent holdout retains that L0
receipt while excluding the promotion's admission and measurements.
An unmodeled scheduler edit alongside a deployment change yields
`driver_incompatible`. Each endpoint gets a new isolated system Python process for one
comparison. A process keeps its state across steps. A cached parent trace
at the same calibration version can replace the parent replay. Only the
submitted sources and the public workload enter prediction. The private
S4 selection and candidate measurements remain unavailable.

For Mode 1B, set `gpu_screening.window.entry` to a relative policy path.
Declare a top-level synchronous function or assign the callable directly
to `decide_step`. The host inspects declarations without importing the policy.
Declare a top-level function such as

```python
def decide_step(state):
    budget = state["max_num_batched_tokens"]
    cap = state["max_seq_prefill_tokens"] or budget
    return [budget, min(cap, 1024) if state["running"] else cap]
```

The state contains a zero-based `step`, `max_num_seqs`, the two token limits
above and the current `waiting` and `running` lists. Each row contains `id`,
`input_tokens`, `output_tokens`, `computed`, `emitted` and `remaining`.
`remaining` accounts for reusable prefix tokens. Two positive integers
restrict the FCFS budget and per-request slice for this step. An explicit
ordered batch such as `{"batch": [[2, 256], [1, 128]]}` instead selects
request IDs and token counts. The optional `preempted` list releases running
requests for recomputation. The host enforces queue membership, uniqueness,
token limits, sequence slots and KV capacity. Each JSON Lines message must
fit in 64 KiB. An invalid decision ends the comparison.

Mode 2 requires a trusted absolute path to a dedicated dependency tree
compatible with the system Python ABI. The sandbox mounts the tree read-only.
Both `site-packages` and `dist-packages` layouts work. A minimal example for a configured
hardware SKU is

```json
{
  "gpu_screening": {
    "vllm_driver": {"site_packages": "/opt/serving/lib/python3.12/site-packages"},
    "prewarm_scheduler": true
  }
}
```

The worker imports the trusted PyTorch and vLLM packages before staging
either submitted scheduler. It constructs a CPU `VllmConfig`, a full-attention
KV cache at the deployment block size and a structured output manager. It
checks both the imported module and the file defining `Scheduler.schedule`
against the staged path. The single-file scheduler replay has been tested
with vLLM 0.19.1 and 0.34.0. Missing dependencies, incompatible APIs,
additional vLLM source edits or a path mismatch yield
`inconclusive / driver_incompatible`. Failure to establish the isolation
boundary yields `cpu_isolation_unavailable`. An explicit policy uses the system
standard library without the dependency mount.

The CPU scheduler uses a synthetic decoder configuration with the frozen
model dimensions, synthetic tokens and the matrix's shared prefixes. It
loads no weights and uses no GPU. Mode 2 uses V1's block occupancy and
computed-token counts, including blocks recovered after preemption. The
host checks request state, block alignment, sequence slots and token limits.
V1 does not report a count for `prefix_evictions`, so this field is null.
Both dynamic modes fit pending baseline receipts before the online step.
The DES prices each actual batch with the current published calibration.
Dynamic traces stay at their original
calibration version because deployment parameters cannot reconstruct them.
The first different batch is recorded in `first_divergence`.

Mode 2 measures elapsed time inside `Scheduler.schedule()` and excludes RPC,
model output handling and dependency startup. It compares the two medians.
A change must exceed both 10 microseconds and three times the sum of the
two median absolute deviations scaled by 1.4826. The DES replays the
candidate's recorded decisions locally with this signed `schedule_delta_ms`
per step, retaining the common calibrated host cost. Identical valid batches
yield `no_schedule_divergence` and unknown advice when both host scheduling
time and modeled latency are unchanged. A deployment edit can still change
device costs for identical batches.

### Time and budget

The online step has a 500 ms deadline including both endpoints. A stalled
callback returns `inconclusive / deadline`. Preparation and online prediction
share the same 10% service-time budget. On a cold start the harness prepares
missing GenZ costs in a time-limited process. It starts two V1 workers in
parallel on a parent cache miss and one on a hit. `prewarm_scheduler` and
`--prewarm` request both deployment tables even when the parent trace is cached.
Preparation that cannot fit yields `skipped / insufficient_budget`. A failed
start establishes a lower bound for the same worker count. Successful
startup wall times supply the median for later budget checks.

`timings.driver_preparation_seconds` includes `driver_import_seconds`.
`elapsed_seconds` covers online prediction. The account charges
`total_elapsed_seconds` once, including preparation and any failed hot
switch. `skipped_s1_seconds` reports time spent on skipped attempts.
Cold preparation runs synchronously and can take tens of seconds.
A caller can also
prepare a single pair in advance with `_gpu_s1.prepare_scheduler(...,
deadline=monotonic() + seconds)` and pass `prepared=...` to `predict`
inside the context. Workers never carry candidate state across rounds.

To exercise the real adapter with the GPU extra and bubblewrap installed,
point the test at the matching dependency tree.

```sh
INFERRSI_TEST_VLLM_SITE_PACKAGES=/opt/serving/lib/python3.12/site-packages \
  python -m pytest tests/harness/test_gpu_s1_screening.py -k real_scheduler_source
```

## Calibration and accounting

For C1 and static C2 on synchronous S4 text matrices, the estimator runs an
FCFS continuous-batching simulation. Client concurrency controls dispatch.
The engine independently applies `max_num_seqs`, `max_num_batched_tokens`,
`max_seq_prefill_tokens`, chunked prefill, prefix caching and KV capacity.
Graph hits charge padded dense operators and attention on active contexts.
The adaptive surrogate records held-out GenZ errors, falls back to native
queries on inaccurate shapes and flags incomplete validation.

Both native and interpolated prefill attention charge
`q * (prefix + (q + 1) / 2)` visible query-key pairs. Masking reduces compute
and on-chip score traffic. All K/V rows still incur reads, and each step
incurs its own launch cost. Use `predict_raw_step(step, causal=False)` to
inspect the original rectangular estimate. Old rectangular tables, cached
parent trajectories and incompatible forecast diagnostics are invalidated on upgrade.
Verified reference receipts remain available for refitting.

Each bucket averages request TTFT, TPOT and E2E before the objective reduces
repetitions. The rate is 1000 divided by the geometric mean of bucket E2Es
in milliseconds. The signed latency change is parent rate divided by candidate
rate minus one. A negative value means improvement. Advice converts this
ratio to the frozen objective's signed gain in percent. Each direction
uses its own threshold with the noise level as a lower bound.
Media and asynchronous scheduling have no
supported DES driver in this version.

Under the session lock, settlement stores bound observations and the identifiers
of completed S4 repetitions. Accounting reopens matching ledgers after
settlement to compare request counters. A new baseline, verified
reference or promoted candidate schedules a refit before the next prediction.
Settlement and publication serialize checkpoint changes with the same private
lock. Prediction never reacquires the caller's session lock. Publication checks
the scope, reference, revision and remaining budget against the current file.

Each refit starts from the frozen hardware prior. The baseline and up to four
recent references preserve evidence for eager and graph execution. The solver
compares additive launch costs with an eager floor seeded from measured decode
intervals. Repetitions of one schedule retain the hardware launch prior.
When references produce distinct schedules and half the floor exceeds the
hardware launch scale, the solver uses the geometric mean of those two scales
as the prior standard deviation. The prior mean stays fixed. The solver
replays admission changes and bounds the common frontend delay
by the shortest verified TTFT. The initial model shares a device scale.
Independent compute and memory scales require identifiable columns and a
lower held-out error. Only TTFT, TPOT and explicit step anchors enter the fit.
For singleton observations the solver borrows the pooled within-reference
relative variance for the same bucket and metric. It applies the noise floor
before dividing variance by the repetition count. This reduction is exact
for independent means and approximate for medians.
Response tails come from the interval after the last token. Fixed-order
trajectories use cumulative costs for repricing. Time-sensitive fits replay
the event loop. Parent traces are reused at the same calibration version.
The timing report separates cold GenZ imports (`import_seconds`) from surrogate
construction (`build_seconds`). Both count toward the S1 budget.

Prediction precedes all candidate feedback. The evaluator alone decides
promotion. Inconclusive results, failed quality checks, unverified cleanup and
final verification are excluded from calibration. Non-matrix and disaggregated
workloads use the step estimator with anchor calibration. Under the session
lock, only cached step costs can enter the fit. Settlement retains unpriced
anchors with their original prefill or decode deployment. The next prediction
prices them within its deadline. A cold step or KV cache miss runs in a
time-limited worker. The reference receipt and `history.json` record
`settlement_seconds` through calibration, before checkpoint publication.
This cost enters the scope's amortized preparation total once. Work deferred
to prediction is already included in `s1.json` elapsed time.

Service predictions
keep the physical step cost, including for graph edits and scheduler windows.
The service disables online edit-cost learning for new and resumed sessions.

With this checkout installed, inspect a session's private predictions, model
progress and amortized costs under `.private/gpu_s1/` using

```sh
python -I trace/gpu_screening/account.py SESSION_DIRECTORY
```

## M0 physical forecasts

Each C1 or C2 comparison prices the parent and candidate at one DES
calibration version. The reported `relative_change` is exactly
`phys_relative_change`. The only entry in `models` is `M0`. Its log latency
ratio is `log1p(relative_change)`. Both the retest and settlement distributions
use this mean and the sum of the parent and candidate measurement variances.
The parent variance accounts for available repetitions. The candidate uses
the single-measurement estimate available before evaluation.

Each track keeps up to 24 settled forecasts for interval and direction
diagnostics. A refit leaves issued forecasts intact. Only forecasts from the
current calibration version contribute to the window. The empirical 90%
interval can widen after nine observations and retains the measurement noise
as its lower bound. Past errors never shift the predicted latency ratio.
The service ignores legacy residual pairs and drops them on the next DES
checkpoint update. Pre-upgrade forecasts retain their original scores in
the report. Their conditional intervals do not enter the M0 window.

A directional call requires a one-sided 90% bound beyond the noise-adjusted
gain or loss threshold. A binomial lower tail below 5% for interval hits
(90% nominal) or correct directions (50% chance, issued calls only) also
suppresses advice. Reusing a parent limits the interpretation of these
diagnostics as independent trials. The main objective probabilities and
their difference (`priority_score`) are separate from `bucket_limit_risk`,
which compares each predicted E2E with the parent and initial reference.
Missing evidence yields `null`.

The report places `n_scored`, `nll` and `interval_coverage_90` directly under
`evaluation.tracks.<track>` and in each parent and capture group. Only
observed outcomes with a frozen distribution enter these scores. Advice
coverage includes all attempts. Recall and false-prune rates retain all
applicable measured outcomes, including skipped forecasts.

## Offline C1 and C2 evaluation

Run from a checkout with the GPU extra installed. The replay uses a temporary
campaign, retained entries, L0 decisions and the original reference order.
It excludes final verification. The v1 comparison uses the corrected GenZ
forecast CSV and the corresponding chronological service observations.

```sh
python trace/gpu_screening/replay.py SESSION_DIRECTORY --attempts
python trace/gpu_screening/replay.py SESSION_DIRECTORY --attempts --prewarm
python trace/gpu_screening/replay.py SESSION_DIRECTORY --holdout-parent 41
python trace/gpu_screening/account.py SESSION_DIRECTORY --replay-csv V1.csv --rounds-csv rounds.csv
python trace/gpu_screening/replay.py CALIBRATION/eager --compare CALIBRATION/split
```

For the independent comparison, use the original absolute paths of two
completed mixed S4 baselines with identical evaluation settings. The command
revalidates the reference receipts, reads both retained source trees to make
a prediction in a temporary session, then opens the candidate measurements.
It reports per-repetition counter agreement and aggregate signed changes
in rate, D TPOT and X E2E.

The retained single-GPU mixed text sessions contain 100 rounds per track.
The table compares the original v1 and Phase 1 physical estimates before
the causal attention and variance corrections. Pair accuracy compares siblings
only and awards half credit for tied predictions. A constant forecast has
undefined Spearman correlation. Pairs with distinct measured outcomes still
count toward pair accuracy.

| Cohort | n | v1 Spearman | DES Spearman | v1 pair accuracy | DES pair accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 overall | 100 | 0.819 | 0.801 | 75.78% | 82.04% |
| C1 parent 10 | 90 | 0.813 | 0.856 | 75.87% | 82.16% |
| C2 overall | 100 | −0.438 | 0.399 | 47.10% | 55.36% |
| C2 parent 4 | 37 | 0.086 | 0.398 | 53.45% | 65.02% |
| C2 parent 41 | 59 | −0.163 | 0.052 | 44.65% | 51.64% |

In the Phase 1 point-only replay for C1 parent 10, all 44 candidates losing decode
coverage received regression advice. None of the 46 retaining coverage did.
The Phase 1 C2 sibling gain remains uncertain. A paired bootstrap resampling
candidates within each parent
(10,000 draws) gave a 95% interval of −4.63 to +20.48 percentage points.
These historical sessions cannot establish performance on new campaigns.

With causal attention, four running sequences and the per-sequence slice
reduced from 4096 to 1024 tokens, three repetitions per setting yielded
the following changes. Positive latency changes are regressions.

| Client concurrency | Source | Rate | D TPOT | X E2E |
| ---: | --- | ---: | ---: | ---: |
| 2 | DES | +2.53% | −2.09% | −0.25% |
| 2 | S4 | +1.12% | −6.41% | −3.63% |
| 8 | DES | +5.23% | −9.81% | −3.81% |
| 8 | S4 | +3.86% | +14.76% | +10.51% |

The saturated queue still has two direction errors. As a separate diagnostic,
fitting both concurrency-8 settings together estimated a 3.52 ms eager launch
cost and 7.34% bucket fit MAPE. The resulting rate and X E2E changes were
+1.07% and +1.18%. This fit uses both sets of measurements and cannot measure
generalization to an unseen schedule. The S4 ledgers contain
request timestamps and cumulative counters but lack individual step durations.
The counter matches alone cannot verify the timing of stalls. For the 100 C1
rounds, D TTFT has a median absolute error of 30.45 ms and a mean absolute
percentage error of 48.41%. The report includes `bucket_mdae_ms` alongside
`bucket_mape` because short observations amplify relative errors.

### M0 replay

The `gpu-s1` extra pins `genz-llm==0.0.16` for local runs and CI. Each release
uses a separate cost cache and can change estimated latencies. Before updating
the pin, rerun both retained sessions with `--attempts` and repeat the parent
holdouts with `--holdout-parent 10` for C1 and `--holdout-parent 41` for C2.
The table reports local observations. The original session inputs are outside
this repository.

The sequential replay preserves reference order and refits physical parameters
on verified references. `--holdout-parent ROUND` freezes calibration before
the selected promotion and predicts all direct children before settling any
of them. Only the first child can finish a pending fit. If publication fails,
later siblings stay on the previous version. The replay rejects a cohort
with multiple calibration versions.

| Track | Rounds | Sibling pair accuracy | Directional calls | 90% interval coverage |
| --- | ---: | ---: | ---: | ---: |
| C1 configuration | 100 | 82.04% | 45 | 95% |
| C2 scheduler | 100 | 56.93% | 0 | 85% |

Across these retained sessions, all 200 physical latency ratios, predicted
bucket times and bucket limit checks matched the earlier Phase 5 replay.
C1 made no directional errors. C2 round 24 retained its predicted latency
increase of 23.07%. Scoring the previous observations without a shared-parent
offset widened the interval. The regression probability fell from 96.37%
to 89.12%, so the decision became `unknown`. C2 direction accuracy is
undefined because the model abstained on every round.

## Optional preparation

To freeze explicit shapes or an initial calibration before starting a session,
supply a case with positive `reuse`. Both helpers resolve model, GPU and
parallelism from the evaluation settings and apply explicit case overrides.
Provide `steps` to prepare a table. Outside S4 matrices, omitted steps default
to the unique anchor shapes. S4 generates its own workload, so omitting
`steps` keeps the table empty even with a probe. With a timing history,
the helper precomputes requested costs within its budget.
Without history, the round prices the shapes in process as needed.

```sh
python -I trace/gpu_screening/prepare.py evaluation.json case.json prepared.json
```

### Optional Round-0 CUDA measurements

Use a dedicated baseline process with CUDA-enabled PyTorch for collection.
The default preparation and all online rounds remain CPU-only.

```sh
python -I trace/gpu_screening/probe.py evaluation.json case.json steps.json \
    --factory /opt/baselines/forward.py --warmup 3 --repetitions 9
python -I trace/gpu_screening/prepare.py evaluation.json case.json prepared.json \
    --probe steps.json
```

`--factory` runs trusted operator code directly in the CUDA process. Keep
candidate code out of this file. Define `build_step(deployment, step, capture_width)`
to allocate baseline inputs and return a zero-argument forward callable
on the current stream. Prepare weights, KV state and any host transfers before
timing. Repeated calls must represent the same step. Width zero requests
eager execution. For a positive width, pad dense work to the indicated bucket
while retaining the active requests' KV contexts. The collector handles
warmup, graph capture, replay and synchronization.

Include prefill, decode and mixed shapes in the case's `steps` array.
Each covered decode batch yields separate eager and graph rows. For example,
a batch of two with capture sizes `[1, 4]` yields widths 0 and 4. A probe
describes one deployment with colocated prefill and decode.
Collection records the CUDA stream's device. Collection and import reject
known GPU mismatches. Verify generic targets and unknown aliases manually.

Each repetition pairs CUDA Event `device_ms` with CPU enqueue `host_ms`
measured before waiting for completion. Enqueue can overlap device work.
Preparation keeps only per-mode median device times as `step_anchors` and
accounts for the probe's elapsed time once in `preparation_seconds`.
DES adds `step_host_ms` once per scheduler iteration. Preparation saves the
initial fit as `calibration` and the original settings as `calibration_prior`.
Each matrix refit starts from that prior and combines the original anchors
once with settled TTFT and TPOT observations.
Keep the original `steps.json` for the paired timings.

Existing device measurements can instead be supplied as `step_anchors` in
the case, for example

```json
{"step_anchors": [{"step": {"phase": "decode", "lengths": [128, 512]},
                   "capture_width": 0, "observed_ms": 6.2, "weight": 1.0}]}
```

Omitting `capture_width` freezes the deployment's usual execution mode.
An explicit width must match its capture bucket or be zero. Each shape and
width pair must be unique across explicit anchors and probe measurements.
Put raw anchors in the case and run `prepare.py` before freezing a plan.
A deployment refresh invalidates the anchors and their calibration.

Regenerate older settings that used a deferred Python worker. Private adaptive
state uses schema 3 with explicit scope and deployment fields. The accounting
reader also accepts schema 2 checkpoints. Use the original frozen runtime for
existing sessions.
