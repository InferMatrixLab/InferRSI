# Optional MindIE screening for Ascend services

Use a new [multistage service campaign](../../docs/guides/candidate-static-check.md#multistage-screening-for-new-sessions).
Leaving the evaluation file unchanged disables both stages. S1 uses a CPU
cost table. S3 requires S1 and a single [Ascend hotspot](../stream_pool_operator/ascend.md).
S1 and S3 have no vote in selection. A performance observation cannot stop S4.
Only the S4 precision rule can trigger an early stop.

## Before the baseline

Use the [MindIE environment](../../docs/examples/mindie-diagnosis.md) with
the full simulator installed. Use the same InferRSI revision for the installed
package and the preparation scripts. The prepared identity records the installed
InferRSI build version and MindIE-Agent version. Changing either invalidates
cached step costs. Run preparation with `python -I` so the CLI and worker
resolve package versions in the same isolated environment. Choose the
deployment first. The example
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
`--multistage`. For a dedicated measurement client without a matrix,
set `sampling.s4_mode="task"` before intake. Verified cold operators already
use their task client. The task freezes the resulting
`mindie_screening` settings. The harness imports no MindIE package and makes
no SDK or profiler calls during a candidate round. Keep the inputs outside
candidate sources. Use an explicit Ascend runtime and set
`conditions.effective_config.soc` to the selected SKU. The simulator checks
the resolved hardware, model, parallelism, precision, quantization
and KV cache dtype. An unsupported configuration yields no prediction.

### Tensor, data and expert parallelism

S1 supports a single service with tensor parallelism (TP), data parallelism
(DP), or both, with optional expert parallelism (EP). For example, a
four-device MoE service with two replicas and two devices per replica on
`Ascend910_9362` uses these fields in `conditions.effective_config.hardware_profile`.
Set both `conditions.effective_config.soc` and the window's `sku` to the exact
same SDK identifier.

```json
{
  "devices": 4,
  "parallelism": {"tp": 2, "dp": 2, "pp": 1, "expert_parallel": true},
  "serve_args": ["--tensor-parallel-size", "2", "--data-parallel-size", "2",
                 "--enable-expert-parallel"]
}
```

When a profile includes `serve_args`, its effective launch settings must
match the declared parallelism, even for unnamed profiles. Omitted size
flags default to 1 and omitted EP defaults to off.
For native Box, preparation and cache reuse check the engine arguments
in the order Box emits them, including the boundary with trailing
`serve_args`. The native model must match the reviewed `model_path` when
set, otherwise the declared model. Use
`tensor_parallel_size`, `data_parallel_size`, `pipeline_parallel_size` and
`enable_expert_parallel` in `engine_args`. S1 rejects aliases even when their
values agree because the launcher can emit duplicate flags alongside its defaults.
Multiple served model names are valid. The launcher passes each name as a
separate argument, so S1 rejects scalar or list values that introduce parallel
flags, even if a later argument reverses them. In `serve_args`, use full
option names or the explicit short forms `-tp`, `-dp`, `-pp` and `-ep`.
S1 cannot verify abbreviated parallel flags or settings loaded via `--config`.
Use `--additional-config.tag=demo` for a dotted option before a parallel
switch. With a separate value, vLLM can consume the switch as data. An
ambiguous pair prevents preparation and cache reuse. Frozen rounds skip
prediction with `deployment_changed` when the launch cannot be verified.
Plan validation checks the frozen inputs. S1 checks the active Box adapter
or registered profile before preparing or using a row.

Without a named profile, use `tensor_parallel_size`, `data_parallel_size`
and `enable_expert_parallel` in `conditions.effective_config`. The defaults
are 1, 1 and false. Omit `tp`, `dp` and `expert_parallel` in `window.json`
to inherit the deployment or set them to the same values. The example above
uses `tp=2`, `dp=2` and an EP group spanning all four ranks. EP shares the
TP × DP devices. Pipeline parallelism and separate prefill/decode services
are outside this S1 path. S3 remains limited to a single device with EP off.

Each step's `lengths` describes the whole batch. For DP=2, the ordered
lengths `[128, 96, 64]` give replica 0 requests of lengths 128 and 64 and
replica 1 a request of length 96. The SDK predicts one elapsed time for
the whole step. The scheduler replays the service as one virtual device
and charges that time once, even when a replica has no work. This assumes
round-robin placement within each batch.

### Precision and preparation

New preparations use identity schema 3. For vLLM-Ascend, the CPU worker
parses the reviewed launch with MindIE's `from_launch`. It uses model and
batch limits, prefix caching, graph mode, speculative method and proposal
count, shared expert DP and overlap, sequence parallelism, HCCL settings,
task queue and allocator configuration. JSON and dotted options map to the
same supported fields. Dotted options accept unquoted method and graph
names. An explicit `additional_config.enable_sequence_parallel`
is checked against the resolved `parallel.sp`. MindIE interprets the model
length `128K` as 131072 tokens and `128k` as 128000.
The native Box launch must include every modeled option declared by the
profile with the same effective value. For example, if the profile sets
`--max-model-len=8192`, set `max_model_len` to 8192 in `engine_args` or
pass the equivalent flag in `serve_args`. Omitting it blocks preparation
and reuse. A frozen round skips S1 with `deployment_changed`.
Eager mode disables graph capture even when Box derives the adapter later.
To disable chunked prefill or asynchronous scheduling in an explicit native
adapter, pass `--no-enable-chunked-prefill` or `--no-async-scheduling` in
`serve_args`. Box omits false engine values for these switches.
The task still supplies the quantization recipe, KV dtype, CANN version
and Engram CPU offload. The launch selector `ascend` alone does not specify
the weight recipe. The worker never runs a launch script. Existing frozen
identities retain their original table semantics. Prepare a fresh table
when changing the schema or deployment.

For a W4A8 deployment with BF16 residuals, set `conditions.precision` to
`bf16` and `conditions.effective_config.quantization` to `w4a8`. Include
`engram_cpu_offload` in the effective config when the deployment sets it.
Use the SDK catalog name in the case. An optional checkpoint suffix must match
the declared recipe, including `c8` in `-w4a8c8`. For a checkpoint ending in
`-w4a8` with an INT8 cache, set `quantization` to `w4a8` and `kv_cache_dtype`
to `int8`. Integer recipes include `w4a8`, `w8a8`, their `_dynamic`
variants and `w8a8_static`. A recipe in `precision` alone
implies a BF16 residual stream. KV defaults to the residual dtype. Set
`kv_cache_dtype` to `int8` for an 8-bit cache, or use `w4a8c8` or `w8a8c8`.
Conflicting declarations or a different resolved recipe yield no prediction.
A scheduler cost requires SDK support for the complete step on the selected SKU.
The step cost is an estimate for the declared recipe. It cannot establish
per-layer quantization or accuracy of a mixed-precision checkpoint.

* Set `reuse` to the expected number of cold and warm consumers. Optionally
  supply `history` with `cold` and `warm` arrays of previous complete S4 wall
  times in seconds on this task, protocol and deployment. With history,
  `estimate_seconds` limits the number of missing rows to prepare. The SDK
  process has a wall-clock timeout of 10% of the smaller median times `reuse`.
  If its process group cannot be confirmed empty, the preparation command
  stops before writing a configuration. Check cleanup before trying again.
  Without history, preparation freezes the missing shapes and the absolute
  path of the trusted SDK interpreter in the reviewed configuration. Make
  that environment available on the campaign host. After each reference epoch's
  baseline releases its lease, one CPU worker may fill the missing rows
  within the allowance derived from that baseline. The worker runs before
  the first candidate and never retries during search. In new sessions a
  reference refresh starts a separate history and preparation budget.
  Only rebuilding the initial baseline can prepare new rows. Older frozen
  plans keep the same prepared table and budget history for each stage,
  protocol and deployment across refreshes. A failed simulation
  with verified cleanup leaves the existing rows available for prediction.
  If cleanup is uncertain, the harness discards the new output, retains
  the completed baseline receipt and holds the baseline attempt pending.
  No candidate or final measurement can start. After cleanup, run
  `inferrsi session recover --session SESSION` on the original host.
  Recovery checks the private `launch-simulation.json` for this attempt.
  A live or unobservable group keeps the session blocked, even with a
  service cleanup receipt. Once the group is verified empty, recovery
  commits the original baseline without rerunning it or the SDK.
* Pass `--reuse previous.json` to reuse matching rows from an earlier prepared
  evaluation. Matching covers the SDK version, deployment conditions, protocol,
  model, SKU, TP, DP, EP, phase, ordered lengths and optional `prefix`. A
  legacy table without DP and EP means DP=1 and EP off. One SDK scenario
  supplies missing rows. Verification also matches the proposal count and
  optional acceptance count. Reuse retains matching logical evidence and its
  ABI gap. To retry that prediction, prepare without the cache. Other requested
  gaps remain until their row succeeds. A partial table remains usable. Reuse never
  copies a previous device authorization.
* The optional scheduler window supports a standalone Python candidate file
  exposing `evaluate(requests, table)`. It returns batches of request indices
  such as `[[0, 1]]`. The existing bubblewrap sandbox exposes system Python
  without device access. S1 reads a committed admission. For a cold operator
  or scheduler, the manager releases the session lock for replay before
  dispatching the service precheck. Where a separate S2 device probe is
  mandatory, it retains its original clock and runs before the advisory work.
  Box resolves hot reuse before deciding whether to run S1.
  Each request must appear once. The virtual clock
  advances by arrival times and matching prefill or decode costs. Missing
  shapes, isolation, decisions or comparable parents give no direction. This
  adapter cannot import a full vLLM runtime.
  In new sessions, only a change to the configured policy invokes this
  replay. A transitive scheduler label still requires all admitted checks.
  The baseline uses `parent_batches`. S1 replays a promoted policy in a
  separate process with the same requests, table and deadline. Frozen
  sessions retain their saved parent `window_ms` behavior.
* For a kernel, omit `window`. A rewrite with unchanged shape has unknown
  benefit in S1. New receipts list coverage gaps for unmodeled changes.
  Schema 3 omits the legacy `s1.step` field. The first row is a reference
  cost and cannot serve as a candidate estimate.
  A scheduler delta applies only to the replayed window. Required task checks
  remain separate. If a step lacks a native vector ABI in the SDK, the
  worker records the affected shape and operator and retains other valid
  rows. A missing decode cost cannot establish TPOT. The accounting report
  distinguishes a completed observation from a comparable prediction.

### Read source changes

New sessions record the formal parent and candidate in `s1.comparison`.
S1 compares both L0 path lists so that reversions, additions and deletions
remain visible. If the parent lacks a path list, a bounded scan covers both
trees. A mismatched baseline, snapshot or reference scope prevents comparison.

`s1.source_diff` lists per-file changes, qualified symbols, calls and guards.
Static analysis reads source without importing the model. A unique direct
module-level registration supplies the custom operator's `implementation`.
`step_guards` follows `operator_steps` for up to 32 distinct steps.
`s1.step_guard_basis` labels this a `global_step_hypothesis`. With DP=1
it uses the SDK's active tokens when available. Legacy rows
use the prefill suffix or one row per decode sequence. A guard can be
`excluded`, `possible` or `unknown`. Check the operator's local input
rows in `effects` for a guard after a split or gather.
MindIE uses tensor dimensions and parallel configuration fields, including
their local aliases. Scalar names such as `rows` alone carry no step value.
In comparisons, `and` and `or` preserve the selected operand. For example,
`(self.layer_id or 0) < 2` matches layers 0 and 1.
After a branch, a binding stays known if all continuing paths agree.
Handlers and loop iterations may observe intermediate assignments. S1 keeps
those names unknown until reassigned. For `match`, S1 checks supported integer
and OR patterns in case order, including guards. Other patterns can stay unknown.
Runtime layout, dtype and capture may still prevent execution. Source evidence
alone supplies neither call frequencies nor a latency estimate.
If step annotations push the receipt over the JSON read limit, S1 marks
files with omitted symbols as `truncated` and records `partial_source`.
Required task checks and S3 eligibility remain independent of this detail.

### Read local operator evidence

Preparation collects `operator_table` alongside the six-field step costs, in
the same CPU worker. Eager and baseline preparation use the same ordered
lengths, prefix and phase. Reuse follows the step cache identity. Old rows
without physical evidence remain usable. The scheduler sandbox receives
only its requests and step costs. Each summary table covers at most 32
shapes and reserves three quarters of the 4 MiB record budget for other
data. Check `operator_summary_limit` and `missing_operator_summary` before
interpreting partial coverage. A price pair must name a requested step.
The worker saves each completed step atomically. After a timeout with
verified cleanup, cached rows and the last complete checkpoint remain
usable. The in-flight step has no receipt. Check `gaps` for missing steps
and their reasons. When private history approaches 4 MiB, S1 drops whole
operator summaries from older epochs first and keeps the timing rows
and accounting. If those alone exceed the limit, the previous index stays
in place.

For chunked prefill, give the cumulative length and already computed prefix
for each requested block. The examples below use a 16-token tail and a
separate four-row verification. Preparation prioritizes the shortest
requested tail, a verification, and first, middle and last full blocks
before spending the remaining budget in input order. Repeat counts belong
to the workload. Each distinct shape needs only one table entry.

```json
[
  {"phase": "prefill", "lengths": [4096]},
  {"phase": "prefill", "lengths": [65536], "prefix": 61440},
  {"phase": "prefill", "lengths": [131072], "prefix": 126976},
  {"phase": "prefill", "lengths": [131088], "prefix": 131072},
  {"phase": "verify", "lengths": [131072], "proposal_tokens": 3, "accepted_tokens": 2}
]
```

* `shape` records request context, query lengths, draft roles, verification
  width, active and padded tokens, capture mode and buckets. The SDK indexes
  per-rank valid and allocated counts by DP replica. `ranks` identifies the
  graph representatives actually returned. In a physical occurrence
  `r1:s0:i2:embedding`, replica 1 runs stage 0 on die 2. Physical groups
  use the die as their rank. Legacy groups can encode rank in the leading
  `r` component with `i0`. Charge the global span once.
  Local tensor rows can change across a gather or split.
* Verification lengths are contexts. Omit `accepted_tokens` for unknown
  acceptance. Zero is an explicit count. `advanced_tokens` describes SDK
  progress for the supplied assumption. Actual commits and visible output
  events still need separate evidence. Only priced prefill and decode go
  into `table`. Complete verification spans live in `verification`.
* A missing vector or affine ABI, or a failed logical binding check, leaves
  a gap for that request. When available, its shape, logical graph and
  isolated `operator_costs` samples remain in the summary. Each
  `isolated_us` belongs to the named logical occurrence. Unsupported prices
  remain gaps. These samples supply no step duration or service comparison.
  On a deployment without speculation, a Verify hypothesis can require a
  draft unavailable in the SDK catalog. Its gap preserves the other requests.
  Deployment, identity and unexpected worker errors still fail the batch.
* On the trusted side, `_mindie_ops.unpack(entry)` expands a bounded,
  compressed JSON payload into `groups` and `graph`. Packing each step as a
  unit compresses repeated layer layouts and occurrence names. Each physical
  graph retains occurrence IDs, tensor ports, compute and traffic, data and
  control dependencies, stream synchronization and kernel intervals.
  `_mindie_ops.replay_parent(graph)` checks the recorded arrivals and returns
  the parent boundary in nanoseconds. The SDK rounds start and end times
  independently, so the interval can differ from the reported duration
  by up to one nanosecond. Residual waits apply only to the recorded
  execution. Size limits discard graph evidence as a unit.
  Missing graph details (`incomplete_parent_graph`) and contradictory
  intervals or replay (`inconsistent_parent_graph`) retain the independent
  step timing and available shape. Neither supplies local prices or bounds.
  Legacy summaries without kernel intervals retain their timing and scope.
* For each physical data edge, S1 checks the producer occurrence, output
  name and dtype. A view can change the shape. An empty producer with
  rank `-1` denotes an implicit ABI operand.
  Older graphs may omit the persistent buffer catalog. Neither an implicit
  operand nor a buffer establishes a shared producer output.

For each changed source path, `s1.operator_steps` maps calls and guards to
physical rows, rank, stream and main or draft layers. It covers attention
projection and AllReduce, local shared experts, QSA quantization reuse,
QSA normalization and MRoPE, and TextGR NZ dispatch. S1 checks each
physical layer before joining a projection to its collectives. The shared
expert's installed prepare callback uses captured constants to identify
a short-input fallback. An unresolved local binding cannot inherit the
value of a global with the same name. An already fused kernel gets no
second fusion credit.

* `effects` records possible or excluded paths and outstanding assumptions.
  For matching QKV and index quantizers, `bounds` requires a new reuse
  path at this shape, model role and layer. Both `bounds` and `reference`
  require a validated physical graph showing that the two quantizers read
  the same producer occurrence and output on that die. The group tuple
  `["norm", "x"]` names the producer and the quantizer's input. It cannot
  distinguish `norm.normalized` from `norm.residual`. A legacy step with
  only groups contributes zero to `upper_bound_steps`. A call retained in both
  versions can already provide reuse. S1 matches the registered operator
  and its operands across spellings such as `op` and `op.default`, keeping
  the original guard. Starting at `forward` and module calls, S1 follows
  local helpers in each version, including nested functions and unchanged
  callers. Each `via` row binds the actual inputs and combines the guards
  along one call path. Positional inputs follow their argument slots across
  renames. A callback supplied by the caller keeps its origin through
  aliases, helper arguments and closures. A nested function sees captured
  values at the call site. Same-name definitions keep their own branch
  guards, and a saved alias still calls the definition it captured.
  The helper definition contributes no independent invocation. An uncalled
  definition, a recursive edge or an unresolved helper that could forward
  the same inputs supplies at most reference evidence. S1 never imports model
  code. S1 expands literal tuple, list
  and keyword dictionary arguments. If a retained quantizer might receive
  the same input but the match is uncertain, only `reference` applies.
  The bound shows the exposed time of
  the second quantization per rank and stream. This assumes the same
  quantization parameters, compatible consumers and full removal on the
  candidate path. It applies only to the covered baseline work. When
  dispatch is uncertain, `reference` reports baseline exposure separately.
  It contributes nothing to `upper_bound_steps` or candidate savings.
* `local_changes` requires reviewed prices for a one-for-one replacement.
  To supply these, add an optional `operator_pairs` list to the preparation
  case. Copy the physical occurrence IDs from the matching step. For example,
  this synthetic case replaces one call in a layer.

  ```json
  {
    "operator_pairs": [{
      "phase": "prefill", "lengths": [4096], "prefix": 0,
      "file": "model.py", "symbol": "Layer.forward",
      "occurrences": ["r0:s0:i0:s0.l0.o_proj"],
      "costs_us": {"old_projection": "sdk", "new_projection": 80},
      "source": "reviewed equal-work fixture", "serial": true
    }]
  }
  ```

  The two keys identify the calls in the parent and candidate. Prices
  are microseconds per occurrence. Only the baseline parent may take its
  duration from `"sdk"`. Use numeric prices for both implementations when
  comparing a promoted parent. Supply the reviewed mapping with each new
  case. It is never copied from a reused table. S1 compares argument
  bindings, literal types and defaults of caller parameters used in the
  call. When both callees resolve in the same file, S1 checks the argument
  bindings and compares defaults for omitted arguments. The `default_group`
  numbers compare these defaults only within one caller across both versions.
  S1 reads constants at the function definition, including local aliases
  and simple integer sums, differences and products. Later assignments
  do not change those defaults. A call that relies on an unresolved
  default gets `unconfirmed_replacement`. Explicit arguments override it.
  If only one callee resolves locally, S1 reports `unconfirmed_replacement`
  and skips pricing that pair. If neither resolves locally, the reviewed
  pair and explicit arguments still determine eligibility.

  Each tensor guard needs evidence from
  the corresponding physical input port. S1 counts each physical occurrence
  once and excludes conflicting prices. Set `serial` only for confirmed
  non-overlapping work. Otherwise set it to false to see separate costs.
  Sums stay within one step, role, rank and stream.
  Positive `saved_us` means less time and
  `relative_change` is candidate time divided by parent time minus one.

`s1.metric_coverage` tracks prefill and decode evidence for TTFT and TPOT
separately. A logical-only step contributes to both `steps` (local evidence)
and `missing_steps` (no whole-step cost). These counts overlap.
Step costs alone lack request order, waiting time and output
token counts. Both service estimates stay unknown. A scheduler window has
its own advice. Local changes and bounds cannot change admission, device
authorization or S4 selection.

## Optional short measurement

For `ascend-hotspot-cold-v2`, use the existing operator evaluation file and
a previously authorized MindIE Profiler reconciliation JSON from
`mindie sim reconcile`. The frozen trace URI, SKU, driver and selected operator must
identify one matched occurrence. Keep capture and calibration offline.
For repeated kernels, copy the exact `occurrence_key` from the chosen
`layer1_ops` row into the corresponding [hotspot profile](../stream_pool_operator/ascend.md)
before preparation. Missing or duplicate matches cannot authorize S3.

```sh
python -I trace/mindie_screening/prepare.py evaluation.json window.json prepared.json \
  --report reconciliation.json --short-measurement
```

Include the short measurement in the original task's real-device execution
authorization. The switch declares the requested scope. It cannot acquire a
device. S3 only runs after the existing precheck has verified the live lease,
physical mapping, SoC, AscendCL version, loaded image and mandatory outputs.
After the S2 verdict is durable, S3 uses the same lease and a separately
supervised process. It checks the driver record in
`/usr/local/Ascend/driver/version.info` and toolkit metadata beside the
mapped AscendCL library. Missing or incompatible software records skip S3.
It reloads the verified binary read-only, checks its device image and takes
three independent samples with fresh inputs and readback. Process startup,
loading, readbacks, cleanup and result publication count toward the budget.
Unverified device identity or release stops further dispatch. Ordinary S3
tool failures leave S2 intact. S2 samples never enter the median.
Comparison uses the parent's matching launch-to-sync `compute` time.
The profiler's kernel duration and the simulator's step duration have
different boundaries and remain separate.

## Inspect cost and advice

Hot switches skip both stages. Cold and warm starts use their own full-run
median including startup, warmup, measurement, quality and cleanup. Each
complete run updates the private history, including unselected candidates.
Early stops are excluded. Diagnostic
capture is excluded. With only the other start mode available, the harness
uses the measured post-ready interval. With no usable timing it skips both.
S1 and S3 share 10% after deducting the estimated preparation share. The
outer deadline still applies. Unknown or noisy results never trigger a retry.

Read `.private/mindie/<attempt_id>/s1.json` and `s3.json` under the session.
A running S1 that exhausts its budget, including during sandbox preflight,
records `deadline`. A sandbox that cannot start within an otherwise available
budget records `cpu_isolation_unavailable`.
A completed formal run can also write `reference.json`. Replay uses existing
evidence and never launches either stage. To check the effect of stopping a
campaign earlier than planned, run

```sh
python -I trace/mindie_screening/account.py SESSION_DIRECTORY
```

The report includes the S1 and S3 advice, reasons and relative changes.
Use `s1_local_comparable`, `s1_operator_steps` and `s1_metric_coverage`
to inspect local comparisons separately from `s1_comparable` for windows.
It also counts changed source files and exposes `s1_failure_side` and
`s1_replay_error` for window failures. Uncovered shapes, invalid decisions
and worker failures have separate reasons.
For a completed S3 with a matching, quality-checked operator measurement,
`s4_compute_relative_change` uses the same parent compute time as S3.
Negative changes mean less time. A missing comparison is `null`.
The report divides preparation time by actual consumers of each stage and
protocol, excluding hot and skipped attempts. It shows measured stage costs
and flags budget overruns. A stage with no consumers retains a separate
`unamortized_seconds` entry. A paired on-device comparison with screening
disabled is still needed to measure total dispatch, persistence and cleanup
overhead. Timing alone cannot certify a tenfold speed difference.
