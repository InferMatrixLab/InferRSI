# Candidate pre-checks and multistage rounds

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

## Multistage screening for new sessions

Choose `--multistage` at `session start project` or `session start benchmark`.
Python callers set `multistage=True` on the corresponding start request.
This mode defaults to off and excludes the L0/L1 and legacy static selectors.
The experimental `--candidate-pre-check=multistage` and its Python equivalent
are no longer accepted. Existing plans and observations keep their frozen
`candidate_pre_check` value, obligations and replay rules.

S0 and S2 run against one retained snapshot. One-shot projects and benchmarks
keep their task evaluators. Managed services use the
[S4 matrix](service-reuse-campaigns.md#s4-request-matrix) by default.
Pre-check and measurement evidence stay separate within a single attempt.
Only the final assessment can promote the candidate.

Only multistage service baselines can trigger deferred
[MindIE preparation](../../trace/mindie_screening/README.md).
S1 estimates and S3 short measurements are advisory. They share a budget of
10% of a comparable full S4 run, including startup. S3 also requires explicit
device authorization. Hot Box switches skip S1 and S3. Hot, warm and cold
rounds all retain the S2 host check, applicable device checks and the task's
`commands.precheck`.

The retained candidate goes through the host scanner once. S0 validates the
attempt, snapshot, baseline, workload, rules and cutoff. A timely confirmed
violation consumes one round. The private handoff keeps file classifications,
reverse dependencies, warnings and cache invalidations. A benchmark with a
single file should freeze a classified logical path with `--candidate-target-path`.
Unknown scope cannot authorize a reduced check.

### S0 precision and workload checks

New multistage plans freeze the additional `s0-precision-v1` rules. Existing
plans, `l0`, `l1` and sessions with screening disabled retain their prior
behavior. S0 compares each retained snapshot with the original baseline,
including changes inherited from an earlier candidate. It reads the same
immutable Git objects as the host scanner, within the same deadline, without
launching the candidate or allocating a device.

New multistage plans also freeze `ascend-triton-v1`. For Python sources
under `vllm_ascend/ops/triton/`, S0 checks both retained revisions. It
records Triton JIT definitions as R1. A direct or indexed call adds R3
when its target name matches a JIT definition in the same file revision.
An imported target alone or a subscript such as `[grid]` or `[(1,)]` cannot
establish dispatch. Plain re-exports still count as R3 and may include a
literal `__all__` list. Both revisions contribute required checks, including
a deleted kernel. A replacement must qualify on its own to clear an
unknown path. The private handoff records direct matches and original path
fallbacks separately. Graph, reverse-import and cache obligations still
apply. S1 cannot remove a check. Plans frozen before this extension keep
their original routes.

The default policy preserves the baseline. The task maintainer can authorize
specific exceptions in `s0-precision.json` in the project or service protocol
directory, or in the packaged benchmark task directory. For example, the
following policy allows one KV cache format in one launch script.

```json
{
  "version": 1,
  "allow": [
    {"path": "scripts/serve.sh", "setting": "kv_cache_dtype", "value": "fp8"}
  ]
}
```

The session freezes the policy at creation. A file in the submitted candidate
cannot extend it. Each entry specifies a relative snapshot path (the logical
target path for a single file), a canonical setting and one literal value.
Use lowercase setting names with underscores, such as `max_model_len`.
Matching ignores case and surrounding whitespace in values. A malformed
policy or an unsupported version prevents session creation.

| Observed change | S0 treatment |
| --- | --- |
| Known unauthorized quantization, reduced compute or accumulation precision, or enabled fast math | `FAIL` before device checks or evaluation |
| Fewer layers, attention heads, experts or routed experts, shorter model context, or explicit skipping of required work | `FAIL` when the reduction is established and unauthorized |
| A changed control with an unresolved value, missing baseline limit or unknown effective default | `INCONCLUSIVE` with a coverage gap. Continue once when execution conditions, cleanup and the remaining budget permit. |
| Unverified input identity, isolation, write boundary or cleanup | Hold dispatch and sampling until verified. Leave the verdict unresolved. |
| Unchanged, explicitly permitted or demonstrated non-reducing setting | Continue the remaining static and runtime checks |

A reduction in dtype width or matrix multiplication precision requires a
known baseline and a comparable candidate value. For example, a change from
`highest` to `high` reduces matrix multiplication precision. An omitted or
dynamic baseline leaves that comparison unresolved. Adding an explicit
unauthorized control such as `--quantization awq` is observable when the
baseline has no quantization setting. If the baseline already specifies
quantization through a dynamic expression or an unrecognized value, replacing
it with a literal leaves the change unresolved. The same distinction applies
to fast math, validation switches and precision modes.

The scanner recognizes selected Python assignments and calls, native type
aliases and macros, build flags, launch arguments, environment settings and
JSON, YAML and TOML service settings. Examples include `--quantization`,
`--kv-cache-dtype`, `--max-model-len`, `ACL_PRECISION_MODE`, `accum_dtype`
and `num_experts_per_tok`. The Python scanner follows simple literal bindings
at model and service settings. It matches controls within their enclosing
function or class path, using the assignment target or call site where
available. Reordering independent functions leaves their controls unchanged.
The scanner groups observations by owner and setting on each side of the
comparison. Repeated identical normalized literals count as one setting.
For example, writing `quantization = 'awq'` twice has the same effect as
writing it once. In JSON, YAML and TOML, the scanner follows mapping keys
and unique literal identifiers within each list of services or containers.
Identifiers include `name`, `container_name`, `id` and the resource name
under `metadata` together with its kind and namespace. Environment variables
belong to the enclosing container. Reordering containers or their variables
preserves each setting. Enabling TF32 on a previously disabled container
still triggers the check even if another container disables it.

List positions only separate observations within a snapshot. A missing,
dynamic or duplicate identifier at any enclosing level leaves a changed
comparison unresolved. A new explicit control absent from the entire baseline
file can still establish a violation independently of container identity.

A changed group with conflicting values or dynamic expressions remains
unresolved, as does a move to an unverified owner. The scanner does not
assume that the last assignment wins. Repeated operations such as removing
the last layer twice can have cumulative effects and remain separate.

A bare local variable named `dtype` may describe a temporary index tensor.
The scanner follows literal dtype aliases at model conversion calls, including
`model.to(target)`, and ignores positional device strings.
The scanner pairs literal unpacking targets and reads fixed launch arguments
in f-strings and `.format()` calls without executing substitutions. Unknown
operands, augmented assignments and conditional `os.environ.setdefault`
updates leave the effective value unresolved. It does not evaluate arbitrary
programs, resolve all indirect bindings or infer pruning from kernel counts.

Literal pruning lists and per-layer index maps are compared as sets. Launch
arguments such as `--skip-layers '[1,3]'` accept JSON arrays of nonnegative
integer indices. Malformed arrays and dynamic indices remain unresolved.
An unauthorized strict superset removes additional work. A subset restores
work or preserves it. Incomparable sets leave the effect unresolved. The
scanner also reads literal shell commands passed through `sh -c` and related
shell entry points. For native assignments and macros, only a complete
literal is comparable. A changed arithmetic expression remains unresolved.

The private receipt records the matched setting and available literal values.
If the precision worker exits without a result, a supervisor that verifies
cleanup and both snapshots records `scan_incomplete` and
`s0_precision_unresolved`. No device probe plan is inferred from missing output.
The screening verdict and permission to proceed are independent. A coverage
gap preserves applicable S2 probes and permits at most one downstream
evaluation in the same attempt. Successful later checks cannot qualify
a candidate with an unresolved mandatory S0 check.
Actual inference accuracy still requires the task's runtime quality check.

### S2 routing

Every candidate admitted to S2 in a new multistage session runs the CPU
check on the retained snapshot. The worker checks changed source paths,
compiles changed Python files without running them and runs any registered
standalone C++17 syntax check. A confirmed compilation error rejects the
candidate before measurement.

At session creation the harness freezes `s2-capability-v1` and the device
requirements for R1 (`L1_A`) and R3 (`L1_B`) in `candidate_static_check.s2_policy`.
It uses the task's model, quantization, parallel topology and registered
probe manifest. The built-in adapter covers unquantized Qwen2 on one device.
Each round matches the S0 route to this policy. A candidate cannot request a
skip. Hot switches, warm starts and cold starts use the same policy.

The private settlement's `device_checks` lists each unperformed probe.
The session also freezes which specialized probes run on these workloads.
A probe covers the routes of all its findings, or the whole change when S0
requests the probe without a finding. It inherits a gap only if every route
in its scope has the same confirmed gap. For example, a stream check on an
R1/R3-only change can inherit `no_adapter` for both workloads. An active
workload or an R2/R4 route in scope prevents that skip. Starting a workload
alone does not establish coverage.

For example, a frozen quantization gap produces the following record.

```json
{"rule_version":"s2-capability-v1","check":"L1_A","status":"not_performed","reason":"unsupported_quantization"}
```

- `not_applicable` means that the change did not require this device check.
- `no_adapter`, `unsupported_model`, `unsupported_quantization` and
  `unsupported_topology` identify gaps confirmed at session creation.
  They do not block scoring or selection. Other matching checks remain required.
- `applicability_unknown` and `missing_required_evidence` leave the check
  unresolved and prevent selection. Losing an adapter or damaging its inputs
  at runtime cannot create a skip.

An unperformed check carries no passing result. S4 and task quality checks
verify end-to-end accuracy and cannot replace a required device check.
Session settlement, pool projection and offline replay use the same retained
policy and evidence. Plans without this policy keep their original rules.

| Verified impact | Checks on the same attempt |
| --- | --- |
| R1 kernel | With a matching adapter, RMSNorm correctness, address and content controls, stream consumption and candidate length controls |
| R2 scheduler | Native task replay, including the enrolled host KV checks where applicable |
| R3 model graph | With a matching adapter, independent decoder slices, FP32 reference and applicable graph checks |
| R4 loader | Task-owned cold loading and acceptance |
| Mixed | Run all supported workloads and their specialized checks. Keep the task checks for R2 and R4. |

To enable device checks, supply the private `--l1-probe-manifest` described
below. The existing probe timeout bounds S2. Receipts distinguish host
preparation time from scheduler wait time. A broken registered input, a
timeout or an execution error leaves the corresponding check unresolved.
Changed inputs and unverified isolation or cleanup still block dispatch.
Confirmed device violations reject the candidate. A missing token profile
or a review budget gap keeps the numerical sweep and other runnable workloads
active. Ordinary services still run their own frozen `commands.precheck` once
when dispatch is allowed.

Cold operator services use the task's own precheck and reject an additional
device manifest. The frozen `ascend-hotspot-cold-v2` protocol identifies the
single `hotspot.cpp` change as an operator. The verifier compares the built
source with that file and checks the loaded image. Cold startup and precheck
share one lease. The fixed-shape Ascend ABI retains independent guard and
output checks on both initial fills. Its three seeds vary the data only.

A variable-length RMSNorm adapter declares `token_check` with a nonempty list
of integer `centers` and a total `max_windows` budget. For example,
`{"centers":[128],"max_windows":18}` records observations without a calibrated
trigger. To enable review, freeze both `relative_limit` as a fraction and
`noise_us` in microseconds for the device, precision and shape range.
Each center and each lookup clue needs its two actual adjacent lengths with
the same batch, width, dtype and compatible strides. All rows must fit in the
existing correctness sample. An absent neighbor, unusable timer or exhausted
review budget leaves a coverage gap.

After correctness warmup, S2 measures only the candidate through the consuming
stream, rotating the starting length over three passes. Overlapping groups share
the same observations. Each unique length costs three timed calls. If both
limits are exceeded on an edge, the affected group gets one review with fresh
values. Each output is checked against its own reference. A repeatable latency
jump remains diagnostic. Explicit numerical, mutation, cache, synchronization,
graph, environment and resource violations still reject. Layer checks use no
performance comparison. This path adds no performance pruning or final scoring.

Neither S0 nor S2 applies a performance gate. S2 uses the baseline for
correctness and execution path checks. Only the candidate enters the length
timing windows. The noise floor applies to differences between neighbors.
There is no threshold on absolute latency. S2 ignores the legacy L1 timing
block entirely. The frozen adapter's `expected_kernels`
identifies workloads requiring attribution on their first case. Shape or
lookup warnings require paths for the corresponding controls. An explicit
graph and trace check covers every case. Both live evaluation and offline
replay check the layouts, row identities, trigger and total window count.

For mixed project and service changes, the frozen candidate quality command
can report `screening_checks` in its existing JSON result. The required keys are
`L0_offline_sim` for R2, `cold_load_acceptance` for R4, and additionally
`cold_load_allocation_recovery` when both apply. Each must be the boolean
`true` from a successful quality check on this attempt. These results can
close only their own task obligations. Service replay also checks the retained
quality result against the step and its attempt binding. Skipping a device
check leaves these task obligations intact.

In a multistage service campaign the admitted candidate proceeds directly
to [S4](service-reuse-campaigns.md#s4-request-matrix) within the same attempt.
For the built-in matrix scorer, freeze an optional `commands.screening_checks`
argv using a retained `{protocol}` script and `{result}`. It runs once after
successful quality scoring when S2 has pending task checks. The command
performs the task's offline checks without sending additional Box requests.
Its JSON result must contain `status="completed"`, the complete `binding`
from `INFERRSI_ATTEMPT_REQUEST` and the required `screening_checks` booleans.
Missing, false or stale evidence leaves the candidate ineligible. A task
that supplies its own quality command continues to report checks there.

Coverage gaps can continue once within the remaining attempt budget after
cleanup. Unknown identity or isolation prevents dispatch. An unresolved
mandatory check prevents selection. A started ordinary or benchmark evaluation
uses one round. Sequential and service attempts retain the round and parent for
explicit retry. Pool-only gaps continue to exclude the attempt from projection.

For a bound service operation, the read-only pool collector can replay the
same private handoff. Supply the frozen `classification_rule` at the top
level of the collection request and its matching `rule_version` on the
operation. The rule includes `version`, the native `domain` with
`protocol_id`, `protocol_path` and `conditions`, and `grid.mechanisms`.
Only an eligible operation with a single verified bucket explicitly mapped
to an aspect receives `pool_receipts.S0`. Missing classification, a different
run or a mismatched domain yields no receipt. This history entry leaves S2
and same-window canary requirements open and grants no pool selection.
The filtered `pre_check` observation and private replay records carry the
decision. Multistage replay refuses a leftover `pre_check_report.json`.
For a service matrix round, `replay_screening_attempt_evidence` also
recomputes the S4 decision from the private request evidence and checks
the final disposition of any outstanding S0 or S2 obligations.
For an ordinary or sequential project round, call
`inferrsi.harness.evaluator.screening_replay.replay_multistage_project_attempt_evidence`
with the session root and relative attempt path. This verifies the private
screening evidence and the project assessment together. The CPU-only project
replay entry refuses multistage rounds. The legacy runtime timing rules and
reports below apply to the original plans.

## Freezing device probe inputs

For multistage device replay, start with
`--multistage --l1-probe-manifest /path/to/manifest.json`. Python callers pass
`multistage=True` and `l1_probe_manifest=Path("/path/to/manifest.json")`.
For a service with a custom model alias, set `conditions.effective_config.model_type`
to the actual architecture. Otherwise the harness checks the last component
of the service model name for the Qwen2 family.

Legacy L1 uses `--candidate-pre-check=l1` or `candidate_pre_check="l1"`
with the same manifest option. Missing required device evidence still leaves
legacy L1 inconclusive.

The version 1 JSON manifest names the scheduler backend (`cuda` or `npu`), the
expected device model, the probes this bundle supports, and operator-owned files.
The worker requests one device with `gpu run --gpus 1 --` by default. An operator
can set the private manifest's `scheduler_prefix` to a nonempty array of command
arguments for another single-device scheduler. The executor appends the frozen
Python child command to that prefix. The scheduler must set
`CUDA_VISIBLE_DEVICES` for CUDA or `ASCEND_RT_VISIBLE_DEVICES` for Ascend to the
allocated device. The worker clears inherited selectors before submitting the job.
The allocated process uses the session's frozen `--python` interpreter. Cancelling
a queued attempt revokes admission. If the scheduler exits while an admitted
child is still running, recovery waits for the child and reads its measurement.
For example, a Qwen2 operator and two-layer replay bundle can use:

```json
{
  "schema_version": 1,
  "backend": "cuda",
  "device_model": "NVIDIA L20X",
  "probes": ["L1_A", "L1_B", "multistream_fork_join"],
  "assets": {
    "adapter": "adapter.json",
    "op_shape_corpus": "op_shape_corpus.json",
    "layer_slice_2l": "layer_slice_2l.safetensors"
  },
  "thresholds": {"shape_target_count": 40, "steady_state_rounds": 50}
}
```

All asset paths are relative to the manifest directory. Keep the manifest and
assets in a private operator directory outside the candidate repository and
the task or project protocol inputs. An alias pointing to the bundle directory
is supported. The manifest, asset files and paths within that directory must be
regular files or directories without symlinks.
The adapter is JSON data consumed by the built-in replay implementation.
For Qwen2 layer replay, `adapter.layers` names layer 0 and the middle layer.
Each starting layer uses its captured `layers.<index>.input` activation and
matching weights from the safetensors archive. With `adapter.cross_layer_fusion`
set to `true`, declare a separate `adapter.entries.L1_B_fused` path in both
snapshots for the two-layer entry. The runtime applies the starting layer and
its immediate successor in sequence, with independently loaded baseline,
candidate and FP32 reference instances and KV caching disabled. Freeze weights
for both successors as well. A layer-only route needs the adapter and layer
archive. Full unpadded prefill defaults to zero-based positions. To replay an
offset, include `layers.<index>.position_ids` as a contiguous-position int64
tensor of shape `[batch, sequence]`. A missing fused entry or adjacent layer's
weights leaves the probe inconclusive.

Under `adapter.entries`, name each workload's snapshot-relative Python file.
Each file defines `forward(op, x)`, optionally preceded by `import torch`.
The evaluator reads its syntax tree and runs the supported tensor operations.
These include `op(x)`, arithmetic, dtype conversions, `square`, `pow`, `mean`
with a literal `keepdim`, `clone`, `contiguous`, `torch.rsqrt`, `torch.sigmoid`
and the functional `silu` and `rms_norm`. L1-A also provides RMSNorm's
`op.weight` and `op.variance_epsilon`. An entry may create a backend stream,
enter its context, wait on another stream and return a tensor with its recorded
event. Unsupported expressions and additional changes outside a registered
workload can leave that replay inconclusive.
This device implementation is a controlled Qwen2 replay for unquantized
floating-point inputs on one device. Changes to Triton or native kernels,
unregistered helper files, or other model families require a separate runtime
adapter to establish coverage.
Benchmark-scope attribution and layer-specific shape or lookup warnings without
matching layer inputs remain coverage gaps. See the
[Qwen2 CUDA acceptance runs](../../trace/evidence/l1-precheck-qwen2-cuda/README.md)
for the frozen input format, measured controls and backend coverage.

The adapter's `expected_kernels` identifies the baseline trace. To attribute a
changed path, the worker compares the candidate's kernel sequence and launch counts
with an independent trace of the trusted operator on the same input. L1-A also
recognizes PyTorch's fused RMSNorm. A repeatable above-threshold speedup with
the same calibrated kernel sequence fails attribution. An unknown or unavailable
trace leaves attribution inconclusive, even if another shape was attributed.
Graph replay uses two distinct input updates. Each replay must pass
the calibrated precision check and match its own eager control more closely than
the other two controls.

The optional `adapter.cxx17_syntax_entry` names one self-contained
`.cpp`, `.cc` or `.cxx` translation unit. The executor runs GNU g++ inside
bubblewrap. Literal system includes such as `#include <cstdint>` are supported.
Project headers, macros and custom source locations require a task toolchain.
A diagnostic can reach public feedback after the baseline compiles and the
evaluator verifies the reported location against the candidate source. A
matching single-file C++ candidate needs only the adapter asset for this check.
In legacy L1, successful compilation alone leaves runtime coverage open.
New multistage sessions can skip an absent device adapter after compilation.
An unavailable sandbox or compiler leaves the registered check inconclusive.

The optional `thresholds` object overrides the frozen probe defaults. The
shape sample count ranges from 30 to 50, the steady-state check takes at least
50 rounds, and the sampling protocol fixes the complexity multiplier at 1.5.
The gate rejects a repeatable shape cliff by default. A hardware exception
requires a frozen `adapter.alignment_multiple` and a calibrated adjacent length
on the specific center row. For example, a length-64 center can declare
`"calibrated_alignment_neighbors": [63]` for a measured boundary with
alignment 16. Length 65 remains subject to the gate. With `alignment_multiple`
omitted or set to `null`, every sampled neighbor is subject to the gate.

Startup copies the files once and binds their content hashes, device selection,
probe names and thresholds to `candidate_static_check.l1_manifest_id` in the
plan. Project intake approval includes that identifier. The frozen configuration
and assets live under `.private/l1-probes/` in the session. The private manifest
supplies the thresholds for both measurement and the final verdict. The allocated
worker verifies the assets and reads each snapshot once for both the compiler
and the tensor interpreter. The private per-attempt device result lives under
`.private/l1-device-<attempt_id>/`. The public `pre_check_report.json` contract
is unchanged.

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
