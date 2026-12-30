# Fixed-target video quality for lossy optimizations

An Agent can change any declared project inputs. The fixed-target quality
protocol judges complete generated outputs against an immutable baseline using
relative VBench aggregate loss. It supplies a quality command to the existing
project session; that session still owns candidate snapshots, performance,
budgets, process supervision, selection and independent final execution.

New CLI preparations default to `--quality-mode gates` with `--require-vbench final`.
Search can skip VBench on a pixel match. An independent final must pass
VBench on the frozen target to succeed. This path uses no confidence
sequence, risk allocation or statistical early acceptance. It judges the frozen
selected target; it does not claim a confidence level about unselected prompts.
The existing project session still owns real performance measurements and the
candidate retention rule. A direct `video-quality run` judges quality only.

By default the gates run in this order:

1. Measure the candidate against its comparison reference. In the default sequential
   project session this is the currently retained parent, before the attempt.
   A candidate without the required positive gain skips quality; a failed attempt
   leaves the parent unchanged. The final campaign target is checked separately.
2. Check every generated output for defects. NaN/Inf, shape/dtype mismatch,
   whole-black output, excessive relative blur or appearance drift give FAIL.
   These checks take precedence over pixel acceptance.
3. During search, if **every frame of every selected request** meets both the
   minimum PSNR and minimum SSIM, the candidate can pass the quality screen
   without scoring either side.
   Higher PSNR/SSIM mean smaller differences. One similar prefix cannot accept
   the whole target. A defect can stop future candidate generation immediately.
4. For an independent final or a search candidate that misses the pixel
   thresholds, score both sides over the complete selected target. Reuse the
   videos generated for that attempt and any verified baseline score. Accept
   quality when relative aggregate loss is at most the frozen budget
   (`--max-loss-pct`).

The task must supply the VBench loss budget and, for gates mode, the minimum
PSNR, SSIM and sharpness ratio and the maximum appearance distance. Preparation
freezes these five values before search. For a task with a 1% relative loss
budget, pass `--max-loss-pct 1`. No task-independent tolerance is assumed.
Blur uses each frame's Laplacian-variance ratio to its baseline frame; a flat
baseline cannot establish relative blur. Appearance drift uses the maximum
normalized RGB Wasserstein distance across channels in a fixed 2×2 spatial grid.
This is a palette/layout proxy, **not a complete semantic style detector**.
VBench fallback assesses its applicable appearance/temporal-style dimensions.
Pixel passing is a task-authorized similarity rule, not proof of perceptual equivalence.

For new gates protocols, `video-quality prepare` records the scoring policy
in `quality.json` for both execution and offline replay. The table applies
after performance and defect checks succeed.

| Scoring policy | Search with a pixel match | Independent final with a pixel match |
|---|---|---|
| Omitted or `--require-vbench final` | Skip scoring | Score the complete target |
| `--require-vbench always` | Score the complete target | Score the complete target |

Pixel similarity can miss [temporal flicker](../reviews/issue1032-video-gate-agreement.md#a-pixel-pass-can-miss-temporal-flicker).
If the required score is missing or invalid, offline assessment returns
`INCONCLUSIVE`. A pixel receipt cannot substitute for that score.
A scored candidate reports `pixel_shortcut_eligible` when the comparison
completes. A true value means every screen would have passed without scoring.
The complete score determines the quality verdict in that case.

Budget for scoring both sides at final when search skipped all scoring.
Subsequent comparisons can reuse the verified baseline score.

In gates mode, `run --full-target` bypasses the pixel shortcut. Hard defects
can still stop generation. A study of rejected candidates needs an independent
complete scoring run for each such candidate.

## Migrating previous prepare commands

Preparing a new protocol is a **breaking CLI change**. The earlier
`prepare … --max-loss-pct <percent>` command, with or without `--risk-pct`,
now stops before qualification and prints migration instructions. A top-level
`device` alone cannot establish where generation ran, and the previous profile
does not supply complete validation budgets.

To keep full scoring with one generator invocation per request, append
`--quality-mode full --generation-mode per_request` to the previous command.
Keep `--risk-pct` only for an explicitly authorized sequential run. Gates mode
rejects this flag. For both full and sequential preparation:

1. Set `generation.device` to the actual inference device and supply the
   [validation budget](#preflight-complete-budgets-and-execution-recovery).
2. Return `inference_device` with the request identity in each generator result.
3. Prepare a fresh output directory and baseline. A per-request adapter needs
   no generation-session marker.

Evaluator source files are part of the frozen protocol identity. Replay old
recordings with the evaluator revision that produced them. Historical gates
plans without `require_vbench` allowed pixel acceptance in both phases.
To use the new evaluator, prepare a fresh protocol and baseline. Full and
sequential scoring keep their existing behavior.

## One generator initialization per source

New CLI preparations default to `--generation-mode per_side`. Baseline and
candidate code stay isolated: each source opens one model context, generates its
selected requests in order, and closes before VBench scoring. The immutable
baseline can subsequently be reused from its verified cache. This is one cold
start per source, not one shared model across different candidate revisions.

In gates mode each output is screened before the next request is generated.
The first hard defect stops remaining generation; pixel acceptance still needs
every selected request. VBench fallback reuses these exact outputs and never
reopens the generator. The complete generator lifetime is one Harness trial;
screens have their own real trial receipts. Per-request output records bind to
that shared receipt, without fabricated per-request process/cleanup receipts.
Timeout, missing results or unconfirmed cleanup cannot establish acceptance.

The adapter supplies `generation-session.json`:

```json
{"schema_version": 1, "lifecycle": "per_side"}
```

Its `generate.py` uses the Apps entry below. `load_declared_model` and
`encode_if_valid` are task-owned functions, illustrated here rather than supplied
by InferRSI:

```python
from contextlib import contextmanager
from inferrsi.apps.workflows.video_quality import generation_main
from inferrsi.benchmark.validators.video_rules import observe_output

@contextmanager
def open_generator(candidate):
    model = load_declared_model(candidate)
    try:
        def generate(request):
            # Reset request-local state and honor the exact frozen seed/settings.
            frames = model.generate(request)
            observation = observe_output(frames)  # Before encoding or dtype casts.
            encode_if_valid(frames, request["output"])
            return {"identity": request["identity"], "output_observation": observation,
                    "inference_device": str(model.device)}
        yield generate
    finally:
        model.close()

if __name__ == "__main__":
    raise SystemExit(generation_main(open_generator))
```

The callback returns each raw-output observation and writes its video to the
supplied output path. It must reset random generators and request-local caches
so reuse preserves the declared model/output contract. Model reuse does not
relax quality gates. The enclosing Harness trial owns descendant cleanup even
when a timeout prevents normal context teardown.

Missing lifecycle declarations fail during per-side preparation. Protocols
without `generation_mode` use one invocation per request. Programmatic callers
that omit the mode fields retain the full, per-request mode selection. New
preparations still require the device contract described above.

## Preflight, complete budgets and execution recovery

New CLI protocols require `validation_budget` in the profile. Programmatic
preparation enables the same contract with `project_runtime_contract=True` or an
explicit profile budget; older frozen protocols retain their existing behavior.
The values are task-specific wall-time bounds, not inference metrics or acceptance
thresholds. Measure/calibrate them before freezing. `measurement_seconds` covers
one complete measure invocation, including its startup/warmup/encoding/cleanup.
The generation, screening, VBench, context and cleanup bounds cover the **entire
quality invocation**, including both sides when an uncached baseline is possible,
all selected videos/frames and the fallback path. Include scoring model loads and
before/after context checks; do not supply a per-video/per-dimension timeout as
the whole-task bound. Harness sums these five bounds in the listed order, using
exact integer addition for whole-second integer inputs and `math.fsum` otherwise.
The frozen estimate may equal `worker_timeout_seconds`. Any smaller timeout is
rejected without a tolerance.

`prepare` emits `project-runtime.json` and the matching `quality_command`. Use
that returned command unchanged when starting the project session. Harness loads
the contract, prepends a managed scoring preflight before performance, and retains
its actual subprocess/context receipts. This exercises the scoring interpreter
and environment used by quality without generating video or accepting its quality.
An initial context mismatch stops before the first formal baseline measurement.
The normal hard-defect/pixel/VBench gates remain after performance.

Before a new session starts, Harness checks that the complete evaluation fits its
timeout, that final reserve covers the independent final, and that the total
budget covers the initial sequential baseline (when used), planned search and
final reserve. `up_to` needs capacity for at least one complete search attempt;
`exact` counts every requested round. Warmups/repetitions, AB/BA's two sides,
reference-check timeouts and configured pre-check bounds are included. Runtime
admission checks remaining time again before allocating an attempt. The steps
share their parent's absolute deadline; inner quality processes cannot restart
the timeout clock or exceed a smaller parent bound. The cleanup budget reserves
three successive windows for nested screen cleanup, generator cleanup and
controller finalization. Computation stops before these windows. Insufficient budgets block
before expensive work and require a new approved plan. Infrastructure timeouts
remain INCONCLUSIVE and cannot become a quality FAIL or acceptance PASS.

Preflight must leave positive working time after two of the three cleanup
windows. Set `preflight_seconds` strictly above two thirds of `cleanup_seconds`
and allow for preparation and the probe. An invalid split is rejected before
creating the output directory. Correct the profile and retry the same path.

The preflight bound also limits protocol preparation's managed qualification.
Freezing sources and assets consumes that bound. Session budgets begin
at session initialization; preparation/calibration time is reported separately
and must also fit the operator's overall task deadline.

New protocols freeze a host-shared execution-state directory, defaulting to the
user's InferRSI cache; set `INFERRSI_QUALITY_STATE_DIR` **before preparation** when
controllers need an explicitly shared location. Changing output/cache/temp
directories does not create a second execution identity. A second invocation
returns the original job/result reference without launching another scorer.
The state path is frozen; a later conflicting override is rejected. This
coordination applies to cooperating new-protocol CLI executions on the shared
state filesystem, not to unrelated hosts or historical private runner scripts.

```bash
inferrsi video-quality status --protocol <frozen-quality-protocol>
inferrsi video-quality recover --protocol <frozen-quality-protocol>
```

Status is read-only and launches no device work. Recovery starts no scoring: it
checks the original retained Harness launch domains and only clears an interrupted
claim when every known domain is confirmed empty. A pre-spawn inventory retains
every expected launch path independently of the work directories. Missing
inventory or launch evidence blocks recovery. Failed baseline caches move to
a retained `.interrupted/<job-id>/` archive before a fresh baseline attempt.
Recovery can resume if interrupted during this archive operation. A live/unobservable process or
unconfirmed launch intent stays blocked. Investigate the original job, then use
the existing Harness cleanup/recovery path; do not start `score.py` or another
output directory to fill a missing result. A completed serial independent final
still gets fresh candidate work and a new execution ID; this coordination never
substitutes search-candidate scores for independent-final evidence.

## Prepare the task inputs

Use a prepared classic VBench checkout and its compatible scoring environment.
In full-target mode the adapter calls the upstream `compute_<dimension>` functions
in one scoring process, once per dimension, over the complete selected metadata. It preserves
metadata annotations and upstream reducers, including frame-count weighting.
It reads the checkout's `scripts/constant.py` normalization and group weights
without executing that file. It neither clamps scores nor zero-fills missing
dimensions. The inspected source interface is
[classic VBench](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490),
particularly [dimension loading](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/utils.py),
[reducers](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/subject_consistency.py)
and [final scoring](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/scripts/cal_final_score.py).
VBench 2.0 and distributed scorer layouts are outside this adapter's scope.

Provide an adapter directory with these trusted, task-specific scripts
(the single-request form below applies to explicit legacy mode):

- `measure.py <candidate_directory> <result_path>` measures a complete request
  under the approved performance protocol and writes its numeric metric. The
  example below calls it positionally; callers may supply a different argv.
- `generate.py --candidate <directory> --request <json> --result <json>` loads
  the frozen candidate and writes one complete video at the request's `output`.
  It must honor `prompt`, the actual integer `seed`, and `generation`, including
  the declared batch layout. It writes a JSON execution result and exits zero
  only on completion. Runtime dependencies belong in the declared project
  inputs or the qualified task environment.

Every generator result must return the request's `identity` unchanged.
Before scoring and during offline replay, the evaluator compares it with the
expected protocol, source, phase and attempt for that baseline or candidate.
Missing or mismatched identities invalidate the evidence even when the device
and file digests match.

In gates mode, the result must also include
`output_observation = observe_output(actual_rgb_frames)`, using
`inferrsi.benchmark.validators.video_rules.observe_output` **before** any encoding
or cast that could hide NaNs or change dtype. Supply a CPU NumPy array with layout
`[frames, height, width, 3]`; convert a device tensor without changing its dtype.
Freeze the expected output dtype with `--output-dtype`; this is the generator's
RGB output contract, not its internal computation dtype. For a detected output
contract defect, retain the observation and finish the adapter result even if
there is no encodable video. A failed worker or missing observation gives
INCONCLUSIVE, never acceptance. The trusted frozen adapter owns this observation.
Encoded video alone cannot establish absence of pre-encoding NaNs.

The scoring environment needs the `image` extra (NumPy and scikit-image), ffmpeg
and ffprobe for RGB PSNR/SSIM screening. Every frame is decoded without resizing
or rotation. Screen worker results, pre-encoding observations, media hashes and
supervised execution receipts are retained for offline reassessment.

The managed generator/scorer working directory is the frozen protocol directory.
Keep outputs at the supplied paths and temporary/model-cache writes outside that
directory; a write to protocol resources invalidates the evaluation. A manual
`run --side baseline` requires candidate and baseline source digests to match.

The request list, source metadata, adapter directory, upstream scorer resources
and normalization are copied and hashed. Source and executable-resource identities
include POSIX execute bits as well as content hashes. Sealing's write-bit changes
do not alter that execution identity. The complete worker/resource identity is
also part of the frozen protocol, so an executable-bit or scorer change cannot
reuse the previous baseline cache. A new profile requires `generation.device` and
contains:

```json
{
  "generation": {"model": "<model-id>", "steps": "<task-value>", "layout": "batch1",
                 "device": "npu:0"},
  "media_contract": {"width": 512, "height": 512, "frames": 81, "fps": "16/1"},
  "provenance": {"model_revision": "<revision>", "scorer_environment": "<environment-id>"},
  "worker_timeout_seconds": 3600,
  "validation_budget": {
    "measurement_seconds": 120,
    "preflight_seconds": 120,
    "generation_seconds": 1200,
    "screening_seconds": 300,
    "vbench_seconds": 1200,
    "context_seconds": 600,
    "cleanup_seconds": 60
  },
  "assets": ["<absolute-model-weight-path>"],
  "scorer_cache": "<absolute-prepared-vbench-cache-directory>"
}
```

These media/timeout/budget values illustrate a task profile, not repository acceptance
defaults. List external generator weights and configuration files in `assets`;
their byte digests are checked before and after evaluation, including cache reuse.
The generator remains responsible for loading those declared inputs.

VBench uses the frozen inference device from `generation.device`: `cpu`,
`cuda[:index]` or `npu[:index]`. Omitted indices mean logical device zero within
the inherited device visibility environment; a multi-device generator declares
the logical device used for single-process scoring. The optional legacy top-level
`device` must be `inference` or match `generation.device`; a CPU override for an
accelerator generator is rejected. The adapter must honor the declared device
and return `inference_device` in **each** generation result, including the shared
`generation_main` path. This is the adapter's runtime device report, checked
against the frozen device during generation and offline evidence inspection.
Sequential scoring checks every generation result before scoring its batch,
including batches that can trigger an early decision. Offline replay requires
each generated `result.json` in the evidence manifest and checks its device
again. A missing or mismatched report makes the evidence inconclusive.

The scoring interpreter must have the matching PyTorch backend and scoring
dependencies. NPU workers import `torch_npu` before importing VBench, select the
requested logical device and run an allocation/execution probe. GPU/NPU absence,
invalid indices, missing bridge packages or scoring errors stop qualification or
produce incomplete evidence; there is no automatic CPU fallback. The runtime
identity records the selected device, accelerator name, PyTorch/bridge versions
and CUDA/Ascend visibility fields, so a changed scoring context cannot reuse a
CPU baseline cache. Protocols frozen before this policy keep their original
device and receipt semantics; replay them with their original evaluator.

Only dimensions covered by the frozen target are imported; full targets still
require every dimension. Upstream models and compiled extensions must support
the selected backend; this device routing does not translate CUDA-only kernels.
For new accelerator protocols, an audited adapter removes classic VBench Swin
`PatchEmbed.forward`'s hardcoded CPU convolution round trip. Projection, flattening,
transpose and normalization stay unchanged, on the model/input device. Unknown
method bodies fail preparation and require a fresh audit. The adapter is included
in evaluator identity and recorded in the actual scoring-device context; frozen
upstream files and historical results are unchanged.
Video decoding, pixel gates and some upstream preprocessing/reductions use CPU.
Backend routing alone does not establish score equivalence between CPU, GPU and
NPU. Qualify numerical behavior for the task in a new protocol before making
quality claims; historical CPU scores are not retroactively NPU results.

`scorer_cache` must be a fully prepared classic VBench cache, including DINO's
local code checkout, all scoring weights and any dependency model caches. Its
ViCLIP inputs include both the model weight and
`ViCLIP/bpe_simple_vocab_16e6.txt.gz`, which upstream resolves during import.
Missing required paths are reported before the qualification worker is launched.
The cache's
files and execute bits are frozen. The worker supplies explicit local paths to
every dimension, checks the actual imported VBench cache root, isolates HOME and
derived caches, and blocks implicit downloads/fetch subprocesses. Missing files
fail qualification; prepare dependencies and weights before freezing the protocol.
An explicitly different `VBENCH_CACHE_DIR` is rejected before cache lookup.

`prepare` runs a managed qualification probe on the declared scoring device,
using `--scorer-python` (default: the current interpreter). The probe imports the selected scoring dimensions without
generating media or loading their scoring models. It binds the actual interpreter,
import search order, standard-library/dependency file trees, ffmpeg/ffprobe
binaries and execution environment fields. Editable source roots come from the
scoring environment's PEP 610 `direct_url.json` metadata or legacy `.egg-link`
files, so their complete file identities are frozen even before the first import.
For other local import-hook layouts, repeat `--scorer-runtime-root <directory>`
to qualify additional source roots during preparation. Imported filesystem sources
outside these roots, the interpreter's paths, the trusted InferRSI package and the
frozen protocol/cache are unsupported and rejected. Late imports within a
qualified root do not expand the frozen identity; changed file contents do.
Keep session, scratch and media output directories outside editable/extra runtime
roots: those roots are hashed whole, so generated files there would change the
qualified environment. Use source-only roots for explicitly added local code.
The declared `scorer_environment` is provenance only. Scoring uses this frozen
interpreter with isolated imports and a fresh bytecode prefix, independently of
the generator's Python/PYTHONPATH. The bootstrap loads only the trusted InferRSI
package by its package path; it never adds the caller's install root/site-packages
to the scorer's module search path. Other dependencies resolve in the scorer's
own environment. Materialize directory symlinks in the scoring
environment and prepare any compiled extensions in advance.

Every online evaluation launches a fresh managed context probe **before** checking
the baseline cache. Scoring checks the context again before and after computing
the dimensions, and retains it in the raw result. Changed dependencies, decoder
binaries, cache paths, DINO code or weights require a newly prepared protocol and
baseline. Context hashing reads full file contents and can be expensive for large
environments/caches; it does not load or compare generated videos. It is an
identity check, not a qualification of device/numerical equivalence or a security
sandbox. Offline `assess` reads retained context and evidence only.

```bash
inferrsi video-quality prepare \
  --adapter <adapter-directory> --vbench-root <vbench-checkout> \
  --scorer-python <prepared-scoring-python> \
  --profile <profile.json> --output <quality-protocol-directory> \
  --prompt-count <x> --selection-seed <selection-seed> \
  --seed-count <s> --first-seed <first-seed> \
  --quality-mode gates --generation-mode per_side --output-dtype <output-dtype> \
  --max-loss-pct <percent> --min-psnr-db <db> --min-ssim <ssim> \
  --min-sharpness-ratio <ratio> --max-style-distance <distance>
```

`seed_count` defaults to one; actual seeds are the consecutive integers starting
at `first_seed` (default zero). Selection shuffles sorted, case-sensitive unique
prompts using the explicit selection seed, then freezes the actual list.
All metadata entries for a selected prompt are retained. A gates target can use
`--prompt-count 50` or another explicit size without covering all 16 dimensions.
There are x × s generation requests; one video may serve several applicable dimensions.

An uncovered dimension is `null` with status `not_in_target`, not score zero.
For the audited classic color reducer, videos with no detected eligible object
have no color score. If all are excluded, its final empty mean is recorded as
`null` / `no_eligible_videos`, with per-video counts; other dimensions continue.
Other scorer failures are not swallowed. Unsupported color source revisions
require an adapter audit before use.

VBench fallback freezes its comparison mask to the immutable baseline's available
dimensions. Both sides use that same mask, renormalizing dimension weights within
each quality/semantic group and then active group weights. An empty group is
omitted. If baseline has no scored dimension, the result is INCONCLUSIVE. If the
candidate loses a baseline-scored dimension, it is also INCONCLUSIVE; dropping
that dimension cannot improve its total. Reports list available, omitted and
comparison dimensions. This subset total is a **custom** score, not the official
complete 16-dimension total. When all dimensions are available, the original
aggregation is preserved. Legacy full mode still requires all 16 dimensions.

This is a **custom VBench-derived target**, including when x covers every
prompt. It is not an official five-slot submission, and single-seed videos are
never copied to fill five official slots. The upstream human-action scorer
derives labels from filenames, so those media retain prompt-based basenames.
Use a host/filesystem supporting the selected names and paths. Model/scorer
execution is unverified until tested in the task's prepared environment.

## Connect the existing project session

`prepare` prints the quality command and task fields. Supply these to the
ordinary `session start project` entry with the approved intake, instructions,
project includes, time/round budgets and performance criteria:

```text
--comparison reference_then_candidate
--reference-guard '<approved reference-guard JSON>'
--quality-order after_performance_pass
--min-improvement-pct 0
--measure-command '"{python}" "{protocol}/adapter/measure.py" "{candidate}" "{result}"'
--quality-command '<quality_command printed by prepare>'
--quality-key quality_passed
--quality-benchmark vbench-fixed-target-v1
```

Project commands expand `{session}`, `{attempt_dir}`, `{side}` and
`{evaluation_phase}` as well as the existing source/protocol/result tokens.
This applies to measurement and quality argv alike; these spellings are reserved
for substitution, including when they occur inside a longer argument.

A definitive quality result uses a Boolean admission field (`unit: boolean`).
For scored comparisons the frozen quality command compares `relative_loss_pct`
in percent against the chosen loss tolerance. A search pixel pass has no
measured loss. The existing intake's
Boolean bound must not reinterpret the percentage as an absolute quality score.
The frozen loss budget records `threshold_source: explicit_user`. Gates mode
claims no statistical risk.

For sequential sessions, run `session baseline` once before `diagnose` and search.
The `after_performance_pass` order returned by `video-quality prepare` runs
preflight, warmups and measurements before quality. The baseline receives a
full output check. Each candidate must improve on its retained parent before
candidate quality runs. A FAIL or INCONCLUSIVE performance verdict skips quality
and records `quality_status: not_performed`, `quality_passed: null`.
Only candidates passing performance and quality become the next parent.
The immutable initial baseline remains the video quality reference, preventing
small quality losses from silently accumulating across accepted parents.

`--min-improvement-pct` is the candidate retention threshold. Zero requires a
strictly positive measured gain; a task may explicitly choose a larger threshold.
It is independent of `protocol.target_kind` and `protocol.target_value` in the
approved intake. For example, latency 100 → 90 → 75 → 60 has a cumulative 40%
reduction, although no individual step saves 40%. A 90 → 93 regression is rejected
before quality even though it remains faster than the initial 100. Independent
final checks the retained candidate against its recorded acceptance parent and
checks the total goal against the initial baseline. Do not copy a requested
total reduction into the candidate threshold.

Use `after_performance` in a one-shot sequential project when quality must
consume every side's completed samples, even if performance misses the target.
With `--comparison abba`, both post-measurement orders compare against the
frozen baseline and skip both quality commands unless performance passes.
On a pass, baseline quality runs before candidate quality. The default remains
`before_performance`. Managed-service projects keep their own staged policy.

The gates baseline is generated and output-checked on its first invocation;
its VBench scores are computed lazily only for fallback. Media and full-score
completion manifests are separate, so adding scores does not rewrite a previously
retained media completion. It is reused under its source and protocol identity.
To populate it before
search, call `video-quality run` on the retained baseline snapshot with
`--side baseline`, the same session cache, protocol and Python environment.
The generator/scorer layout must match the frozen profile. No baseline cache is
reused from a different target, seed list, scoring definition or asset digest.

The shared cache uses a nonblocking lock for evaluation. If another protocol
holds that lock, the new invocation returns INCONCLUSIVE before registering a
job or launching workers. For protocols with a validation budget, the generated
`quality.py` reports `quality_cache_busy` and exits with code 2. Retry after the
lock is released. This contention alone requires no recovery. Finish baseline
pre-population before starting search.

Candidate quality always uses its enclosing session attempt's identity and
directory. `session final` creates another attempt and executes that candidate
again. Search media, scores and PASS receipts cannot become final completion
by changing phase. Only confirmed stages of the **same** quality identity can
be recovered; a launch without a committed execution receipt refuses automatic
redispatch. Reconcile cleanup through session recovery before further execution.
An unconfirmed baseline-cache entry remains unusable in that cache namespace;
after cleanup and budget reconciliation, use a new session/cache namespace if
the baseline must be executed again. Preserve the original launch evidence.
When the enclosing session interrupts a nested worker, its cleanup protocol
still governs; this adapter introduces no independent retry loop.

## Read the decision and evidence

For the full-target path, with positive baseline aggregate B and candidate aggregate C:

```text
relative_loss_pct = 100 * (B - C) / B
PASS iff relative_loss_pct <= frozen max_loss_pct
```

An improvement can have negative loss. Exact equality satisfies the gate.
Zero/nonpositive baseline, missing required videos/comparison dimensions, mismatched identities,
failed execution, unknown cleanup or changed evidence give INCONCLUSIVE.
Complete valid evidence exceeding tolerance gives FAIL. Overall optimization
acceptance still needs the session's performance and other frozen requirements.
This aggregate protocol does not certify extra per-example semantic/safety
requirements; tasks needing those must retain their additional frozen checks.

`execution/quality-candidate/result.json` records the custom scope, target hash,
planned/completed counts, dimension/group/total scores, relative loss, identities,
the assessment basis and unused statistical risk. Gates decisions also record
the pixel/defect/VBench route. Pixel acceptance has `relative_loss_pct: null`,
`vbench_status: not_performed`; it never fabricates a VBench quality score. Raw
videos, scoring results and process receipts are retained under the attempt and
included in session evidence verification. Hard links avoid duplicating media
when available; otherwise retention copies files. Baseline cache storage and
per-attempt audit retention can still be substantial.

`observations.json` binds every raw scoring row to a frozen request ID and the
raw result digest. The original scoring file and its path strings stay unchanged
as provenance. Offline assessment checks those strings against the retained
generation requests, then checks request-ID coverage; it reads media only at the
frozen relative paths inside the supplied evidence directory. Both per-attempt
`baseline-evidence` / `candidate-evidence` copies can therefore be assessed after
relocation without access to the original execution or cache directories.

Offline reassessment starts no worker, network request or device operation:

```bash
inferrsi video-quality assess --protocol <frozen-protocol> \
  --baseline <retained-baseline-source> --candidate <retained-candidate-source> \
  --baseline-run <baseline-evidence-directory> \
  --candidate-run <candidate-evidence-directory> \
  --phase <search-or-final> --attempt <original-attempt-identity>
```

The original run records are immutable evidence. A separate offline verdict
does not reopen an attempt, dispatch missing work or alter search/final identity.
CPU tests use explicit synthetic generator/scorer fixtures; they establish
protocol behavior, not perceptual quality, scoring equivalence on real video
or hardware speedups. The separate sequential tests exercise mathematical
coverage on finite synthetic populations and actual generator dispatch counts.

## Compare video screens with independent scores

Run `python -m tools.experiments.video_gate_replay study.json` from a checkout.
This offline diagnostic compares a screen's shortcut with the aggregate on the
same target. It never changes the session verdict. A per-frame sharpness warning
can coexist with an improved aggregate, for example when the only score assigned
to that video measures temporal flickering. See the
[paired pilot and synthetic controls](../reviews/issue1032-video-gate-agreement.md).

Export **one frozen target per file**. Run the independent scorer on all selected
requests for each candidate, including pixel shortcuts and early rejections.
Collect screens past the first rejection in a separate experiment. An ordinary
early-stop receipt alone cannot supply this data. Use the original validator to
verify media, scorer, frame coverage, baseline and request identity before export.
The tool checks consistency of the supplied labels and totals. It cannot verify
the source artifacts or reconstruct a scorer from per-video averages.

This synthetic example has one request and a passing reference at the boundary.

```json
{
  "target": {
    "target_id": "example", "frames": 3, "baseline_total": 0.8, "max_loss_pct": 1,
    "requests": [{"id": "a", "dimensions": ["temporal_flickering"]}]
  },
  "candidates": [{
    "id": "trial",
    "screens": {
      "a": {"verdict": "FAIL", "reason": "output_defect",
            "defects": ["blurred_frame:1"], "black_frames": []}
    },
    "reference": {
      "target_id": "example", "candidate_id": "trial", "request_ids": ["a"],
      "comparison_dimensions": ["temporal_flickering"],
      "baseline_total": 0.8, "candidate_total": 0.792, "max_loss_pct": 1
    }
  }]
}
```

- Bind `target_id` to the baseline, ordered requests, generation settings, gates,
  scoring protocol and weights. List the **actually scored** dimensions per
  request in the baseline comparison mask. Use the same mask on both sides.
  Copy identities and unrounded totals independently from the reference run.
  An optional reference `verdict` must agree with the recomputed result.
  Use `reference: null` for unavailable or inconclusive comparisons.
- Export each pair's `verdict`, `reason` and `defects` from the screen assessment.
  Include `contract_errors` unchanged for any contract failure.
  The other two combinations are `PASS` / `pixel_similarity` and `CONTINUE` /
  `requires_vbench`, each with an empty defect list. For proxy-only rejections
  include `black_frames` from the frame measurements, in increasing zero-based
  order. Even one black frame can trigger a sharpness or appearance warning
  without triggering a whole-video black check.
- Read `first_reject` in target order and `affected` for all flagged requests.
  In the example `reject_vs_pass` calls for review. Black frames in rejected
  pairs, contract errors and unknown defects keep a hard rejection even when
  the aggregate passes. A pixel shortcut against a failing reference is
  `accept_vs_fail`. Neither disagreement establishes perceptual ground truth.
- `counts` counts candidates once. `by_route` separates the two shortcuts from
  VBench fallback and retains missing references as `INCONCLUSIVE`. A fallback
  provides no independent shortcut decision. An empty route supplies no error
  estimate. Changing the request subset can change weights as well as scores.
  Report such comparisons separately and keep overlapping subsets out of the
  independent candidate count.

## Legacy sequential protocols: validate using complete results

Explicit `--quality-mode full --generation-mode per_request` preparation can
freeze `--risk-pct <whole-session-percent>` and
`--batch-size <requests-per-batch>` (batch size defaults to 16). Risk is the
probability budget for an erroneous statistical quality decision across all
search candidates and independent final attempts in one session. It is distinct
from `--max-loss-pct`, the allowed relative loss of the original total score.
`--batch-size` applies only when `--risk-pct` enables sequential execution.
The risk budget does not quantify errors in VBench's perceptual validity or scorer behavior.

First obtain complete results under that same frozen protocol using
`video-quality run ... --full-target`. This forces full generation and the
original full scorer; it spends no statistical risk. Use a different attempt
directory from a stopped run. Then replay the retained full evidence offline:

```bash
inferrsi video-quality replay \
  --protocol <protocol> --baseline <baseline-source> --candidate <candidate-source> \
  --baseline-run <full-baseline-evidence> --candidate-run <full-candidate-evidence> \
  --phase search --attempt <original-full-attempt> \
  --repetitions <permutations> --order-seed <explicit-seed> --alpha <per-replay-risk>
```

The result includes the exact full-target loss/verdict, per-permutation stopping
counts, disagreements with the exact verdict, and failures to cover the full
loss at any inspected prefix. Replay continues checking the complete results
after the simulated stop. `simulated_requests_saved` estimates dispatch savings;
`actual_generation_saved` is zero because these videos already exist. Replaying
the same population many times tests order sensitivity; it does not establish
calibration for arbitrary models, populations or scoring errors. The input alpha
is a probability in (0,1), not a percent. No online ledger is modified.

If a confidence sequence becomes empty before any decision and before exhaustion,
replay records INCONCLUSIVE with the observed request/prefix counts and the
unstarted requests. It keeps the full verdict only as a comparison value and
retains the coverage diagnostic; `inconclusive_runs` counts these outcomes.
Only actual exhaustion uses the exact full verdict. A later diagnostic never
overwrites an earlier simulated online PASS/FAIL.

Use good, bad, near-threshold, heterogeneous and rare-degradation populations;
retain failures as well as successes. The CPU suite additionally enumerates all
permutations of small finite populations and compares simultaneous noncoverage
with the requested risk. This tests the engine against complete ground truth
before a real model is run. Real model/scorer qualification remains a subsequent
step; synthetic fixtures are not model acceptance evidence.

## Generate only the batches needed for a decision

Without `--full-target`, the opt-in protocol performs these steps:

1. Generate and score the complete immutable baseline, or verify its cache.
2. Qualify the scorer using those retained baseline videos: compare full results
   with the online scope layout and a different batch size with reversed metadata
   and video order. Compare every bounded request count, exact-only dimension
   score and the reconstructed original total. Cache the raw qualification evidence
   under the protocol, scorer context and complete baseline-media identity.
3. Spend an attempt-specific risk allocation in the session ledger and freeze a
   fresh random permutation, after the candidate source is fixed.
4. Generate the requests needed to measure every exact-only dimension completely.
   Score those dimensions once using all their original metadata and reducers.
5. Generate one complete batch from the remaining random order, score its
   applicable dimensions and update the total-loss confidence sequence.
6. PASS when the interval's upper endpoint is at most the frozen allowed loss;
   FAIL when its lower endpoint exceeds that loss. Otherwise dispatch the next
   batch. Missing/failed workers, broken evidence, unknown cleanup or an exhausted
   time budget give INCONCLUSIVE. They are never skipped and replaced by later cases.
7. If all requests are generated, bypass the final batch scorer and run the original
   complete scorer once, using its exact verdict including threshold equality.
   Earlier batch scoring remains additional work when the run reaches exhaustion.

Qualification generates no additional videos. A demonstrated count/score mismatch
stops further qualification scoring, disables statistical admission, and the candidate
uses complete generation/scoring
without a statistical risk allocation. Missing, interrupted, changed or unconfirmed
qualification evidence gives INCONCLUSIVE; it never authorizes an early PASS.
Successful qualification scores the retained corpus with both variants and can be
expensive. Later candidates/final reuse it only under the identical frozen baseline
and scorer identities. This is empirical qualification on that corpus, not proof
of batch invariance for every possible future video. Source auditing and the fixed
potential-score assumption remain explicit.
This repeated scoring of retained media is scorer-qualification evidence; it does
not count as independent A/A generation, candidate completion or final execution.

An early decision prevents dispatch of the remaining generator requests. The
receipt distinguishes generated count, statistical prefix length and requests
saved. `completed` counts observed evidence, never inferred completion. Processes
remain supervised by Harness. Batches run serially in this version, so a slow
request cannot move a later request into the statistical prefix. Batch size is
requests, not a generator's internal GPU batch layout.

The first bounded adapter supports only audited classic VBench count reducers:

| Dimension | Statistic and reason for range | Treatment |
| --- | --- | --- |
| human action | Per-video correct count is 0 or 1 | Sample the per-video mean |
| object class, multiple objects, scene | Successful frames / 16 sampled frames | Require frame_count=16 and integer successful counts; sample the per-video mean, equal to the original global ratio |
| All others, unknown sources or duplicated dimension membership | No implemented bounded-reducer certificate | Complete measurement before statistical stopping |

The adapter checks source hashes for these modules and the shared frame loader
against the audited [classic source](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490).
The exact-only set includes color (whose denominator/row inclusion depends on
detection) and learned aesthetic/imaging/style scores. Normalization Min/Max are
not mathematical bounds. Scorer outputs are never clamped. A source mismatch
falls back to complete measurement; an observed count/reducer contract violation
is INCONCLUSIVE. The mandatory request union may be large, or cover the whole
target. This implementation promises no particular savings on a real workload.

For each sampleable dimension, paired baseline-minus-candidate observations
lie in [-1,1]. Map them to [0,1] and apply a finite-population betting confidence
sequence. A null population mean m implies conditional mean
`(N*m - previous_sum)/(N - previous_count)` at the next uniform draw without
replacement. A nonnegative betting factor with conditional expectation one
forms a test martingale. The implementation uses both signs, tests at 2/alpha,
and inverts the tests to obtain an interval valid across inspection times.
It intersects intervals with deterministic finite-population bounds and previous
intervals. Exact rational factors, downward-rounded capital and outward interval
endpoints make numerical rejection conservative. The count intervals propagate
through the unchanged positive VBench normalization and group weights.

The proof requires fixed potential per-request scores invariant to batch and
completion order, uniform sampling without replacement, and the audited count
contracts. Frozen generator seeds and scorer resources identify the task;
qualification of actual device/scorer stability is still needed in the later
model pilot. Statistical total-score acceptance does not certify unobserved
videos' individual correctness, successful generation or additional hard rules.
Tasks requiring every request to satisfy such rules must obtain complete evidence
for them before overall acceptance; this quality command cannot replace that coverage.

The mathematical construction follows
[Waudby-Smith and Ramdas](https://arxiv.org/abs/2006.04347) and the finite-population
null/truncation approach in [confseq](https://github.com/gostevehoward/confseq/blob/master/src/confseq/betting.py).
This implementation uses an independently written, fixed capped bet; it does not
claim the power or optimality of confseq's other betting strategies.

## Risk, recovery and offline sequential assessment

`prepare` adds `--risk-ledger "{session}/quality-risk.json"` to the generated
quality command. For standalone sequential runs, supply this argument explicitly
and share it across all candidates and final in the same search. Keep it outside
the baseline cache namespace. Candidate allocation k spends
`alpha_total / (k*(k+1))`; the sum across arbitrarily many attempts is at most the
session risk. Divide each allocation across active sampled dimensions, and each
dimension across both test directions. Early rejection also consumes its allocation.

Harness commits durable allocation receipts under a nonblocking OS lock before
candidate dispatch. Each allocation binds an execution nonce and its permutation;
reusing an attempt in a fresh directory cannot buy another order with the same risk.
The identical identity/execution resumes with the same allocation and order.
Failures are not refunded; final uses a different identity and allocation.
A missing ledger with a remaining anchor/journal, policy changes, inconsistent
journals or unconfirmed launches fail closed. Recovery does not reshuffle, retry
unknown processes or reset risk by changing the baseline cache. Deliberately
deleting an entire session is outside this accounting mechanism's threat model.

Early completion retains the raw scorer qualification, every observed video's
generation request, raw batch
scores, scope metadata, worker receipts, random order and immutable allocation.
`video-quality assess` independently recomputes the original stopping decision
from those files, without dispatching missing work. The retained copies support
relocation. Rewriting a search receipt as final, changing the prefix or removing
an observed request invalidates the decision. The ledger remains append-only in
meaning; receipts already retained in older attempts do not change when later
candidates allocate risk.
