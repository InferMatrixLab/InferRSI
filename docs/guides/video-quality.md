# Fixed-target video quality for lossy optimizations

An Agent can change any declared project inputs. The fixed-target quality
protocol judges complete generated outputs against an immutable baseline using
relative VBench aggregate loss. It supplies a quality command to the existing
project session; that session still owns candidate snapshots, performance,
budgets, process supervision, selection and independent final execution.

This first implementation measures the **entire selected target**. It does not
enable confidence-sequence stopping, claim statistical confidence or spend a
statistical risk budget. It adds no local operator-distance gate. The existing
paired performance decision, when selected, is separate from video quality.

## Prepare the task inputs

Use a prepared classic VBench checkout and its compatible scoring environment.
The adapter calls the upstream `compute_<dimension>` functions in one scoring
process, once per dimension, over the complete selected metadata. It preserves
metadata annotations and upstream reducers, including frame-count weighting.
It reads the checkout's `scripts/constant.py` normalization and group weights
without executing that file. It neither clamps scores nor zero-fills missing
dimensions. The inspected source interface is
[classic VBench](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490),
particularly [dimension loading](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/utils.py),
[reducers](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/subject_consistency.py)
and [final scoring](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/scripts/cal_final_score.py).
VBench 2.0 and distributed scorer layouts are outside this adapter's scope.

Provide an adapter directory with these trusted, task-specific scripts:

- `measure.py <candidate_directory> <result_path>` measures a complete request
  under the approved performance protocol and writes its numeric metric. The
  example below calls it positionally; callers may supply a different argv.
- `generate.py --candidate <directory> --request <json> --result <json>` loads
  the frozen candidate and writes one complete video at the request's `output`.
  It must honor `prompt`, the actual integer `seed`, and `generation`, including
  the declared batch layout. It writes a JSON execution result and exits zero
  only on completion. Runtime dependencies belong in the declared project
  inputs or the qualified task environment.

The managed generator/scorer working directory is the frozen protocol directory.
Keep outputs at the supplied paths and temporary/model-cache writes outside that
directory; a write to protocol resources invalidates the evaluation. A manual
`run --side baseline` requires candidate and baseline source digests to match.

The request list, source metadata, adapter directory, upstream scorer resources
and normalization are copied and hashed. Source and executable-resource identities
include POSIX execute bits as well as content hashes. Sealing's write-bit changes
do not alter that execution identity. The complete worker/resource identity is
also part of the frozen protocol, so an executable-bit or scorer change cannot
reuse the previous baseline cache. The profile must contain exactly:

```json
{
  "generation": {"model": "<model-id>", "steps": "<task-value>", "layout": "batch1"},
  "media_contract": {"width": 512, "height": 512, "frames": 81, "fps": "16/1"},
  "provenance": {"model_revision": "<revision>", "scorer_environment": "<environment-id>"},
  "device": "cuda",
  "worker_timeout_seconds": 3600,
  "assets": ["<absolute-model-weight-path>"],
  "scorer_cache": "<absolute-prepared-vbench-cache-directory>"
}
```

These media/timeout values illustrate a task profile, not repository acceptance
defaults. List external generator weights and configuration files in `assets`;
their byte digests are checked before and after evaluation, including cache reuse.
The generator remains responsible for loading those declared inputs.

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

`prepare` runs a managed CPU qualification probe using `--scorer-python` (default:
the current interpreter). The probe imports all scoring dimensions without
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
  --seed-count <s> --first-seed <first-seed> --max-loss-pct <loss-percent>
```

`seed_count` defaults to one; actual seeds are the consecutive integers starting
at `first_seed` (default zero). Selection shuffles sorted, case-sensitive unique
prompts using the explicit selection seed, then freezes the actual list.
All metadata entries for a selected prompt are retained. The target must cover
all 16 dimensions; too small a selection is rejected rather than silently
changing the scoring definition. Increase x if necessary. There are x × s
generation requests; one video may serve several applicable dimensions.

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
--comparison abba
--quality-order after_performance
--measure-command '"{python}" "{protocol}/adapter/measure.py" "{candidate}" "{result}"'
--quality-command '<quality_command printed by prepare>'
--quality-key quality_passed
--quality-benchmark vbench-fixed-target-v1
```

Project commands expand `{session}`, `{attempt_dir}`, `{side}` and
`{evaluation_phase}` as well as the existing source/protocol/result tokens.
This applies to measurement and quality argv alike; these spellings are reserved
for substitution, including when they occur inside a longer argument.

The quality admission field is Boolean (`unit: boolean`); its supporting
`relative_loss_pct` is reported in percent. The frozen quality command decides
that Boolean from the explicitly chosen loss tolerance. The existing intake's
Boolean bound must not reinterpret the percentage as an absolute quality score.
No task-independent loss tolerance or statistical risk default is installed.

After necessary existing prechecks, AB/BA performance measurements run first.
FAIL or INCONCLUSIVE performance skips **both** quality commands and records
`quality_status: not_performed`, `quality_passed: null`. A successful performance
check runs baseline quality, then candidate quality. Default project ordering
remains available through `before_performance`. The new ordering currently
requires one-shot AB/BA; it is rejected for sequential/managed-service sessions.

The baseline is generated/scored completely on its first quality invocation,
then reused under its source and full protocol identity. To populate it before
search, call `video-quality run` on the retained baseline snapshot with
`--side baseline`, the same session cache, protocol and Python environment.
The generator/scorer layout must match the frozen profile. No baseline cache is
reused from a different target, seed list, scoring definition or asset digest.

The shared cache uses a nonblocking lock for evaluation. A concurrent invocation
using that cache returns INCONCLUSIVE without launching quality workers, rather
than waiting in a queue. Finish baseline pre-population before starting search.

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

For positive baseline aggregate B and candidate aggregate C:

```text
relative_loss_pct = 100 * (B - C) / B
PASS iff relative_loss_pct <= frozen max_loss_pct
```

An improvement can have negative loss. Exact equality satisfies the gate.
Zero/nonpositive baseline, missing videos/dimensions, mismatched identities,
failed execution, unknown cleanup or changed evidence give INCONCLUSIVE.
Complete valid evidence exceeding tolerance gives FAIL. Overall optimization
acceptance still needs the session's performance and other frozen requirements.
This aggregate protocol does not certify extra per-example semantic/safety
requirements; tasks needing those must retain their additional frozen checks.

`execution/quality-candidate/result.json` records the custom scope, target hash,
planned/completed counts, dimension/group/total scores, relative loss, identities,
`assessment_basis: full_target_measurement` and unused statistical risk. Raw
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
protocol behavior, not perceptual quality, scoring equivalence on real video,
hardware speedups, or statistical early-stopping validity.
