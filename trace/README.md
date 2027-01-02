# Case Trace

Use the **Case** selector in the [Dashboard](../docs/dashboard.md) to follow a
search, open the selected attempt and inspect recorded timings. The automatic
session page, static or live `inferrsi dashboard` and offline checkout review
use the same [viewer](../src/inferrsi/apps/views/trace_dashboard.html).
The native command also includes experiment details below the viewer.

## Checkout layout

Keep runnable cases at `trace/<case_id>/` with a `case.json` beside each runner.
The reserved [`trace/evidence/`](evidence/) directory holds the original campaign
bundles, templates and public records. The Dashboard reads both from this tree.
A session's own `<session>/trace/` contains private, generated files.
The standard library owns the Python module name `trace`.

| Entry | What it describes |
|---|---|
| [qwen_image/case.json](qwen_image/case.json) | A checkout declaration. `case_id` matches the directory name. `name`, `kind`, `entrypoint` and `artifacts` describe the local files. |
| [case_trace.schema.json](case_trace.schema.json) | JSON Schema for one **exported** Case Trace. A protocol with no run has empty attempts and no measured verdict. |
| [Evidence inventory](../tools/evidence/evidence_inventory.json) | Validated references to the [immutable evidence](evidence/) with the original review rules and checksums. See [frozen archive links](#frozen-archive-links). |

Add a case by creating `trace/<case_id>/case.json` with `schema_version: 1`
and tracked relative filenames. Use `protocol`, `example`, `diagnostic` or
`exploratory` for `kind`. The [catalog](../tools/evidence/case_catalog.py)
reads tracked declarations. Importing a new result format requires an explicit
projection. Listing a file never executes the runner or authorizes raw data import.
Keep user results in a session directory outside the checkout catalog.

## Default session artifacts

A managed CLI project or benchmark session now creates its own local review.
After a successful launch, open **`<session>/trace/dashboard.html`** from the
location printed to stderr. Reload that file after the next command. The CLI
prints the path again at finalization. No server, upload or manual export is needed.

| Local file | Purpose |
|---|---|
| `command-timing.json` | Private Apps receipt of completed CLI intervals, retained independently of the view |
| `trace/dashboard.html` | Self-contained Search Path with a separate command-level Task Profile tab |
| `trace/trace.json` | Private review snapshot of the committed session, including candidate decisions, knowledge links and gaps |
| `trace/feedback.json` | Counts only, with no session name, prompts, skill IDs, machine paths, code, scores or raw logs |

Both `session start project` and `session start benchmark` use this path, as does
`benchmarks session`. A completed CLI mutation such as `diagnose`, scoped `find` or
`read`, `round`, `recover` or `final` refreshes the files from retained receipts.
Use `--strategy`, `--alternative`, `--selection-reason` and `--knowledge-ref` where
applicable to preserve the actual choices and citations. A missing field stays
unknown. A failed candidate can still have a committed decision. Preparation,
read-only status, wait, and invalid invocations do not create a review. Direct
Python calls to Harness do not trigger this CLI feature.

The writer uses a private directory, independent lock and same-directory replacement
per file. It refuses to replace unrelated files or follow a linked trace directory.
If publishing fails, the CLI warns that the local view may be stale. The command
result, stdout, session state and independent delivery are unchanged. The next
successful mutation rebuilds the view. The files are derived, never signing inputs.
Set `INFERRSI_AUTO_TRACE=0` in the CLI environment to disable refresh. Doing so
does not remove earlier snapshots or disable the normal session evidence.

Apps commits the timing receipt before rendering. With refresh off, no
`trace/` directory is needed. Open the session with
`inferrsi dashboard --input <SESSION> --output <OUTPUT_HTML>` to see the
retained intervals. Viewing a session adds no observations. If timing cannot
be saved, the CLI warns on stderr and keeps the previous receipt. If rendering
fails, the new timing is still available for manual review.

Task Profile shows the newest 256 observed commands and marks truncation.
Use the selector to inspect earlier independent clock windows. Intervals
share a timeline only when the clock is continuous. On Linux this requires
the same boot and time namespace across processes. Otherwise, continuity
is limited to the recording process. Unobserved time stays unknown. Command
timings cannot establish search cost, component latency or request latency.

A legacy `trace.json` can match the campaign name without proving which
session produced it. On the first write, Apps keeps valid legacy intervals
in a separate `unverified_legacy` section of the private receipt, in their
original order. They count toward the retention limit and expire first.
Views report how many were withheld and exclude them from measured timing.
A damaged or foreign receipt makes timing unavailable even when an old view
exists. **Search Path is independent of timing.**

## Follow a search path

![Synthetic optimization path from three queries to a combined candidate](../docs/assets/search-path-simulated.png)

```bash
mkdir -p runs
python -m tests.fixtures.search_path_demo --out runs/search-demo
python -m tools.evidence.trace_view --search-campaign runs/search-demo \
  --record 20261203T135346Z-bb5499bd8788 --output runs/search-review
```

Open `runs/search-review/index.html`. Select M1 to see the two independent
directions it combines. Follow a Skill back to Find, inspect the pruned and
untried options, or jump to an attempt in the direction-by-round matrix. The
fixture uses synthetic text and decisions. The reconstructed H3 record has
36 attempts and no knowledge receipts. The viewer does not invent its searches.

Pass `--search-campaign DIR` repeatedly to inspect selected managed sessions or
reviewed optimization-log v2 campaigns. Run this from a trusted checkout. The
exporter reads only registered captures and keeps explicit option IDs. A search hit,
a retained delivery and a declared citation are different observations. Dashed
edges show source declarations without a matching delivery and use record.
The option status describes the recorded snapshot. Round order never establishes
source ancestry. On a managed session the space is partial, with alternatives
and exclusions only where recorded. A final verdict is separate from selection.

### Analyze voluntary feedback

No file is transmitted or added to Git automatically. Keep raw sessions, HTML
and full traces private. They can contain local queries or proprietary decisions
even after field filtering. Review the small counts file before explicitly
sharing it through an approved channel. For a public run record use the separate
[review and submission process](evidence/records/README.md).

```bash
python -m tools.evidence.trace_feedback run-a/trace/feedback.json run-b/trace/feedback.json
```

Supply one current file per session. The reader rejects unexpected fields, symlinks
and repeated file identities. Identical copies saved under distinct file identities
cannot be distinguished without tracking users. The unit for delivery and citation
rates is one Find hit at a specific revision in a specific retrieval. Repeated reads
do not inflate that denominator. `adopted_hits` counts hits cited in an adopted
submission and is not a causal measure. Compare pooled citation and final-record
coverage alongside counts of unavailable captures, unresolved citations and
rejections. An absent denominator yields null. Aggregate data describes the
volunteered sample only and cannot promote a rule or authorize a performance claim.

## Try the three-round example

![Task Profile with simulated overlapping reads](../docs/assets/task-profile-simulated.png)

This example is simulated. It includes overlapping reads and one slow request.
It needs no accelerator, model, credentials or browser server. From the checkout run

```bash
mkdir -p runs
python -m tests.fixtures.task_profile_demo --out runs/simulated.json
python -m tools.evidence.trace_view --task-profile runs/simulated.json --output runs/demo
```

Open `runs/demo/index.html`, choose R2 and expand a Knowledge Read. In **请求明细**,
choose **性能 Benchmark** and sort by **最慢优先** to inspect `demo-req-055`.
The Chrome Trace download keeps concurrent reads on separate tracks.

## Inspect task time

The [local CPU example](skill_retrieval_cpu/capture_cpu.py)
calls real InferRSI components on a small synthetic retrieval task. It starts only a
loopback server and uses no model or device. Use Python 3.11+ with PyYAML installed.

```bash
mkdir -p runs
python trace/skill_retrieval_cpu/capture_cpu.py --repo . --out runs/cpu.profile.json
python -m tools.evidence.trace_view --task-profile runs/cpu.profile.json --output runs/profile
```

Open `runs/profile/index.html`. The example's `post_json_median_ms` measures the
HTTP client call. Its request spans also cover decoding and the output check.
The dashboard reports nearest-rank percentiles over the full request spans.
Repeat `--task-profile` to switch between tasks.
Each input must use one monotonic origin and one source class. Author a new flat JSON
object for each task. Never fill a missing timestamp with elapsed time from another clock.

| Field | Contract |
|---|---|
| Task | `task_id`, `label`, `source` (measured or simulated), positive `duration_ms`, `spans` |
| Each span | Unique `id`, `parent` (ID or null), string `round`, `group`, `component`, `label`, `kind`, `start_ms`, `end_ms` |
| Groups | Harness, Knowledge, Agent, Experiment, Other |
| Kinds | startup, warmup, quality, performance, request, shutdown, other |
| Optional | `api`, `lane`, `attribution`, `request_id`, `arm`, `transport_ms`. Use only reviewed labels and identifiers. |

A span must fit its parent and round. Calls count individually. Each lane reports the
union of its intervals and the union of the portions when it had no active children.
Different lanes can overlap. The stage view attributes nested work to its outer
experiment. The component view attributes work to the active leaf. Concurrent branches
and uncovered wall time have separate buckets. Request percentiles use nearest rank,
grouped by their ancestor stage. Export Chrome Trace from the selected task to inspect
individual intervals. All timing inputs are diagnostic and excluded from learning.

The [time projection](../src/inferrsi/apps/views/task_profile.py) reads reviewed inputs only.
It does not instrument arbitrary production runs or reconstruct timings from historical
point markers. Profiles up to 4 MiB, 5,000 spans and 128 rounds are supported.
Run `python -m pytest tests/repository/test_task_profile.py` for timing edge cases.

## Build a local review

From a trusted checkout run the following offline commands. The second creates a **new**
output directory. Each input is optional. Omitted datasets are never inferred from names.
The inventory and all declared cases remain visible with no selected runs.

```bash
python tools/evidence/validate_evidence.py
python -m tools.evidence.trace_view --output runs/trace-review \
  --record 20261203T135346Z-bb5499bd8788 \
  --vats qwen-vats-gvo-910b1-20261124
```

Open `runs/trace-review/index.html`. It embeds the same data as `trace.json`, works
offline and never sends session data. The Git revision identifies
the source checkout base. Counts use tracked paths. The tool does not download external
archives, execute a validator from a bundle or change any recorded verdict.

- `--record` selects a [reconstructed v1 record](evidence/records/README.md).
  The [record loader](../tools/evidence/optimization_records.py) verifies its bytes,
  log and attempt alignment before projection. Native deliveries use their own schema.
- `--vats` selects a registered VATS diagnostic with a pinned trial index and summary.
  It retains repetitions of the same source and separates root, training and online costs.
- `--qwen-http DIR` validates a [1024×1024 HTTP baseline](qwen_image_http/README.md).
  Its optional `--qwen-http-profile FILE` must match the task and receipt.
  With no override, the catalog includes the reviewed 910B2 snapshot.
- `--qwen-result <file>` selects one private A2 `result.json`. The exporter reads only
  that file, ignores paths to raw media and logs, and reports any broken chain or missing
  independent comparison. Completed quality failures retain their reported counts. A summary cannot certify original receipts.
  Review source digests and timings before sharing any output.

## Read a trace

The JSON envelope is `trace_review` v2. Select a member of `cases[]` by its
unique `case_id`. Each member follows [Case Trace v1](case_trace.schema.json).
`sources` describes available checkout files. The session-only `history` stores
the validated CLI clock window for the next refresh. The publisher's ownership
marker is independent of the review schema version.

| Within a case | Contract |
|---|---|
| `source`, `root`, `verification`, `verdict` | Source format, optional record root and independent verification status. A reported result alone cannot certify an evaluation. |
| `attempts[]`, `controls[]` | Same row shape. `attempt_id` identifies an occurrence across both lists, including repeats. `round` and `candidate_id` can repeat. |
| Decision | `phase`, `status`, `decision`, `verdict`, `performance_verdict` and `quality_verdict` are separate. `hypothesis`, `rationale`, `option_ids`, `knowledge_refs`, `reason` and `next_step` preserve the recorded choices. |
| `metrics[]` | Each attempt or control carries measurements with `name`, `value`, `unit`, `ref` and `extensions`. The absence of a measurement never implies zero. |
| `coverage` | Reports the search state, timing source and attempt, control and measured-attempt counts. |
| `search_path`, `profile`, `feedback` | Independent, nullable projections. A standalone `--task-profile` receives its own case ID. No search or timing association is inferred from argument order. |
| `extensions` | Source-only fields such as H3 `ordinal` and `log_ref`, VATS costs and digests, A2 `reported_final` or exploratory Inkling labels. |

For H3, use `round` for the original campaign round and `extensions.ordinal`
for the recorded attempt order. The control record's `extensions.execution_metrics`
and the result table can describe the same measurement. Preserve both sources
without counting them twice. JSON pointers are zero-based. JSONL references use
one-based line numbers. The search graph links to a single attempt only when an
explicit occurrence or a unique round and candidate pair resolves it.

To migrate a v1 offline view, run the exporter again against its original inputs.
Read `case.search_path` and `case.profile` instead of indexing separate top-level
arrays. Managed sessions refresh on the next committed CLI operation and reuse
valid timing history only. Existing self-contained offline pages remain readable.

[Indexer evolution](../docs/guides/indexer-evolution.md) uses separately designated
development sessions. The Indexer packer omits review exports even if a caller labels
them as development summaries. Historical records, caller statements and held-out
data do not supply automatic training rewards. Use the [claim rules](../docs/contributing.md#evidence-and-claims)
for any performance claim.

## Frozen archive links

Some frozen READMEs use relative links from the old checkout
layout. Follow the second column for the current document or tool. For an
exact replay use the revision recorded in the bundle.

| Preserved source | Current destination |
|---|---|
| [Drama3 Ascend](evidence/drama3-ascend-20261023/README.md) | [910B1 field notes](../docs/field-notes/drama3-ascend-910b1.md) |
| [KV reclamation](evidence/kv-reclamation-20261030/README.md) | [Qualification guide](../docs/kv-reclamation-qualification.md) |
| [Qwen VATS](evidence/qwen-vats-gvo-910b1-20261124/README.md) | [Measuring GVO](../docs/guides/speculative-search.md#measuring-the-contribution-of-gvo) |
| [Qwen VATS validator](evidence/qwen-vats-gvo-910b1-20261124/validator/README.md) | [Measuring GVO](../docs/guides/speculative-search.md#measuring-the-contribution-of-gvo) |
| [Realtime Venus](evidence/realtime-venus-day0/README.md) | [Deployment notes](../docs/realtime-venus-vllm-omni.md) |
| [Realtime Venus validator](evidence/realtime-venus-day0/validator/README.md) | [Lifecycle probe](../tools/experiments/realtime_venus_lifecycle.py) |

## Examples by purpose

| Purpose | Entry |
|---|---|
| Qwen HTTP baseline | [Measured 910B2 Case Trace and receipt replay](qwen_image_http/README.md) |
| Qwen A2 protocol | [Ascend A2 journey](../docs/e2e-qwen-image-codex.md) and [runner](qwen_image/test_user_journey.py) |
| CPU timing | [Skill retrieval](skill_retrieval_cpu/capture_cpu.py) |
| Qwen B300 HTTP campaign | [Runner](qwen_image_b300/qwen21_turbo_b300.py), [image gate](qwen_image_b300/qwen21_turbo_quality.py), [legacy adapter](qwen_image_b300/qwen21_turbo_validation_adapter.py). New campaigns need fresh frozen helpers. |
| Multi-session protocol | [MiniMax-H3 nightly](minimax_h3_nightly/README.md) |
| Local integration | [External service](external_service_cpu/README.md), [stream pool](stream_pool_cpu/README.md), [Ascend build](vllm_ascend_native_build/README.md) |
| Knowledge retrieval | [Delegated Indexer](delegated_indexer/README.md), [session assistance](session_assist/README.md) |
| Exploratory MLX observations | [Inkling](inkling2_mini_mlx/README.md). Historical keep labels are superseded. |
| Exploratory 4×L20X Hy4-Flash-FP8 traces | [Arm C · InferRSI + Codex](hy4_flash_fp8_l20x_inferrsi_codex/README.md), [Arm D · InferRSI + Gemini 4 Neon](hy4_flash_fp8_l20x_inferrsi_gemini4_neon/README.md). Review-only snapshots. |

The former `e2e/qwen_image` and `examples` entries now live here. No forwarding
packages or duplicate inventories are installed. Use historical commands at their
recorded revision. Run the offline checks with
`python -m pytest tests/repository/test_case_*.py tests/repository/test_trace_*.py tests/repository/test_evidence_inventory.py`.
