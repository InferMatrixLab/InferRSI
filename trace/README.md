# Optimization traces

Start here to find a reproducible case, a historical result or a reviewed trace.
This is a checkout directory. Keep the Python standard library's `trace` name free.

| Entry | Owner and intended use |
|---|---|
| [Qwen A2](../workloads/qwen_image/) | [Ascend A2 journey](../docs/e2e-qwen-image-codex.md). Three separate one-round sessions, original receipts and independent cumulative retest. Run outputs stay private. |
| [Workloads](../workloads/) | Runners, protocols, integration examples and explicitly exploratory observations. No run is implied by the presence of an example. |
| [inventory.json](inventory.json) | Single validation inventory. Resolve bundle names under the original [evidence root](../evidence/). Keep historical paths, checksums, review ownership and public submission rules intact. |
| [Packaged dashboard](../src/inferrsi/apps/views/trace_dashboard.html) | The checkout exporter embeds the selected review data. Open the generated HTML. For live or native session inspection use the [existing dashboard](../docs/dashboard.md). |

## Default session artifacts

A managed CLI project or benchmark session now creates its own local review.
After a successful launch, open **`<session>/trace/dashboard.html`** from the
location printed to stderr. Reload that file after the next command. The CLI
prints the path again at finalization. No server, upload or manual export is needed.

| Local file | Purpose |
|---|---|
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

Command spans measure up to 256 observed actions on one host with a monotonic
clock. Gaps are unknown. After a timing reset, only the retained window is shown.
No component or request duration is inferred from a saved receipt. Use explicit
profiles below for finer measurements. **Search Path is independent of timing.**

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
[review and submission process](../evidence/records/README.md).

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

The trace directory is flat. Workload code lives in [workloads](../workloads/), and frozen
campaign bytes retain their original paths. The [local CPU example](../workloads/capture_cpu.py)
calls real InferRSI components on a small synthetic retrieval task. It starts only a
loopback server and uses no model or device. Use Python 3.11+ with PyYAML installed.

```bash
mkdir -p runs
python workloads/capture_cpu.py --repo . --out runs/cpu.profile.json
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
The inventory and A2 protocol remain visible with no selected runs.

```bash
python tools/evidence/validate_evidence.py
python -m tools.evidence.trace_view --output runs/trace-review \
  --record 20261203T135346Z-bb5499bd8788 \
  --vats qwen-vats-gvo-910b1-20261124
```

Open `runs/trace-review/index.html`. It embeds the same data as `trace.json`, works
offline and opens GitHub only through explicit source links. The Git revision identifies
the source checkout base. Counts use tracked paths. The tool does not download external
archives, execute a validator from a bundle or change any recorded verdict.

- `--record` selects a [reconstructed v1 record](../evidence/records/README.md).
  The [record loader](../tools/evidence/optimization_records.py) verifies its bytes,
  log and attempt alignment before projection. Native deliveries use their own schema.
- `--vats` selects a registered VATS diagnostic with a pinned trial index and summary.
  It retains repetitions of the same source and separates root, training and online costs.
- `--qwen-result <file>` selects one private A2 `result.json`. The exporter reads only
  that file, ignores paths to raw media and logs, and reports any broken chain or missing
  independent comparison. Completed quality failures retain their reported counts. A summary cannot certify original receipts.
  Review source digests and timings before sharing any output.

## Read a trace

The view has `kind=trace_review`, `schema_version=1`, and `allowed_use=review_only`.
Its `sources` list describes the catalog. Only `traces` contains selected details.
Identity is scoped by source kind, root and relative `ref` within this snapshot.
JSON pointers are zero-based. JSONL references use one-based line numbers.
Do not join on a display name, a token in a candidate ID or a source hash alone.

| Collection | Relevant fields |
|---|---|
| Each trace | `kind`, `name`, `root`, `attempts`, `controls`, `verification`, `verdict`, `split`, `eligible_for_evolver`, `exclusion_reasons` |
| Reconstructed campaign | `ordinal`, `campaign_round`, `candidate_id`, `session_alias`, `hypothesis`, `rationale`, `reason`, `next_step`, `log_ref`. The action taken, quality, performance and delivery verdict remain separate. |
| Observations | `execution_metrics` retains recorded control values. `metrics` contains result rows with explicit scenario and control bindings. Do not count these two descriptions as independent trials. Empty means no matching row in the result table. |
| VATS | `owner`, `phase`, `selection`, `candidate_sha256`, `result_sha256`, `score`, `verdict`. The trial verdict applies only to that evaluation. |
| A2 | `stage`, loop `number`, `starting_source_sha256`, `candidate_sha256`, per-loop times, optional `reported_final`. The original reported verdict stays distinct from an independently verified verdict. |

[Indexer evolution](../docs/guides/indexer-evolution.md) uses separately designated
development sessions. The Indexer packer omits review exports even if a caller labels
them as development summaries. Historical records, caller statements and held-out
data do not supply automatic training rewards. Use the [claim rules](../docs/contributing.md#evidence-and-claims)
for any performance claim.

## Examples by purpose

| Purpose | Entry |
|---|---|
| Qwen B300 HTTP campaign | [Runner](../workloads/qwen21_turbo_b300.py), [image gate](../workloads/qwen21_turbo_quality.py), [legacy adapter](../workloads/qwen21_turbo_validation_adapter.py). New campaigns need fresh frozen helpers. |
| Multi-session protocol | [MiniMax-H3 nightly](../workloads/minimax_h3_nightly/README.md) |
| Local integration | [External service](../workloads/external_service_cpu/README.md), [stream pool](../workloads/stream_pool_cpu/README.md), [Ascend build](../workloads/vllm_ascend_native_build/README.md) |
| Knowledge retrieval | [Delegated Indexer](../workloads/delegated_indexer/README.md), [session assistance](../workloads/session_assist.md) |
| Exploratory MLX observations | [Inkling](../workloads/inkling2_mini_mlx/README.md). Historical keep labels are superseded. |

The former checkout roots `e2e/` and `examples/` now share `workloads/`. No forwarding
packages or duplicate inventories are installed. Use historical commands at their
recorded revision. Run the offline checks with
`python -m pytest tests/repository/test_trace_view.py tests/repository/test_evidence_inventory.py`.
