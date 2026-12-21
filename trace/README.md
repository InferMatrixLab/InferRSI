# Optimization traces

Start here to find a reproducible case, a historical result or a reviewed trace.
This is a checkout directory. Keep the Python standard library's `trace` name free.

| Entry | Owner and intended use |
|---|---|
| [Qwen A2](../workloads/qwen_image/) | [Ascend A2 journey](../docs/e2e-qwen-image-codex.md). Three separate one-round sessions, original receipts and independent cumulative retest. Run outputs stay private. |
| [Workloads](../workloads/) | Runners, protocols, integration examples and explicitly exploratory observations. No run is implied by the presence of an example. |
| [inventory.json](inventory.json) | Single validation inventory. Resolve bundle names under the original [evidence root](../evidence/). Keep historical paths, checksums, review ownership and public submission rules intact. |
| [Dashboard template](dashboard.template.html) | The checkout exporter embeds the selected review data. Open the generated HTML. For live or native session inspection use the [existing dashboard](../docs/dashboard.md). |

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

The [time projection](../tools/evidence/task_profile.py) reads reviewed inputs only.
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
