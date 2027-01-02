# Repository tools

Start with the task, then follow the linked source. Run from a checkout with the project's
development dependencies. `file` means `python tools/<path>`, `module` means
`python -m tools.<dotted path>` (omit `.__main__`), `shell` means `bash tools/<path>`.
Use `--help` on argument parsers before supplying inputs. Workers and trusted CI entry points
have environment contracts. Never run them as smoke tests. A `support`, `input` or `spec` row
belongs to the named operation in its section and has no independent command.

* [Build or inspect Knowledge](#knowledge) · [Evaluate a skill](#skill-evaluation) · [Check documents](#document-navigation)
* [Check repository policy](#governance) · [Build plugins](#plugins) · [Prepare a release](#release)
* [Verify or publish evidence](#evidence) · [Run Φ-Bench](#φ-bench) · [Check RunStore](#runstore)
* [Reproduce an experiment](#experiments) · [Render the workflow](#illustrations)

## Compatibility and admission

[Issue #1402](https://github.com/InferMatrixLab/InferRSI/issues/1402) changes all former root
paths together. The last column maps each former basename exactly once. For example, replace
the former `skill_eval_pr.py` invocation with `python -m tools.skill_eval.pr`. Update automation and
its checkout together. Pin the original commit for historical commands, frozen reports and
replay archives. No forwarding scripts are installed. The commands below are checkout interfaces,
not wheel APIs. Private support files may change with their callers. Each section supplies the
owner, lifecycle, effects and offline checks for its rows. Maintained commands last until their
consumer retires or a reviewed replacement identifies a migration. Treat failure or incomplete
output as a failed check, never as permission to publish, spend or retry a write.

1. Search this index, symbols, tests and workflows first. In the PR identify the closest operation
   and justify a new file or domain. Prefer extending the existing command. Add one linked row
   per tracked file, including data and helpers, in the same PR. Keep this file alone at the root.
2. Keep reusable retrieval in Knowledge, execution in Harness, measurement in Benchmark and
   product composition in Apps. Tools may drive the product. Product code must run without this
   tree. No catch-all domain, module cycles, new dynamic loaders or implicit test dependencies.
   The layout test enumerates cross-domain imports. Navigation uses the read-only Git contract,
   PR evaluation the sanitized GitHub error type, and Knowledge lifecycle checks the evidence
   parsers, feedback validator and temporary release rebuild. Never call a publisher from a probe.
3. Describe ownership, inputs, outputs, privileges, failure behavior, retention and an offline
   test. Require confirmation or the existing authorization check for external changes. Test
   denials without writes. Update workflow filters, trusted inputs, controller manifests and
   callers together. Explain new white-box probes or frozen exceptions in review.
4. Run `python -m pytest tests/repository/test_tools_layout.py` and the affected section checks.
   Do not edit retained evidence to silence a path check.

## Knowledge

Knowledge maintainers · maintained. Read local Git objects, trees and skill sources. Builders
write generated files only in generation mode. Use check mode for validation. Index compilation,
anchor checks and indexer evaluation inspect private source snapshots, search inputs and selection
to detect drift. Keep these probes local. Run `python -m pytest tests/knowledge`.

To inspect the next catalog, use Git 2.45 or newer and the skills extra. Run
`python tools/knowledge/build_skill_index.py --source-revision HEAD --catalog-dir <scratch>`
with a fresh path outside the library. The command writes and verifies the registry
and both compiled inputs privately, then renames the directory in one step. Repeating
an identical build does nothing. Use a new path for a new generation. Add `--check`
to compare without writing. The v2 manifest distinguishes the reviewed registry's Git
digest from the generated digest.
The default command reproduces a v1 snapshot only when the existing registry is complete.

For a new local candidate, the CUDA and Ascend platform directories fix the backend.
Host and playbooks are shared. Elsewhere declare `backend` inside `metadata.inferrsi`.
Keep provenance files in their owner and all references, including third-party notices,
inside the library. Use regular tracked files. The build rejects links in the library
and checks local bytes against Git even when the index hides edits. Nested `sub-skills`
require a parent skill or dispatcher and remain resources. Staging alone does not
install a skill or grant access to it.

For a [staged Record and route](../docs/guides/knowledge/knowledge-contribution-workflow.md#check-staged-record-and-route-sources),
use `PYTHONPATH=src python -m tools.knowledge.check_staged_sources --help`.
The check reads local Git objects and a review file. Only `--preview-parent`
creates files, in a new directory outside the working tree. No grant changes.

With `PYTHONPATH=src`, run `python -m tools.knowledge.check_knowledge_lifecycle --help` for the
[offline lifecycle checks](../docs/guides/knowledge/knowledge-contribution-workflow.md#check-a-snapshot-or-a-proposed-change).
Use full Git revisions and a UTC review time. The command reads committed inputs
and rebuilds grants in scratch space
without credentials or a device. Keep the JSON report outside the checkout. CI retains it for
seven days. Incomplete comparisons fail and require investigation. Findings do not grant approval.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [knowledge/build_skill_index.py](knowledge/build_skill_index.py) | file | Compile catalog and search inputs or check freshness | `build_skill_index.py` |
| [knowledge/build_skill_coverage.py](knowledge/build_skill_coverage.py) | file | Generate coverage views from skill data | `build_skill_coverage.py` |
| [knowledge/check_staged_sources.py](knowledge/check_staged_sources.py) | module | Verify landed Record and route bytes and optionally create an isolated preview | — |
| [knowledge/check_knowledge_lifecycle.py](knowledge/check_knowledge_lifecycle.py) | module | Audit deadlines, changes, capacity and retirement | — |
| [knowledge/lifecycle_inputs.py](knowledge/lifecycle_inputs.py) | support | Read immutable lifecycle inputs and inventory | — |
| [knowledge/lifecycle_records.py](knowledge/lifecycle_records.py) | support | Assess authored and pinned Record items | — |
| [knowledge/lifecycle_release.py](knowledge/lifecycle_release.py) | support | Verify and reconcile the installed generation | — |
| [knowledge/orphan_retention.json](knowledge/orphan_retention.json) | input | List retained unreachable atoms with reason and consumers | — |
| [knowledge/frozen_pins.json](knowledge/frozen_pins.json) | input | List intentionally frozen historical atom refs excluded from re-pinning | — |
| [knowledge/lifecycle_submission.py](knowledge/lifecycle_submission.py) | support | Check proposal scope and evidence exceptions | — |
| [knowledge/lifecycle_capacity.py](knowledge/lifecycle_capacity.py) | support | Compare tracked and installed sizes with the baseline | — |
| [knowledge/lifecycle_retirement.py](knowledge/lifecycle_retirement.py) | support | Trace consumers and preview grant withdrawal | — |
| [knowledge/plan_pins.py](knowledge/plan_pins.py) | file | Plan and apply mechanical atom re-pins for changed local sources | — |
| [knowledge/check_skill_layout_migration.py](knowledge/check_skill_layout_migration.py) | file | Compare two on-disk skill layouts | `check_skill_layout_migration.py` |
| [knowledge/check_vllm_ascend_source_anchors.py](knowledge/check_vllm_ascend_source_anchors.py) | file | Match source claims against local Git objects | `check_vllm_ascend_source_anchors.py` |
| [knowledge/compare_find_layouts.py](knowledge/compare_find_layouts.py) | file | Compare Find results and timing on pinned worktrees | `compare_find_layouts.py` |
| [knowledge/evaluate_indexer.py](knowledge/evaluate_indexer.py) | file | Measure retrieval quality on CPU | `evaluate_indexer.py` |
| [knowledge/git_read.py](knowledge/git_read.py) | support | Restrict Git reads for catalog, layout and navigation checks | `git_read.py` |

## Skill evaluation

Skill evaluation maintainers · maintained, except the historical pilot, retained for accounting
and replay until its evidence retires. Use `python -m tools.skill_eval.compare` for comparison
and `python -m tools.skill_eval.pr` for trusted PR operations. Offline plans, export, replay
and reports use local artifacts. Execution may spend provider credits or run untrusted workloads.
Keep provider credentials, workflow permissions, sandboxing, label control, budget reservations,
feedback writes and quarantine in their authorized contexts. A denied or incomplete run cannot
qualify a change. Never retry ambiguous charges automatically. Snapshot parsing checks private
skill metadata for reproducibility. Run `python -m pytest tests/skill_eval`.

Version 2 binds the split entry points and transitive controller files by path and SHA-256.
PR plans also bind the case map and auto policy. Legacy reports can be verified only against
their original trusted ancestor. Do not translate a frozen manifest or infer missing entries.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [skill_eval/compare/__main__.py](skill_eval/compare/__main__.py) | module | Prepare, run, capture and regrade paired comparisons | `skill_eval_compare.py` |
| [skill_eval/compare/core.py](skill_eval/compare/core.py) | support | Freeze comparison plans and validate reports | — |
| [skill_eval/compare/artifact_guidance.py](skill_eval/compare/artifact_guidance.py) | support | Construct comparison artifact instructions | `skill_eval_artifact_guidance.py` |
| [skill_eval/compare/improve.py](skill_eval/compare/improve.py) | support | Materialize bounded skill improvements for the comparator | `skill_eval_improve.py` |
| [skill_eval/compare/local.py](skill_eval/compare/local.py) | support | Stage and capture author-run local arms | `skill_eval_local.py` |
| [skill_eval/compare/pilot.py](skill_eval/compare/pilot.py) | module | Run the bounded generation pilot with explicit provider access | `skill_eval_pilot.py` |
| [skill_eval/compare/snapshot.py](skill_eval/compare/snapshot.py) | support | Bind comparison arms to selected skill sources | `skill_eval_snapshot.py` |
| [skill_eval/compare/verifier.py](skill_eval/compare/verifier.py) | module | Verify a generated artifact under the comparison protocol | `skill_eval_verifier.py` |
| [skill_eval/pr/__main__.py](skill_eval/pr/__main__.py) | module | Prepare, control, package and publish trusted PR evaluations | `skill_eval_pr.py` |
| [skill_eval/pr/core.py](skill_eval/pr/core.py) | support | Resolve PR revisions, inputs, plans and execution | — |
| [skill_eval/pr/auto.py](skill_eval/pr/auto.py) | support | Authorize automatic evaluation and settle reservations | `skill_eval_auto.py` |
| [skill_eval/pr/auto_config.json](skill_eval/pr/auto_config.json) | input | Automatic evaluation policy and limits | `skill_eval_auto_config.json` |
| [skill_eval/pr/budget.py](skill_eval/pr/budget.py) | support | Validate PR budget and daily accounting transitions | `skill_eval_budget.py` |
| [skill_eval/pr/budget_git.py](skill_eval/pr/budget_git.py) | support | Persist budget state under guarded Git updates | `skill_eval_budget_git.py` |
| [skill_eval/pr/cases.json](skill_eval/pr/cases.json) | input | Map skill changes to PR evaluation cases | `skill_eval_pr_cases.json` |
| [skill_eval/pr/feedback.py](skill_eval/pr/feedback.py) | support | Render bounded PR feedback | `skill_eval_feedback.py` |
| [skill_eval/pr/quarantine.py](skill_eval/pr/quarantine.py) | module | Stop automatic admission for an incident with trusted write access | `skill_eval_quarantine.py` |
| [skill_eval/pr/retained.py](skill_eval/pr/retained.py) | support | Authenticate archived controllers and publish retained reports | `skill_eval_retained.py` |
| [skill_eval/cloud/export.py](skill_eval/cloud/export.py) | module | Convert retained generation artifacts to bounded replay data | `skill_eval_cloud_export.py` |
| [skill_eval/cloud/qualify.py](skill_eval/cloud/qualify.py) | module | Exercise the artifact verifier with trusted controls | `skill_eval_qualify.py` |
| [skill_eval/cloud/replay.py](skill_eval/cloud/replay.py) | module | Validate inert submissions and replay in isolation | `skill_eval_cloud_replay.py` |
| [skill_eval/historical/job.py](skill_eval/historical/job.py) | module | Prepare, execute and package the authorized main-only pilot | `skill_eval_historical_job.py` |
| [skill_eval/historical/accounting.py](skill_eval/historical/accounting.py) | support | Account for historical reservations and results | `skill_eval_historical_accounting.py` |
| [skill_eval/historical/config.json](skill_eval/historical/config.json) | input | Historical pilot workload | `skill_eval_historical_config.json` |
| [skill_eval/historical/authorization.json](skill_eval/historical/authorization.json) | input | Fixed pilot authorization | `skill_eval_historical_authorization.json` |
| [skill_eval/goal_checkpoint.py](skill_eval/goal_checkpoint.py) | module | Check progress from retained comparison reports | `goal_checkpoint.py` |
| [skill_eval/speculative_skill.py](skill_eval/speculative_skill.py) | module | Compare speculative search skills under provider bounds | `speculative_skill.py` |

## Document navigation

Documentation maintainers · maintained. `python -B -E -S -m tools.doc_navigation` reads Git
snapshots and reports navigation faults without writing documents. Its own RFC governs refresh.
Run `python -m pytest tests/repository -k doc_navigation` to include the Ready job tests.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [doc_navigation/__main__.py](doc_navigation/__main__.py) | module | Inspect Markdown navigation between revisions | — |
| [doc_navigation/__init__.py](doc_navigation/__init__.py) | support | Mark the navigation package | — |
| [doc_navigation/facts.py](doc_navigation/facts.py) | support | Check documented totals against the source Knowledge library | — |
| [doc_navigation/interface.py](doc_navigation/interface.py) | support | Detect changes to public Task entry points without importing the CLI | — |
| [doc_navigation/markdown.py](doc_navigation/markdown.py) | support | Parse links and tables for inspection | — |
| [doc_navigation/navigation.py](doc_navigation/navigation.py) | support | Check document reachability and references | — |
| [doc_navigation/snapshot.py](doc_navigation/snapshot.py) | support | Read navigation inputs from immutable Git objects | — |

## Governance

Ready CI uses the [pytest partition helper](../tests/repository/ready_shards.py)
inside the test suite. It writes finished node IDs under `RUNNER_TEMP` and
checks downloaded reports against the checkout. Exercise it with
`python -m pytest tests/repository/test_ready_shards.py tests/repository/test_ci_pytest_reports.py`.

Repository maintainers · maintained. Read Git, event payloads, policy and optionally GitHub
metadata. The trusted runner may fetch revisions and report checks with CI permissions.
Never use a proposed checkout to decide its own policy. Stop on missing inputs or uncertain
authorization. Run `python -m pytest tests/repository/test_check_labels.py tests/knowledge/test_knowledge_model_policy.py`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [governance/audit_issue_labels.py](governance/audit_issue_labels.py) | file | Inspect selected issues and PRs without mutations | `audit_issue_labels.py` |
| [governance/check_labels.py](governance/check_labels.py) | file | Validate label definitions and evaluation policies | `check_labels.py` |
| [governance/check_pr_references.py](governance/check_pr_references.py) | file | Check PR reference syntax and issue links | `check_pr_references.py` |
| [governance/check_knowledge_model_policy.py](governance/check_knowledge_model_policy.py) | file | Enforce Knowledge declarations against trusted policy | `check_knowledge_model_policy.py` |
| [governance/run_knowledge_model_policy.sh](governance/run_knowledge_model_policy.sh) | shell | Select trusted inputs and invoke policy in CI | `run_knowledge_model_policy.sh` |
| [governance/knowledge_declaration_paths.py](governance/knowledge_declaration_paths.py) | file | Derive declaration paths from a Git diff | `knowledge_declaration_paths.py` |
| [governance/github_errors.py](governance/github_errors.py) | support | Parse and sanitize GitHub failures for policy and PR evaluation | — |
| [governance/label_audit_evidence.py](governance/label_audit_evidence.py) | support | Collect audit evidence from issue events | `label_audit_evidence.py` |
| [governance/label_cutover.py](governance/label_cutover.py) | support | Replay label history for issue audits | `label_cutover.py` |

## Plugins

Plugin maintainers · maintained per supported host. Read canonical runtime sources and write
local bundles. No installation or publishing. Run `python -m pytest tests/apps -k plugin`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [plugins/build_antigravity_plugin.py](plugins/build_antigravity_plugin.py) | file | Build an Antigravity archive | `build_antigravity_plugin.py` |
| [plugins/build_codex_plugin.py](plugins/build_codex_plugin.py) | file | Build a Codex archive | `build_codex_plugin.py` |
| [plugins/build_dsh_plugin.py](plugins/build_dsh_plugin.py) | module | Build a DeepSeek Harness bundle | `build_dsh_plugin.py` |
| [plugins/build_workswarm_plugin.py](plugins/build_workswarm_plugin.py) | file | Build a WorkSwarm archive | `build_workswarm_plugin.py` |
| [plugins/plugin_bundle.py](plugins/plugin_bundle.py) | support | Package shared runtime bytes and the checksummed feedback helpers | `plugin_bundle.py` |

## Release

Release maintainers · maintained. Use trusted revisions, staging directories and built packages.
These checks do not authorize publication. Generated notes may contact a model and fall back to
GitHub notes. Run `python -m pytest tests/repository -k release` with offline fixtures.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [release/check_release.py](release/check_release.py) | file | Plan releases, verify packages and check manual plugin feedback archives against their source | `check_release.py` |
| [release/check_release_windows_tasks.py](release/check_release_windows_tasks.py) | file | Exercise Task CLI against an installed Windows wheel | `check_release_windows_tasks.py` |
| [release/generate_release_notes.py](release/generate_release_notes.py) | file | Generate a bounded optional release overview | `generate_release_notes.py` |
| [release/stage_release_knowledge.py](release/stage_release_knowledge.py) | file | Prepare permitted generated files in a staging tree | `stage_release_knowledge.py` |

## Evidence

Evidence maintainers · maintained. Read inventory, records and hashes. Downloads require explicit
selection. Rebuilds and charts produce local files. Review redaction before explicitly publishing
with GitHub write permission. Never replace a frozen input or turn a layout check into a verdict.
Run `python tools/evidence/validate_evidence.py` and `python -m pytest tests/repository -k evidence`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [evidence/task_profile.py](evidence/task_profile.py) | support | Check task spans and compute wall time and request percentiles for the trace view | — |
| [evidence/search_path.py](evidence/search_path.py) | support | Bind reviewed optimization logs to the selected search and read receipts | — |
| [evidence/trace_feedback.py](evidence/trace_feedback.py) | module | Aggregate explicitly selected counts-only feedback locally | — |
| [evidence/case_catalog.py](evidence/case_catalog.py) | support | Read declared trace cases and historical exploratory scores | — |
| [evidence/trace_view.py](evidence/trace_view.py) | module | Build a [local trace review](../trace/README.md) in a new directory from checked records, Qwen HTTP baseline receipts and optional A2 summaries | — |
| [evidence/validate_evidence.py](evidence/validate_evidence.py) | file | Check local inventory, layout and content hashes | `validate_evidence.py` |
| [evidence/evidence_inventory.json](evidence/evidence_inventory.json) | input | Registered evidence for inventory validation | `evidence_inventory.json` |
| [evidence/verify_evidence_archive.py](evidence/verify_evidence_archive.py) | file | Inspect metadata or verify selected archive bytes | `verify_evidence_archive.py` |
| [evidence/evidence_archives.py](evidence/evidence_archives.py) | support | Normalize and bound archive reads for verification | `evidence_archives.py` |
| [evidence/optimization_records.py](evidence/optimization_records.py) | support | Validate and prepare redacted optimization records | `optimization_records.py` |
| [evidence/rebuild_model_evidence.py](evidence/rebuild_model_evidence.py) | file | Regenerate compact views from verified archives | `rebuild_model_evidence.py` |
| [evidence/submit_optimization_record.py](evidence/submit_optimization_record.py) | file | Prepare, review or explicitly submit a native record from a checkout or the bundled feedback skill | `submit_optimization_record.py` |
| [evidence/campaign_summary_chart.py](evidence/campaign_summary_chart.py) | file | Render a campaign summary from records | `campaign_summary_chart.py` |
| [evidence/agent_prompt_cache.py](evidence/agent_prompt_cache.py) | file | Report prompt-cache reads, writes and idle gaps from one recorded agent log | — |

## Φ-Bench

Benchmark maintainers · research interface until the paired task protocol retires. Requires an
external task tree. Runs subprocesses, writes result files and may use devices. Calibration can
write back into the task package. Use disposable copies. Preserve timeouts and missing pairs.
Run `python -m pytest tests/benchmark/test_phibench_ab.py` with fake tasks.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [phibench/ab.py](phibench/ab.py) | file | Drive paired sampling and emit an A/B report | `phibench_ab.py` |
| [phibench/worker.py](phibench/worker.py) | file | Run one external task or calibrate its reference in place | `phibench_task.py` |

## RunStore

Harness maintainers · bounded white-box probe until the H01 re-entry contract retires. Run
`python -m tools.run_store_reentry.check`. It inspects private RunStore state and uses the
test child process in `tests.harness.run_store_child` for real re-entry observations. Allow
temporary local stores and processes only. Run `python -m pytest tests/harness/test_run_store_reentry_tool.py`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [run_store_reentry/check.py](run_store_reentry/check.py) | module | Check bounded traces against process observations | `check_run_store_reentry.py` |
| [run_store_reentry/model.py](run_store_reentry/model.py) | support | Compute expected re-entry transitions for the checker | — |
| [run_store_reentry/README.md](run_store_reentry/README.md) | spec | Explain the re-entry assumptions and replay commands | — |
| [run_store_reentry/RunStoreReentry.cfg](run_store_reentry/RunStoreReentry.cfg) | input | Configure the bounded model check | — |
| [run_store_reentry/RunStoreReentry.tla](run_store_reentry/RunStoreReentry.tla) | spec | Specify permitted re-entry transitions | — |
| [run_store_reentry/RunStoreTrace.tla](run_store_reentry/RunStoreTrace.tla) | spec | Constrain the model to observed traces | — |

## Experiments

Benchmark maintainers own the read-only Indexer replay until the fixed suite is retired.
Run `python -m tools.experiments.indexer_replay` in an editable checkout. It prints scores or
a JSON report to stdout and rejects changed inputs, policy or corpus. Add `--expanded` for
the [separate development set](../tests/fixtures/indexer/inference/expanded/README.md).
Use `knowledge/evaluate_indexer.py` to compare worktrees and timings. Check both sets offline
with `python -m pytest tests/benchmark/test_indexer_replay.py tests/benchmark/test_indexer_expanded.py`.

Harness maintainers own synthetic measurements and parallel rounds, Apps maintainers own Realtime,
and Knowledge maintainers own reproduction. Retain each probe while the corresponding experiment
needs replay. Review it when that protocol changes and retire with a pinned revision. Synthetic
outputs cannot replace device evidence. The Realtime probe requires a designated service and
explicit permission to use it.
Benchmark maintainers own the [Qwen HTTP container](../docs/benchmarks/engineering-benchmarks.md#qwen-image-21-turbo-http).
It provides a disposable Ascend environment for an individual evaluation or a standard
benchmark session. Results are copied out before cleanup. Run
`python -m pytest tests/apps/test_direction_alpha_replay.py tests/harness/test_parallel_round.py tests/knowledge/test_external_skill_reproduction.py tests/benchmark/test_qwen_http.py`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [experiments/continuous_lane.py](experiments/continuous_lane.py) | file | Coordinate Continuous Lane open/claim/narrow/serve/drain offline | — |
| [experiments/corsi_evaluation.py](experiments/corsi_evaluation.py) | module | Migration notice for [inferrsi corsi evaluate and verify](../docs/examples/corsi-evaluation.md). Retire after one release cycle without regressions | — |
| [experiments/direction_alpha_replay.py](experiments/direction_alpha_replay.py) | file | Replay UCB choices on synthetic rewards and print JSON offline | — |
| [experiments/indexer_replay.py](experiments/indexer_replay.py) | module | Replay the [fixed inference queries](../tests/fixtures/indexer/inference/README.md) on local Harness Find | — |
| [experiments/measurement_simulation.py](experiments/measurement_simulation.py) | file | Simulate paired measurement statistics on CPU | `measurement_simulation.py` |
| [experiments/mindie_diagnosis.py](experiments/mindie_diagnosis.py) | module | Compatibility launcher for [inferrsi mindie import](../docs/examples/mindie-diagnosis.md). Retire after one release cycle without regressions | — |
| [experiments/parallel_round.py](experiments/parallel_round.py) | file | Coordinate a synthetic round with local processes and files | `parallel_round.py` |
| [experiments/qwen_http_container.sh](experiments/qwen_http_container.sh) | shell | Run a Qwen HTTP measurement or open a session workspace on Ascend | — |
| [experiments/minimax_h3_container.sh](experiments/minimax_h3_container.sh) | shell | Prepare the pinned MiniMax-H3 image and engine, measure a baseline or open an Ascend A2 optimization session | — |
| [experiments/realtime_venus_lifecycle.py](experiments/realtime_venus_lifecycle.py) | file | Send audio over WebSocket and report protocol outcomes | `realtime_venus_lifecycle.py` |
| [experiments/reproduce_external_skill.py](experiments/reproduce_external_skill.py) | file | Reproduce a pinned synthetic Git skill over loopback | `reproduce_external_skill.py` |

## Illustrations

Documentation maintainers · retained until the workflow figure is replaced. Rendering writes
local artwork and supplies no evidence. Check offline with `python -m ruff check tools/illustrations`.

| Source | Form | Task or owning operation | Former basename |
|---|---|---|---|
| [illustrations/render_inferrsi_loop.py](illustrations/render_inferrsi_loop.py) | file | Render the target workflow figure | `render_inferrsi_loop.py` |
