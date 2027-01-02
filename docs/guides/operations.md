# Operation guide

Use the intent map to choose a command or Python entry point, then follow the
linked contract for the complete procedure.

For lossy video candidates, [fixed-target video quality](video-quality.md)
connects `video-quality prepare|run|assess|replay` to the existing project session,
including optional performance-first evaluation and independent final execution.
`prepare` and `run` are experiment-executing: they launch managed scoring-context
probes; `run` also generates and scores media, optionally stopping between batches.
`assess` and full-result `replay` are read-only and offline.

Effect classes used below:

- **Read-only** — no writes outside caller-chosen output files.
- **Candidate-writing** — writes only inside one explicitly authorized local store.
- **Report-generating** — writes an HTML report into the caller-selected run directory.
- **Experiment-executing** — runs caller-supplied commands under the experiment contract.

Offline `inferrsi profile summarize` and `inferrsi profile compare` replay
retained diagnostic evidence and can produce a draft for `session diagnose`.
See the [profiler contract](profiler.md).

Open a Task procedure with `inferrsi read --task <task>`. Use
`inferrsi knowledge find` for the installed Task and reference directory.
For authoring, see [preview a local Knowledge contribution](knowledge/knowledge-contribution-workflow.md#preview-a-local-contribution).

## Intent map

For autonomous orchestration set both `INFERRSI_AGENT_GUIDANCE=1` and
`INFERRSI_AGENT_TRACE=1` on each invocation for that task. Guidance alone
enables the [component view](plugins/runtime-protocol.md#optimization-components),
read-only status hints and optional diagnostics when establishing a managed
baseline. Automatic recording requires both settings.

Use
[`trace decision`, `trace span-start`, `trace span-end` and `trace artifact`](../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md)
for opt-in local observations in `<session>/agent_trace.jsonl`. Each event is a
validated, bounded line. These writes are outside the experiment ledger and do not spend
rounds, approve access, change state or override evidence. Keep the session
private. With both settings, the shared Case Trace includes Agent activity in
`cases[].extensions.agent_trace` and shows it alongside Search Path and Task Profile.
The optional journal stays out of `feedback.json`, scoring and selection.
The next managed refresh incorporates new activity. To view later manual
events immediately, use `dashboard --input DIR` with both settings.
A prior trace, manual event or work ID never switches modes.
Automatic observations are best effort. Missing events may reflect incomplete capture.
Read `trace report --session DIR` offline to compare declared spans with recorded
experiment windows. Inspect `overlap_intervals` for simultaneous work IDs and
attempt IDs. The totals count each instant once even when several actors were
active. A missing interval is not evidence that the agent was idle.
The fixed-attempt `trace --record-ref` interface is unchanged.

Use `find "<question>"` to look up inference knowledge. If a relevant hit
includes `read_args`, pass them unchanged to `inferrsi` to open the body.
If they are absent, check the hit's limitations and any `unreadable` reason
before choosing another entry. Open supporting files by resource path and
revision.

In a managed project or benchmark, run `find "<question>" --session <dir>`
when the frozen plan permits knowledge. A manual campaign uses the same command.
For a fixed local query, hosts can also [delegate Indexer preparation](../../trace/delegated_indexer/README.md).
The result includes the campaign-relative path of its search receipt. Follow the emitted scoped `read` command to
receive the selected body and retain its delivery. Append `--resource PATH`
to those same read arguments to open one supporting file. Each requested file
has its own delivery receipt. A large file returns `next_read_args`; run those
arguments until no continuation remains. Each page records only its returned
bytes, with UTF-8 boundaries preserved. The continuation keeps the same
resource, revision and search reference.
Cite a used read's `reference.path` with `round --knowledge-ref` in a one-shot
project or benchmark. A `service_reuse` round also accepts a local Read receipt
from the same session and the current reference epoch. The citation is stored
on that attempt and listed by `session status`; each retry records its own.
Find receipts, receipts from other sessions and stale receipts are refused
before the round launches. A successful reference refresh or stage switch
starts a new epoch. Record any passage that influenced the candidate in its
hypothesis. If the host clipped an asynchronous round's response, use
`session status --session DIR --round-receipt N` before closing the archive.
It reads the verified observation for completed round N.
For a benchmark with a required card, run the supplied query with its scenario
and read the required hit before submitting round one. The comparison report
uses the budget frozen in the experiment plan. It counts bytes actually delivered
and excludes over-budget pairs.
See [round decisions](knowledge/knowledge-retrieval-trace.md#round-decisions).

| Intent | Entry | Effect class | Boundary |
| --- | --- | --- | --- |
| Inspect one saved Omni diffusion summary | Python [`read_omni_report`](#offline-omni-summary-python) | Read-only local file | Facts and evidence gaps only. No session, service or scoring |
| Compare the same agent with and without InferRSI, or vary knowledge, Indexer or Analyzer policy | CLI `benchmarks compare [--focus knowledge\|inferrsi\|indexer\|analyzer]`; [comparison workflow](../benchmarks/benchmark-comparison.md); [rule slots](rule-slots.md) | Local experiment records / explicit native handoff / report-generating | Apps freezes paired plans (InferRSI vs plain agent with synchronous cold host scoring via `--action grade`, retaining `--action grade-status` for older asynchronous plain plans, [shared search profiling](profiler.md#search-diagnostics) in `--focus inferrsi` with plain requests via `--action profile`, knowledge on/off, Indexer `--candidate-ranking-policy-file`, or Analyzer `--candidate-analysis-policy-file` with optional `--evolution-report` overhead), returns host actions, verifies retained finals and frozen policy receipts, and reports Benchmark comparisons; no hidden Agent launch |
| Compare two Indexer ranking rules on CPU | CLI `benchmarks indexer-compare`; Python `apps.workflows.indexer_comparison.compare_indexer_policies`; [Indexer guide](indexer-evolution.md#offline-cpu-comparison-benchmarks-indexer-compare) | Read-only (optional new JSON report via `--output`) | Deterministic CPU retrieval and byte-budgeted delivery comparison over a pinned corpus and frozen query suite; enforces split isolation and optional `RankingSpace` checks; descriptive offline retrieval only, never a task or service `PASS` |
| Compare two Analyzer paired ranking rules on CPU | CLI `benchmarks analyzer-compare`; Python `apps.workflows.analyzer_comparison.compare_analyzer_policies`; [rule slots](rule-slots.md) | Read-only (optional new JSON report via `--output`) | Deterministic CPU paired stage-hotspot comparison over a frozen paired-Profile suite using `compare_manifest`; scores `top_k_hit_rate` plus hard `unavailable_preservation_rate == 1.0` and `exact_replay_consistent == True` gates; descriptive offline feedback only, never a task or service `PASS` |
| Run a bounded P2 Analyzer evolution loop on CPU | CLI `benchmarks analyzer-evolve`; Python `apps.workflows.analyzer_evolution.run_analyzer_evolution`; [rule slots](rule-slots.md) | Local evolution records (`--output` directory) | Evolves only the four paired `AnalysisPolicy` parameters inside a frozen `AnalysisSpace` using deterministic coordinate search or an external provider routed through Harness `_agent_sessions.py`; enforces disjoint dev/held-out suites, verified delivery-boundary citations, budget reservation on interrupted calls, equal-budget repeated H0 control, mandatory rerun, and single-use held-out gate; offline CPU paired-Profile feedback only, never a task or service `PASS` |
| Run a bounded P1 Indexer evolution loop on CPU | CLI `benchmarks indexer-evolve`; Python `apps.workflows.indexer_evolution.run_indexer_evolution`; [Indexer guide](indexer-evolution.md#bounded-evolution-loop-benchmarks-indexer-evolve) | Local evolution records (`--output` directory) | Evolves only the six `RankingPolicy` weights inside a frozen `RankingSpace` using deterministic coordinate search or an external provider routed through Harness `_agent_sessions.py`; enforces verified delivery-boundary citations, budget reservation on interrupted calls, mandatory rerun and single-use held-out gate; offline CPU retrieval only, never a task or service `PASS` |
| Complete a task optimization in the current Agent | CLI `session start benchmark/round/status/final/recover`, `find --session` / `read` | Experiment-executing / local records | Freeze the [task execution policy](../benchmarks/optimization-benchmarks.md#search-execution-by-package) with `--box`, `--box-zygote` and `--async-overlap`. After asynchronous submission use `session wait --session DIR --attempt ID --until settled`. The current Agent drives edits within the frozen budget. Real usage is imported explicitly. Recovery collects an existing execution using its [pinned runtime](optimization-workflow-unification.md#release-boundary-recovery) |
| Optimize an ordinary project in the current Agent | CLI `session start project --reference-guard <json>`, then `baseline/diagnose/round/status/final/recover` | Experiment-executing / local records | The default measures A once per reference epoch, then measures candidates in order. Use `--comparison abba` for paired samples. See [shared workflow](optimization-workflow-unification.md) |
| Contribute a verified project optimization to GitHub | CLI `upstream review --session` / `upstream publish --session` | Local preview / explicitly approved GitHub write | Reuses a saved review to open a draft PR from the host account's fork. See [result delivery](result-delivery.md#contribute-a-verified-project-optimization-upstream) |
| Run an evaluation with a per-attempt service instance | CLI `session start project --evaluation-config <json>`, then `baseline/round/profile/status/recover/final` | Experiment-executing / local records | The evaluation config contains the explicit reference guard and service commands. `refresh-references --drift` resets stale references after verified cleanup. See the [service instance protocol](service-reuse-campaigns.md) |
| Screen an ordered batch of committed service candidates | CLI `session screen-candidates` or Python `ScreenServiceCandidates` | Experiment-executing / diagnostic records | Run independent attempts or use one Executor-owned parent service with an enrolled Box profile. See [managed candidate search](service-reuse-campaigns.md#managed-candidate-search) |
| Evaluate candidates across two local sessions | CLI [`stream-pool search`](#search-across-two-local-sessions) | Experiment-executing / local records | Binds the sessions, runs multistage rounds and maintains one winner. Use `--finish` to close the search and request Final |
| Inspect a paired search | CLI [`stream-pool status`](#search-across-two-local-sessions) | JSON on stdout | Reads the latest pool record without acquiring devices or advancing the search |
| Replay a two-slot CPU fixture | CLI [`stream-pool --fixture`](#replay-a-two-slot-cpu-fixture) | Local control records | Explicit synthetic replay only. No candidate execution, device access or native session writes |
| Inspect settled service attempts | CLI [`stream-pool collect`](#collect-settled-service-records) | JSON on stdout | Quiescent single-stage service roots only. No locks, recovery, execution or promotion |
| Inspect an offline archive | CLI [`stream-pool archive`](#replay-an-offline-archive) | JSON on stdout | Historical index or synthetic MAP-Elites replay. No session access or dispatch |
| Check a scheduler change on CPU | [Host replay example](../../trace/stream_pool_cpu/README.md) | Temporary isolated package trees and JSON on stdout | Explicit Linux CPU task with synthetic feedback. No device, service submission or promotion |
| Prepare and record a fresh native Agent | CLI `agents prepare/dispatch/bind/record/status` | Local records / explicit host handoff | The initiating Agent calls native host tools. Records prevent repeated dispatch; exported host observations do not establish task acceptance. See [native sessions](native-agent-sessions.md) |
| Discover packaged tasks | CLI `benchmarks list [--iterative]` / `benchmarks show`; Python `benchmark.registry.builtin_tasks` / `describe_task` | Read-only | Reads the installed registry and [task manifests](../benchmarks/engineering-benchmarks.md). The optional filter selects task packages with an `optimization.py` file at their root |
| Execute one packaged task | CLI `benchmarks run`; Python `apps.workflows.benchmark_operations.run_task` | Experiment-executing | Application launches the task entry, supplies the execution callback and preserves arguments and exit status. The task owns its device, measurement and assessment protocol |
| Run and grade a public-suite task | CLI `benchmarks external list` / `run` / `selfcheck`; Python `apps.workflows.external_benchmark` | Experiment-executing / local records | Lands a reference control, candidate patch or agent command in a [Φ-Bench task](../benchmarks/public-benchmarks.md) and scores it with the suite's own grader. Docker delegates to the suite runner; `rootless` replays the image layout under proot and records its fidelity. `--suite openrsi` delegates [OpenRSI oracle and agent runs](../benchmarks/public-benchmarks.md#openrsi-ai-infra-bench) to RSI-Harness |
| Inspect [RSIBench-Infra Lite](../benchmarks/public-benchmarks.md#rsibench-infra-lite) | `benchmarks external list` / `run --print-config` with `--suite rsibench-infra`; Python `benchmark.external.rsibench_infra.read_result` | Local read / preview file | List a pinned checkout, compile a config in a network namespace, or inspect an existing trial. No cloud job or formal score. |
| Run [one approved RSIBench-Infra trial](../benchmarks/public-benchmarks.md#authorize-one-codex-score-trial) | `benchmarks external run --suite rsibench-infra --live`, Python `benchmark.external.rsibench_trial.summarize` for offline rechecks | Billable Modal job and model calls, private files | Requires an explicit task, Codex, a built plugin and one-use runner approval. Retain the controlled trial and verify resource cleanup. |
| Research local repository history | CLI `research history --repo`; Python `apps.api.research_history`; [history contract](#research-local-repository-history) | Read-only (explicit new report via `--output`) | Opt-in, bounded local Git discovery; unvalidated commit leads only, no session integration or managed Read receipt |
| Find relevant cases, skills and records | CLI `find` | Read-only standalone / local records with `--session` | Find returns hits with read commands. A scoped read records a delivery for the round |
| Browse the L0 Knowledge directory | CLI `knowledge find` | Read-only | Lists the seven Task entries and supporting material grouped on the installed generation |
| Inspect catalog records | CLI `knowledge find --records` / `knowledge read ID --metadata`; catalog API | Read-only | Filtered inventory and ID lookup in the current checkout or installed snapshot |
| Enter an inference task or discover/read skills | CLI `read --task` / `list` / `show` / `resource` / `reference` | Read-only | `read --task` loads one primary owner's complete procedure before evidence search. `list`/ `show` inspect skill metadata and instructions. `resource`/`reference` resolve paths for your file reader. |
| Consult a knowledge subagent | CLI `session assist knowledge` | Three scoped searches return up to five ranked readable hits; `--advice` requests a pinned quotation | Select a Codex model with `--model` or supply an OpenAI-compatible `--provider-base-url` and model ID. The default is Codex with Sol high. See [commands and examples](../../trace/session_assist/README.md). |
| Retrieve and cite external session knowledge | CLI `find --session`, then execute the hit's `read_args` with `inferrsi` | Local evidence-writing | Select an external source at session start from an approved Git project. Cite a delivered receipt with `round --knowledge-ref`. [External knowledge in a session](../benchmarks/optimization-benchmarks.md#include-external-knowledge-in-a-session) |
| Collect selected knowledge | CLI `knowledge read --id`; Python `KnowledgeReader.collect` | Read-only | Inventory or batch assembly of known IDs, with revision pins, resources and omissions |
| Select from a frozen catalog | CLI `knowledge find Q --catalog` then `knowledge read --catalog Q --selection FILE`; Python `select_catalog_evidence` | Read-only | Presents scoped entries for agent selection, then delivers pinned evidence and optional decision cards within the requested budgets. See [catalog selection](../catalog-selection.md) |
| Read exact material/resources | CLI `knowledge read` / `knowledge read --resource ... --output`; Python `KnowledgeReader.read` / `KnowledgeReader.resource` | Read-only | Returns the requested revision or an explicit unavailable/stale error; never substitutes newer bytes |
| Export legacy cited material | CLI `knowledge read --format markdown` | Read-only | Markdown export of package records selected by filters or explicit IDs |
| Create/update a store candidate | Python `KnowledgeStore.create` / `KnowledgeStore.update` | Candidate-writing | One explicitly authorized local store; expected-revision updates with reason and evidence; retained history; no promotion and no edits to package/checkout content |
| Inspect a store candidate's history | Python `open_knowledge_store(...).history` | Read-only | Opens an existing store and reads the revision lineage for one store ID |
| Amend repository-owned knowledge | Scoped repository PR | — | Repository review and integration authority apply; this is not a runtime store Update |
| Discover plugin runtime capabilities | CLI `plugin capabilities [--json]`; [runtime protocol](plugins/runtime-protocol.md) | Read-only | Reports protocol and bundle identity, supported operations and dependency availability; no project/host probe, network or execution |
| Validate or preview a YAML task file | CLI `task validate` / `task preview [--json]` / `task schema` / `task template`; [task input](task-input.md) | Read-only | Reads a schema v1 task file, or bounded stdin for preview with an explicit absolute base directory; prints field errors, effective normalized values, their sources and plan/run blockers. Starts no process or probe and writes no workspace, plan, run or evidence file. A complete preview does not authorize execution |
| Confirm missing inputs before a measured task | CLI `task intake evaluate` / `answer` / `summary [--json]`; `session start project --intake`; [task intake](task-intake.md) | Local record | Evaluates an intake/v1 record against the packaged field spec and returns the questions that unblock the next stage. `evaluate` and `answer` update the named record under a sibling file lock; `summary` reads. Starts no process or probe. A complete record does not authorize execution or freeze a gate |
| Inspect/prepare experiments | CLI `doctor`; `plan` or `--dry-run` | Read-only inspection / preview | `doctor` may invoke bounded probes and does not certify target compatibility; `plan` previews a specification without persisting a campaign or authorizing execution |
| Execute/inspect experiments | CLI `run`; `status`; `report` | Experiment-executing / read-only / report-generating | `run` executes caller-supplied commands and records evidence; `status` reads recorded progress; `report` generates HTML from recorded evidence |
| Deliver retained results | CLI `export --input --output [--agent-job]`; Python `apps.delivery.export_bundle` / `read_bundle` | Report-generating | Publishes Markdown, offline HTML, versioned result JSON and artifact index from one snapshot without remeasurement. Optional native-job input verifies standalone Benchmark terminal token usage. Iterative CLI final returns separate delivery status. See [result delivery](result-delivery.md) and [Benchmark metrics](../benchmarks/benchmark-metrics.md) |
| Check a private retrospective | Python `apps.workflows.retrospective.save_retrospective` / `read_retrospective` | New private directory / read-only | [Recheck cited measurements](result-delivery.md#recheck-a-private-retrospective) against one fixed managed delivery and its local observations and plan. |
| Inspect/verify archived evidence | `python tools/evidence/verify_evidence_archive.py`; [archive contract](evidence-archiving.md) | Read-only by default; explicit network/local scratch with `--download` | Default validates metadata offline; `--archive`/`--download` authenticates and bounds archive reading; `--recomputed` compares separately generated v2 results; never executes archived code or changes verdicts |
| Rebuild scoped legacy evidence views | `python tools/evidence/rebuild_model_evidence.py <manifest> --archive <path> --output <new-directory>` | CPU-only; creates a new output directory | Authenticates original bytes and pinned projection/code; no extraction, network, archived-code execution or campaign qualification |
| Inspect evidence inventory / generate budget input | `python tools/evidence/validate_evidence.py [--budget-assets]` | Read-only | Offline layout/hash/schema checks; optional disposable #328 metadata view derived from campaign authority; no downloads |
| Execute one ordinary local CPU command with a fixed record | Python `inferrsi.harness.records.allocate_attempt`, `inferrsi.harness.executor.execute_attempt` and `RunStoreReader.read(attempt_id, record_version)` | Experiment-executing / record-writing | One explicit RunStore root and one trusted local CPU target; ordinary command mode only; a record holds execution facts, so exit 0 is not a verdict; no device, model or network fallback |
| Seal a generation request before execution | Python `inferrsi.harness.executor.prepare_generation`; [original bounds](../contracts/generation-bounds.md) | Local record-writing | Seals approved context, plan and original deadline/budget metadata; allocates no attempt, starts no process and does not enable generation-lineage evaluation |
| Verify a frozen preparation binding before registration | Python `verify_prepared_binding`, `read_prepared_binding` and `project_prepared_binding` from `inferrsi.harness.executor` | Read-only / pure projection | Fixed ArtifactRef and read-only stream capability; no registration, entry resolution or execution; [binding contract](../contracts/harness-prepared-binding.md) |
| Verify and execute one frozen source evaluation entry | Python `inferrsi.harness.executor.execute_attempt` with trusted `LocalCpuTarget(module_root=...)` | Experiment-executing / record-writing | Fixed preparation and expected code digest; actual source captured after registration; T37 refusals start no worker; [source-entry contract](../contracts/harness-entry-verification.md) |
| Evaluate one retained generated candidate | Python `inferrsi.harness.executor.execute_attempt` with `generation_record_ref`; [same-Store lineage](../contracts/generation-lineage.md) | Experiment-executing / record-writing | Same authorized Store, sealed successful generation and exact retained candidate; distinct attempt, original deadline/budget scope and policy; registered replay precedes fresh source reads; no worker-manifest parsing or automatic rerun |
| Capture and seal evaluation proofs | Python `execute_attempt(..., evidence_capture=...)`; [capture contract](../contracts/harness-evidence-capture.md) | Read-only capture callback / record-writing | H authorizes attempt bytes, seals actual provenance and retains drafts before one commit; ordinary mode and replay never call the observer |
| Assemble evidence capture by role | Python `apps.api.EvidenceCapture`; [host adapter](../contracts/apps-evidence-capture.md) | Read-only byte assembly / injected pure projection | Reads only H-authorized candidate/report refs; no grading, producer sealing or record/archive writes; reentry is short-circuited by H |
| Replay the same saved execution request | Python `inferrsi.harness.executor.execute_attempt` | Existing-state query / fixed record-reading | Same attempt and canonical digest; existing state short-circuits fresh binding/execution; [replay and original limits](../contracts/harness-evaluation-replay.md) |
| Freeze a configured P1 preparation | Python `benchmark.preparation.PreparationService.prepare`; [production prepare](../contracts/production-prepare.md) | Read-only resource access / pure encoding | Verifies supplied frozen worker/resource bytes and returns a preparation, protocol and role-keyed closure; Apps separately archives them before publishing a Ref |
| Evaluate saved requests | CLI `evaluate prepare/execute/assess`; [saved-request CLI](apps-evaluate-cli.md) | Local archive/output writing; execute additionally runs the configured H target | Explicit saved request, output ID, storage and trusted runtime configuration; reuses Apps ports and results without allocating attempts, selecting feedback or retrying |
| Assess one fixed P1 record offline | Python `benchmark.assessment.assess`; [production assess](../contracts/production-assess.md) | Read-only retained evidence / pure encoding | Verifies the frozen protocol, actual capture and proof bytes; returns independent claims without launching a worker or writing an archive; Apps selects the primary key and archives the result |
| Project P1 worker reports into capture drafts | Python `benchmark.proofs` codecs / `ProofProjector.project`; [proof drafts](../contracts/production-proofs.md) | Pure computation | Produces proof bytes from supplied capture facts and reports; H must authenticate, retain and seal them before commit; no worker or grader execution |
| Configure the CPU evidence-smoke task | Python `benchmark.cpu_smoke.prepare_service`; [task contract](../contracts/p1-cpu-smoke.md) | Read-only owned resource configuration | Freezes the standalone worker and same-source baseline for the existing prepare port; actual execution/retention stays in H; no performance-gain claim |
| Seal a generation with frozen feedback authorization | Python `harness.executor.prepare_generation`; [opt-in feedback profile](../contracts/generation-feedback-policy.md) | Local context / policy / generation-plan retention | Optional fixed policy and source record Refs authorize original scope/check proofs before provider calls. Absent-policy calls remain a trusted-host path; no automatic execution or policy-approval authentication |
| Seal host-approved generation context without a policy Ref | Python `harness.executor.prepare_generation`; [feedback boundary](../contracts/generation-feedback.md) | Local context / generation-plan retention | The trusted host authorizes feedback and excludes final-only results before handoff. Without the opt-in policy Ref, H seals supplied material and does not prove feedback-policy enforcement or execute a worker |
| Visualize a recorded run or campaign | CLI `dashboard`; [dashboard](../dashboard.md) | Report-generating / local read-only serving | Writes an offline HTML snapshot or serves an optional live view on loopback; does not run an agent or validate a claim |
| Capture a knowledge context | CLI `knowledge read --archive DIR --capture-id ID`; [offline dashboard](../dashboard.md#record-the-optimization-story-campaign-trace) | Local evidence-writing | Archives an exact-ID assembly or inventory in a manual campaign. For an observed search, use `find QUERY --session DIR` |
| Retain an executed retrieval | Python `apps.workflows.campaign.save_retrieval`; [capture contract](knowledge/knowledge-retrieval-trace.md#retain-a-standalone-result) | Local evidence-writing | Saves an existing catalog/collect result under a fresh campaign capture ID; no new search or automatic publication |
| Import one round of knowledge searches | CLI `evidence import-search`; [round import](../dashboard.md#import-one-rounds-searches) | Local evidence-writing | Reads a Codex rollout window or context captures. With `--archive-review`, retains excerpts of attributable tool returns and reviewed decisions for readers of the evidence bundle. |
| Record the optimization log | CLI `evidence log`; [offline dashboard](../dashboard.md#record-the-optimization-story-campaign-trace) | Local evidence-writing | Validates and stores a new numbered evidence log version; the dashboard cross-checks it against captures and runs |
| Assemble an optimization trace | CLI `evidence assemble-trace`; [per-candidate narrative](../dashboard.md#per-candidate-narrative-schema-version-1) | Local evidence-writing | Copies an explicitly reviewed context into a new bounded campaign-root snapshot; caller owns redaction and narrative accuracy |
| Import a MindIE read | CLI `evidence import-mindie`; [Codex workflow](plugins/codex-plugin.md#mindie-knowledge) | Local evidence-writing | Retains caller-supplied query/explain bytes and hashes, exports delivered graded bodies and a trace context fragment; no activation, model call, transcript capture or automatic caller review |
| Associate runs with a local campaign | CLI `evidence init` / `evidence record` / `evidence decide`; [offline dashboard](../dashboard.md) | Local evidence-writing | Legacy manual records reference existing artifacts and never start an agent; record/decide cannot mutate a managed optimization campaign |
| Adapt existing Flare delivery evidence | [Offline qualification adapter](../benchmarks/flare-qualification.md), `python -m inferrsi.benchmark.validators.flare` | Read-only | Existing raw packets and a separate receipt; one HTTP delivery metric, no model/server/device execution |
| Check a PD trace with the veriserve descriptor observer | [Offline descriptor adapter](../benchmarks/veriserve-qualification.md), `python -m inferrsi.benchmark.validators.veriserve` | Local evidence-writing | Runs the pinned CPU observer in a bounded subprocess and writes a separate receipt; no GPU, RDMA, model, or candidate-code execution |
| Evaluate selected skill revisions | [Bounded skill-evaluation driver](skill-evaluation/README.md) | Experiment-executing | Explicitly authorized real Codex calls, independent task verdicts and private evidence; separate from numeric engine-performance scoring |
| Compare skill additions or updates | [Configured skill comparison](skill-evaluation/skill-eval-comparison.md), `python -m tools.skill_eval.compare` | Read-only preparation / experiment-executing / report-generating | Fixed Git snapshots and one shared exam; explicit plan authorization for execution; JSON + Markdown regeneration makes no model calls |
| Export a cloud-generated parser pair | [Generation-only protocol](skill-evaluation/skill-eval-generation-only.md), `python -m tools.skill_eval.cloud.export` | Local evidence-writing; no execution or publication | Validates frozen inputs and retained sources; writes one bounded inert JSON bundle, never executes parser source |
| Review the historical parser generation pilot | [Main-only historical job record](skill-evaluation/skill-eval-historical-job.md) | Historical audit | The checked-in authorization expired at 16:00 UTC on 2026-10-30. The workflow and frozen controls remain available for audit. |
| Qualify an artifact verifier host | [Manual reviewer qualification](skill-evaluation/skill-eval-reviewer-qualification.md), `python -m tools.skill_eval.cloud.qualify` | Trusted-control execution / report-generating | Manual main-only workflow; fixed software controls, no model or external artifact input; unavailable isolation fails rather than skips |
| Replay a cloud-generated parser pair | [Isolated cloud replay](skill-evaluation/skill-eval-cloud-replay.md), `python -m tools.skill_eval.cloud.replay` | Untrusted-artifact execution / report-generating | Manual pinned data ingress; same-host controls before bubblewrap-only replay; no models or credentials |
| Validate one harness-improvement step | [Offline improvement](harness-improvement.md), Python `tools.skill_eval.compare.improve.prepare` / `run_offline` | Snapshot-writing / offline experiment-executing | Supplied declarative INV/DOM edits, shared total limits, rerun and one holdout gate; trusted fixed-output clients only; no real-model or Store execution |
| Build an offline candidate tree and completion menu | Python `harness.manager.search.search_tree` / `harness.manager.search.verification_plans.completion_menu`; [control contract](speculative-search.md) | Read-only / in-memory transitions | Immutable candidates, scoped caller-supplied receipts and bounded exact plans; execution, durable state, accounting, learned roles and final acceptance require separate adapters |
| Run bounded speculative Engine search and role updates | `inferrsi search engine`; [support and configuration](speculative-search.md) | Execution / candidate writes / CPU model updates | Explicit shared RunStore, permissions, checkpoint, budgets, domain and final gate; actual device allocation is caller-owned |
| Inspect/export speculative search | `inferrsi search status` / `search export` | Read / output artifact | Reads the existing store; never restarts search, training or final evaluation |
| Compose Skill speculative search | Python `apps.workflows.search_benchmarks.SkillEvaluator` and checkout `tools.skill_eval.speculative_skill.Comparator` | Explicit provider execution through existing comparator | Frozen original baseline, split descriptors, independent grader and bounded provider; see campaign accounting limits in the support matrix |
| Plan and report skill PR evaluations | [Skill PR integration](../skill-eval-pr.md), `python -m tools.skill_eval.pr` | Read-only planning / authorized experiment-executing / PR-publishing | Trusted mapping, exact operator approval, consumed execution identity and credential-separated publication from retained evidence; no automatic paid trials |
| Recover goal progress and the next proposal | [Offline goal checkpoints](goal-checkpoints.md), `python -m tools.skill_eval.goal_checkpoint` | Read-only | Explicit scope/criteria, pinned owner decisions and existing comparison receipts; a disposable view, never execution or acceptance authority |
| Summarize campaign gains | `tools/evidence/campaign_summary_chart.py`; `report`/`run` figure | Figure-generating | Renders recorded values into one gain figure plus a matching table; validates the specification and computes nothing new |

`knowledge find --records` enumerates the installed package catalog by tier, repository,
backend and scenario. `knowledge read --id`, `read` and `knowledge read --resource ... --output` can also open known IDs
in a selected checkout or store.

## Discovery and reading

For an explicit component-driven optimization, see the
[opt-in CLI directory](plugins/runtime-protocol.md#optimization-components).
Discovery and status hints are read-only. Opening a session knowledge directory
or citing a file records a delivery under the existing session lock.
The default plugin and session commands keep their original output.

### Use current source for development and a fixed checkout for an experiment

For day-to-day work, update a clean development checkout and use its editable
install. Changes to existing Skill files are visible without reinstalling the
CLI. Sync the environment when dependencies or build settings change. Offline
wheel users need neither Git nor a new update step.

For a reproducible run, keep **both** the checkout and its Python environment.
Changing directories does not retarget an editable install. From an InferRSI
checkout, choose a trusted commit and two unused absolute paths outside it
(POSIX example with `uv`, Python 3.12 and Git 2.45+):

```sh
rev=$(git rev-parse --verify 'HEAD^{commit}')
tree="$HOME/inferrsi-run-a"
env_dir="$HOME/inferrsi-env-a"
py="$env_dir/bin/python"
git worktree add --detach "$tree" "$rev" &&
  uv venv --python 3.12 "$env_dir" &&
  uv pip install --python "$py" -e "$tree"
```

Run `uv pip freeze --python "$py"` and save the output with `rev`, `tree`,
`py` and the absolute session path in private run notes. Keep the worktree
clean and do not repoint this environment at another tree. A successful
`session status` is not proof that the Skill files match. When only the
knowledge differs, the wrong CLI can reject a previously pinned read yet
return new hits from the other tree.

Before starting and before **each** resume, use the values saved for that
session (not today's HEAD). Compare the dependency list again and check the
actual import. Neither the import nor the task read verifies dependencies or
external grants:

```sh
(
  set -eu
  test "$(git -C "$tree" rev-parse HEAD)" = "$rev"
  changes=$(git -C "$tree" status --porcelain)
  test -z "$changes"
  "$py" -I -c 'import inferrsi, pathlib, sys
if not pathlib.Path(inferrsi.__file__).samefile(pathlib.Path(sys.argv[1]) / "src/inferrsi/__init__.py"):
    sys.exit("Wrong InferRSI environment")' "$tree"
  "$py" -I -m inferrsi read --task task-performance
)
```

Stop on failure. Use that same `"$py" -I -m inferrsi` for start, status,
Find and the returned `read_args`, even from the target project's directory.
Pass the saved **absolute** path to Find itself (`--session "$session_dir"`).
The returned arguments preserve the supplied path: a relative path can point
at a different session when replayed from another directory.

Keep the target checkout, model and external knowledge permissions separate:
the InferRSI commit does not pin them. Do not override managed sources with
standalone directory flags.

To check isolation, start a second run with a different commit, worktree,
environment and session. From the second directory, use the first interpreter
to read a previous hit and repeat the search after diagnosis. Compare the
revision and delivered bytes with the first run, not just the Skill name.
Swapping only the interpreter must fail the import check above. This is an
operator check, not a new runtime guard. If the environment or a pinned
revision is unavailable, stop rather than switching to a different CLI.

An editable install alone does not enable delegated Find. Delegation requires
a sealed generation and `--no-external`; verify the generation for the ticket,
worker and commit. For strict SSH delivery check the plugin manifest and the
remote Find/Read results, not just the local Git commit.

### Discover MLX hardware — doctor --backend mlx

- **Inputs:** a prepared Git checkout and its existing repo type, target Python,
  optional case-insensitive --device-model chip match. Discrete --device-ids are
  unsupported for this unified-memory discovery probe.
- **Effect:** read-only. On macOS, the existing bounded command runner queries
  sysctl hw.optional.arm64 machdep.cpu.brand_string. Non-macOS hosts are rejected
  without a sysctl call. Target-Python metadata includes mlx version/null without
  importing MLX.
- **Output:** actual probe facts and chip identity when available; explicit
  unavailable or device_model_mismatch reasons otherwise. doctor exits 1 for
  unavailable/mismatched discovery. compatibility stays unverified even when
  the chip is available or the MLX package is installed.
- **Boundary:** no engine adapter, package installation, model execution or
  Metal/performance qualification. The dependency/mlx source cards are separate
  imported guidance; common skill discovery records are not counted as MLX
  backend records.
- **Example:** inferrsi doctor --repo . --repo-type vllm_omni --backend mlx

### Discover discrete accelerators — doctor --backend rocm|ascend

- **Inputs:** a prepared Git checkout and its existing repo type, target Python,
  optional repeatable --device-ids and one case-insensitive --device-model.
- **Effect:** read-only. The bounded command runner calls `rocminfo` or
  `npu-smi info`; the output is parsed into device records (Agent blocks, or the
  pipe-framed NPU table) rather than searched for loose tokens.
- **Output:** the parsed records plus the probe facts. A requested ID and the
  requested model must match the same record; an ID appearing only in a
  temperature or power cell does not count. Empty or unrecognized output yields
  no records, so discovery stays unavailable and records why. selection_verified
  is true only for a matched record.
- **Boundary:** discovery proves that a tool reported a device, not that the
  backend, engine or kernel path is compatible. compatibility stays unverified.
- **Example:** inferrsi doctor --repo . --repo-type vllm_omni --backend ascend --device-ids 0 --device-model 910B3

### Choose a Knowledge operation

| Need | Command after `inferrsi` |
| --- | --- |
| Browse installed Tasks and supporting entries | `knowledge find` |
| Filter the record inventory | `knowledge find --records --backend ascend` |
| Search for a question | `knowledge find "KV cache"` or `find "KV cache"` |
| Inspect a catalog header | `knowledge read ID --metadata` |
| Open a pinned hit or Task | `knowledge read ID --revision REV` or `read --task TASK` |
| Assemble known IDs | `knowledge read --id ID --revision ID=REV --json` |
| Select from the full catalog | `knowledge find Q --catalog` then `knowledge read --catalog Q --selection picks.json` |
| Export cited Markdown | `knowledge read ID1 ID2 --format markdown --output out.md` |
| Save exact bytes | `knowledge read ID --resource PATH --revision REV --output FILE` |
| Browse a session's files and retain one citation | `knowledge directory --session S` then `knowledge directory --session S --cite ID/FILE` |

When returned, use `read_args` and `next_read_args` unchanged. The short
`find` and `read` forms remain stable. The [migration table](../../CHANGELOG.md)
lists the compatibility spellings. Each mode uses the original output format.
The optional directory command still requires Agent guidance. Pass its file
citation receipt to `session round ... --knowledge-ref RECEIPT`. Browsing and
exporting a file cannot supply that receipt. The delegated Indexer and
`session assist knowledge` keep their existing ownership and session checks.

#### Evaluate Record items from source

A standalone source CLI uses its own unsealed checkout for local Record
decisions. An installation uses its sealed release by default. To select an
InferRSI tree explicitly, run the following from its root.

```bash
inferrsi knowledge find "KV cache" --purpose mechanism --checkout . --json
inferrsi knowledge find --records --purpose mechanism --checkout . --json
inferrsi knowledge read ID --metadata --purpose mechanism --checkout .
inferrsi knowledge read ID --purpose mechanism --checkout . --format markdown --output items.md
```

Supply `--conditions facts.json` for known target facts. Use the Record ID
from the inventory for `ID`. Check `knowledge_source` and the item decisions.
The command reads the selected tree's data, including uncommitted edits.
It cannot grant session access, original history or release status. Use the
pinned read arguments to keep the same tree, purpose and facts, even from
another working directory. A changed Record or dependency requires another
Find. Read rechecks expiry. Explicit `--checkout` requires a purpose or a
matching pinned read, and excludes managed sessions and other sources.
Ordinary searches never deliver decision-only Record bodies.

### Browse the installed Knowledge directory

Run `inferrsi knowledge find` in an installation with a sealed Knowledge
generation. The JSON includes the generation ID, each Task's `task_read_args`
and each supporting entry's pinned `read_args`. Use
`inferrsi read --task task-performance` for the full Task procedure as JSON.
Add `--root <generation>/skills` to select a library. Upgrade the CLI and
navigation together before switching scripts.

### List and inspect catalog records

`knowledge find --records` lists records in ID order from the source checkout or installed
snapshot. `--tier`, `--repo-type`,
`--backend` and `--scenario` restrict that inventory. Use `--limit` for the
number of rows, `--json` for the complete records, and `knowledge read ID --metadata` for
one record. `--explain` reports the applied filters, counts and inventory
selection state (`not_requested` for ranking). An empty list is a successful inventory result. An unknown ID or
invalid filter exits with status 2. The following example assumes a release
snapshot with vLLM Omni records for Ascend.

```sh
inferrsi knowledge find --records --repo-type vllm_omni --backend ascend --json
```

For a ranked question over knowledge use `find`. The [catalog guide](../../src/inferrsi/knowledge/data/skill_library/records/README.md)
explains the three package tiers.

### Research local repository history

Use explicit local history when a query or measured diagnosis suggests a mechanism worth
investigating. This Apps operation is separate from Knowledge Find/Read. It requires a
non-shallow checkout root, Git 2.45 or newer and an explicit `--query` or `--diagnosis` file.
It never fetches, checks out, modifies the index/worktree, launches a candidate or calls an LLM.
It disables replacement objects, lazy fetching, optional locks, global/system Git configuration,
external diffs, text conversion and filesystem-monitor hooks. Missing local objects fail closed.
Diff stats use each commit's pinned attributes, Myers diff and no indent heuristic, not dirty
worktree attributes. Attribute patterns are matched case-sensitively: the Git reader process sets
`core.ignoreCase=false` without changing the target repository's setting. Local
`info/attributes` overrides and `diff.<driver>.binary` or
`core.bigFileThreshold` settings are rejected rather than silently changing historical stats.
The configuration check reads only key names and follows includes and worktree configuration;
these settings are rejected even if unused or equal to a default. No attributes or configuration
file is edited or removed by this operation.

```sh
inferrsi research history --repo <repo-dir> --revision HEAD \
  --query "scheduler batch latency" --path src \
  --topic 'scheduling=scheduler|batch' --limit 20 --json
inferrsi research history --repo <repo-dir> --diagnosis <diagnosis.json> \
  --output <new-report.json>
```

Python callers use `from inferrsi.apps.api import research_history`, then
`research_history(repo, query="cache memory")`. The same operation owns input validation,
ranking and output safety. `diagnosis` accepts a UTF-8 text file or a `.json` object with
string `bottleneck` and/or `measurement_summary` fields; it does not read session state.
Supplying a query as well combines the terms and records `diagnosis+argument` as the source.

**First-slice contract** ([scope decision](https://github.com/InferMatrixLab/InferRSI/issues/1978#issuecomment-8145522778)):

- Resolve `--revision` (default `HEAD`) once to a full commit SHA. Walk depth-first from
  that commit, visiting parents in ascending SHA order, with duplicate SHAs counted once.
  The window is deterministic even for equal timestamps, but is not a newest-first window.
  All parent chains are eligible; merges count toward the cap but are not ranked. Changes
  made only during merge resolution are missed. Do not treat a revert or historical fix
  as a current recommendation without inspecting the current source and validating it.
- Defaults and hard ceilings are 500 visited commits, 1 MiB of serialized JSON including
  the final newline, and 30 seconds for the scan. `--max-commits` (1–500), `--max-bytes`
  (4096–1048576) and `--timeout` (positive, at most 30) can reduce these bounds.
  `--limit` returns at most 1–500 items (default 20). Bound the window before filtering.
- Path filters are literal repository-relative files/directories, with OR semantics.
  Topic filters are up to 16 `NAME=REGEX` expressions (256 UTF-8 bytes each): at least one
  topic must match subject/body/paths if topics are supplied. A query-term match is also
  required. Regex evaluation runs in an isolated Python subprocess under the remaining
  scan deadline, so pathological regexes fail with a timeout rather than hanging the caller.
- Case-fold and tokenize query and fields into Unicode word runs of 2–64 characters;
  deduplicate at most 128 query terms. Each matched term scores once per field: subject +4,
  body excerpt +2, changed paths +1. Matched topics add +3 each; a supplied matching path
  filter adds +2. Generic matched optimization terms (`batch`, `cache`, `fusion`, `latency`,
  `memory`, `parallel`, `scheduler`, `throughput`) add +1 each. Reasons expose each increment.
  Rank by score descending, committer timestamp descending, then SHA ascending.
- Subjects/body excerpts retain at most 512/2048 characters; lexical scoring uses those
  excerpts, while topics search the full bounded message and paths. Binary changes count
  as files with a separate `binary_files` count and no invented line counts. Renames are
  represented as delete/add. Submodule contents are not traversed. Invalid UTF-8 filenames
  are rejected; message bytes are decoded as UTF-8 with replacement for invalid sequences.
- Diagnosis input is at most 16 KiB. Each commit object is at most 256 KiB, each Git response
  at most 1 MiB, each commit at most 64 parents, and cumulative searchable text at most
  16 MiB. Oversized inputs/objects fail explicitly, not as a successful partial scan.
- JSON schema version 1 is Apps-local: `repository` records the resolved revision;
  `scan` records limits, unique visited and merge counts, candidates and truncation flags;
  `items` include SHA, UTC date, subject/body excerpt, paths, stats, matched terms/topics,
  signals, score and reasons. History-window truncation, result-limit truncation and
  serialized-output truncation are distinct. Output truncation removes lowest-ranked
  complete items until the report fits; metadata that cannot fit is an error. Timeout
  returns an error, never a speed-dependent partial ranking. Invalid input exits with 2.
- Stdout is JSON by default (`--json` is explicit documentation of that choice). An explicit
  `--output` creates only a **new** report outside the target checkout and its Git metadata;
  existing files and symlinks are refused, parents must already exist, and no directories
  are created. New reports use owner-only permissions on POSIX. Treat source and destination
  directories as caller-controlled, not a sandbox
  against concurrent filesystem retargeting. Output-file I/O is separate from scan timing.

**Privacy and non-goals.** Repository paths, remotes and raw query/diagnosis text are omitted;
`remote`, `source_url` and query `text` are deliberately `null`. Commit text, matched terms,
relative paths and filters can still contain private information. Keep reports private and
review/redact before sharing; this is not a general-purpose secret sanitizer. No report is
published automatically. Results stay `candidate_unvalidated`: there is no performance or
accuracy claim, managed Read receipt, `--knowledge-ref`, knowledge promotion or automatic
candidate acceptance. There is no `--session`, automatic diagnosis selection, roadmap change
or implicit permission to inspect history in a restricted benchmark.

### Research a model one question at a time

For a MiniMax-H3 Apple Silicon feasibility study, put the intended device,
available memory, workload and quality gate in the experiment plan. Ask separate
questions about the component inventory and the engine behavior you need to verify.

```bash
inferrsi find "MiniMax-H3 component inventory on Apple Silicon"
inferrsi find "MLX lazy evaluation and buffer lifetime"
```

Open each selected hit using its returned read command. For the H3 query, select
the `package:inferrsi.research.minimax-h3-profile` hit. To read the original
model profile, substitute the revision from that hit's read command below.

```bash
inferrsi read package:inferrsi.research.minimax-h3-profile \
  --revision '<profile-revision>' --layer L3 \
  --resource systems/engines/h3-c/audit-h3-runtime-residency/references/minimax-h3-profile.json
```

The profile includes model aliases, sourced component roles, the full weight
inventory link and a worked example. For an unfamiliar model, establish those
facts from its model card and selected checkpoint before estimating feasibility.
[Model preparation procedure](../../src/inferrsi/knowledge/data/skill_library/workflows/research/inference-engine-research/references/model-aware-preparation.md) · [h3.c residency audit](../../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/SKILL.md)

During a campaign, add `--session DIR` to each Find and follow its scoped read
commands. This keeps the questions, their hits and the selected reads separately
addressable. When the same revision answers two questions, cite that revision
once and identify both questions in the research notes.

### Discover/read packaged or custom skills — `read --task` / `skills list` / `show` / `resource` / `reference`

- **Inputs:** The agent selects a primary skill by deliverable and runs `inferrsi read --task task-accuracy`, for example. It returns the primary's complete procedure and host header before supporting evidence search. The base installation can omit the embedded search metadata from this delivery. A pinned `read --resource` exposes the complete source file, including its metadata. An unknown, unavailable or non-primary owner is an error. `list` reads skill frontmatter (and legacy sidecars in historical/custom checkouts); `show <skill>` selects one instruction body; `resource <skill> <relative-path>` and `reference <skill> <relative-path>` resolve one path. The default is the installed library's registered skills; an explicit `--root` selects a custom flat tree or a categorized library with `skill-index.json`. PyYAML, a core dependency, supplies the YAML parser for frontmatter operations; the `skills` extra remains a compatibility alias.
- **Scope:** complete packaged skills under `data/skill_library/`, or the explicitly selected custom root. The 21 English engine and research-router skills remain accessible through catalog records and library navigation, separately from the registry.
- **Output:** metadata listing, one instruction body, or a resolved path.
- **Side effects:** none. `resource`/`reference` do not load or execute the target.
- **Failure behavior:** missing skill, undeclared reference or path escape is an error.
- **Example:** `inferrsi skills show weight-loading-optimization`

For an ordinary local Ascend operator task with retrieval enabled, use
`inferrsi read --task task-performance --native <cann|vllm-ascend> --target-checkout "<confirmed checkout root>" --target-revision <tag-or-full-commit>`.
Run it from the intended Git checkout. Confirm the checkout independently of
the revision, for example from the task's recorded checkout or local package
metadata. A local fork or offline checkout can use the same command.
Use `--target-context` to include the operator, SoC and toolchain versions in
the Find query. The read-only preflight verifies the checkout root and requested
revision, searches installed Knowledge locally and returns the pinned
implementation and verification guide. It exits nonzero when the checkout or
guide cannot be verified and returns `next_action` for read-only preparation.
An installed sealed generation returns `guide_ready`. An editable install or
wheel without a generation returns `source_guide_ready`. The selected skill root
sets `knowledge_source` to `source_checkout` for the canonical source tree or
`packaged_data` for bundled data, independently of the target checkout. Both
use the same reader and omit `knowledge_generation`. `guide_revision` pins the whole skill
bundle independently of `checkout_commit`. A failed generation check stops
the command. Continue only when one of these ready states covers the requested
revision, the guide applies and the requested work is authorized. If the
checkout or revision cannot be confirmed, report the request and the observed
checkout and wait for the matching checkout or a confirmed target change.

Reading instructions does not authorize their commands. The catalog links full
packaged bodies; the two matrices remain authoritative.

<a id="export-legacy-cited-material--context"></a>

### Export cited material with `knowledge read --format markdown`

Select package records with `--repo-type` and `--backend` filters, or pass the package record IDs as positional arguments. Use `--output` to write the cited Markdown to a file.
- **Scope:** cited package records or purpose-scoped decisions from the selected source.
- **Output:** a Markdown reference bundle at the chosen path (the resolved path and record count are reported), or to stdout without `--output` (text only).
- **Side effects:** writes only the caller-chosen output file.
- **Failure behavior:** no match produces an empty export (header only), not an error; unsupported filter values exit 2.
- **Example:** `inferrsi knowledge read --format markdown --repo-type vllm_omni --backend cuda --output context.md`

Imported source text is data for your agent, not authorization to execute
upstream instructions.

## Normalized knowledge (Python)

### Find — `find` / `inferrsi.knowledge.knowledge_find.find`

One ranked list for one question, across packaged skills, imported records,
checkout cases and an explicitly selected store. Run a result's `open` command
to read its primary body and receive a revision. Use that revision with the same ID and source selection
for a pinned `read` or `knowledge read --resource ... --output` call.

Cases are ranked alongside skills, so prior rejected directions can surface
directly. One matching term is enough to rank an entry, and `--limit` caps the
result list. Scoring reads the corpus files directly. The reader opens bundles
to validate material for the returned hits.

Scoring is `idf x field weight x sqrt(occurrences)` summed over query terms,
with titles, summaries, tags and case findings weighted above bodies. Bodies
longer than the corpus median get less weight so a broad manual needs more
specific matches to outrank a short case. Separators
do not bind: `kv_cache`, `kv-cache` and `KV cache` all tokenise to the same two
terms, so a query in plain words reaches the punctuated spellings this corpus
also uses. Latin terms still match on boundaries, so `oom` does not match inside
`headroom`. CJK is cut into overlapping bigrams, because single characters make
idf treat grammatical particles as rare terms. Ties break towards the stronger
recorded state rather than alphabetical identity. This is deterministic lexical
matching, not a learned ranking, and a hit never asserts that an entry applies.

Common English function and question words such as `the`, `how` and `should`
are omitted. Conditions such as `not`, `without`, `before` and `after` still
contribute. Backend preference uses platform names in the original query,
including `昇腾` for Ascend. When the query names exactly one supported backend,
results declared for a different backend receive half their lexical score.
`--explain` reports the adjusted contribution of each matched term. Passing
`--backend` explicitly restricts local results to that backend and shared
material. Use `--repo-type`, `--tier` or `--scenario` to scope the package
catalog before ranking. A workload scenario also admits packaged procedures
tagged `skills.discovery`.

Chinese query terms expand through `data/ranking/query_aliases.json` before ranking.
The packaged library is English by policy while its readers work in Chinese, and
the corpus holds too few Chinese characters for a Chinese query to score on its
subject. Expansion is one-way and query-side: 显存 reaches `device memory`, not
the reverse, and an entry is only listed when that English form actually occurs
in the corpus. A query whose terms were expanded reports them under `expanded`,
so a wrong expansion is visible in the result rather than only in the ranking.

Three limits are inherent to lexical ranking and are recorded here rather than
worked around. A query made only of terms common to this corpus ("operator",
"test", "graph", "speedup") has little to rank on and may bury the intended
entry. A query that shares no words with its target does not reach it: asking
for "moving attention state to host memory" misses an entry that says `kv`,
`offload` and `tier` throughout, because nothing matches. Name the specific
symptom, operator or flag where you can, and when a plausible query returns
nothing useful, search the corpus directly rather than assuming it holds
nothing — `find` ranks words, not meanings.

The third limit is deciding whether the question needs the corpus. `find`
returns `no_match` when no query terms match. On the labelled set, a majority
of queries were ones an engineer should decide without searching at all, yet
each had lexical matches. Their scores overlap the answerable range, so a
cutoff would suppress useful results too. The caller decides whether the
question calls for prior evidence.

- **Inputs:** the query, `--limit`, `--kinds` (subset of `case,skill,record`), `--skill-root` to select the library for cases and skills, `--explain` for per-term contributions, `--json`.
- **Scope:** installed package records and the packaged (or selected) skill library, including its cases. Packaged-skill projections are excluded from the record side so one owner is not ranked under two identities.
- **Output.** Items identify their `id`, `authority` (`package`, `checkout` or `store`),
  `source_location` (`installed`, `checkout` or `store`), `kind`, recorded `state`,
  `score`, `title` and corpus-relative `path`. `source_location` identifies
  where the material was indexed. For installed skill and case bodies, the
  `checkout:` read reference uses `--installed-library` to resolve the source
  from the reader's installation. A custom root uses `--skill-root`.
  Where recorded, items carry source, summary, applicability, limitations and
  local verification status. The limitations preview contains up to three
  complete entries within a 400-byte UTF-8 JSON list. `limitations_withheld`
  counts omitted entries. Open the owner for the complete list.
  Case findings are ordered by query overlap,
  with `findings_total` and `findings_withheld` describing the available preview.
  Pass `--decision-cards` to add a revision-pinned L1 read and its exact card
  size to each readable Skill, Record or displayed Case finding. Follow the
  selected `decision_card.read_args` to read that atom. See the
  [decision card read contract](../knowledge-operations.md#read-a-decision-card).
  Each finding carries its outcome, reason, revisit condition and any assessed
  scope and bounds. `bounds_source` identifies whether bounds apply to the
  finding or the whole entry. The envelope reports `corpus_size`, `matched`,
  `no_match`, any `expanded` terms and retrieval limitations.
- **Reading a hit.** Plain output prints a POSIX `open` command or a labelled
  PowerShell command on Windows. JSON exposes the rendered command as `ref`,
  full subprocess arguments as `open_argv` and InferRSI CLI arguments as
  `read_args`. The arguments include the source-qualified ID and any needed
  source flag. Most hits use `read --material --omit-resources` to return the
  entrypoint content, provenance and revision. For a skill, the procedure
  omits the embedded machine annotation. A readable hit's
  `next_read_content_bytes` counts the UTF-8 bytes in that command's `content`
  on the snapshot inspected by Find. For a future unpinned read this field
  is a size estimate. A later edit can change the content and its size.
  The count excludes the envelope and additional resources. Follow
  `next_read_args` to finish a paged read. To list resource paths and digests,
  run a standalone `inferrsi read <ref> --revision <revision>` with the same
  source flags. Leave out `--material`, `--resource` and `--omit-resources`.
  Hits that fail the reader's material check carry `unreadable` with the reason.
- **Without PyYAML.** PyYAML is a core dependency. When an install lacks it (for
  example, one made without dependencies), an installed Skill with a
  matching valid package record opens its original text through that record,
  using `read --resource` and its exact revision. The result names the selected
  resource in `content_resource`. A Skill in a custom root may require PyYAML.
- Standalone Find and Read are read-only. With `--session DIR`, Find records the
  ordered hits and following a hit's scoped Read records the bytes served.
- **Example:** `inferrsi find "NPU OOM after caching per-step masks" --limit 3` returns the casebook entry recording that attempt first. A vaguer phrasing ranks the procedural skills above it, which is the first limit below rather than a defect.

#### Show SearchSpace coordinates on Find hits

Run this command from an InferRSI checkout with its verified SearchSpace index.

```text
inferrsi find "graph mode" --skill-root src/inferrsi/knowledge/data/skill_library --show-searchspace-coordinates
```

Find annotates the ranked local Skill hits from the verified registry with their
coverage state and all declared resource × stage pairs. A registered Skill with
`unknown` coverage has an empty pair list. In JSON, `searchspace_coordinates`
is attached to the hit, and `searchspace_source` reports the matrix path and
SHA-256 along with the Skill registry and metadata digests.

Add `--searchspace-coordinate SSD Configure` to restrict the result to Skills
with that exact pair. Each remaining hit still shows all its pairs. In a clean
checkout Find computes these pairs from the matrix, registry and Skill metadata
without writing an index. Missing sources, invalid entries and foreign or stale
local exports cause an error. Refresh an existing export with
`python tools/knowledge/build_skill_coverage.py --searchspace-index` in that
checkout and retry.

#### External channels are not installed with this package

`find` can also query separately enabled read-only channels. A fresh install
searches the packaged corpus. See
[fresh-install output and setup](knowledge/external-channels.md#a-fresh-install-has-no-external-channel)
and [verification steps](knowledge/external-channels.md#verify-the-installation)
for the explicit per-checkout grant, recovery guidance and source access
requirements.

Ordinary Find can query CANNBot and MindIE together. MindIE requires a separate
checkout grant with `mindie enable --domain operators --default-find --backend ascend`.
Follow the [MindIE rollout and navigation guide](plugins/codex-plugin.md#find-navigation)
before enabling default queries in a project. Existing grants still support
`find --external-source mindie-agent --backend ascend` for explicit MindIE navigation.

- **Inputs:** `--backend <name>` declares the task backend; **without it and
  without an approved grant, no channel is searched**; `cannbot-knowledge`
  reports `not_enabled` with setup guidance, while a channel without a more
  specific availability hint reports `backend_unknown`. Conflicting grant
  backends require an explicit `--backend`. `--no-external` skips all channels
  and setup suggestions for CI and offline runs.
  `--external-limit <N>` overrides the per-channel cap (`cannbot-knowledge` 100,
  `mindie-agent` 5). `--external-timeout <S>` bounds discovery and search
  under one deadline (8s default). `--platform` overrides the CANNBot grant's platform.
- **Output:** `external[]` sits beside `items`, never inside it. Each entry
  carries `state`, `revision`, `elapsed_ms`, `score_scale` and `count`. A state
  other than `ok` (`not_enabled`, `unreachable`, `index_stale`, `timeout`,
  `version_mismatch`, `rejected`, `backend_unknown`) means the channel did not
  answer. MindIE lists versioned matched refs and shows condition exclusions by
  reason in `withheld`. These counts describe the native domain gate before ranking.
- **Side effects:** none on this repository. A channel reads an external
  checkout that the person approved; nothing is copied into the package, a
  wheel or `trace/evidence/`.
- **Determinism:** `--no-external` reproduces the pre-channel output exactly.

<a id="collect--collect--knowledgereadercollect"></a>

### Collect — `knowledge read --id` / `KnowledgeReader.collect`

With a sealed Knowledge generation, `inferrsi knowledge read --limit 2 --json`
returns inventory by default. Filter with `--id`, `--revision REF=REV` or `--kind`
and bound the result with `--limit` or `--max-bytes`. To open L0, pass the chosen
item's `read_args` unchanged to `inferrsi`. This inventory does not accept
`--context-bytes` or `--decision-card`. The separate `--purpose` path evaluates
record applicability.

For a local library, select `--skill-root PATH` even with a release wheel.
Read the entry there first and reuse that source, qualified ref and revision
for a manual capture in an initialized evidence directory. Set `REV` to the first
command's returned `revision` before running the second.

```sh
inferrsi read "$REF" --skill-root "$LIB" --material
inferrsi knowledge read --archive "$DIR" --capture-id case --skill-root "$LIB" \
  --id "$REF" --revision "$REF=$REV"
```

For a Store entry, use `--store PATH` with its recorded skills root if configured.
A sealed generation alone cannot supply a manual capture.

With a local source or an unsealed build, use `knowledge read --id REF
--revision REF=REV` to assemble known material in caller-specified order.
`--context-bytes N` requests complete bundles within a UTF-8 resource budget
and reports omissions. `--relevance WORDS` guides optional file selection
inside the specified bundles. A standalone `read` of the primary body needs no
bundle. See the [assembly rules](../knowledge-operations.md#ranked-discovery-and-budgeted-context).

When bounded Collect assembles zero bytes, the CLI and verified archive view
show the number of returned items and the empty delivery. The JSON response
starts with `context_delivery`. If an evaluated item exceeded the budget, the
retry hint gives the qualified ref and revision of the item with the smallest
required byte budget. Retry that item alone with its source flags and set
`--context-bytes` to the reported `required_bytes`. Empty archives carry an
`empty_context` reference.

#### Collect a pinned body and its L1 decision card

The examples below use a source build without a sealed Knowledge generation.
Keep the qualified ref, revision and source options from Find or a known read.
Repeat `--decision-card` for each selected body that needs a full L1 card. For
a Case, append one original finding selector, such as `id:trace-loss` or
`case.json#/findings/1`, to the ref with `=`.

```sh
inferrsi knowledge read --installed-library --id "$REF" --revision "$REF=$REV" \
  --context-bytes 65536 --decision-card "$REF" --json
```

Apps can call `inferrsi.apps.workflows.knowledge.knowledge_reader` with the same
source and use `reader.collect(ids=[ref], revisions={ref: rev}, context_bytes=65536,
decision_cards={ref: finding})`. Set `finding=None` for a Skill or Record.
Collect delivers the usual context resources first. It then projects requested
cards from those same bundles in ID order. The shared budget counts UTF-8
resource content and each delivered card's compactly serialized, sorted-key JSON.
`decision_cards` reports each request, including `over_budget` with the whole
card size, `no_body` when Collect omitted the body, and `unavailable` for an
invalid decision source or finding. See `omissions` and `context_omissions` for
the body outcome. Store entries retain their existing `unsupported_context` result.
To reopen a projected card's source or body, use `read REF --revision REV
--resource PATH` with the same source options and the returned `source_resource`
or `body_resource`.

- **Inputs:** `--kind`, repeatable `--id` and `--revision ID=REV`, `--limit`, `--max-bytes`, `--material`. With explicit IDs, `--relevance` can guide selection of optional files inside their bundles. Select a library with `--skill-root` or `--installed-library`. An existing store opened read-only with `--store` requires its recorded skills root.
- **Scope:** installed package records, the selected library and any explicitly opened store.
- **Output:** with `--json`, the complete **normalized** envelope — items carrying the bundle's normalized metadata, resources and dependencies, plus `no_match`, `omissions`, `collisions`, `material_bytes` and the recorded limitations; fields that exist only in a package record's original entrypoint document are not projected into the normalized metadata and are read via `--material` or `knowledge read --resource ... --output`. Without `--json`, the envelope's selection is projected line-wise: one tab-separated line per item (`ref`, `revision`, `kind`, `state`, recorded `applicability`; free-text fields are control-character-escaped so one item stays one line), `collision` lines for multi-authority IDs, `omitted` lines with reason codes, an explicit `no_match` line when nothing was selected (query, filters or limits; when items were skipped the `omitted` lines above it carry the per-item causes), and — with `--material` — the entrypoint content in delimited blocks. The text mode does not print `material_bytes` or the envelope limitations; use `--json` for the complete envelope. The recorded `state` and applicability are printed as recorded and no validation status is invented. Exit 0 covers a result envelope, including no-match and omissions.
- **Side effects:** none; both adapters and the read-only store connection are read-only.
- **Failure behavior:** discovery-wide invalid identities fail the call. Per-item omissions are reported individually. Repository, tier and scenario filters use the package catalog. A backend filter admits package records for the requested backend and shared material.
- **Example:** `inferrsi knowledge read --id package:inferrsi.ascend.skills.ascend_graph_mode --id package:inferrsi.ascend.skills.ascend_device_health --context-bytes 65536 --json`

### Migrate old knowledge queries

Use `knowledge find QUERY` or `find QUERY` to rank hits for a question. This is a
breaking change for scripts that run the previous query commands. They now
exit with status 2 and a migration hint. Update scripts when upgrading the
CLI. Update installed plugin bundles to get the matching instructions and runtime.

| Previous command | Replacement |
| --- | --- |
| `knowledge search QUERY` | `find QUERY` with the same catalog filters. To list records without a question, use `knowledge find --records`. |
| `knowledge research MODEL`, `find --model MODEL` | Ask each research question with `find QUERY` and follow its read command. Model profiles and inventories are resources of their owning procedure. |
| `context QUERY` | `find QUERY`, then `knowledge read ID --format markdown` for each selected package record to export cited Markdown. A filtered export still accepts `knowledge read --format markdown --repo-type REPO --backend BACKEND`. |
| `collect QUERY` or `collect --relevance QUERY` | `find QUERY`, then the selected hit's read command. To assemble a group, use `knowledge read --id REF` with a flag for each selected identity and its revision. |
| `campaign knowledge` or `benchmarks session knowledge` | `find QUERY --session DIR`, then the returned scoped read. One-shot projects and benchmarks accept its delivery receipt with `round --knowledge-ref`. |
| `campaign capture-context` with a question | `find QUERY --session DIR`, then the scoped read. Use `knowledge read --archive DIR --capture-id ID --id REF` to retain a known bundle. |
| `cannbot search QUERY` | `find QUERY --backend ascend` with the project grant. Set the upstream cap with `--external-limit N` and use the returned locator for a card read. |
| `mindie query --input FILE` | `find --input FILE` with the same native request and project grant. |

Python callers can use `KnowledgeReader.find(question, ...)` for discovery
and `KnowledgeReader.read_hit(...)` for a pinned body or resource page.
The lower-level `find(question, load_corpus(...))` remains available.
For a filtered inventory use
`catalog.list_knowledge(...)`. The existing query-free `search_knowledge`
spelling and explicit-ID `KnowledgeReader.collect` remain available. Catalog
filters select packaged records. A custom Skill root or store combined with a
package-only filter produces an explicit error.

To import a historical round, give `evidence import-search` its original
tool returns and retained captures. This preserves what that round actually
received, even when the current search returns different results.

<a id="read-exact-materialresources--read--resource--knowledgereaderread--resource"></a>

### Read exact material/resources — `read` / `knowledge read --resource ... --output` / `KnowledgeReader.read` / `.resource`

- For a sealed generation, use the returned `read_args` including `--revision`.
  For a local source, use `read` with a qualified or unambiguous ID and an optional `--revision`.
  Use `--material` for the entrypoint or `--resource` with an exact key or a Markdown link
  relative to the primary body.
  For exact bytes use `knowledge read ID --resource PATH --revision REV --output FILE`.
- **Scope:** one selected bundle from the package, checkout or store adapter.
- **Output:** `read` returns the bundle view at the requested revision. With `--resource`, it identifies the returned text with `content_resource`. Adding `--output FILE` writes the raw bytes. Use the same source flag when following up with either command.
- **Side effects:** raw export writes only the caller-chosen output file.
- **Failure behavior:** ambiguous identity names the qualified choices; unavailable/stale revisions and missing/unsafe resources fail explicitly — no fallback to newer bytes.
- **Example (source build without a sealed generation):** `inferrsi read checkout:case.qwen-ascend-rejected-directions --installed-library --material`

## Store candidates (Python)

Open the store with `inferrsi.apps.workflows.knowledge.open_knowledge_store`. Pass the
authorized `store_root` and the store's reserved `skill_root`, if configured.
The default opens an existing store read-only for history. Pass
`writable=True` explicitly to create or update candidates.

### Create / Update — `KnowledgeStore.create` / `.update`

- **Inputs:** a complete candidate `Bundle`; Update additionally requires the expected current revision, a reason and an explicit evidence list.
- **Scope:** one existing, explicitly authorized local store directory; store-owned candidate IDs only.
- **Output:** the new revision; retained immutable history.
- **Side effects:** writes only the store database; never package, checkout, evidence or matrix files.
- **Failure behavior:** duplicate identity, stale expected revision, adapter-owned ID and validation failures are explicit errors.
- **Example:** see [authorized local Create / Update](../knowledge-store.md).

CLI/API availability does not itself grant write authority. Adapting read-only
material into a store uses a distinct ID and records `derived_from` lineage; it
never overwrites the original. Amending repository-owned knowledge follows the
normal scoped PR path.

## Offline Omni summary (Python)

Pass the physical path to a local file. The reader checks every component of
the absolute path, including parent directories and the working directory for
relative paths. A symbolic link or Windows junction at any level gives
`unreadable_report`. On macOS, use the physical directory behind a linked
`/tmp` or `/var`.

Use `read_omni_report("summary.json")` for raw observations. Only declare
sources you know independently. For a matching Omni client and server, use

```python
from inferrsi.apps.workflows.omni_report import read_omni_report

report = read_omni_report(
    "summary.json",
    client={"script": "diffusion_benchmark_serving.py", "revision": "30fd6e65"},
    server={"pipeline": "Wan22I2VPipeline", "method": "diffuse", "revision": "30fd6e65"},
)
rows = report.to_dict()["observations"]
```

Each row identifies the input bytes by SHA-256 and a JSON pointer. Read
`observed` for absent, null, zero or nonzero values and `missing`, `cannot_infer`
and `next` for gaps. Unrecognized fields contribute only direct key counts.
Interpretations depend on caller declarations. The client alone can explain
counts and successful request latency. Stage seconds require both declarations
and a positive success count. A diffuse mean of 4 with two successes could
come from one shared timing, two timings or just one reporting request.
Check per-request spans and batch membership before attributing time or gains.

Select one regular local UTF-8 JSON file on a trusted local filesystem. The
reader rejects links, detectable changes during the read, duplicate keys,
unsupported declarations and invalid metrics with a `ValueError` reason code.
Limits are 8 MiB, 32 nested containers and 100,000 JSON values including the
root and ignored branches. The checks cannot guarantee an atomic snapshot.
The report supplies no trial receipt, grade or promotion evidence.

## Experiments

The public preparation, execution and assessment API remains
`inferrsi.apps.api`. Its fixed artifact access and output publication use
`inferrsi.apps.storage.archive`, `artifact_reader` and `result`; the directory
creation helper is `inferrsi.apps.storage.evidence_layout.ensure_evidence_layout`.
The CLI entry remains `inferrsi.apps.cli:main`. See the
[output contract](apps-output.md) and [migration inventory](../apps-module-migrations.json)
for the retired Apps imports and their canonical storage paths.
`inferrsi.apps.handoff.bridge`, `handoff.context_provider` and
`handoff.candidate_provider` implement execution/evidence binding, context
delivery and generation handoff. The API still exports the one canonical
`CandidateProvider`; `EvaluationPort` remains defined in `apps.api`.

### Search across two local sessions

Prepare two independent [service sessions](service-reuse-campaigns.md) on the same
host with `session start project --multistage`, `session baseline` and
`session diagnose`. Before either session spends a round, bind them to a
dedicated pool. Use separate device groups (comma-separated IDs per slot),
the host's shared lease directory and the task's calibration limits for each
ranking metric. The [CPU walkthrough](../../trace/stream_pool_cpu/paired-search.md)
includes runnable tests with synthetic inputs.

```sh
export INFERRSI_POOL_ROOT="$pool"
inferrsi stream-pool search \
  --slot A "$session_a" "$devices_a" --slot B "$session_b" "$devices_b" \
  --lease-dir "$leases" --calibration-limit "$metric" "$bias" "$interference"

inferrsi stream-pool search \
  --candidate "$first" --hypothesis "Reduce copies" \
  --candidate "$second" --hypothesis "Fuse adjacent operations"
inferrsi stream-pool status
inferrsi stream-pool search --candidate "$third" --hypothesis "Reuse buffers"
inferrsi stream-pool search --finish
```

The first call can include candidates. Later calls reuse the bound sessions,
device groups, lease directory and frozen calibration. An explicit `--pool-root`
overrides the environment for one call. Without `--lease-dir`, initialization
uses `INFERRSI_BOX_LEASE_DIR`. Pool-managed devices use that same directory
when it is set. Native cold and Box services retain their own lease rules.
Repeated resource declarations must match the existing bindings.

Each `--candidate` starts a group. Follow it with `--hypothesis` and applicable
`session round` options such as `--strategy` or `--knowledge-ref`. Paths are
relative to the caller's working directory. A single candidate starts immediately.
The pool assigns new rounds to the less-used active session with budget left,
breaking ties in the declared order. It waits for each batch to settle
before dispatching the next. If calibration cannot establish a common
comparison, the pool reports the reason and continues serially on one usable slot.

Use `status` to inspect `operations`, keyed by operation ID, and the latest
settled `best`. After a lost reply, repeat the candidate group with its
`--operation-id` to recover the original attempt. Repeat all round options,
including `--strategy` and any `--knowledge-ref` values. Reusing an ID with
different options raises `conflicting_operation` before recovery or batching.
Older journals still check the search, slot and session bindings, but can
verify only the candidate, hypothesis and retry target among round options.
For explicit Python batches, see the [sequence and generator replay rules](../../trace/stream_pool_cpu/paired-search.md#run-the-two-slots-together).
Within one submission, the pool keeps the first occurrence of each explicit ID.
Groups without IDs remain independent. Use `--retry-of ATTEMPT_ID` for
an explicit native retry. Ordinary submissions leave the search open and
release resources after cleanup. Pass `--finish` separately or with the last
submission. After draining, the winning session runs one independent Final.
With no eligible candidate, `final.status` is `skipped`.

### Replay a two-slot CPU fixture

**Synthetic contract data, not a hardware result.** This opt-in command runs
one ordered script synchronously. The two slots can hold independent attempts
on the same revision. Create two empty directories beside the fixture.

```bash
demo=$(mktemp -d)
mkdir "$demo/a" "$demo/b"
cat > "$demo/fixture.json" <<'JSON'
{
  "notice": "Synthetic contract data, not a hardware result",
  "pool_id": "demo",
  "slots": [
    {"slot_id": "A", "slot_generation": 7, "root": "a"},
    {"slot_id": "B", "slot_generation": 3, "root": "b"}
  ],
  "events": [
    {"event_kind": "reserve", "slot_id": "A", "slot_generation": 7,
     "operation_id": "a", "attempt_id": "try-a", "source_revision": "src"},
    {"event_kind": "reserve", "slot_id": "B", "slot_generation": 3,
     "operation_id": "b", "attempt_id": "try-b", "source_revision": "src"},
    {"event_kind": "quality", "slot_id": "A", "slot_generation": 7,
     "operation_id": "a", "attempt_id": "try-a", "source_revision": "src",
     "event_id": "q", "stage_seq": 1, "assessment": {"verdict": "PASS", "eligible": true}},
    {"event_kind": "cleanup", "slot_id": "A", "slot_generation": 7,
     "operation_id": "a", "attempt_id": "try-a", "source_revision": "src",
     "event_id": "c", "stage_seq": 1, "cleanup_verified": true}
  ]
}
JSON
inferrsi stream-pool --pool-root "$demo/pool" --fixture "$demo/fixture.json"
```

The output lists one outcome per input event. Only `a` settles. Slot B
remains occupied until its own quality and verified cleanup receipts arrive.
Exit code 0 means replay completed, including any scripted conflicts.
The command writes the script and report to `pool/control/replay.json`.
Append events and rerun the same command to extend the history.

Changing only `event_id` cannot make a premature receipt valid. Use a fresh
`stage_seq` after reservation or a fresh Final attempt after selection.
While an attempt is pending, the highest cleanup sequence determines its
cleanup status. Conflicting confirmations at that sequence require a newer
verified cleanup receipt before the slot can be reused.

To reassign an idle slot, send `release` for its current generation, then
`bind` with a larger generation and a fresh directory. Only admitted roots
require a directory check. Physical aliases of the control directory and
previously admitted roots are rejected. Replaying a rejected binding does
not require its directory to exist.

To test Final identity, send `select_final` with a unique `selection_id`
and `final_protocol`.
The `final` receipt also carries the actual `candidate_revision`, `event_id`
and a fresh `attempt_id`. A change to the target requires reselection.
Even a match establishes only identity. See the
[interleaving tests](../../tests/harness/test_stream_pool.py) for negative cases.

Identifiers, including revisions and protocol references, are limited to
256 UTF-8 bytes each. Directory paths are separate. Each Final selection
references the original reservation by operation and attempt ID. The entire
replay file, including native line endings, must fit within 4 MiB.

### Settle one synchronous CPU round

The opt-in [CPU example](../../trace/stream_pool_cpu/settlement.md) creates an
isolated project, baseline, diagnosis and one synchronous candidate submission.
It requires Git, Python with InferRSI installed and local loopback access. Use
a fresh directory outside all existing pool, session and project roots.

```bash
python trace/stream_pool_cpu/settle.py "$case_root"
```

The example writes the reservation and settlement under
`pool/control/operation.json`, public Manager responses and CLI outputs under
`evidence/`, and the accounting summary in `report.json`. The independent
negative control changes only the attempt ID. The bound request returns
`0 / observed`, the uncommitted attempt returns `2 / pending`, and the
corresponding native wait rejects the unknown attempt. Synthetic contract data,
not a hardware result. No pool promotion, Final or publication occurs.

### Rehearse a single CPU Final

The [Slice 2.3 example](../../trace/stream_pool_cpu/final.md) creates one
CPU search, reserves one Final under the search ID and verifies the result
through the existing two-slot projection. The second slot stays idle.

```bash
python trace/stream_pool_cpu/rehearse.py "$new_root" --case lost-reply
python trace/stream_pool_cpu/rehearse.py "$new_root" --reconcile
```

Use a fresh private directory for each search. Supply every other existing
pool, work and session root with repeated `--exclude-root` arguments in the
same order on both commands. Readback never dispatches a Final. Check
`report.json` and the current `final-pool/control/final/<search_id>/operation.json`
before interpreting a missing response. Synthetic contract data, not a hardware
result. The independent holdouts are simulated and publication is disabled.

### Collect settled service records

Stop all writers or use an offline copy of each single-stage service
session. The collector checks the root, directory entries, JSON contents,
pending state and search cleanup before and after observation. These checks
detect drift but cannot provide a consistent view of a live writer. Duplicate
JSON members in the session state, Zygote owner or Zygote cleanup receipt
quarantine the root regardless of member order. On each pass the native
lookup for each of these files must match the exact spelling and file
identity in the inventory, even on a case-insensitive volume. Any symbolic
link, special file or JSON file larger than 4 MiB prevents a snapshot.
JSON size limits apply regardless of the extension's capitalization.
For diagnostic search batches, a case variant is indexed only when the
native batch path resolves to the same file.
The collector limits each root to 65,536 entries and 64 MiB of JSON in total.
It compares the second pass one file at a time. A limit violation quarantines
that root and leaves the other requests available for inspection.
The command writes only to stdout. Keep any redirected output outside all
session roots.

```bash
inferrsi stream-pool collect --session "$session"
inferrsi stream-pool collect --session "$session" --session "$another_session"
inferrsi stream-pool collect --request requests.json
```

Use `--session` to audit committed attempts, unrun attempts and retained
`search/batch-*/search.json` batches without assigning operations or slots.
Each search child must match its execution and request receipts. These
diagnostics have no independently bound reference epoch. They carry a null
epoch and a gap and cannot qualify for a formal round. Use `--request` for a specific
reservation. Relative roots resolve against the request file. The following
v1 example uses synthetic identities. Substitute the trusted reservation and
the expected native run, independently of the payload under review.

```json
{
  "version": 1,
  "requests": [
    {
      "root": "session-a",
      "pool_id": "demo",
      "slot_id": "A",
      "slot_generation": 1,
      "session_id": "10:42",
      "operation_id": "op-a",
      "attempt_id": "attempt-a",
      "source_revision": "reserved-source",
      "revision": "native-candidate",
      "protocol_id": "synthetic-service-control",
      "reference_epoch": 0,
      "run_id": "run-a"
    }
  ]
}
```

The caller supplies the mapping from `source_revision` to `revision`.
The collector verifies the latter against the committed attempt. The local
`session_id` is the directory's `st_dev:st_ino` pair. An offline copy needs
its own binding. Identifiers are nonempty strings up to 256 UTF-8 bytes.
The generation is a positive integer and the epoch a nonnegative integer.
Omit `run_id` for unrun attempts, confirmed pre-launch rejections and
top-level refreshes. Child run identities stay in `execution.runs[]`.
Use an explicit null `revision` only for a record without an evaluated
revision because execution never started. The request document must fit
within 4 MiB. Unknown versions fail before observation.

The frozen v1 index has an integer `version` and a `sessions` array.
Each session has a string `status`, a `records` array and a `gaps` array.
An observed session includes the following fields.

| Fields | Source and type | Interpretation |
| --- | --- | --- |
| `session_id`, `campaign_id`, `protocol_id`, `reference_epoch`, optional `binding` | Local identity, native header and state, verified request | Three strings and an integer. The optional object retains the reservation separately from the native records. |
| `initial_reference`, `comparison_parent`, `best`, `accepted_attempt_ids` | Native state, nullable reference objects and an array of strings | Acceptance in this epoch, selection at settlement and current best are separate facts. |
| `rounds[]` | Native settled rounds | Each object carries the round number, member IDs and native `comparable`, `search_only` and `promoted` flags. Current acceptance requires unique membership in a terminal round with a matching epoch. A missing membership list is null with a gap. |
| `records[]` | Control entries matched to retained observations | Each object retains kind, attempt identity, available revision, epoch, protocol path, references and assessment. Optional `assessment_before_settlement` is diagnostic. |
| `scenarios`, record `sampling` and `execution` | Protocol array, role settings and retained execution object when applicable | Step results, per-objective samples, aggregates and checkpoint paths remain distinct. A checkpoint path alone supplies no sample. |
| Record `cleanup` and execution cleanup flags | Owner, stop and recovery receipts, where applicable | A confirmed skipped launch has `service: "not_performed"`. Domain evidence and inspection references remain separate from the native and client cleanup flags. |
| Record `current_eligible` | Boolean check of current native evidence | Requires a completed ordinary candidate with a literal eligible PASS, current acceptance and verified evidence. Search-only, interrupted, unrun, baseline, final and refresh records cannot qualify. |
| `gaps[]`, record `gaps[]`, `pool_gaps[]` | Collector diagnostics with string `field`, `source`, `reason_kind` and `reason` | Missing required fields are null with a reason. Optional fields such as `qualification` remain absent when inapplicable. Unavailable contexts affect only attempts that reference them. Native sessions alone cannot establish S0, S2 or same-window canary evidence. No archive decision is made. |

Baseline, round and Final attempts require a receipt for each executed
precheck, even when functional rejection prevents measurement. A rejection
before execution has no such obligation. An empty service domain cannot
establish completion if the service step or its retained result reports
failure or an operation still in progress.
A stop receipt supports cleanup only if both the stop step and
its matching result completed and the result confirms cleanup. Missing or
contradictory evidence leaves the native assessment intact and prevents
current eligibility.

Identical deliveries collapse within one invocation. Each physical root
binds to a single pool, slot and generation, and each such tuple has a
single root. An operation within a pool identifies one attempt. Conflicting
bindings quarantine all participants. Failed batch entries retain zero-based
`request_indices`, including all duplicate positions.
Exit 0 means every requested snapshot was observed, even with a failed
candidate or evidence gaps. Exit 2 indicates invalid input or at least one
`pending` or `quarantined` result. These entries have no records. Check
the other entries for independently observed sessions.

**Synthetic contract data, not a hardware result.** The
[v1 request](../../tests/fixtures/stream_pool/v1-request.json) and
[expected report](../../tests/fixtures/stream_pool/v1-report.json) cover
an observed candidate, a pending attempt and a rejected Boolean generation.
The [CLI test](../../tests/apps/test_stream_pool_collect.py) replaces the
example identities, paths and process ID with native CPU fixture values
and compares every output field and JSON type. Run it from the checkout with
`python -m pytest tests/apps/test_stream_pool_collect.py -k v1_examples`.

### Replay an offline archive

Choose exactly one input. The command reads only the supplied JSON file and
prints the result to stdout. Paths in the input are inert identifiers.

```bash
inferrsi stream-pool archive --report tests/fixtures/stream_pool/v1-report.json
inferrsi stream-pool archive --synthetic tests/fixtures/stream_pool/archive-log.json
```

**Historical index.** Use `--report` with the frozen v1 output of
[`collect`](#collect-settled-service-records). The index preserves native
eligibility, gaps and failed requests, including `root`, `request_indices`
and `conflict_key` when present. Every session is excluded as
`history_only`, even when an attempt is currently eligible. The archive stays
empty. A v1 report supplies neither a global commit order nor same-window
canary evidence.

**Synthetic contract data, not a hardware result.** The [example log](../../tests/fixtures/stream_pool/archive-log.json)
and [expected archive](../../tests/fixtures/stream_pool/archive-result.json)
exercise the Benchmark fixture through `--synthetic`. Each event and the log
must carry the example's synthetic label. Rules use the independent
`map-elites/1` schema. The log contains all snapshots, with each
`rule_version` naming one definition. No default policy or external protocol
is loaded. Replay the complete log, including withdrawals.

**Identity and order.** Only the log's nonnegative integer `commit_seq`
orders events. Identical deliveries collapse by `event_id`. A committed
round identifies one settlement by `binding.pool_id`, `binding.slot_id`,
positive integer `binding.slot_generation`, `binding.session_id` and
`attempt_id`. A new event ID or sequence number cannot change its evidence.
Identical aliases count once. Conflicting settlements prevent publication.
Use `accepted_event_ids` to distinguish attempts with the same local name
in different sessions. Each receipt must match the binding, source revision,
candidate revision, rule version, attempt, round and reference epoch.

**Admission.** Only committed ordinary rounds with completed receipts,
an eligible `PASS`, the reason `fixed_checks_satisfied` and a corresponding
acceptance record can enter. Reference measurements and search-only results
are excluded. A failed check explains the exclusion in `events`.

- Match the entire execution domain to its snapshot. Freeze task, protocol ID
  and path, benchmark reference, sampling and all `conditions`, including ID,
  workload, model, hardware, topology, precision, runtime, timing scope and
  effective configuration. Each scenario specifies a workload, request count
  and minimum successes. Every repetition must report the same workload and
  request count, with successes between the minimum and the request count.
- The synthetic canary shares the measurement window and matches the frozen
  manifest, mask and epoch. For every scenario, `valid_positions` repeats the
  frozen list of distinct zero-based request positions once per repetition.
  `coverage` counts the verified positions across these repetitions.
- Verify cleanup in both the cleanup receipt and the execution, including
  external and any reported client cleanup. S0 is required for classification.
  A waiver for S2, precheck or quality requires `not_performed` and the exact
  frozen reason.

**Grid and comparison.** The grid maps the S0 mechanism to an aspect.
Both S0 and the execution features must agree with that mapping. Ordinary
prefill share at or below `decode_max` or at or above `prefill_min` enters
the corresponding outer bin. For a hot switch, relative peak growth up to
`compact_max` is compact. Other supported launch modes require a restart.
Coverage uses only reachable `aspect/workload/resource` cells and is null
with a reason when none are reachable.

Every metric, including a guard outside `ranking`, requires its declared
scenario, unit, full sample count, in-range samples and matching mean or
median. Verify the reported signed changes against the receipt's
`parent_value` and the snapshot's `initial_value`. All regression limits
must hold. At least one gain objective must improve by a positive amount
meeting its threshold. These checks only restrict synthetic admission.
Only the ordered subset in `ranking` can break ties within one domain,
epoch and cell. Exact equality advances to the next metric. For the first
unequal metric, a win must exceed the absolute neutral band in that metric's
units. Otherwise the incumbent stays.

**Refresh and withdrawal.** A `refresh` names its source `rule_version`
and the proposed **next** `reference_epoch`. Optional `previous_epoch`
must match the current epoch. A committed, completed `PASS` clears the
old acceptance list. A failed or incomplete refresh retains it and records
the reason and resulting state. For a changed domain, provide a distinct
`target_rule_version` whose snapshot starts at the proposed epoch.
A stage switch also binds `switch_target` to the target domain's `stage_id`.
The target waits for a successful refresh, which retires the source domain.

To exercise withdrawal, append the following event to the example's
`events` array and replay the full log. The output should have no active
cells and exactly one revocation for `a`.

```json
{
  "label": "Synthetic contract data, not a hardware result",
  "event_id": "withdraw-a",
  "kind": "withdraw",
  "target_event_id": "a",
  "commit_seq": 2,
  "rule_version": "fixture-a",
  "reference_epoch": 0,
  "source_revision": "audit-a",
  "committed": true,
  "reason": "sample_retracted"
}
```

A `withdraw` targets a known event or alias within its domain.
`invalidate_reference` retires all survivors in the current epoch.
Both require `committed: true` and, if supplied, `status: completed`.
Later withdrawals of inactive entries preserve the reason and source
revision without revoking twice. Replay rebuilds cells and stagnation
counts from the surviving observations in commit order.

Exit 0 reports a completed projection, including exclusions. Invalid input,
unknown or conflicting rules, duplicate JSON members, unknown withdrawal
targets, conflicting settlements, event IDs or commit positions exit 2
without printing a partial archive.
This operation never writes session state, promotes a candidate or starts
a measurement.

### Validate/preview a task file — `task validate`, `task preview`

- **Inputs:** one YAML task file (schema v1: `optimization`, `environment`, `acceptance`); `preview` alternatively accepts `--stdin --base-dir <absolute-directory>` and also takes the mapped `plan`/`run` flags as explicit overrides. `task schema` and `task template` print the packaged schema and template.
- **Scope:** format and value errors by field, the effective normalized task with each value's source (`yaml`, `cli`, `default`, `missing` or `invalid`), and the fields a full plan/run still needs.
- **Output:** text, or JSON with `--json`. Exit 0 for a valid file, even an incomplete draft; 1 for an invalid file or a rejected override; 2 for a malformed flag.
- **Side effects:** none. Reads the task file or bounded stdin only: no subprocess, probe, install or file write.
- **Failure behavior:** unknown or duplicate keys, unsupported versions and type or range errors are reported with field paths; an acceptance flag that disagrees with the file is a conflict.
- **Example:** `inferrsi task preview task.yaml --json --repetitions 7`

Explicit flags override YAML values, YAML values override built-in defaults, and an
omitted flag never replaces a YAML value. Acceptance fields come from the file. See
[task input](task-input.md). `plan --task` and `run --task` use a complete file with
the same merge (see [use with plan and run](task-input.md#use-with-plan-and-run)).

### Inspect/prepare — `doctor`, `plan`, `--dry-run`

- **Inputs:** repository/backend/device flags; `plan` takes the full experiment specification as flags, or a complete YAML task file with `--task <task.yaml>` plus explicit mapped overrides.
- **Scope:** environment inspection and specification preview.
- **Output:** environment facts, or a preview of the RunSpec. With `--task`, the preview adds a `task` block equal to `task preview --json` for the same file and flags, and a `frozen_gate` block that reports whether the task's acceptance fields agree in content with the local frozen gate record named by `acceptance.reference`. `agrees` is content agreement only; it does not authenticate the record's provenance.
- **Side effects:** `doctor` may invoke bounded read-only probes; `plan`/`--dry-run` persist nothing.
- **Failure behavior:** unavailable devices or invalid flags are reported explicitly. With `--task`, task field errors, conflicting acceptance flags and blockers are printed by field to stderr, exit 2, before any probe. Without `--task`, `--baseline-command` and `--candidate-command` are required.
- **Example:** `inferrsi doctor --repo . --repo-type vllm_omni --backend cpu`

`plan` previews a specification. That preview alone does not persist a frozen
campaign and does not authorize execution. Inspection does not certify target
compatibility.

### Execute/inspect — `run`, `status`, `report`

- **Inputs:** the full experiment specification as flags or as a complete `--task <task.yaml>` (`run`); a run ID and output directory (`status`/`report`). With `--task`, the caller/host must first establish that `acceptance.reference` names the accepted frozen gate record. InferRSI checks that the task and that local record agree in content (`agrees`); it does not authenticate the record's provenance and takes no expected digest.
- **Scope:** caller-supplied benchmark, candidate and validation commands under the experiment contract.
- **Output:** a run ID and evidence directory; recorded progress; an HTML report. With `--task`, the run directory also holds `task.json`, the task preview, and `frozen_gate.json`, the gate result with the record's SHA-256 for citation in the acceptance issue.
- **Side effects:** `run` executes the supplied commands and owns child-process cleanup; `report` writes HTML into the run directory.
- **Failure behavior:** exit codes 0 PASS, 1 FAIL, 2 INCONCLUSIVE/input errors; cancellation is recorded. With `--task`, task field errors and blockers exit 2 before any probe. A task whose acceptance fields differ from the frozen gate record (`mismatch`), or whose gate cannot be checked (`unverified`: an HTTP(S) reference, a missing file, or a record that is not a schema v1 `acceptance` section stating the gate), also exits 2 before any probe; see [frozen gate record](task-input.md#frozen-gate-record). A baseline checkout `HEAD` that differs from `acceptance.baseline_revision` exits 2 after inspection. In all three cases no command starts and nothing is written.

Task-mode RunSpec validation, including local candidate-directory checks, runs before
environment probes. The frozen baseline also binds the execution through the existing
`RunSpec.revision` field, while the observed source identity binds the existing
`RunSpec.snapshot_id`: Harness compares the actual initial and pre-trial baseline
snapshots, including working-tree changes, with those pins. A later
checkout mismatch starts no trial from that snapshot and leaves the failed diagnostic
run as `INCONCLUSIVE` with its source/error facts retained.
- **Example:** see [quickstart: real remote experiment](../quickstart.md#real-remote-experiment)

Operation success, recorded execution state and the experiment verdict are
distinct conclusions; a completed run does not upgrade imported knowledge or
unvalidated candidates.

### Inspect a fixed attempt — `status --record-ref`

Pass a JSON `RecordRef` file and its trusted `--storage-config` JSON. An
optional `--assessment-ref` JSON adds the archived claim outcomes and scopes
for the same record revision. The output shows committed execution facts,
including phase, process outcome, cleanup and recording time. A successful
read exits 0. Invalid references, archive integrity failures and mismatched
revisions exit 2.

The execution view preserves the committed `generation_record_ref` in full.
Reports and Dashboards show its attempt ID, fixed record revision and SHA-256,
without displaying its artifact location. A null reference is shown as
"Not linked"; an older saved view without the field is shown as "Unknown".
Reading the view does not open the referenced generation or resolve a current
record, so it can still present a link whose source is unavailable. This is a
recorded association, not a fresh lineage authorization or an assessment.
A missing or malformed reference field in a v1 committed record is an archive
integrity failure; it is not converted to an unlinked record.

The same read-only view is available through
`inferrsi.apps.api.read_attempt_view`. The legacy `status --run-id` form
reads the legacy experiment directory.

Use the same reference files with `trace`, `report` or `dashboard`.
`trace` prints the view plus recorded steps, checks and error codes. An
unknown step time stays null. `report` and offline `dashboard` accept
`--output <file.html>` and present the same facts and claims. With
`dashboard --live`, the loopback page and its state endpoint serve the
snapshot pinned at startup. The campaign Dashboard remains available through
`--input`, including its reviewed translation overlay.

## Campaign summary figure

### Summarize a campaign figure — `tools/evidence/campaign_summary_chart.py`

- **Inputs:** one JSON specification (chain of accumulating steps, or a set of independent trials); an output path.
- **Scope:** recorded values only. The renderer computes gains, validates the specification and writes a figure; it measures nothing.
- **Output:** an SVG figure, plus a Markdown table with the same values when `--markdown` is given. `report` and `run` also write `summary-chart.svg` into the run directory and inline it in the HTML report. When selected trial checks leave the current comparison incomplete, the report omits the figure (including a campaign specification) and removes any previously generated SVG; raw measurements and the campaign JSON remain available.
- **Side effects:** writes the requested files; nothing is executed and no network or GPU is touched.
- **Failure behavior:** exit code 2 with the offending field name when the specification is incomplete, ambiguous or inconsistent; a report without a paired measurement states why it has no figure.
- **Example:** [campaign summary chart](../dashboard/campaign-summary-chart.md)

## Optimization requests

- **Measure the value of knowledge.** Start with `inferrsi benchmarks compare --help`
  and follow `next_action`. The default comparison uses Qwen denoising and MoE
  forward in independent on/off sessions. For plain Codex vs Codex with InferRSI,
  use `--focus inferrsi`. See the [comparison workflow](../benchmarks/benchmark-comparison.md).
- **Optimize your project.** Use `inferrsi session` in the current Agent
  conversation. Collect the quantitative performance target, benchmark, accuracy
  bound, scripts and budget through [task intake](task-intake.md). Read back
  the complete brief and obtain a separate user approval before measurement, then
  record the measured bottleneck before candidate search. The
  [shared workflow](optimization-workflow-unification.md) defines round limits,
  recovery and dashboard generation from the Harness control record.
- **Check a candidate before evaluation.** Opt in with `--candidate-pre-check=l0|l1`
  (or legacy `--candidate-static-check`) when starting a managed project or
  benchmark session. Choose [multistage rounds](candidate-static-check.md#multistage-screening-for-new-sessions)
  with `--multistage` at session start for integrated screening and formal evaluation.
- **Optimize a packaged task.** Follow the [benchmark session workflow](../benchmarks/optimization-benchmarks.md)
  through rounds and independent final retest. By default the initiator prepares,
  dispatches and binds one [fresh native session](native-agent-sessions.md). The
  execution Agent owns the optimization lifecycle without redelegating. An
  explicit current-conversation request uses the same workflow directly.
  `benchmarks run` measures one candidate within that workflow.
- **Hand later rounds to a direction policy after a plateau.** Start a packaged session with
  `--direction-policy` and `--round-mode up_to`. Pass `--direction-receipt` and
  `--mechanism-id` to `round` or, for an infeasible direction, to
  `exclude-mechanism` with a supporting `--reason`. `tools/experiments/direction_alpha_replay.py`
  shows the scale of the UCB coefficient on synthetic rewards. See the
  [direction policy guide](optimization-direction-policy.md).
