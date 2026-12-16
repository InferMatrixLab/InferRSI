# Harness

Harness owns execution, source checks, budget accounting, recovery, and
retained run evidence. Apps assembles runtimes and ports. Benchmark defines
measurement and assessment rules.

## Entry points

- [Executor](executor/__init__.py) exposes `execute_attempt(store, target, spec)` for
  single-attempt execution. The [Executor supervisor](executor/local_process.py) owns the process domain.
- [Records](records/__init__.py) exposes `allocate_attempt(...)` and provides
  `RunStore` and `RunStoreReader` for namespaced records and content-addressed artifacts.
  Use `RunStoreReader.read(attempt_id, record_version)` to replace the former `Harness.read`. Pass `record_version`
  to read a fixed record and use `open(ref)` to read retained artifact bytes.
  The [service observation reader](records/service_observations.py) reconstructs settled
  rounds, including older embedded profiles. Service readers and writers share the
  [path, JSON and diagnostic limits](records/service_io.py).
- [Profiler](profiler/__init__.py) decodes verified traces offline and projects named scope
  totals for one diagnostic capture.
- [Manager](manager/__init__.py) exposes `run_session` for typed requests such as
  `StartProjectSession`, `StartBenchmarkSession`, `EvaluateSessionRound` and `RecoverSession`.
  Apps resolves task resources and supplies the ranking policy, knowledge reader and assessor.
  Hosts use `read_session_records` to read the retained plan, rounds and final assessment.
  [Executor](executor/__init__.py) exposes `prepare_task_protocol` to freeze task resources
  and `run_task_protocol` to run their operations in an [isolated child](executor/protocol_child.py).
  For an ordinary project, `prepare_project` freezes the checks and `execute_ordinary` runs each
  allowed step before the shared deadline. [Evaluator](evaluator/__init__.py) checks each
  completed step before Executor launches the next process.
- [Evaluator](evaluator/joint_close.py) exposes `replay_joint_close_evidence(evidence_dir)`
  in `inferrsi.harness.evaluator.joint_close` for a saved parallel round's `runs/joint-close`
  directory. It reads the frozen inputs and the round's `close.json` to recompute
  `promote` or `retain` offline.
  Missing, damaged or mismatched evidence returns `status: refused` with a reason.
  Replay leaves the recorded files intact.
- [Skill trials](executor/skill_evaluation.py) execute commands and retain their results.
  The [artifact sandbox](executor/artifact_sandbox.py) captures
  and replays submitted artifacts.
- [Profiler](profiler/__init__.py) decodes verified traces offline and projects named scope
  totals for one diagnostic capture.
- [Manager](manager/__init__.py) exposes the common session loop as
  `from inferrsi.harness.manager import run_experiment`. Apps supplies the
  `execute`, `snapshot`, `assess` and `report` ports. Manager records the
  returned assessment. [External trials](executor/trials/external.py) run and retain
  each command with the supplied metric reader.
- Manager also exposes `EngineSearchPlan`, `run_engine_search` and
  `read_engine_search`. It checks the budget before starting a search.
  Its [improvement loop](manager/search/improvement.py) uses injected assessments.
  [VATS](manager/search/vats.py) selects edits and verification jobs. The
  [search campaign](manager/search/search_campaign.py) coordinates GVO updates
  and final evaluation, and [work control](manager/search/work_control.py)
  records claims, receipts and budget use in the RunStore.
  See the [speculative search design](../../../docs/guides/speculative-search.md) for recovery rules.
- [Executor](executor/__init__.py) supplies the host's `LocalCpuTarget`, the
  canonical `request_digest` and `runtime_environment`. Child processes use the
  same InferRSI installation as their parent. Manager calls `process_group_empty`
  on Executor when verifying a recorded service's process group.
  Import `launch_server` and `stop_server` from Executor to supervise a Linux server.
  The same package supplies `post_json` and `ImageProtocol` for sending requests.
  Hosts import `prepare_generation` here to seal the context and plan before
  registration. `read_prepared_binding` verifies the fixed artifact bytes,
  `project_prepared_binding` reads the execution fields from those bytes, and
  `verify_prepared_binding` compares them with the requested execution spec.
  [Local execution](executor/_execution.py) snapshots inputs and the trusted entry before
  starting a child. It seals captured evidence before the RunStore commits the attempt.
  [Candidate retention](executor/candidates.py) fixes the input bytes for execution.
  The [command supervisor](executor/confinement.py) runs commands within the selected backend.

## Managed optimization loop

Both `session start` modes construct the same requests a Python host passes to
[`manager.run_session`](manager/__init__.py).
Scoped `find` and `read` call `manager.knowledge_operation` with the Knowledge reader.
The agent chooses a hypothesis and edits a candidate between rounds.

- **Manager** owns the session ledger, round and time budgets, pending work, recovery and final
  retests. These operations share the [round controller](manager/_state.py).
- A packaged session may freeze a [direction policy](manager/_direction_policy.py) in
  `plan.json["direction_policy"]` with its rule version and configuration digest. Manager
  stays its only writer: the round controller admits a round against the outstanding
  one-time decision, settles the reward of a conclusive round, records an excluded infeasible
  direction and reselects, resets statistics when the diagnosed bottleneck changes, and
  recomputes the statistics from the retained records on every
  load. See the
  [direction policy guide](../../../docs/guides/optimization-direction-policy.md).
- **Analyzer** [validates the reported bottleneck and measurement summary](analyzer/__init__.py).
  [Manager](manager/__init__.py) records the diagnosis ID, time and condition epoch. The performance-ceiling
  analysis skill lives in Knowledge.
- **Indexer** [checks managed deliveries](indexer/README.md) against the frozen ranking.
  Apps supplies the Knowledge reader. Knowledge [ranks matches](../knowledge/atomic/knowledge_find.py)
  and reads the pinned resource selected from a Find result. The session retains a search
  receipt and a separate receipt for each read. A new session can use
  `--ranking-policy applicability` to raise the
  applicability weight from 2 to 3. The default keeps the original six weights.
- **Executor** owns the retained candidate, task runner and [service lifecycle](executor/serving/_attempt.py),
  including measurement collection, process ownership and cleanup.
- **Evaluator** uses the frozen rules and stage receipts to decide the next stage or verdict.
  `assess_ordinary` dispatches packaged tasks to the frozen task assessor supplied by Apps.
  For AB/BA projects, `assess_project` rereads retained evidence with the same
  `inspect_project_step` rule used during execution. Service screening is
  diagnostic. [Service evaluation](evaluator/service.py) reads formal samples and quality evidence.
  Its decision tells Executor which stages to skip, whether to collect or reuse a quality receipt,
  and when the candidate has a formal verdict that can be checkpointed before cleanup.

New plans freeze the ranking ID, scoring version and all effective weights. Ordinary
plans and delivery receipts include a configuration digest. Service plans, manifests
and deliveries retain the values directly. Use the original runtime to continue a
historical plan without these fields or a session whose installed rule has changed.
The [rule-slot contract](../../../docs/guides/rule-slots.md) describes how each
component's rule is identified, frozen, resumed and replayed, and which components
have a replaceable rule today.

To try an unregistered candidate rule, start a new session with
`--ranking-policy-file <rule.json>` instead of `--ranking-policy`. The file holds the
`id`, `version` and all six `weights`, optionally with `config_sha256`; its ID cannot
reuse a registered name. The plan records `ranking_policy_source: configuration`.
Resume, Find and Read rebuild the rule from the frozen configuration, checking its
digest where recorded, rather than looking it up in the installed registry. Every
search and read receipt carries that configuration.

To reproduce a ranking experiment, pin the scoring runtime revision and the complete
eligible corpus alongside the query, filters and policy. Document frequency and median
body length depend on entries outside the delivered context. The [ranking regression](../../../tests/apps/test_indexer_deliveries.py)
runs both policies against the same [complete corpus](../../../tests/fixtures/indexer/ranking-corpus)
at that Git revision. It also verifies an old capture after an undelivered entry changes
the score in a fresh search.
Knowledge's [`verify_replay`](../knowledge/atomic/ranking_replay.py) reproduces a bound Find and
delivery from its frozen rule, including an unregistered candidate. It reports
`reproduced` only for the identical corpus and scoring version, separately from capture
verification.

## Managed session interfaces

This diagram describes the component boundaries accepted for the [Harness migration](https://github.com/InferMatrixLab/InferRSI/issues/702).
The loop runs synchronously. Manager alone commits session state. Executor owns live processes
and leases. Evaluator reads frozen criteria, references and stage receipts.

New project sessions default to `comparison.protocol = "reference_then_candidate"`. The
initial baseline A is measured once per reference epoch. Each round measures only its
candidate against the retained parent and A. Only a passing, strictly better candidate
becomes the next parent. Final runs a new independent evaluation of the retained selection.

`service_lifetime.scope` is independent of comparison order. One-shot commands use
`task_protocol` and frozen source fingerprints. A project started with
`--evaluation-config` uses `attempt` and reconstructs the managed service from Git,
with verified cleanup before switching revisions. Packaged benchmark tasks retain their
frozen protocol. Select `--comparison abba` explicitly for paired project samples.

New sequential plans freeze an explicit `reference_guard`. It can bound reference age,
completed rounds and a short baseline probe. A stale or drifted reference blocks candidate
execution until `refresh-references --drift` or an explicit close. Refresh remeasures the
initial baseline and current parent, keeps the remeasured parent as incumbent and requires
a new selection in the current epoch before final. Status reads the frozen policy and
retained evidence without writing. Older sessions continue under their frozen plans.

```mermaid
sequenceDiagram
    participant C as Apps (host)
    participant M as Manager (session and budget)
    participant A as Analyzer
    participant I as Indexer
    participant K as Knowledge (injected reader)
    participant X as Executor (service and lease)
    participant V as Evaluator
    C->>M: Operation, options and dependencies
    opt Register a diagnosis
        M->>A: Reported bottleneck and measurement evidence
        A-->>M: Diagnosis draft for Manager to bind and record
    end
    opt Request a managed knowledge delivery
        M->>I: Request ID, diagnosis ID, condition epoch and frozen ranking
        I->>K: Find or read through the injected Knowledge reader
        K-->>I: Ranked hits or pinned resource bytes
        I-->>M: Checked request, content and receipt
        M->>M: Check ID, diagnosis and epoch under lock, retain context and register once
    end
    alt Recover an existing attempt
        alt Ordinary session
            M->>M: Check the runtime fingerprint and retained execution
        else Service-reuse session
            M->>M: Check the plan version before writing
            M->>M: Match the checkpoint and cleanup proof to the original attempt and service
        end
    else Execute a new attempt
        M->>M: Record pending work and its budget under the lock
        M->>X: Frozen candidate, execution identity, protocol and deadline
        alt Service-reuse evaluation
            X->>V: Functional precheck receipt
            alt Precheck rejects or evidence is incomplete
                X-->>M: Return FAIL or INCONCLUSIVE before service start
            else Precheck passes
                X->>X: Start the service and verify readiness and binding
                opt Configured candidate performance screening
                    X->>V: Screening samples for a diagnostic estimate
                end
                X->>V: Role, binding, frozen references and formal measurements
                V-->>X: Performance decision and required quality evidence
                opt Quality required
                    X->>V: Live quality receipt or retained baseline reference
                    V-->>X: Quality decision or incompatible evidence
                end
                opt Candidate reached a formal verdict
                    X->>X: Persist the candidate checkpoint
                    opt Eligible verdict and configured inline profiling
                        X->>X: Capture profile on this service and record the result or interruption
                    end
                end
                X->>X: Stop the service and capture cleanup proof
                X-->>M: Stage receipts, any checkpoint and cleanup proof for this attempt
            end
        else Ordinary project steps or packaged task
            opt Per-step check for an ordinary project
                loop Until the first rejected step or the end of the plan
                    X->>V: Inspect the completed step through the injected check
                    V-->>X: Continue or stop before the next step
                end
            end
            X-->>M: Execution, measurement and cleanup receipts
            M->>V: Frozen protocol, execution receipts and injected assessor if applicable
            V-->>M: Verdict and evidence references
        end
    end
    M->>M: Under the lock, validate identity and evidence, then settle or retain pending work
    M-->>C: Status, verdict and receipts
```

Each deliberate dispatch receives a new request ID. Redelivery of the same request can
commit once. A fresh diagnosis invalidates an outstanding result, even within the same
condition epoch. If these calls move to worker threads, Manager will persist pending work
under the lock before waiting and recheck request identity, deadline and cleanup on return.
Workers can exchange immutable inputs and evidence references. Live processes, leases and
storage connections stay with their owners.

The ordinary project runner inspects each completed step before starting the next one.
Final assessment reuses the same inspection rules. A service candidate proceeds from
screening to formal measurements even when the screening estimate is low. A formal
performance failure skips quality. A baseline may reuse a matching quality receipt.
An incompatible scorer yields INCONCLUSIVE. Refreshing the parent performance reference
skips both quality and profiling. In a service-reuse candidate, a
successful gate check or formal performance failure permits inline profiling after the
checkpoint and before cleanup. A quality failure skips profiling. If that capture is
interrupted, recovery uses the checkpoint and retained capture progress. The separate
profile backfill operation uses its own live service, capture allowance and cleanup
receipt. Evaluator consumes the recorded results. Executor owns each live capture.

Records can retain a completed capture using `retain_profile(root, source, receipt)`.
`ProfileReceipt` binds the capture, attempt, service, revision, metric, unit, capture
window, artifact-ready time, raw SHA-256 and decoder version. The capture ID binds to
one receipt. A recapture uses a new ID and can point to an earlier receipt with
`supersedes_capture_id`, and binds `original_attempt_id` to the original attempt in
that lineage. The revision, metric and unit must agree with the prior receipt.
Analyzer can run `replay_profile(root, receipt)` on the
retained bytes after the service and original files are gone. It verifies the binding
and digest before decoding. Missing, altered or unsupported evidence fails the replay.

For `kineto-summary-v1`, use `retain_profile(root, source, receipt, decode=decode_profile)`
with `decode_profile` from `inferrsi.harness.profiler`. The serving collector injects it
automatically. This version reads one Chrome trace object or event array, plain or gzip,
within the existing 64 MiB raw limit. Replay returns a JSON-compatible `ProfileSummary`.
A named scope path belongs to one process and thread. Operator self time excludes nested
operators on the same lane. Device shares partition the interval from first to last
observed activity on that device, including concurrent categories and internal idle gaps.
Host busy shares use each host lane's own observed interval. An explicit
`host_preparation` category or named host annotation on one observed host process
allows the decoder to intersect preparation time with device idle gaps on the trace clock.
The coverage fields report ignored events, partial lanes and output limits.

`project(summary, scopes)` returns elapsed microseconds and counters for one capture.
For a diagnostic comparison, freeze a JSON manifest before analysis and record the
SHA-256 of its exact bytes in the workload plan. Each key is the collecting attempt's
ID from its immutable receipt. The corresponding object contains `capture_id`,
`revision`, `repetition` (an integer), `comparison`, `workload`, `rank`, `clock`
and `window`. Include `member` when selecting a named trace inside an archive.
Use a separate entry for each collecting attempt. The [profiler guide](../../../docs/guides/profiler.md#offline-replay-and-diagnosis)
describes how to supply the expected digest to the CLI and dashboard.

Pass the baseline and candidate `DiagnosticCapture` lists to
[`compare_diagnostics`](analyzer/profile_diagnostics.py) with the expected revisions,
repetition IDs and scope names. Pass the manifest path as `manifest` and the digest
from the frozen plan as `manifest_sha256`. The reader verifies the manifest bytes
(up to 1 MiB), finds each binding by the retained receipt's attempt ID and checks its
capture ID and labels before comparing repetitions. Missing or mismatched bindings
yield `unavailable`. Named scopes must resolve to
the same nested path and host or device domain in both arms. Use the decimal rank from
`distributedInfo.rank` when exported. Elapsed durations can be paired across captures
with different clock origins. An incomplete or incompatible set returns `unavailable`.
`explain()` reports `unverifiable` for a declared mechanism. This read-only path
leaves formal performance and quality samples out of the comparison.
Analyzer's `compare_manifest(..., include_analysis=True)` adds a versioned report for
diagnosis and retest planning. Its scope medians and receipt references come from the
same verified pairs used for the mechanism check.

A service collector can describe immutable raw evidence in the `profile_evidence`
object of its validated `execution/profile/result.json`. The object carries
`capture_id`, `metric`, `unit`, `decoder_version`, and the attempt-relative
`raw_artifact` path. The capture interval must fall within the live profile step.
The collector publishes `execution/profile/artifact-ready.json` after it finalizes
the raw bytes. It includes the same `binding` and `profile_evidence`, the
`artifact_ready_at` Unix timestamp, and `raw_sha256`. Executor checks that the
timestamp is within the capture allowance, verifies the receipt after cleanup,
and asks Records to retain the
bytes by digest. A delayed or invalid collection is a profile diagnostic. A
formal result that already reached its checkpoint remains available.

## Evaluate retained runs

With the Apps saved-request CLI, a trusted caller allocates the attempt before
execution. Use `--runtime-config` to supply the trusted runtime for `prepare`
and `execute`. The `--storage-config` file authorizes retained data access,
including the RunStore mount selected by its Harness namespace. Use
`--output-id` to publish the operation result. `execute --capture-evidence`
opts a fresh attempt into production proof capture. Assessment reads fixed
retained evidence.
See the [evaluation options and replay behavior](../../../docs/guides/apps-evaluate-cli.md),
the [iterative workflow](../../../docs/guides/optimization-workflow-unification.md),
and the [improvement workflow](../../../docs/guides/harness-improvement.md).

For extension points, see the [architecture](../../../docs/architecture.md#where-to-extend).
The [RunStore tests](../../../tests/harness/test_harness_run_store.py) and
[task protocol tests](../../../tests/benchmark/test_qwen_optimization_protocol.py) cover
the storage and execution boundaries.

The [pre-migration session fixtures and replay instructions](../../../tests/fixtures/optimization-session/component-freeze/README.md) record the ordinary and service-reuse contracts at the start of the component migration.

## Accelerating candidate iteration

An application can assemble these ports for another task without importing a
model or a GPU library in the controller. The [H3 worker assembly](../apps/workflows/benchmark_worker.py)
is one example. The [CLI walkthrough](../../../docs/benchmarks/engineering-benchmarks.md#candidate-iteration-tools)
covers the public screen and separate final.

| Operation | Reusable implementation | Caller supplies |
| --- | --- | --- |
| Live A/B trials | [ResidentStudy and paired_sweep](manager/resident.py), [Box activation](executor/variant_box.py) | Preloaded model, source loader, input and scoring callbacks |
| Derive, merge, omit one edit | [derive and combine](manager/variants.py) | A common UTF-8 base and named single-file edits |
| Profile reference vs candidate | [capture_summary and compare_kernels](profiler/inproc.py) | Untimed work and the worker's profiler runtime |
| Compute, memory and communication bounds | [calibrate_cuda and estimate_roofline](analyzer/roofline.py) | Per-rank work, bytes and rates for the same scope |
| Stop on cheap failures | [fast_gate](evaluator/block.py) | Ordered checks returning booleans on each rank |
| Time one block | [block_bench](evaluator/block.py) | Restored inputs, device events, rank collection and a trusted output check |
| Overlap proposals with measurements | [GPUQueue and serve_jobs](executor/gpu_queue.py), [iterate and screen_candidates](manager/ab.py) | Immutable submissions and one device group per worker |
| Reuse a complete success | [VerifiedResults](records/verified_results.py) | Worker epoch, protocol binding, source identity and original measurement receipts |

For Python callers, `iterate(steps, propose, evaluate, overlap=True)` prepares
the second edit in each pair while the first is evaluated. The proposal callback
receives the one-based step and a tuple of settled observations. The evaluation
callback receives the step and the proposal. Only one evaluation writes session
state at any time. For a sequential, feedback-dependent policy use `overlap=False`.
A task still owns the final verification policy. Box and private directories
assume trusted source and do not sandbox a candidate.
