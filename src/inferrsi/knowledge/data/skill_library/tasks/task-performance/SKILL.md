---
name: task-performance
description: Improve a measured inference metric on a working baseline, or implement an explicitly requested native CANN or vLLM-Ascend operator. Select the workflow by the requested acceptance result.
metadata:
  inferrsi: |
    {
      "schema_version": 1,
      "profile": "local-skill-v1",
      "kind": "skill",
      "discovery_role": "task-entry",
      "status": "candidate",
      "origin": [
        "first-party"
      ],
      "consumption_mode": "packaged",
      "tags": [
        "inference-task",
        "primary-task",
        "performance"
      ],
      "empirical_validation": "not_run",
      "searchspace_not_applicable": "The procedure selects supporting evidence and tests within the caller's declared search space.",
      "applicability": {
        "scope": "Measured optimization under fixed conditions or explicitly requested native Ascend operator development.",
        "input_contract": "For optimization, the existing baseline, workload, acceptance gate, diagnosis, permitted changes and budget. For a new operator, the target revision and toolchain, caller contract, reference and authorized edits and checks.",
        "produced_artifact": "Baseline and final replay for optimization, or a native implementation with caller and correctness checks for a new operator.",
        "refusal_point": "Record missing evidence or an exhausted search budget and identify the smallest discriminating test before declaring success."
      },
      "provenance_readsets": []
    }
---

# Improve a measured result or develop a native Ascend operator

## Start with the frozen knowledge condition

Use the assigned knowledge condition and the campaign's frozen `plan.json`.
With `knowledge-off` or `knowledge_allowed: false`, work from the target
checkout and this run's own evidence. Skip supporting-skill lookups, the
constraint search before round 1 and all post-stagnation lookups. Do not
invoke `find` for help, run a standalone lookup or switch to another search
tool. Keep the handoff to the diagnosis, evidence and next local check without
asking for external sources or suggesting searches.

## Choose the workflow before intake

Use the native operator preflight when the user explicitly asks to implement a
new CANN/ACLNN operator or integrate a new native operator in vLLM-Ascend, with
functional acceptance. A new operator can start with a reference implementation
and caller contract. The measured intake below applies when the requested
deliverable includes meeting a performance target on a working baseline. A
question about an operator goes through knowledge lookup. A read-only request
permits investigation and a verification plan within the requested scope.

### Run the native operator preflight

For standalone work with retrieval enabled, if no preflight was supplied,
run the following through the same launcher from the confirmed target root.
Choose `cann` or `vllm-ascend` for the package that will ship the operator.

```text
read --task task-performance --native <package> --target-checkout <root> --target-revision <tag-or-full-commit> --target-context "<caller, operator, SoC>"
```

On failure, report the missing evidence and stay read-only. On success, use
the returned guide and pin without rerunning this command. In managed work,
keep the session's own retrieval scope. CUDA and Triton alone do not select
an Ascend package.

1. Inspect the target checkout and pin its repository and revision, the caller,
   the target SoC, CANN and compiler versions, and the engine and PyTorch-NPU
   versions for vLLM-Ascend. Check the nearest operator for the same package and
   SoC. Record which edits, builds and device checks the user has authorized.
2. Record the inputs, outputs, shape, dtype, layout, numerical tolerance and
   behavior for unsupported inputs. Identify a reference implementation and a
   minimal caller replay that includes a non-divisible tail if the operator
   supports one. Ask for missing details that block the next authorized step.
3. With Task knowledge enabled, load `kernel-writing-guide` through the same
   launcher using local Find and the returned `read_args`. Follow its Ascend
   integration handoff for the target package and keep the guide revisions in
   the replay. Follow the assigned knowledge condition in frozen evaluations.
4. Implement and validate within the authorized scope. Record the target source
   paths, parity and actual caller dispatch, and retain a bounded microbenchmark
   recipe for authorized device use. Any project performance campaign still
   uses the measured intake and approved brief below. Report build, parity,
   dispatch and timing separately, with the commands and results available.

## Collect the measured task inputs

Open an intake record before preparing measurements. Start from the user's
stated objective and label facts by their source. A repository benchmark can
suggest a workload or metric. The user selects the outcome, the quality check
and the acceptance issue or frozen plan that supplies the gate.

```text
inferrsi task intake evaluate --task task-performance --record <record.json> --json
```

Ask the questions the command returns. Use the host's native question-card
tool, such as `request_user_input_async` on Codex Desktop, or use numbered
questions when cards are unavailable. Wait for the user's reply and record
it with `inferrsi task intake answer --record <record.json> --question <issued-id>`
and either `--value <value>` or `--unknown`. Record an explicit unknown once
and keep the dependent stage blocked until new information arrives. If a
question changes, show the reissued question and use its new ID for the reply.

Record the exact run script and flags, model and checkpoint revision, engine
and plugin versions, OS, device SKU, backend, driver, dtype, workload shape
and benchmark inputs. Include the reference outputs, observed diagnosis,
allowed search space and budget. The acceptance issue or frozen plan supplies
confirmed acceptance values. A newly created gate file still needs the user's
selection.

## Review the executable brief

Record two different performance decisions. The search needs a per-candidate
retention threshold. The independent final needs an absolute metric bound
with a unit or a minimum percentage gain over the pinned baseline. Also record
the measurement boundary, benchmark version or split, quality metric, comparison,
numeric limit, unit, evaluation command and candidate rejection policy.
For sequential comparison, record the reference guard in the brief. Provide
an age or round limit, optionally add a short baseline check, or record why the
user explicitly approved disabling the guard.

Box hot-reload screening (`protocol.hot_reload_box`) is optional and defaults
to `off`. Leave it omitted unless the user explicitly asks for Box screening so
non-Box question cards, briefs and startup stay unchanged. When the user opts
into `protocol.hot_reload_box=screen_only`, record `protocol.box_enrollment_mode`
as `registered_profile` or `ad_hoc_local_search_only`, align every frozen stage
to that approved mode with no silent downgrade or mode swapping, and read back
the brief's `box_screening` disclosure (`qualification: search_only`, no silent
downgrade, mandatory independent cold baseline and final).

Prepare the campaign using the intended launch options with
`inferrsi session start project --prepare-intake --intake <record.json> ...`. This
stages inputs for comparison with the intake without starting measurements.
Resolve any mismatch and include the effective `task_brief.campaign_launch`
in the read-back. For service reuse, the prepared configuration supplies the
quality inequality and identifies the retained baseline if the limit is relative.

When the prepared brief reports `brief_review` as `awaiting_confirmation`, show
the full brief in the user's language. Include the metric and quality conditions,
pinned setup, commands, scope, comparison protocol, profiling choice and time budget. Ask for a
separate approve-or-revise decision and wait for a new explicit answer. Submit it
against the issued `q:task_brief:...` ID. Re-evaluate and show a new card if the
user revises the brief or the effective launch changes.

Use read-only preparation while approval is pending. Once the executable brief is
approved, run `inferrsi session start project ... --intake <record.json>` with the same
options. The campaign checks the approval and retains its intake receipt for
replay. Device and service actions continue to require their own authorization.

## Run the procedure

1. Replay the supplied benchmark unchanged. Pin requests, shape/batch mix, concurrency, warmup, timing boundary, repetitions, aggregation rule and quality oracle. Capture the baseline distribution and end-to-end output on the actual engine and device.
2. Identify the stage dominating the target metric. If the user chose profiling, collect diagnostic traces separately from timed measurements. If they declined, use existing traces and benchmark evidence. Separate queueing, prefill, decode, transfer or modality generation where observable. Estimate how much changing that stage can move the end-to-end metric.
   With `knowledge-off`, proceed directly to candidate design. With retrieval
   enabled, run one local constraint check after baseline capture and initial
   `session diagnose` and before submitting round 1:
   `inferrsi find "<engine> <platform> constraint pitfall" --session <dir> --kinds case,record --no-external`.
   Open a relevant hit via its emitted `read_args` and respect its bounds
   before editing. If no hit applies, continue to candidate design.
3. Choose one change inside the allowed search space whose mechanism matches the measured bottleneck and the installed hardware/engine. Record the predicted profile signature. Compare the candidate against retained references using the same workload, quality evaluation and resource conditions. Alternate unchanged baseline and candidate trials only when the approved brief selects AB/BA. If the sequential guard marks a reference stale, refresh both the initial baseline and the incumbent before submitting another candidate. When the approved brief opts into Box screening (`screen_only`), you may pre-screen `>= 1` committed single-module candidates with `inferrsi session screen-candidates` and an absolute `INFERRSI_BOX_LEASE_DIR` (using `--box-profile` and optional matching `--box-lease-dir` for `registered_profile`, or a frozen `box_local_spec` without `--box-profile` for `ad_hoc_local_search_only`), with no silent downgrade between modes; Box outputs remain `search_only`, and promoted candidates still require independent cold `session round` and `session final`. When the campaign uses formal resident Box rounds (`box_round` with `service_reuse`, an absolute `INFERRSI_BOX_LEASE_DIR`, and without `candidate_static_check`) and the installed CLI exposes `session round --async` and `session wait` (otherwise keep using synchronous `inferrsi session round`), prefer `inferrsi session round --session <dir> --async ...` so candidate snapshot sealing completes under `.session.lock` and returns control immediately while the detached worker evaluates on the device; Phase 1 refuses `--async` on non-Box campaigns and whenever `candidate_static_check` is enabled. Before `inferrsi session wait --session <dir> --until measured --attempt <id>` returns (during the `measure` window), overlap only low-CPU work (thinking, reading code, designing the next hypothesis, editing text), avoiding both accelerator contention and contention for the worker's CPU cores on the same host; defer heavier local CPU validation (`py_compile`, container import checks, offline unit tests, and commit checks) until `measured` is reached and the `quality` window begins, or pin those checks to CPU cores the worker does not use. Never run device microbenchmarks, extra model loads, or any process that contends for the reserved accelerator while an async round is active. Read the early performance summary returned by `inferrsi session wait --session <dir> --until measured --attempt <id>` as non-authoritative (`authoritative: false`, `verdict: null`) to steer next-round edits during the `quality` window, then always wait for `inferrsi session wait --session <dir> --until settled --attempt <id>` (authoritative verdict) before admitting the next round, updating the incumbent, or claiming acceptance.
4. After each change, compare the target metric, uncertainty and quality gate. Restore the incumbent if quality fails or the benefit is indistinguishable. When the bottleneck moves, revisit the evidence within the approved profiling choice. If repeated valid rounds under the same diagnosis fail to advance the incumbent, use the current run history to revisit the diagnosis under `knowledge-off`. With retrieval enabled, follow the post-stagnation retrieval protocol in `optimization-search-policy`. Recheck the selected change end to end with the original script.

## Select supporting skills from observed evidence

When retrieval is enabled, load the skill whose trigger is observed. Check its revision, prerequisites and
scope before using its output. If none fits, search the observed component and
symptom, then verify any result against the actual model, engine, OS and device.

| Observation in this run | Load skill ID | Returned evidence and next decision |
| --- | --- | --- |
| The supplied benchmark lacks an agreed workload boundary or modality quality oracle. | `inference-benchmark-design` | Obtain a workload and parity protocol. Resolve the missing gate and measure the baseline before comparing candidates. |
| A profile hotspot or queue is visible, but which dependency delays the target is unclear. | `diagnose-inference-bottleneck` | Trace the metric to an event or capacity limit, retain the replayable evidence and choose one falsifiable control. |
| Replayable evidence puts an Ascend or CUDA device operator (including Triton) or its dispatch on the critical path and the brief permits edits there. | `kernel-writing-guide` | Trace the actual caller. Follow “Choose the next action from the caller” for authorized CANNBot or MindIE-Agent help on Ascend, or the matching CUDA specialist. Apply native preflight for CANN or vLLM-Ascend integration. Replay dispatch, parity and the approved comparison. |
| The candidate dependency is known and its achievable end-to-end contribution needs a bound. | `performance-ceiling-analysis` | Estimate stage share and achievable headroom. Investigate the next limiting stage if even eliminating this one cannot meet the target. |
| Several legal changes could address the profiled limit. | `optimization-search-policy` | Obtain a ranked shortlist with mechanisms, expected signals and cost. Test one bounded candidate, then retain or revert it using the paired evidence. |
| A prior trial appears to match the bottleneck or an earlier candidate failed. | `inference-optimization-casebook` | Retrieve the prior workload, decision and retry condition. Reuse its hypothesis only after comparing target conditions and retest on this run. |

Continue host diagnosis for a host-bound limit. If the device critical path is
unclear or the brief permits only read access to native code, retain the
diagnosis and evidence as a handoff for the next authorized step.

## Acceptance and handoff

### Functional delivery of a new native operator

Complete the functional handoff when the authorized build succeeds at the
pinned target revision with the selected toolchain, numerical checks pass
against the reference under the frozen contract, and a replay exercises the
intended caller and registered path. Retain the ACLNN caller or vLLM-Ascend
Torch dispatch results, including applicable graph and fallback checks. If
authorization or the target environment is missing, record the checks actually
run and leave the remaining checks pending. A functional request with no
performance target uses these criteria to close the task.

### Delivery against an approved performance target

Finish when the selected candidate meets the user's metric and quality criteria on an independent end-to-end replay. If trials disagree, identify a targeted control such as an unchanged repeat to separate run variance from the candidate effect. Retain the best verified baseline if budget expires.
If the allowed search space or budget is exhausted, record the blocker, the
evidence already obtained and the smallest remaining discriminating test.
