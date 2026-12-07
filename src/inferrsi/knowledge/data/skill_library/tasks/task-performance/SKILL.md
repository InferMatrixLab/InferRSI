---
name: task-performance
description: Use when a correct inference baseline misses a latency, throughput, memory or cost target. Compare compatible changes under the user's workload and quality gate.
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
        "scope": "Optimization of a specified metric under fixed workload, quality and resource constraints.",
        "input_contract": "Actual hardware, model, engine, script and flags, benchmark, acceptance criteria, current diagnosis, permitted changes and budget.",
        "produced_artifact": "Baseline and candidate measurements, quality checks, trade-offs and final replay.",
        "refusal_point": "Record missing evidence or an exhausted search budget and identify the smallest discriminating test before declaring success."
      },
      "provenance_readsets": []
    }
---

# Optimize a measured inference bottleneck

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
3. Choose one change inside the allowed search space whose mechanism matches the measured bottleneck and the installed hardware/engine. Record the predicted profile signature. Compare the candidate against retained references using the same workload, quality evaluation and resource conditions. Alternate unchanged baseline and candidate trials only when the approved brief selects AB/BA. If the sequential guard marks a reference stale, refresh both the initial baseline and the incumbent before submitting another candidate. When the approved brief opts into Box screening (`screen_only`), you may pre-screen `>= 1` committed single-module candidates with `inferrsi session screen-candidates` and an absolute `INFERRSI_BOX_LEASE_DIR` (using `--box-profile` and optional matching `--box-lease-dir` for `registered_profile`, or a frozen `box_local_spec` without `--box-profile` for `ad_hoc_local_search_only`), with no silent downgrade between modes; Box outputs remain `search_only`, and promoted candidates still require independent cold `session round` and `session final`.
4. After each change, compare the target metric, uncertainty and quality gate. Restore the incumbent if quality fails or the benefit is indistinguishable. When the bottleneck moves, revisit the evidence within the approved profiling choice. Recheck the selected change end to end with the original script.

## Select supporting skills from observed evidence

Load the skill whose trigger is observed. Check its revision, prerequisites and
scope before using its output. If none fits, search the observed component and
symptom, then verify any result against the actual model, engine, OS and device.

| Observation in this run | Load skill ID | Returned evidence and next decision |
| --- | --- | --- |
| The supplied benchmark lacks an agreed workload boundary or modality quality oracle. | `inference-benchmark-design` | Obtain a workload and parity protocol. Resolve the missing gate and measure the baseline before comparing candidates. |
| A profile hotspot or queue is visible, but which dependency delays the target is unclear. | `diagnose-inference-bottleneck` | Trace the metric to an event or capacity limit, retain the replayable evidence and choose one falsifiable control. |
| The candidate dependency is known and its achievable end-to-end contribution needs a bound. | `performance-ceiling-analysis` | Estimate stage share and achievable headroom. Investigate the next limiting stage if even eliminating this one cannot meet the target. |
| Several legal changes could address the profiled limit. | `optimization-search-policy` | Obtain a ranked shortlist with mechanisms, expected signals and cost. Test one bounded candidate, then retain or revert it using the paired evidence. |
| A prior trial appears to match the bottleneck or an earlier candidate failed. | `inference-optimization-casebook` | Retrieve the prior workload, decision and retry condition. Reuse its hypothesis only after comparing target conditions and retest on this run. |

## Acceptance and handoff

Finish when the selected candidate meets the user's metric and quality criteria on an independent end-to-end replay. If trials disagree, identify a targeted control such as an unchanged repeat to separate run variance from the candidate effect. Retain the best verified baseline if budget expires.
If the allowed search space or budget is exhausted, record the blocker, the
evidence already obtained and the smallest remaining discriminating test.
