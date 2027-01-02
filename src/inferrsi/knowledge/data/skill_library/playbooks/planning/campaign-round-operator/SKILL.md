---
name: campaign-round-operator
description: >-
  Plan, run, and monitor an InferRSI optimization Test with a fixed number of
  completed parallel Rounds. Use when assigning lane agents, deciding whether
  a joint close spent the Round budget, or handing off a campaign in progress.
metadata:
  inferrsi: |
    {
      "schema_version": 1,
      "profile": "local-skill-v1",
      "kind": "skill",
      "discovery_role": "playbook",
      "status": "candidate",
      "origin": ["first-party"],
      "consumption_mode": "packaged",
      "tags": ["optimization", "campaign", "operator", "parallel-round"],
      "empirical_validation": "not_run",
      "provenance_readsets": [],
      "searchspace_not_applicable": "This checklist organizes an experiment; it does not select an optimization for a SearchSpace coordinate.",
      "applicability": {
        "scope": "A fixed-round campaign in which isolated lane edits are evaluated together before the next incumbent is selected.",
        "prerequisites": "A parallel-round harness and the ability to identify the incumbent, read the campaign receipts, and reserve devices for the declared workload.",
        "input_contract": "An agreed initial tree, a close budget, a planner and lane assignments, an exclusive device pool, a repeatable workload, and the frozen gate parameters.",
        "produced_artifact": "A round ledger backed by completed close receipts, with the evidence and selected incumbent needed to resume the campaign.",
        "refusal_point": "Do not start against an unverified incumbent or advance the campaign without a completed close receipt."
      },
      "recommendations": [
        "Give one planner responsibility for adapting the next assignment from the previous close.",
        "Use the harness receipts to distinguish a completed retain from a round waiting for evidence or devices.",
        "Record the selected incumbent, the paired gate result, and the reason for the next set of directions."
      ],
      "validation_plan": [
        "Match counted rounds to committed close receipts and bind each next assignment to the resulting incumbent.",
        "Check the joint evidence against the frozen gate and keep queued or refused closes out of the completed count."
      ],
      "limitations": [
        "Applies to the parallel-round harness, not Continuous Lane.",
        "Does not prescribe a product-specific workload, retry count, or performance target."
      ]
    }
---

# Run a fixed-round optimization Test

A Test owns a campaign directory and a budget of **completed** Rounds. A Round
starts from one incumbent. Lanes propose independent patches, and the harness
judges the combined candidate once. A successful close either promotes a
successor or retains the incumbent. Use
[`parallel-round-campaign`](../parallel-round-campaign/SKILL.md) for lane intake
and for reading the joint verdict.

## Open the Test

Record the initial revision and verify the bytes the service will actually
load. Start a new Test from the agreed clean tree unless the user names a
specific earlier successor. Keep the Test directory, worktrees, leases, and
running services distinguishable from those of other campaigns. Do not borrow
devices held by another Test or stop a service you do not own.

Before spending a Round, agree on:

- The Round budget, lane IDs and disjoint edit scopes, allowed device IDs and
  topology, selected serving entry point, protected setup files, deadlines, and
  the owner of the run. The harness owns builds, serving, and measurement.
- The exact workload and gate direction. For a service, specify the model,
  endpoint, input shape or request size, seed if relevant, and the measurement
  boundary. Compare the same workload on both sides; a smaller request is a
  separate result. Log component timings on both sides without substituting a
  component for the declared gate.
- The number of end-to-end trials per arm (`metric.repeats` for the
  parallel-round plan), the improvement floor (`min_improvement_pct`), and the
  number of complete joint pairs (`minimum_pairs`). Pick the sample count before
  observing either side. Readiness is not a sample; use trials from the actual
  serving configuration once ready. Do not change the workload, repetitions, or
  thresholds to rescue a candidate.

## Dispatch, then close

Give a dedicated planner the frozen incumbent and the last committed result.
For a multi-agent Test, keep this role distinct from the operator and lane
editors; the planner does not need a measurement device. For each assignment
record the plan revision, lane scope, reachable code path, and a falsifiable
prediction about the measured workload. Check that the lane
received the intended scope. An off-path or unchanged submission goes back to
the planner; it is not evidence that the hypothesis failed. Start any baseline
work the operator workflow supports while lanes edit, without treating those
results as the baseline for joint close.

Send unsuccessful startup evidence back to the responsible editor: keep the
readiness failure and log excerpt, keep repairs inside the lane, and follow the
campaign's debug budget and the harness deadline. Don't manufacture a rejected
receipt from an unmeasured or unresolved attempt. If the harness reports an
unsettled or missing receipt, diagnose it and retry through the supported
workflow in the same Round.

Call joint close only when the submitted tickets have settled.

- **Measurement:** if there are passing lane overlays, the harness compares
  their stack with the frozen incumbent on each fitting device group from the
  plan that it can lease and qualify. A replica is one such measurement group,
  not one of the editors.
- **Decision:** an explicit replica assess `FAIL` vetoes promotion. Missing
  evidence is not a veto. The harness can promote using the remaining readable
  assess-`PASS` trials if their complete pairs satisfy the frozen gate and the
  successor still verifies. Use the
  [two-group example](../parallel-round-campaign/SKILL.md#interpret-the-joint-decision)
  to distinguish a short pool from a refused measurement.

## Resume from the receipt, not the dashboard

- **Closed and accepted:** record the verified successor as the next
  incumbent. **Closed and retained:** reuse the incumbent. Either outcome uses
  one Round. A settled round with no passing lanes can retain without a joint
  measurement; record that reason instead of inventing a speed result.
- **Queued:** the Round is still open; check the planned leases or device
  qualification. Don't book another Round to replace it.
- **Refused:** leave the Round open. Keep the reason and any evidence already
  produced; resolve the faulty stage before retrying. Do not edit harness
  receipts or promote by merging the lane trees manually.

Use the harness `close.json` as the completion record. Record its Round and
incumbent identity, ticket results, any successor, per-replica assess outcomes,
pair count, comparable metrics and the evidence location. The evidence and
receipt belong together. While watching, report running lanes, the reason an
open close is blocked, and the completed count; don't restart a live
measurement to get a tidier log. Feed the committed result back to the planner
before the next dispatch and record why the plan changed or stayed the same.
Stop once the completed count reaches the budget, even if the last Round
retained the incumbent.

## Check that this is the right harness

Continuous Lane schedules charged attempts and settles candidates as the
incumbent changes. It does not insert a joint-close barrier between batches of
lanes. Use its own contract ([#1197](https://github.com/InferMatrixLab/InferRSI/issues/1197))
for planning triggers, resume, and settlement. A live watchdog or worker alone
does not prove that the planner is receiving results.

Implementation anchors: `prepare_parallel_round`, `parallel_ticket_status`,
and `close_parallel_round` in
`src/inferrsi/harness/manager/_parallel_round.py`; the close and receipt
scenarios in `tests/harness/test_parallel_round.py`.
