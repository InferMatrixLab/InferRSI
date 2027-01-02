---
name: parallel-round-campaign
description: >-
  Scope parallel optimization lanes, submit in-scope edits against one
  incumbent, and interpret the combined candidate's joint close. Use for
  parallel-round campaigns with per-lane gates and paired replica evidence.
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
      "tags": ["optimization", "experiment-design", "campaign", "parallel-round"],
      "empirical_validation": "not_run",
      "provenance_readsets": [],
      "searchspace_not_applicable": "Lane ownership and replica verdicts are experiment mechanics, not hardware-layer or lifecycle choices.",
      "applicability": {
        "scope": "A parallel-round plan with protected paths, independent lane scopes, and a joint gate over an explicitly leased device pool.",
        "prerequisites": "A prepared round plan, the matching incumbent tree, lane scopes checked against that tree, and a harness that owns the trial commands and device leases.",
        "input_contract": "The incumbent snapshot, authorized edit globs, a direction on the measured call path, the workload and devices, and the frozen repeat, pair, and improvement requirements.",
        "produced_artifact": "In-scope tickets with harness outcomes and a joint close receipt backed by correct pairing and replica assessments.",
        "refusal_point": "Do not submit an unchanged or out-of-scope tree, close with unresolved tickets, or accept a successor without a committed promote."
      },
      "recommendations": [
        "Verify file ownership and the live call path before dispatch.",
        "Use the same gate contract for the two arms and let the harness own the measurements.",
        "Separate explicit assess failures, which veto promotion, from unavailable evidence, which may leave the round open."
      ],
      "validation_plan": [
        "Check each ticket's changed paths against its lane scope, then verify the close used matched incumbent/candidate trials on each contributing device group.",
        "Read replica assessments and pair counts, and check the recorded disposition against the frozen gate and close receipt."
      ],
      "limitations": [
        "This procedure does not choose which devices, workload, or performance hypothesis a campaign should use.",
        "A synthetic example describes verdict semantics, not an observed accelerator result."
      ]
    }
---

# Submit lane edits and read the joint gate

Use the [operator playbook](../campaign-round-operator/SKILL.md) to freeze the
Test budget and decide when to open another Round. This playbook starts at lane
intake and ends at the joint close receipt. In Continuous Lane, a ticket is an
attempt against a changing lineage; do not apply this stack-and-close contract
there. Continuous Lane's plan globs are hints and may overlap. At serve, the
harness checks the paths actually changed by live tickets and refuses a
conflict before charging an attempt.

## Intake: prove scope and relevance

For each assignment verify the lane's glob against the frozen incumbent. It
must match a real file and must not overlap another lane or its protected
inputs. Choose a scope large enough to investigate the bottleneck without
ceding ownership of unrelated code. Check the named file and symbol, then
trace the actual path from the declared request through the selected model and
device branch. Code that is imported but runs only at startup is not evidence
of a bottleneck in a request gate. If the proposed target is outside the scope
or absent from the execution path, send it back with that evidence.

Work from the agreed incumbent. Submit an actual edit contained by that
lane's scope. Before submitting, inspect additions as well as edited files:
the harness rejects unchanged trees, edits outside the lane, deletions and
symlinks, and new paths that hit a protected or shared scope. Keep hypotheses
and traces in the campaign's record, separate from the edit payload. Never
change the measurement script, protected startup settings, or another lane's
files to get a ticket through.

## Measure, then settle the tickets

The harness owns the build, readiness, and trials. Use the same frozen metric
request and repetitions for incumbent and candidate on the allocated devices.
A lane with a better median still fails if its improvement misses
`min_improvement_pct`. For example, on a lower-is-better latency gate with a
5% floor, changing 20 ms to 19.2 ms improves by 4% and is not a pass. These are
illustrative numbers, not data to put in a live receipt.

Return a startup failure to its lane with the failing stage and evidence.
Keep the startup settings fixed while debugging the candidate and follow the
agreed retry budget; don't start a second server or classify a candidate that
never measured as a speed regression. A missing, nonterminal, or `unsettled`
ticket receipt blocks close before selection. Preserve it and let the
operator resolve that ticket in the same Round.

## Schedule the joint measurement

Close selects at most one measured PASS winner per lane and overlays those
tickets on a verified copy of the incumbent. With no passing tickets after
settlement it records a retain. A replica is a group of devices running the
joint comparison; it is not a lane or its patch. For a stacked candidate,
the harness uses each fitting group in the plan that it can lease and
qualify. Group size is the largest device count requested by a selected
lane; idle devices outside the plan are not eligible. If no group is available
or qualifies, the close stays queued.

Each running group compares the stacked candidate with the frozen incumbent.
Do not use the lane timing as either arm of this comparison.

## Interpret the joint decision

Match incumbent and candidate observations by **replica, workload, and
repetition**.
Incomplete or conflicting pairs cannot satisfy the gate. Read the resulting
paired medians in the configured metric direction, not the best device or the
mean of the lane medians.

Read assessments before interpreting the aggregate:

1. A recorded replica assess `FAIL` vetoes the entire candidate. It still
   vetoes when its own trials cannot be read or another replica has enough
   favorable pairs.
2. With no explicit `FAIL`, build the promotion pool from readable trials
   belonging to assess-`PASS` replicas. Readable trials from an incomplete
   assessment may explain a retain but cannot authorize promotion. When the
   replica measurements yield no readable trials at all and no explicit
   `FAIL`, the close is refused; there is no completed Round to record.

For example, the first of two groups produces one complete `PASS` pair that
clears the improvement floor. The other group's assessment cannot be read,
so no pair from it enters the decision. With `minimum_pairs=1` the first
group's pair can support promotion; with `minimum_pairs=2` the incumbent is
retained. A recorded `FAIL` from the second group would retain the incumbent
at either setting. Keep the missing evidence visible in the record and do not
lower the threshold or call the run a planned single-group comparison.

A measured promote requires enough complete pairs, strict improvement in the
declared direction, and the frozen percentage floor. Only the harness can
commit that result after verifying the successor still matches the measured
candidate. Inspect `close.json` and the associated joint evidence before
reporting accepted or retained. The next Round follows that receipt. Neither
an edit-only round nor a queued or refused close consumes the operator's
completed-round budget.

Implementation anchors: `submit_parallel_ticket` and `close_parallel_round`
in `src/inferrsi/harness/manager/_parallel_round.py`;
`decide_joint_close_from_evidence` in
`src/inferrsi/harness/evaluator/joint_close.py`; and the unreadable-replica,
FAIL-veto, and unsettled-ticket cases in `tests/harness/test_parallel_round.py`.
