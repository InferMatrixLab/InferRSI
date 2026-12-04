---
name: parallel-round-campaign
description: >-
  Use when one optimization campaign splits a single model tree into disjoint
  lanes and then accepts or retains that shared base as a whole. Covers
  freezing the outer-round budget and globs, rejecting directions that name
  code outside a lane, re-dispatching a lane that does not edit, returning a
  boot-breaking key once, and measuring one copy of the stacked tree on every
  device group that fits. The joint gate uses complete same-replica pairs.
  An unpaired pool of leftover samples is not a verdict. A repeated receipt
  is one arm only when its value and validity match. It counts only on the
  binding in the verified receipt plan passed beside the samples. A binding
  written on a sample does not choose the key. Replaying it under another key
  does not add a pair. A cross-key receipt with no plan entry is dropped.
  A plan entry that does not name a complete key, or whose key fields use the
  wrong type, drops that receipt. Validity is the boolean true.
  Any other conflict, or a value that is not a finite
  number, drops the pair. A sample that cannot be keyed drops the pair it
  belongs to. A side other than incumbent or candidate drops that pair.
  A key field of the wrong type names no pair. A sample that names no pair
  drops every pair. The pair gate does not abort. Arrival order does not
  change the verdict.
metadata:
  inferrsi: |
    {
      "schema_version": 1,
      "profile": "local-skill-v1",
      "kind": "skill",
      "discovery_role": "playbook",
      "status": "candidate",
      "origin": [
        "first-party"
      ],
      "consumption_mode": "packaged",
      "tags": [
        "optimization",
        "campaign",
        "parallel-round",
        "experiment-design"
      ],
      "empirical_validation": "not_run",
      "searchspace_not_applicable": "The procedure governs how a declared lane campaign is assigned and counted. It does not choose a hardware resource layer.",
      "applicability": {
        "scope": "A fixed number of outer rounds over disjoint lanes. Joint close stacks the passing lanes into one tree and measures a copy of that tree on every device group that fits.",
        "prerequisites": "The outer-round budget, lane globs, gate metric and boot-breaking keys are frozen before round 1. Reading this skill does not start servers, hold devices or change the harness; those steps belong to the composing application and to parallel_round.",
        "input_contract": "The outer-round budget, one glob per lane, the incumbent tree, a direction for each lane, the campaign metric, and the list of boot-breaking keys.",
        "produced_artifact": "One closed record per outer round that actually closes. Each lane either edited inside its glob or was re-dispatched once and then dropped. The joint verdict uses only complete same-replica pairs. A repeated receipt is one arm only when its value and validity match. It counts only on the binding in the verified receipt plan passed beside the samples. A binding written on a sample does not choose the key. Replaying it under another key does not add a pair. A cross-key receipt with no plan entry is dropped. A plan entry that does not name a complete key, or whose key fields use the wrong type, drops that receipt. Validity is the boolean true. A different receipt, a different value, or a value that is not a finite number drops that pair. A sample that cannot be keyed drops the pair it belongs to. A side other than incumbent or candidate drops that pair. A key field of the wrong type names no pair. A sample that names no pair drops every pair. The pair gate does not abort. Fewer complete pairs than the frozen minimum retains the incumbent. Otherwise one median of those paired arms must also clear the frozen min_improvement_pct; a zero incumbent median is not a ratio. Any replica assess of FAIL, or an incomplete assess, retains the incumbent even when other pairs look promotable. An unsettled ticket is not a finished negative: close refuses and writes no closed record, so that outer round is not counted.",
        "failure_modes": [
          "A direction names a file or symbol that is absent from the incumbent or outside the lane glob",
          "A hypothesis note or an edit outside the glob is submitted as the lane change",
          "A change to a boot-breaking key is recorded as a latency result",
          "A lane starts the server or edits the measure script",
          "An unsettled ticket is treated as a finished negative and the outer round is closed anyway",
          "The stacked tree is measured on one device group while other groups that fit sit idle",
          "Samples from the replicas are judged as separate verdicts instead of one median of complete pairs",
          "A candidate sample from one replica is pooled with an incumbent sample from another, so device speed is read as a speedup",
          "An extra outer round replaces a round that retained the incumbent"
        ],
        "refusal_point": "Refuse a direction whose named file or symbol is not inside that lane's glob. Refuse a glob that matches no file. Do not submit a boot-breaking edit or an unchanged tree. Do not open an extra outer round to replace a round that retained the base."
      },
      "recommendations": [
        "Freeze the outer-round budget, the lane globs, the gate metric, and the boot-breaking keys before round 1.",
        "Reject a direction whose named file or symbol is not inside its glob, and re-dispatch once a lane that does not edit inside its glob.",
        "Send a boot-breaking edit back once in the same round; drop the lane if the key is still changed.",
        "At joint close, run one copy of the stacked tree on every device group that fits. Keep a sample only with its same-replica, same-workload, same-repetition partner. Retain the incumbent when complete pairs fall below the frozen minimum, when the paired median misses min_improvement_pct, or when any replica assess is FAIL or incomplete.",
        "Count every closed round, whether the successor was promoted or the incumbent was retained."
      ],
      "limitations": [
        "First-party campaign procedure; no external paper readset and no measured campaign gain is claimed here.",
        "When more than one replica runs, cross-device variation remains inside the median of complete pairs. The same frozen min_improvement_pct gates that joint median."
      ],
      "references": [
        "../optimization-search-policy/SKILL.md",
        "../../measurement/audit-fixed-workload-claim/SKILL.md"
      ],
      "provenance_readsets": []
    }
---

# Run a fixed number of disjoint outer rounds

Use when one optimization campaign must split a shared model tree across
lanes and then accept or retain that base as a whole. This is a first-party
campaign procedure, not a paper-derived plan. It does not choose which edit
to try inside a lane; load `optimization-search-policy` for that shortlist.
It does not audit an already-written measurement report; load
`audit-fixed-workload-claim` for that check.

The outer budget is fixed before the first round. A campaign that asks for
five rounds starts and closes five rounds. Each closed round counts once.
Promoting a successor and retaining the incumbent are both completed rounds.
Those rounds are not repeats of the joint measurement.

## Assign disjoint globs

The planner chooses the globs. A glob must match at least one real file in the
incumbent, and no two globs may overlap. A pattern that matches nothing is
rejected.

## Check the direction before dispatch

A lane direction must name a file and a symbol that can be opened inside that
lane's glob. Search the incumbent tree. If the name is not there, reject the
plan and write another direction from a file that is there. Do not send the
lane after a function, type, or path the tree does not contain, and do not
name a file that lives outside the assigned glob.

The direction has to aim at the campaign metric. Say which metric the lane is
trying to move. A change that speeds a recorded component and slows the gate
can still fail. The gate decides.

## A lane that does not edit inside its glob is unfinished

The lane must change one source file inside its glob. A hypothesis note, or an
edit outside the glob, is not an edit. Revert anything outside the glob before
submit. If the work tree then still matches the incumbent, dispatch that same
lane again inside this outer round, and name a file that exists in the glob.
Do not submit an unchanged tree, and do not spend the next outer round to
replace this lane.

The lane does not start the server and does not edit the measure script.
Startup is the harness's job.

## Boot-breaking edits come back once

The campaign lists keys that stop the service from becoming ready. Changing
those keys is not a latency result. If a lane changes a listed key, send that
lane back once in the same outer round and tell it to restore the key and edit
the named bottleneck. If the key is still changed, drop the lane.

## Close on every device group that fits

Submit only a tree that differs inside its glob. A change that fails to start,
measures slower, or falls outside the glob is a finished negative result for
that lane. An unsettled ticket is not that kind of result. It means the
measurement did not yield a usable number, such as empty output, a timeout
after claim, a missing latency file, or a confinement failure. Close refuses
while any ticket is unsettled. It does not write the close record, and that
outer round is not counted as closed.

Close stacks only the lanes that passed their own measurement. Copy that one
stacked tree onto every device group the round can hold. A group is the device
count one lane used. Three lanes that each took two devices, with six devices
free, means three servers. Each server runs the same stacked tree against the
incumbent, alternating the two sides.

A sample enters the gate only as one arm of a complete pair: the same replica,
the same workload, and the same repetition, with both the incumbent and the
candidate valid. A repeated receipt is that same arm only when the value and
validity match. It counts only on the binding in the verified receipt plan
passed beside the samples. A binding written on a sample does not choose the
key. Replaying that receipt under another key does not add a pair. A
cross-key receipt with no plan entry is dropped. A plan entry that does not
name a complete key, or whose key fields use the wrong type, drops that
receipt. Validity is the boolean true. A
different receipt, a different value, or a value that is not a finite number
drops the pair, and the arrival order does not choose between them. A sample
that cannot be keyed drops the pair it belongs to. A side other than
incumbent or candidate drops that pair. A key field of the wrong type names
no pair. A sample that names no pair drops every pair. The pair gate does
not abort. If either arm is missing or invalid, drop that pair and record
why. Do not fill the gap with a sample from another replica. The gate
compares one median of the candidate arms with one median of the incumbent
arms, and only those paired arms. Freeze the minimum number of complete pairs
and the metric min_improvement_pct before round 1. Below that minimum, retain
the incumbent and do not promote. A median that is strictly better still
retains when the gain misses min_improvement_pct. A zero incumbent median is
not a ratio, so retain. If any replica assess is FAIL, retain and do not
promote from the other replicas. An incomplete assess may explain a missing
arm, but it must not promote.

The unpaired counterexample is a fast replica that keeps only a 10 ms
candidate and a slow replica that keeps only a 100 ms incumbent. Pooling those
leftovers says the candidate is faster. Both pairs are incomplete, so the gate
retains the incumbent. `tests/harness/test_joint_pairs.py` is that case.

A replica that does not become ready contributes no pairs. If every replica
fails to become ready, or the remaining complete pairs are below the minimum,
retain the incumbent and do not invent a joint number. A joint result that is
not strictly better, or that misses the frozen min_improvement_pct, retains
the incumbent. A promote and a retain each write one closed record. A refused
close does not. When the number of closed rounds reaches the budget, stop.

When only one device group fits, the close is that one server. That is the
same rule with one replica.

## Limits

Reading this skill authorizes no server start, device lease, repository edit
or measured claim. The composing application and `parallel_round` own those
steps. The harness close measures one copy of the stacked tree on every free
device group of the lane width, then applies the pair gate above.
