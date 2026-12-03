---
name: parallel-round-campaign
description: >-
  Use when one optimization campaign splits a single model tree into disjoint
  lanes and then accepts or retains that shared base as a whole. Covers
  freezing the outer-round budget and globs, rejecting directions that name
  code outside a lane, re-dispatching a lane that does not edit, returning a
  boot-breaking key once, and measuring one copy of the stacked tree on every
  device group that fits before deciding on one pooled median.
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
        "produced_artifact": "One closed record per outer round. Each lane either edited inside its glob or was re-dispatched once and then dropped. The joint verdict pools the samples from every replica of the stacked tree and either promotes a successor or retains the incumbent.",
        "failure_modes": [
          "A direction names a file or symbol that is absent from the incumbent or outside the lane glob",
          "A hypothesis note or an edit outside the glob is submitted as the lane change",
          "A change to a boot-breaking key is recorded as a latency result",
          "A lane starts the server or edits the measure script",
          "One unsettled lane refuses the whole round",
          "The stacked tree is measured on one device group while other groups that fit sit idle",
          "Samples from the replicas are judged as separate verdicts instead of one pooled median",
          "An extra outer round replaces a round that retained the incumbent"
        ],
        "refusal_point": "Refuse a direction whose named file or symbol is not inside that lane's glob. Refuse a glob that matches no file. Do not submit a boot-breaking edit or an unchanged tree. Do not open an extra outer round to replace a round that retained the base."
      },
      "recommendations": [
        "Freeze the outer-round budget, the lane globs, the gate metric, and the boot-breaking keys before round 1.",
        "Reject a direction whose named file or symbol is not inside its glob, and re-dispatch once a lane that does not edit inside its glob.",
        "Send a boot-breaking edit back once in the same round; drop the lane if the key is still changed.",
        "At joint close, run one copy of the stacked tree on every device group that fits, pool the samples, and decide on one median.",
        "Count every closed round, whether the successor was promoted or the incumbent was retained."
      ],
      "limitations": [
        "First-party campaign procedure; no external paper readset and no measured campaign gain is claimed here.",
        "When more than one replica runs, cross-device variation is part of the pooled median. A harness that still measures the stacked tree on one server has not yet followed this close rule."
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
that lane. An unsettled lane is that lane's negative result. It does not
refuse the whole round.

Close stacks only the lanes that passed their own measurement. Copy that one
stacked tree onto every device group the round can hold. A group is the device
count one lane used. Three lanes that each took two devices, with six devices
free, means three servers. Each server runs the same stacked tree against the
incumbent, alternating the two sides. Pool every finished sample. The gate is
one median of the pooled candidate samples compared with one median of the
pooled incumbent samples. A replica that does not become ready is left out. If
every replica fails, retain the incumbent and do not invent a joint number. A
joint result that is not strictly faster retains the incumbent. Write the
round record either way. When the number of closed rounds reaches the budget,
stop.

When only one device group fits, the close is that one server. That is the
same rule with one replica.

## Limits

Reading this skill authorizes no server start, device lease, repository edit
or measured claim. The composing application and `parallel_round` own those
steps. If the harness still measures the stacked tree on one device group,
report that the close rule above is not yet implemented rather than treating
the single-server result as the multi-replica procedure.
