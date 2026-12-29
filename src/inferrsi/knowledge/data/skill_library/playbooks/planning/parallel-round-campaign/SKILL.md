---
name: parallel-round-campaign
description: Use when one optimization campaign splits a model tree into disjoint lanes, then jointly accepts or retains the base. Reject a direction that names code absent from its glob, re-dispatch a lane that does not edit, measure the stacked tree once on every device group that fits, and count every closed outer round toward a fixed budget.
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
        "input_contract": "The outer-round budget, one glob per lane, the incumbent tree, a direction for each lane, the campaign metric, the gate sample count N, the gate request size when it matters, the list of boot-breaking keys, and the frozen minimum_pairs and min_improvement_pct.",
        "produced_artifact": "One closed record per outer round. Each lane either edited inside its glob or was re-dispatched once and then dropped. The joint verdict pairs incumbent and candidate samples by replica, workload, and repetition, requires at least the frozen minimum_pairs complete pairs, compares paired medians with the frozen min_improvement_pct, and either promotes a successor or retains the incumbent.",
        "failure_modes": [
          "A direction names a file or symbol that is absent from the incumbent or outside the lane glob",
          "A hypothesis note or an edit outside the glob is submitted as the lane change",
          "A change to a boot-breaking key is recorded as a latency result",
          "A lane starts the server or edits the measure script",
          "A missing or unsettled receipt is rewritten to force a counted close",
          "A joint run with no readable measurements or settled hard FAIL is recorded as a retain",
          "A replica assess FAIL is dropped to let another replica authorize promotion",
          "The stacked tree is measured on one device group while other groups that fit sit idle",
          "Unpaired joint samples or each replica judged as its own promote verdict",
          "Fewer complete pairs than the frozen minimum_pairs still promotes",
          "Joint close ignores the frozen min_improvement_pct or reuses Lane means instead of AB pairs",
          "An extra outer round replaces a round that retained the incumbent",
          "A direction lands on a sibling product or device branch the gate request never runs",
          "A win measured on a smaller request size is treated as the contest metric"
        ],
        "refusal_point": "Refuse a direction whose named file or symbol is not inside that lane's glob. Refuse a glob that matches no file. Do not submit a boot-breaking edit or an unchanged tree. Do not open an extra outer round to replace a round that retained the base."
      },
      "recommendations": [
        "Freeze the outer-round budget, the lane globs, the gate metric, the sample count N, minimum_pairs, min_improvement_pct, the request size when it is part of the metric, and the boot-breaking keys before round 1.",
        "Reject a direction whose named file or symbol is not inside its glob, and re-dispatch once a lane that does not edit inside its glob.",
        "Send a boot-breaking edit back once in the same round; drop the lane if the key is still changed.",
        "At joint close, run one copy of the stacked tree on every device group that fits, pair AB samples from replicas with assess PASS, and require a shared promote decision with enough complete pairs, strict improvement, and the frozen min_improvement_pct.",
        "Count every closed round, whether the successor was promoted or the incumbent was retained.",
        "Name the served model path and the device branch the gate actually runs before assigning globs."
      ],
      "limitations": [
        "The procedure states how a declared lane campaign is assigned, measured, and counted. It does not choose a hardware resource layer.",
        "When more than one replica runs, cross-device variation is part of the paired median gate."
      ],
      "provenance_readsets": []
    }
---

# Run a fixed number of disjoint outer rounds

The outer budget is fixed before the first round. A campaign that asks for five
rounds starts and closes five rounds. Each closed round counts once. Promoting
a successor and retaining the incumbent are both completed rounds. Those rounds
are not repeats of the joint measurement.

## Assign disjoint globs

The planner chooses the globs. Prefer broad, directory-level patterns so a lane
can reach the real bottleneck without being pinned to one file. A glob must
match at least one real file in the incumbent, and no two globs may overlap. A
pattern that matches nothing is rejected.

## Stay on the measured path

Before assigning, name the served model and the code path the gate request
actually runs. Globs and directions must land on that path. Sibling products
in the same tree (other pipelines, unused entrypoints, session stacks the gate
does not exercise) are out of scope for that Test even if they look similar. A
Round that only edits off-path files can look busy and still leave the gate
unchanged. That Round was wasted.

Dead code counts as off-path. If the incumbent has no production import of the
named type, do not assign it.

## Match the device branch the gate runs

A file in the right directory is still off the path when the edit sits only in
a branch the gate never takes (for example a CUDA-only kernel while the gate
runs on NPU, or `if not is_npu()` while the request is on NPU). Confirm the
forward the gate uses actually calls the named symbol on that device.

Do not assign a host-side micro-edit as the direction: caching a boolean,
hoisting an import, or shortening an idle dequeue timeout. Those compile,
sometimes pass a noisy short median, and do not move the joint. An idle
timeout bounds the wait when the queue is empty. The success path does not sit
on that timeout.

If a lane finds the named symbol is not on the measured call chain, it does
not edit the symbol just to produce a diff. It says so in
`/traces/hypothesis.txt` (that path, not `/work/traces/`) and edits an
on-path symbol inside the same glob, or stops.

## Declare the gate sample count N

Each side of a comparison is N end-to-end samples on one process. The median is
the gate. Freeze N in the gate inputs before Round 1 and keep it for every lane
and the joint. The common examples (N=30 for a cheap short image request; N=5
for an expensive large canvas such as 4096²) are cost guidance, not a universal
policy; the declared N is the requirement. A lane passes when its median beats
the incumbent median from the same devices and the percent improvement clears
the frozen `min_improvement_pct`; strictly faster alone is not a pass. Do not
spend a second boot to "confirm" a thin median, and do not treat the max-min of
the N as the pass bar.

## Init-once and never-hit caches are not the hot path

A symbol can sit in the served package and still not pay per request step.
Reject directions whose only cost is model `__init__`, registry validate, one
admission check at boot, or a cache whose key changes every step so it never
hits. Prefer work that runs every layer × every step, or a stage the profile
shows is a large fraction of the request.

## Gate size is part of the metric

A small-canvas campaign and a large-canvas contest are different gates. Tile
counts, sequence length, and cross-device traffic can scale with the canvas. Do
not treat a win measured on the smaller request as the contest number. If the
product metric is a fixed size (for example 4096×4096), freeze that size before
Round 1. Read the recipe before assuming the request size equals the compute
size.

## Every Round measures and closes

Edit, boot, sample the gate, then promote or retain. An edit-only pass that
never boots the candidate does not promote a successor, so the next Round
still starts from the same base. Do not spend the outer budget that way.
Stacking many same-base work trees after the Test ends is not a joint close.

## Check the direction before dispatch

A lane direction must name a file and a symbol that can be opened inside that
lane's glob. Search the incumbent tree. If the name is not there, reject the
plan and write another direction from a file that is there. Do not send the
lane after a function, type, or path the tree does not contain, and do not
name a file that lives outside the assigned glob.

The direction has to aim at the campaign metric on the measured path. Say
which metric the lane is trying to move. A change that speeds a recorded
component and slows the gate can still fail. The gate decides.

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

## Boot failure returns to the editing agent

If measurement finds the candidate cannot become ready, that is a debug turn,
not an immediate negative close. Hand the ready-probe reason and the serve log
tail to the same lane agent, let it fix the tree inside its glob, then boot and
measure again. Repeat up to 30 times in the same outer round. After 30 failures,
or if the agent makes no source change, reject the lane with no candidate
samples.

## Close on every device group that fits

Submit only a tree that differs inside its glob. A change that measures slower,
misses the frozen `min_improvement_pct`, or falls outside the glob is a finished
negative result for that lane. A change
that fails to start is finished only after the boot-debug budget above is
spent and the harness has recorded a settled rejection. A missing or
`unsettled` receipt refuses close; do not rewrite it as `rejected`. Preserve
the evidence, resolve the underlying failure through the harness, and retry
close in the same round without incrementing the closed count. If all
receipts are settled and no lane passed, close as retain without joint samples.

Freeze `minimum_pairs` and `min_improvement_pct` before round 1. The joint gate
uses the same `min_improvement_pct` threshold as each lane assess.

Close stacks only the lanes that passed their own measurement. Copy that one
stacked tree onto every device group the round can hold. A group is the device
count one lane used. Three lanes that each took two devices, with six devices
free, means three replicas in parallel. Each replica boots the stacked tree once
and alternates incumbent and candidate trials on the same process against a
frozen incumbent snapshot—not the mean of lane baselines measured on other
devices. Readiness allows sampling; it is not promotion eligibility. Preserve
the evidence from all fitting groups for diagnosis. Only replicas with assess
`PASS` and readable trials can supply promotion evidence. Readable trials from
an incomplete assessment are diagnostic only. Any replica assess `FAIL` vetoes
promotion of the whole stack, even if another replica passes or the failed
replica's metric file is unreadable. Never drop that verdict from the shared
assessment or decide from only the lead or fastest replica.

Enter the joint gate only through **complete pairs**: same replica, workload,
and repetition must have both an incumbent arm and a candidate arm. Drop
incomplete or conflicting pairs; an unpaired pool is not a verdict. Promote
only when the shared joint evaluator returns `promote`, at least `minimum_pairs`
complete pairs remain across the eligible replicas, the paired candidate
median is strictly better in the frozen metric direction, and the percent
improvement clears `min_improvement_pct`.

A settled assess `FAIL` retains the incumbent even if the headline metric
improves. Without an explicit assess `FAIL`, if no replica produces readable
joint measurements, refuse close: keep the incumbent, diagnose the failure,
and retry the same round. Do not invent a joint number, write a closed record,
or count a refused or queued close toward the budget. Stop when completed
promote-or-retain rounds reach the budget.

Only when the round has a single fitting device group is it a single-group
run. One survivor from a multi-group run does not change the required replica
coverage or lower the frozen `minimum_pairs`.

## Continuous Lane (#1333) is not this playbook

InferRSI **Continuous Lane** (`open_continuous_lane`, #1197 contract) reuses Lane
ids but **drops the outer Round barrier**. Lane globs must not overlap;
`open_continuous_lane` refuses a plan whose globs overlap. Do not map those
campaigns onto Test / Round / joint-close steps above.

| | Parallel-round Test (this skill) | Continuous Lane (#1333) |
| --- | --- | --- |
| Progress unit | One **closed Round** (plan → all Lanes → joint close) | One **charged attempt** per claimed ticket (edit → serve → measure) |
| Budget | Fixed **Round** count; promote and retain both count | Fixed **attempt** count; set `no_refill` when the budget must not extend after promote |
| Stack close | Stacked tree + joint gate after each Round | **M0** merge queue promotes one winner at a time; no per-round stack measure |
| Incumbent | Frozen per Round; joint AB pairs against a frozen incumbent snapshot per replica (`joint_pairs`) | Lineage tree moves on promote; orphans need explicit adopt |
| Gate examples | Image median latency, duplex clips | CannBench `official_score` (higher better), kernel eval jobs—**lanes never edit measure** |
| Babysit | Watch closed-round count | Stage **watchdog** (+ optional multi-operator **chain** supervisor), relay health, cancel stale tickets |

Use this file for fixed-round parallel campaigns (for example image Tests). For
unattended CL on Ascend/CannBench, follow the #1197 harness contract and an
operator babysit checklist that imports `inferrsi.harness.continuous_lane` from
the contract checkout—not the parallel-round tree alone.
