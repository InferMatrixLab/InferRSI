---
name: campaign-round-operator
description: >-
  Run a fixed-budget optimization campaign of Tests, Rounds, and disjoint
  Lanes. Use when the user says Test, Round, Lane, campaign, outer round,
  incumbent, successor, joint close, or asks to repeat a measured edit-and-compare
  flow, watch it, or record latency. Guides the operator through assignment,
  measurement, close, and the pitfalls that waste a baseline or corrupt the next test.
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
      "tags": ["optimization", "campaign", "parallel-round", "operator"],
      "empirical_validation": "not_run",
      "searchspace_not_applicable": "The procedure governs how an operator runs a declared Test of Rounds and Lanes. It does not choose a hardware resource layer.",
      "applicability": {
        "scope": "Operating one Test directory with a fixed Round budget, disjoint Lanes, a frozen gate metric, and promote-or-retain joint closes.",
        "input_contract": "Test name and directory, Round budget, Lane ids, gate metric and sample count N, fixed gate request, start tree, device and serve mapping, boot-breaking keys, and the frozen minimum_pairs and min_improvement_pct.",
        "produced_artifact": "Per-Round records with Lane medians, joint paired medians, promote-or-retain decisions, history lines, and a successor only when the joint assessment passes and clears minimum_pairs, strict improvement, and min_improvement_pct.",
        "failure_modes": [
          "A second Test starts on Lanes or devices a live Test still holds",
          "A Round edits without booting, sampling, and closing",
          "A Lane starts the server or edits the measure script",
          "The joint substitutes Lane baseline means instead of pairing AB samples per replica",
          "A replica assess FAIL is dropped to let another replica authorize promotion",
          "An unsettled Lane or joint run without readable evidence or a settled hard FAIL is recorded as a closed Round",
          "Joint close promotes with unpaired samples or fewer than minimum_pairs complete pairs",
          "Joint close ignores the frozen min_improvement_pct",
          "A smaller-canvas win is treated as a larger-canvas contest result"
        ],
        "refusal_point": "Refuse edit-only Rounds as campaign progress. Do not count refused or queued closes. Refuse to open an extra Round to replace one that retained the incumbent. Refuse to continue from a prior successor unless the user names it."
      },
      "recommendations": [
        "Agree the Test name, Round budget, Lane ids, gate metric, N, request size, start tree, and devices before Round 1.",
        "Start incumbent samples as the Round opens, in parallel with planning and editing.",
        "Freeze minimum_pairs and min_improvement_pct before Round 1; close stacks passing Lanes, runs every fitting device group, pairs joint samples, and counts promote and retain alike."
      ],
      "limitations": [
        "Product-specific boot keys and serve scripts belong in the campaign record, not in this skill.",
        "The duplex clip schedule paragraph is an example workload contract, not a universal gate."
      ],
      "provenance_readsets": []
    }
---

# Operate a Test of Rounds and Lanes

This skill is for the operator who starts, watches, and records a campaign.
The lane playbook `parallel-round-campaign` tells each lane how to edit.
Keep this file generic. Name the service, the metric, and the boot-breaking
keys in the campaign record. Do not copy product-specific keys into a new campaign.

## Names

- **Test**: one campaign directory, one start tree, one fixed Round budget.
- **Round**: one outer cycle. Plan, edit, measure each Lane, then one joint close.
- **Lane**: one editor with a glob that does not overlap the other Lanes.
- **Incumbent**: the tree a Round diffs and measures against. Round 1's incumbent is the Test start tree.
- **Successor**: the tree written when the shared joint evaluator returns `promote` with enough complete pairs, paired medians strictly better on the gate metric, and improvement at least the frozen `min_improvement_pct`. The next Round uses it. A completed retain keeps the incumbent; a refused or queued close leaves the Round open.

A Test that asks for five Rounds closes five Rounds. Promoting and retaining both count. Do not open a sixth Round to replace a Round that kept the incumbent.

## Not Continuous Lane (#1333)

**Continuous Lane** shares Lane ids but is a different operator contract: no
outer Round, no stack-and-joint close each cycle. Lane globs must not overlap:
`open_continuous_lane` refuses a plan whose globs overlap. The driver claims
tickets until the **attempt** budget is exhausted; M0 serializes promotes;
CannBench-style gates run in harness jobs the Lane must not rewrite.

Refuse to run this checklist on a `lanes4_cl` tree unless the user explicitly
asks for a **parallel-round** Test with round barriers. For CL babysit (relay,
HOLD, orphan adopt, `BIS_CL_NO_BUDGET_REFILL`, long watchdog windows, multi-stage
chain handoff), use the Continuous Lane operator material tied to #1197—not the
Round steps below.

## Agree this before Round 1

Write it down where the next operator will see it:

- Test name and directory. The next Test is a new directory.
- Round budget and Lane ids.
- The one gate metric, and which components are recorded but do not gate.
- The fixed gate request (same prompt, size, seed, endpoint) used for every incumbent, Lane candidate, and joint sample.
- The start tree. It is a copy of the agreed clean incumbent, the same tree the first Test used, unless the user says to continue a named successor.
- Which live servers and devices boot the candidate trees, and how the edited tree is mounted into those servers. Renaming containers for privacy does not remove this requirement.
- The served model / entry path the gate actually exercises. Planner directions must aim there, not at sibling products in the same monorepo.
- Boot-breaking keys for this service. A change to those keys is not a latency result.
- Frozen `minimum_pairs` for joint close (how many complete replica/workload/repetition pairs must survive pairing to promote).
- Frozen `min_improvement_pct` on the gate metric (same percent bar each Lane assess and the joint gate use).
- Who may use which devices. A Lane never starts the server. The harness does.

A config file handed over only as a secret source contributes that secret and nothing else. Do not copy its tools, memory, debug, or team settings into the agent config.

## Edit-only is not a Round

A Round that only edits and writes `EDIT_ONLY` / `measured=no` does not count as optimization progress. Without boot, gate samples, and a promote-or-retain close, every later Round still starts from the same base. Stacking those work trees after the fact is a diagnostic, not a campaign result. Do not open a multi-Round Test in edit-only mode to "save the live servers" unless the user explicitly asks for an edit-only scratch pass. Privacy-friendly container names are fine; skipping measure is not.

## Image gate: declare the sample count

Each image comparison is the median of N end-to-end requests on the same process. N is part of the frozen gate: declare it before Round 1 and keep it for every lane and the joint. The examples (N=30 for a cheap 1024² gate, or N=5 for an expensive 4096² gate) are cost guidance only; the declared N is the requirement. Pass only when the candidate median beats the incumbent median on the same devices and the percent improvement clears the frozen `min_improvement_pct`; a strictly faster median below that floor does not pass. Do not add a second boot, and do not reject a faster median because the slowest and fastest of the N are far apart.

## One Round

1. The planner reads the lane playbook and the incumbent. It assigns globs that are as broad as practical (directory-level patterns, not single files). Each glob matches at least one real file. Globs do not overlap. A direction names a file and a symbol that exist inside that glob and says which gate metric it tries to move.
2. Each Lane edits inside its glob. Revert anything outside the glob. If nothing inside the glob changed, dispatch that Lane once more in this Round. Do not submit an unchanged tree. While that happens, the harness is already measuring the incumbent. See the schedule below.
3. Refuse a boot-breaking edit before submit. Send that Lane back once and tell it to restore the key and edit the named bottleneck. A second failure stays rejected.
4. Boot the candidate once. Readiness is that same boot. When the server is ready, take the candidate samples on that process. Do not stop it and boot it again for a clean measure. If the candidate does not become ready, hand the error message (ready-probe reason and serve log tail) back to that Lane's editing agent, let it debug inside the same Round, then boot and measure again. Repeat up to 30 times. After 30 failures, reject the Lane with no candidate samples.
5. Compare that Lane's candidate samples with the incumbent samples taken on the same devices. The Lane passes only when that comparison clears the frozen `min_improvement_pct`; a strictly faster median below that floor does not pass and is not stacked.
6. Before joint close, require each submitted Lane to have a settled receipt. A missing or `unsettled` receipt refuses close. Keep the receipt and resolve the measurement or settlement problem before retrying the same Round through the harness. Never rewrite an unsettled receipt to `rejected` to force a close.
7. Close stacks only the Lanes that passed, in Lane order. If all receipts are settled and no Lane passed, close as retain without joint samples. Otherwise boot the stacked tree on every fitting device group in parallel (one replica per group). Alternate incumbent and candidate trials on each replica against the frozen incumbent snapshot; do not substitute Lane incumbent means. Pair by replica, workload, and repetition. Readiness allows sampling only. Only replicas with assess `PASS` and readable trials can supply promotion evidence; readable trials from an incomplete assessment are diagnostic only.
8. Any replica assess `FAIL` vetoes promotion of the entire stack: keep the incumbent even if another replica passes or the failed replica's metric file is unreadable. Without such a verdict, if no replica produces readable joint measurements, refuse close and retry the same Round after fixing the failure. Otherwise use the shared joint evaluator's result, never the lead or fastest replica alone. Promote only on `promote` with at least `minimum_pairs` complete pairs, strictly better paired medians, and improvement clearing `min_improvement_pct`. Count only a completed promote or retain toward the budget.

## Measurement schedule

The incumbent tree is frozen when the Round opens. Lane edits do not change it, and a Lane does not start the server, so the devices are free during planning and editing.

- As the Round opens, start the incumbent samples on each Lane's own devices. That runs at the same time as planning and editing.
- A Lane's candidate is compared only with the incumbent samples from those same devices. Do not reuse another Lane's baseline.
- After Lane serves release devices, run joint close on every device group that fits, in parallel. Each replica boots the stacked tree once and measures incumbent and candidate together on that process.
- Pair joint samples by replica, workload, and repetition. An unpaired arm does not count toward `minimum_pairs`. The joint gate is the median of paired incumbent values versus the median of paired candidate values, with the same `min_improvement_pct` frozen before Round 1.
- Record how many complete pairs entered the gate, how many replicas contributed, and the paired medians. Lane incumbent samples on other devices are not substituted for joint incumbent arms.
- The shared joint-close verdict aggregates complete same-replica pairs from all eligible replica groups; do not decide from only the lead server. A fast lead replica cannot authorize promotion on its own, and a failed replica can prevent promotion. One survivor from a multi-group run does not turn it into a single-group run or lower the frozen pair requirement.
- A Lane that never becomes ready has still spent its incumbent samples. That cost sits under the editing, and it is accepted. Do not measure the incumbent a second time after the failure.

One sample is one full request that runs until the service finishes the reply. The gate metric may cover only the first tokens of each reply inside that request. Fix the input before Round 1 and use it for every incumbent sample, every Lane candidate, and the joint candidate. Do not repeat a long input just to enlarge the sample count.

This duplex campaign plays OmniInteract 1q1a clips 0001, 0002, and 0003. Each clip is its own realtime session: frames go out on the video clock, one tick at a time, and the next clip starts a new session so the prompt does not keep the earlier clip. Each clip is about two and a half minutes. The gate is the median of the replies from all three sessions. The measurement raises stage 1's prompt cap to 49152 for both sides, because 8192 is exceeded about 30 seconds into a single clip. A comparison that already started on the older 30-wav input finishes on that input.

A component can improve while the gate gets worse. The gate decides. Record every component for both sides.

## What to record

For every Lane and for the joint close, store candidate and incumbent of the gate metric and of each recorded component, the sample count, the verdict, and the improvement. A history line that prints components in parentheses may be the incumbent side only. The table must contain both sides.

`change = candidate - incumbent`. Negative means faster.

Also keep the planner and Lane traces, the hypothesis, the ticket id, and the reason a Lane was rejected. If the calls are paid or rate-limited, archive each call. Back off only the call that hit the limit. Do not serialize the other Lanes.

## Pitfalls

- Do not start a second Test on Lanes or devices a live Test still holds. Stopping a Test means stopping that Test's processes only.
- Do not treat a dirty work tree, local patches, caches, or generated files as the start tree. Diff the new Test's incumbent against the first Test's start tree before Round 1.
- Do not let a Lane start the server, edit the measure script, or submit a tree that only changed outside its glob.
- Do not wait until editing finishes to start the incumbent samples. Do not boot a tree, confirm that it is ready, stop it, and boot it again for the samples.
- Do not measure the incumbent a second time for a Lane that never became ready. The samples started at Round open are the only incumbent measurement for that device pair.
- Do not promote from unpaired joint samples or from fewer than `minimum_pairs` complete pairs.
- Do not decide joint promotion from only the lead or fastest replica, or let a better median override a failed shared assessment.
- Do not treat a thin joint win as promote when improvement is below the frozen `min_improvement_pct`.
- Do not substitute the mean of Lane incumbent samples for joint incumbent arms; the harness pairs AB trials per replica.
- Do not change startup concurrency, batch shape, or device placement and assume the configured memory budget is the only thing that matters. Concurrent startup can exhaust memory even when the steady-state budget is unchanged. Leave the known-safe startup mode unless the user asks.
- Do not turn a missing or `unsettled` receipt, or missing joint measurement evidence without an explicit assess `FAIL`, into a counted retain. Recover the failed step and retry close in the same Round.
- Do not repeat the joint measurement N times because the Test has N Rounds. Each Round closes once.
- Do not continue a later Test from a previous successor unless the user names that successor. A new Test starts from the agreed clean tree.
- Do not commit or push unless the user asks.
- There is no edit-only mode. A Round that does not boot, sample the gate, and promote or retain is not a Round.
- Do not accept a planner direction that names another product, pipeline, or unused entry path while the gate runs a different served model. Off-path edits can compile and still leave e2e latency unchanged.
- Do not treat a post-hoc merge of many same-base Lane trees as a substitute for per-Round measure and promote. Most stacked files will miss the hot path; one merge measure is only a sanity check.
- Do not shrink globs to a single file by default. Prefer broad directory globs; keep directions specific.
- Do not treat HTTP 429 and `401 Key is blocked` the same way. 429: wait about one minute and resume that call. Key blocked: stop hammering, poll `/v1/models` until that key is 200 again, then resume. Do not re-dispatch as if it were a normal edit failure.
- Do not drop a Lane on the first boot failure during measure. Return the error to the editing agent and retry up to 30 times in the same Round.
- Do not judge an image lane on 3 samples or an undeclared default. Take the N frozen in the gate inputs and use the median. Do not treat the max-min of those N as the pass bar.
- Do not read one Lane's median as the campaign speed. Judge a Lane only against its own incumbent samples. Promotion is the paired joint gate across every fitting replica, not a single Lane pass.
- Do not assign or keep an edit the author placed on a CUDA-only or CPU-only branch while the gate runs on NPU. Do not treat a cached boolean, a hoisted import, or a shorter idle timeout as a latency result.
- The hypothesis file is `/traces/hypothesis.txt`. A note written under `/work/traces/` does not enter the round record.
- Do not treat three Lane passes as a joint win. Promotion is only the stacked joint gate with enough complete pairs and a clearing `min_improvement_pct`. Several thin Lane passes can still retain.
- Do not assign sibling-product or dead-code symbols while the gate exercises a different served model path. A Lane that only reports "not on this path" still burned the Round.
- Do not equate a smaller-canvas campaign median with a contest metric that freezes a larger size. Start a new Test with the contest size if that is the goal.
- After a structural win of about a second (for example batched VAE tiles), prefer the next Round to attack another large stage. Do not burn the remaining budget on init-once selectors and 0.01 s stacks.

## Watch

When asked to watch, check on the agreed interval. If a Lane is rejected for a known boot-breaking edit or an unchanged tree was submitted, fix the caller and rerun that step. If close is refused for unsettled receipts or no readable joint measurements, diagnose and recover that step in the same Round; the closed count stays unchanged. Leave a measurement that is still taking samples. Report the Test, the Round, which Lanes are measuring, and the closed count.
