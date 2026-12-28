---
name: continuous-lane-campaign
description: 'Run an InferRSI Continuous Lane campaign with no outer-round barrier: claim and edit without charging, charge exactly once at measure_budget_started, drain PASS tickets one at a time, and promote HEAD only when the frozen gate beats the current HEAD. Use when the campaign is Continuous Lane rather than a fixed-budget parallel-round Test.'
metadata:
  inferrsi: |
    {
      "schema_version": 1,
      "profile": "local-skill-v1",
      "kind": "skill",
      "status": "candidate",
      "origin": ["first-party"],
      "consumption_mode": "packaged",
      "tags": [
        "optimization",
        "campaign",
        "continuous-lane",
        "experiment-design"
      ],
      "empirical_validation": "not_run",
      "searchspace_not_applicable": "The procedure governs how a Continuous Lane campaign is claimed, charged, drained and promoted. It does not choose a hardware resource layer.",
      "applicability": {
        "scope": "A Continuous Lane campaign with no outer-round barrier. Lanes keep claiming tickets. PASS tickets drain one at a time. Only a winning close advances trunk HEAD.",
        "prerequisites": "Issue #1197 contract, a frozen measurement gate, an opened campaign ledger, and a caller that owns device assignment. Host paths, phy maps and API endpoints stay in the campaign record, not in this playbook.",
        "input_contract": "Campaign budget in charged attempts, lane ids, recommended globs, the incumbent HEAD tree, a direction for each lane, the gate metric, and the edit allowlist.",
        "produced_artifact": "Durable ticket and merge receipts. attempt_count increases only at measure_budget_started. HEAD advances only with a promote receipt whose close metric beats the HEAD measured in that close.",
        "failure_modes": [
          "Serve is called before a required pre-serve compile check, so a ticket that cannot build still charges an attempt",
          "A cached metric file is used to settle a measuring ticket",
          "Overlapping recommended globs are treated as ownership without narrowing ticket globs to the changed paths before serve",
          "A direction assumes another lane's unpromoted edits will be present in this ticket's work tree",
          "HEAD is treated as updated because a lane said the change was merged",
          "A drain batch larger than one is requested under M0",
          "An extra attempt is counted after boot fail, timeout, retain or no_result_json on an already charged ticket"
        ],
        "refusal_point": "Do not charge before measure_budget_started. Do not serve a ticket that failed a required pre-serve compile check. Do not settle measuring from a stale metric file. Do not promote unless accuracy passes and the close metric is strictly better than HEAD. Do not drain more than one PASS ticket per M0 close. Do not treat parallel-round outer-round accounting as Continuous Lane budget."
      },
      "recommendations": [
        "Keep claim, edit, cancel and any pre-serve compile check at 0 attempt; charge only when serve records measure_budget_started.",
        "Give each ticket a self-contained work tree: serve does not merge unpromoted edits from other lanes.",
        "Recommended globs may overlap. Keep them inside the edit allowlist, lock live same-path edits, and narrow ticket globs to changed paths before serve.",
        "Drain one PASS ticket at a time; promote only after a durable receipt whose stack_measure beats HEAD.",
        "Record promote lessons in campaign knowledge; the harness does not write skill_library."
      ],
      "limitations": [
        "Acceptance wording follows docs/reviews/issue1197-continuous-lane-offline-contract.md.",
        "File locks, compile smoke and process recovery are caller duties. They stay 0 attempt only while serve has not recorded measure_budget_started.",
        "empirical_validation remains not_run until a qualified campaign is recorded separately."
      ],
      "provenance_readsets": [
        "references/contract.md"
      ]
    }
---

# Run a Continuous Lane campaign

Status: candidate. First-party procedure for InferRSI Continuous Lane.
Acceptance wording follows the [#1197 contract](references/contract.md).
Harness charge, M0 drain and receipt-before-HEAD are defined there. This
playbook tells a planner or caller how to operate that contract. It does not
replace a parallel-round Test.

A Continuous Lane campaign has **no outer round**. Progress is **charged
attempts** and **M0 promotes**. Promoting and retaining are both finished
ticket outcomes. They are not extra rounds.

## Contrast with parallel-round Tests

| | Parallel-round Test | Continuous Lane |
| --- | --- | --- |
| Budget unit | Closed outer rounds | Charged attempts |
| Barrier | All lanes finish, then joint close | None; each lane claims again after its ticket ends |
| Close | Stack passing lanes, measure once | Drain one PASS ticket, stack_measure, promote or retain |

Do not apply outer-round counting, disjoint-until-joint stacking of a whole
round, or "five rounds means five closes" to a Continuous Lane campaign.

## Hard gates

1. **Charge once, at serve start.** An attempt is charged when the ticket
   records durable `measure_budget_started`, after the device lease is held
   and before the first serve/boot request. Claim, edit, cancel, compile
   check, repair, narrow, and crash before that event cost **0**. After that
   event, boot fail, timeout, infra fail, retain, pass, or later merge
   discard still cost **1**. There is no second charge for the same
   `attempt_id`.
2. **HEAD moves only on promote.** Drain writes a durable merge receipt
   before projecting `head.json`. A lane must not treat its own edit as
   merged.
3. **M0 drain is one ticket.** `max_batch_size` must be `1`. A PASS ticket
   is re-measured in the close. Promote requires accuracy to pass and the
   close metric to be strictly better than the HEAD measured in that close.
4. **Frozen gate.** Size, prompt, seed, repeats, aggregate and digest stay
   fixed for the campaign.
5. **Lane does not measure.** The lane edits its work tree. Serve, measure
   and drain belong to the caller/harness.

## Ticket path

Each lane repeats:

1. Read the current direction and recommended globs. Recommended globs may
   overlap.
2. Optionally lock the recommended HEAD files so two live tickets do not
   keep conflicting edits to the same path.
3. Claim a ticket bound to the current HEAD digest. Open an independent work
   tree.
4. Edit inside the allowlist. Revert paths outside the allowlist and
   file-lock clashes. An unchanged allowlist is `no_edit`: cancel at 0
   attempt.
5. Optional caller pre-serve compile check. If the caller requires it, a
   failed check must not call serve. Repair on the same ticket is still 0
   attempt. Stop repair when the same build error repeats, the agent makes
   no edit, a repair cap is hit, or a wall clock expires; then cancel at 0.
6. Narrow ticket globs to the changed paths. Call `narrow`, or let serve
   narrow within the ticket's current globs. If the ticket edited allowlist
   files outside the recommended set, pass that allowlist to `narrow`.
7. Call serve. Charge happens here. Then run the frozen gate.
8. PASS tickets enqueue. Release locks and claim again.

On caller restart, adopt open tickets before new claims: cancel empty
uncharged tickets; finish serve for charged or edited tickets. Do not settle
`measuring` by reading a leftover metric file.

## Globs and ownership

Plan / recommended globs may overlap. Live ownership is the narrowed
changed-path set at serve. The harness refuses serve at 0 attempt when two
live tickets own the same path.

A caller may publish overlapping recommended globs only if it narrows each
ticket to the paths that ticket actually changed before serve, and uses a
file-level lock so two live tickets do not keep conflicting edits to the
same path. Recommended overlap is not a license to skip narrowing.

The edit allowlist is the hard boundary. Measure scripts and campaign ledger
paths stay outside it.

## Directions must be independently measurable

Each ticket is measured alone. A direction that needs another lane's
unpromoted edit is invalid. If a change spans files, put those files on
**one** ticket and say so. Keep concurrent lanes on distinct hypotheses so
retain and fail records stay interpretable.

A compile check only proves the tree builds. A ticket can still fail the
gate after a successful compile check; that failure is already charged.

## Drain and promote

Only harness PASS tickets enter the merge queue. Drain one ticket, run
`stack_measure` against current HEAD, write the receipt, then project HEAD
if the verdict is promote. Retain and discard leave HEAD unchanged. Crash
recovery follows the receipt rules in the contract: no silent metric reuse,
no second close after a durable promote receipt.

## Knowledge

The harness does not write `skill_library`. After a promote, the operator
records the merge receipt, metric, member ticket and diff in campaign
knowledge. Negative compile or infra failures belong in a retain/fail note
so the next plan does not reuse a stale root cause from a previous budget
window.

## What this skill does not do

- It does not define host phy maps, hold memory, API bases or model ids.
- It does not change the #1197 charge point to "charge only after a score".
- It does not operate a parallel-round Test.
- It does not authorize editing InferRSI harness sources from a campaign
  work tree.

Host start/stop, probes and recovery live in the campaign host operator
skills. Read those after this playbook when you are on that host.
