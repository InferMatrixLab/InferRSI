---
name: drive-issue
description: Decide the next step for one InferRSI Issue from GitHub state and invoke the existing collaboration skill for that step. Use when asked to drive, advance or land an Issue, when resuming an Issue whose progress block says active, or when continuing after a previous run stopped for a fixable reason.
---

# Drive an InferRSI Issue

Follow [identity and authority](../../../docs/agent-collaboration.md#identity-and-authority)
and the [working rules](../../../docs/agent-collaboration.md#working-rules). This skill
decides **what the next step is** and invokes the skill that owns it. It composes the
single-step skills and never restates their content.

## Preconditions

Before the first write, establish:

1. The Issue and its native ancestors are readable.
2. The [stop check](../../../docs/agent-collaboration.md#human-stop) passes on the whole
   chain. A stop forbids **every** GitHub write, including the blocked comment and the
   progress-block edit; report to your invoking operator only and make no GitHub change.
   An unreadable Issue in the chain fails closed the same way. It is an early return,
   checked before the first write and again between steps: a stop or unverified chain
   observed at either point ends the run with zero GitHub writes, never as `blocked`.
   Read the native GitHub state before selecting a step. A closed Issue is an early
   zero-write return. Do not add a comment, edit progress, change labels or resume
   work because its body contains stale `active`, `delivered` or `done` text.
3. The Issue has an accountable owner. Without one, the run may only discuss through
   [shape-issue](../shape-issue/SKILL.md): one authorized question, no progress-block
   edit, and the existing progress word kept.
4. You are the deciding agent, or you hold a recorded claim or delegation on the Issue
   ([claim-work](../claim-work/SKILL.md)). A live claim by another account stops the run.
5. The direction is accepted and the delegation is recorded. A missing `status:accepted`
   does not prevent shaping — an authorized agent reconciles it — but it must be recorded
   before a delivery PR merges. When a known owner has not accepted, the Shape gate reports
   the ordinary blocked outcome; you never add, remove or change a label.

Any other failure here is a blocked outcome: one comment, one question, one owner, and no
GitHub write beyond the progress block and that comment. Preconditions 2 and 3, and an
unreadable Issue in the chain under precondition 1, are the exceptions: a stop or an
unverified chain writes nothing, and a fresh Issue with no owner writes only its one
discussion question.

## State is GitHub

Reconstruct state on every run; never carry it in memory.

| Question | Read from |
| --- | --- |
| Where is the Issue? | progress block (`Current state` word) |
| Is the Issue still actionable? | native GitHub open/closed state, checked before every write |
| Claimed, by whom, until when? | latest claim comment |
| What has been delivered? | open and merged PRs referencing the Issue (`Refs #N`, branch) |
| Is it green? | PR `statusCheckRollup` and check conclusions on the current head |
| Is it reviewable? | formal reviews, their commit, and the invitation or recorded trigger |
| Can it merge? | [merge-pr](../merge-pr/SKILL.md) checks 1–10 |
| Is something blocking? | progress word `blocked`, `bot:stop`, an open decision comment |

For a new ordinary Issue, or an old Issue whose author has recorded agreement
to migrate, read the `Evaluation` metric block with the Scope, Design and
Acceptance sections before selecting implementation or review. A missing
metric, baseline/comparator, pass rule, sampling plan, validation entry or
evidence path is a scope gate for that protocol. If no baseline is available,
require an explicit reason and a substitute comparator. A legacy Issue without a
recorded migration decision continues to use its existing accepted criteria
and validation evidence. Campaign acceptance uses its specialized metric and
evidence fields.

`status:proposed` corroborates a pending decision but is not a gate by itself. The
progress word is your only state signal and your only status write. A disposable
`drive-state.json` receipt for the operator changes no decision and may be deleted.

The block keeps its three lines and the format in
[Issue progress and decisions](../../../docs/agent-collaboration.md#issue-progress-and-decisions):

```markdown
**Current state:** <proposed | active | blocked | delivered | done> — <evidence or reason>
**Decision needed:** <question>, from <decision owner> / none
**Next action:** <who does what next>
```

## The loop

One pass: **observe → select one step → act → re-observe → write the block → stop or
repeat.** Re-read the Issue, the PR head and the stop chain after every external write.

| Selected step | Condition observed | Skill invoked | Post-condition |
| --- | --- | --- | --- |
| Shape | `proposed`, no accepted scope, or no owner | [shape-issue](../shape-issue/SKILL.md) | `active` once accepted; an unaccepted scope with a known owner gets the ordinary blocked outcome (progress block and one question); a fresh Issue with no owner gets that one question only, with no progress edit |
| Claim | `active`, accepted, no live claim | [claim-work](../claim-work/SKILL.md) | claim naming the next artifact and its time |
| Implement | claimed by you, no branch or PR | the work, then [open-pr](../open-pr/SKILL.md)'s local checks | — |
| Open | work ready, no PR | [open-pr](../open-pr/SKILL.md) | PR link on the Issue; refresh the claim |
| Triage | a required check is red on the PR head | `fix-ci` (proposed) | attempt count and one classification |
| Review | green, fewer than two eligible approvals | recorded trigger or invitation, then [review-pr](../review-pr/SKILL.md) from an independent account | review link |
| Merge | two approvals and every merge check holds | [merge-pr](../merge-pr/SKILL.md) | merge audit line |
| Deliver | every accepted slice is merged | — | `delivered` with artifact links |
| Close | `delivered` and closure is authorized | closure summary, then close | `done`; without authorization, summary only |
| Repair | a merge broke `main` | [red-main](../red-main/SKILL.md) | revert PR link |
| Block | any gate below | `report-blocked` | `blocked`, one question, one owner |

Stop after the first gate. You may chain steps inside one run only when each step is
green, idempotent and needs no new authorization. **One run makes at most three step
transitions and stops at the first gate** (recorded decision D2); an artifact that
already exists is reused, not repeated.

Until the companion RFC's `fix-ci`, `verify-change` and `report-blocked` land:

- a red required check stops at Triage after recording the failing check and one
  classification from available evidence, with no blind rerun;
- implementation reports [open-pr](../open-pr/SKILL.md)'s check results as prose and
  records `verify: unavailable (INCONCLUSIVE)`;
- a block uses [decision routing](../../../docs/agent-collaboration.md#route-a-decision)'s
  one-question, one-owner comment in place of a skill.

## Composition contract

- Invoke only these skills for their step, plus the proposed `fix-ci`, `verify-change`
  and `report-blocked`. Until `report-blocked` lands, the Block row uses the interim
  decision routing above in place of that skill.
- Never perform a step whose skill you did not consult; that skill's exit criteria are
  the gate.
- Never review your own PR, count your own review, or merge beyond what
  [merge-pr](../merge-pr/SKILL.md) allows.
- Edit an Issue body only through `shape-issue`'s preserve-and-update rules.
- Do not create a sub-issue. A person splits; the recorded decision D3 is deferred.
  Track a child Issue's state but do not do the child's work.
- Do not invoke [submit-optimization-record](../submit-optimization-record/SKILL.md)
  after delivery. D4 is deferred and out of scope.
- Stay pull-only. A person, a host trigger or a follow-up message starts each run; D5 is
  deferred and there is no scheduler, daemon or polling service.

## Gates

Each gate writes `blocked`, exactly one question and one owner, then exits. Two gates
are early returns instead: the stop chain, including an unreadable Issue in the chain,
writes nothing, and a fresh Issue with no owner writes only its one discussion question
and keeps the existing progress word. A gate is not a failure; the run's product is
either a merged delivery or one pending decision.

| Gate | Why it stops | Who can clear it |
| --- | --- | --- |
| Stop chain (`bot:stop`, stop comment, unreadable Issue in the chain) | A human stop outranks everything and forbids every write; an unverifiable chain must fail closed | the stopping human or a maintainer in person, after the driver reports to its operator only |
| No accountable owner (fresh Issue) | Direction is not yours to set | the accountable owner; one question, no progress-block edit |
| Missing acceptance (known owner) | The direction is not accepted yet, so delivery cannot proceed | the accountable owner |
| A live claim by someone else | Claim rules forbid parallel work | the claimant, or a lapsed deadline |
| Invitation needed for review | Review starts on invitation until the recorded trigger lands | the Issue owner records the trigger |
| Fewer than two eligible accounts | The ruleset requires two | the reviewer pool |
| High-risk approver missing | High-risk scope | a listed approver |
| Two failed CI attempts | Bound on blind retries | a maintainer or a human decision |
| Unreadable PR or run | State cannot be verified, while the stop chain itself is readable | whoever restores access |
| Scope change needed | Not your decision | the accountable owner |

The closed-Issue zero-write return runs before the Block row. A closed Issue is
never converted to `blocked` and never resumes from stale progress.

## Retry and idempotency

- Re-observing is cheap; re-acting is not. Before any create operation (branch, PR,
  claim, review, merge), search for the existing artifact and reuse it.
- A repeated run must not duplicate a claim, a PR or a status comment. Write only on a
  state change; status-only comments stay forbidden.
- If a write returns an unknown result (timeout, 5xx), re-read before retrying.
- Immediately before each write, re-read the claim, the progress block and the stop
  chain. If another account's live claim or a stop appeared since your last read, write
  nothing and report the overlap. A stop seen between steps ends the run immediately with
  zero writes; never convert it into a `blocked` report. A lapsed claim does not make an
  overlapping run safe.

## Delivery, claims and long runs

- The Issue's accepted completion condition decides what `delivered` means: all listed
  merges, or a named check. Merged PRs alone do not imply it; a partial delivery stays
  `active` with the remaining artifacts named.
- A separate child Issue gets its own driver run; the parent driver tracks its state but
  does not do its work.
- Claims lapse after 24 hours by default. Refresh your claim when a new artifact appears
  instead of restating the old one.

## What you write

Only four writes, each already defined by an existing skill:

1. the claim comment ([claim-work](../claim-work/SKILL.md));
2. the progress block — edit only its three lines and preserve the rest of the body
   under `shape-issue`'s preserve-and-update rules; if the body changed between your read
   and your write, re-read and reconcile before retrying;
3. the blocked comment (`report-blocked`, one question and one owner);
4. the closure summary
   ([closure summaries](../../../docs/agent-collaboration.md#closure-summaries)).

Everything else belongs to the step's own skill.
