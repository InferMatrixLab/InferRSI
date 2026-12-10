# Offline Continuous Lane contract (Issue #1197)

This document is the concrete offline contract draft for
[Issue #1197](https://github.com/InferMatrixLab/InferRSI/issues/1197).
It answers the maintainer review questions on that issue and freezes an MVP
acceptance slice. It does **not** change the existing sync `parallel_round`
prepare / submit / serve / close semantics, and it does **not** yet wire
Ascend device leases into `src/inferrsi/harness/manager/`.

A **reference runtime** that implements the flowchart steps 01–12 now lives at
[`tools/continuous_lane/`](../../tools/continuous_lane/) (CPU toy measure +
directory-digest substrate). That package is the executable proof of the
control flow; harness / apps bind remain gated on maintainer stamp of this
contract.

Interactive intent diagram (author-maintained):
https://numberwan.github.io/campaign-continuous-lane-flow.html

Sync baseline diagram for comparison:
https://numberwan.github.io/campaign-round-flow.html

## Placement decision

| Question | Decision for this contract |
| --- | --- |
| New mode inside `parallel_round`? | **No.** `parallel_round` freezes `incumbent_tree_digest` across prepare → close and keys replay on `close.json`. Mutating a trunk `HEAD` mid-run does not fit that ledger. |
| Separate offline API? | **Yes.** Introduce a sibling offline primitive family (working name `continuous_lane`) next to `parallel_round`, callable from an external orchestrator the same way today's Ascend image campaigns call `tools/parallel_round.py`. |
| Online managed session? | **Out of scope** for #1197. Session plan / state / final / export remain unchanged. |

The existing sync round remains the default parallel campaign path. Continuous
Lane is additive.

## Invariants carried over from sync `parallel_round`

These do not change:

1. **Frozen measurement gate** — size / prompt / seed / repeats / aggregate /
   digest stay fixed for the campaign (see also gate-digest practice used by
   image e2e callers).
2. **Disjoint path ownership** — tickets declare non-overlapping globs; the
   harness rejects overlapping ownership at claim time.
3. **Exclusive device leases** — serve + measure require a lease; no silent
   sharing across active lane work and merge work.
4. **Promote only when beating HEAD** — a candidate (or batch) updates trunk
   `HEAD` only when the frozen gate says it is strictly better than the HEAD
   measured in the same close.

## Substrate: directory digests, not git worktrees (v1)

v1 operates on **harness-managed directory trees** and `tree_digest` values,
matching `_parallel_round.py` today.

- Trunk `HEAD` is a directory snapshot plus an immutable digest string.
- Tickets record `base_digest` (the HEAD digest the lane measured against),
  not a git SHA.
- Rebase / stack apply uses the same overlay / directory-diff machinery the
  joint stack path already uses for sync rounds.
- Git worktrees / commits are **not** required for MVP. A later milestone may
  add an optional git-backed substrate; it is not part of acceptance.

## Objects

### Campaign ledger (append-only)

| Field | Meaning |
| --- | --- |
| `campaign_id` | Stable id for the offline run |
| `gate` | Frozen gate document + `gate_digest` |
| `head_digest` | Current trunk digest |
| `head_tree` | Path to current trunk snapshot |
| `attempt_seq` | Monotonic counter for claimed tickets |
| `merge_seq` | Monotonic counter for merge closes that mutate HEAD |
| `budget` | See Budget |

### Ticket

| Field | Meaning |
| --- | --- |
| `attempt_id` | Monotonic id (`attempt_seq`) |
| `lane_id` | Logical lane that claimed it |
| `globs` | Disjoint path ownership |
| `base_digest` | HEAD digest **at measure time** (required) |
| `work_tree` | Lane fork directory |
| `status` | `claimed` / `measuring` / `pass` / `retain` / `failed` / `queued_merge` / `merged` / `discarded` |
| `metric` | Measured value under the frozen gate |
| `receipt` | Path to immutable attempt receipt |

A ticket **must** record `base_digest`. Batch receipts also record each
member's `base_digest` and the target HEAD digest used for the batch close.

### Merge batch / close receipt

| Field | Meaning |
| --- | --- |
| `merge_seq` | Monotonic |
| `target_head_digest` | HEAD digest at close start |
| `members[]` | Tickets included, each with `attempt_id` + `base_digest` |
| `stack_digest` | Digest of the stacked tree |
| `pre_metrics` | Per-ticket metrics vs their own `base_digest` (informational) |
| `close_metric` | Single measurement of the stack vs `target_head` under the frozen gate |
| `verdict` | `promote` / `retain` / `shrink` / `discard_members` |
| `new_head_digest` | Set only on `promote` |

Replay: every HEAD advance must be reconstructible from the append-only
attempt receipts + merge receipts the same way sync rounds use
`close.json` + joint evidence. v1 should expose a
`replay_continuous_lane_merge_evidence` helper analogous to
`replay_joint_close_evidence`.

## Control flow (caller-owned loop)

Caller remains the director. InferRSI supplies primitives:

1. **Open campaign** — freeze gate, set initial HEAD tree/digest, budget.
2. **Claim ticket** — idle lane gets a new `attempt_id` and disjoint globs;
   fork from **current** HEAD.
3. **Serve + measure** — under device lease, against the frozen gate vs the
   HEAD baseline that was current when measurement started; persist
   `base_digest` on the ticket.
4. **On RETAIN / fail** — mark terminal; lane may claim the next ticket
   immediately (no barrier).
5. **On PASS** — enqueue into the merge queue; lane may claim the next ticket
   immediately (does not wait for merge).
6. **Merge worker** — see Merge policy below; only this path mutates HEAD.
7. **Stop** when budget is exhausted or caller stops claiming.

There is no round-wide sync barrier. Completion times across lanes may skew.

## Merge policy

### Milestone M0 (MVP acceptance)

As requested in maintainer review: keep attribution simple.

- Merge queue is **strictly one ticket at a time**.
- If `ticket.base_digest == current head_digest` (true fast-forward), close
  may reuse the ticket metric **only if** the frozen gate's repeat / margin
  policy still holds; otherwise re-measure once on the stacked tree.
- If `ticket.base_digest != current head_digest`, **re-measure is mandatory**
  after applying the ticket onto current HEAD. Disjoint globs do **not**
  waive re-measure (runtime interaction is possible).
- Promote updates HEAD atomically and appends a merge receipt.
- Failed / regressing tickets are marked `discarded` and do not mutate HEAD.

MVP empirical acceptance (CPU, two lanes) follows the reviewer sketch:

- Lane A finishes and may claim again without waiting for B.
- Lane B later enqueues a ticket whose `base_digest` is older than current HEAD.
- Close against **current** HEAD + the same frozen gate; a stale ticket must
  not overwrite the newer HEAD without winning the re-measure.
- Fail, timeout, and duplicate submit each settle **at most once** in the
  budget ledger.

### Milestone M1 (default batch stack; post-MVP)

Author intent on #1197: merge should not become a single-ticket bottleneck
while lanes keep producing PASS tickets. After M0 is accepted:

- Merge worker may dequeue **N≥1** PASS tickets into a batch, preferring
  non-overlapping globs.
- Stack once onto current HEAD; **one** boot + frozen-gate measure.
- Whole batch promotes only if the stack beats HEAD.
- On failure: **binary shrink** is the v1 shrink strategy (split batch,
  retry halves). Dropped members return to the queue with status
  `queued_merge` and keep their original `attempt_id` / `base_digest`.
- **Offsetting rule:** a batch promote is allowed without per-member
  re-measure only when every member either (a) measured against the same
  `target_head_digest`, or (b) is re-validated by the single stack
  measurement. The receipt must still list each member's pre-metric and
  `base_digest`. If maintainers require "no silent per-member regression",
  M1 adds an optional per-member shadow check; it is **not** part of M0.

M1 is specified here so batch merge is not treated as an afterthought, but
**M0 does not implement batch**.

## Device leases for merge

- Active lane serve/measure and merge close compete for the same lease pool
  unless the caller reserves a **merge slot**.
- Contract: merge worker acquires leases with **priority equal to lanes** by
  default; callers that need non-starvation may pin one free device group as
  `merge_slot` in the campaign ledger.
- Deadlock avoidance: a lane must release its lease before its ticket enters
  `queued_merge` wait (measure is already done). Merge never waits on a lane
  that still holds devices for that same ticket.

## In-flight lanes when HEAD advances

- In-flight measure **finishes** and records whatever `base_digest` it started
  with.
- It is **not** cancelled by a HEAD advance.
- If it PASSes against an old baseline, merge M0/M1 re-measure rules apply.
- Optional caller cancellation is outside the harness contract.

## Budget accounting

Budget units replace "outer rounds":

| Event | Counts as |
| --- | --- |
| Ticket claim that reaches measure start | **1 attempt** |
| Measure that fails to produce a metric (boot fail, timeout) | **1 attempt** (already counted at measure start; no second count) |
| PASS enqueued then discarded on merge re-measure | **1 attempt** (no extra); merge re-measure wall time is recorded but not a second attempt |
| Successful HEAD promote | **1 merge** |
| Duplicate submit of the same `attempt_id` | **0** additional (idempotent settle) |

Discarded post-rebase candidates therefore still consume attempt budget
through their original measure. This keeps the ledger comparable to today's
"every closed outer round counts" practice: work that burned devices is
visible.

Wall-clock deadline, if set, is an additional hard stop checked by the caller
or a thin helper; the harness refuses new claims after the deadline.

## Noise / margin

The frozen gate's `repeats` and any `min_improvement` / margin declared at
campaign open apply to **every** close measurement that can mutate HEAD
(including post-rebase re-measure). Merge receipts store:

- ticket pre-metric + `base_digest`
- close metric + `target_head_digest`
- gate digest

so a promote that is only faster by noise can be audited offline.

## Non-goals (reaffirmed)

- Moving Continuous Lane into online managed session for this issue
- Replacing single-lane / single-candidate flows
- Pixel-exact quality as the sole promote gate
- Changing sync `parallel_round` round accounting

## Reference runtime ↔ flowchart (landed in this PR)

Package: [`tools/continuous_lane/`](../../tools/continuous_lane/)

| Flowchart step | Code |
| --- | --- |
| 01 HEAD | `ledger.write_head` / `heads/head_NNNN` |
| 02 Dispatcher | `ContinuousLaneCampaign.run` issue loop |
| 03 Job ticket | `Ledger` JSONL + `tickets/*.json` (`parent_head` = `base_digest`) |
| 04 Budget ledger | `budget_spent` / `budget_total` |
| 05 Fork HEAD | `trees.fork_tree` |
| 06 Edit only glob | per-lane `edit(...)` |
| 07 Serve + measure | per-ticket `measure(work)` — **no lane barrier** |
| 08 Lane result | PASS → `_pending_better` queue; lane may take next ticket |
| 09 Drain queue → batch | `merge.drain_batch` (`max_batch_size`, default 8) |
| 10 Stack + 一次測 | `stack_onto_head` then **one** `measure` |
| 11 Merge → new HEAD | promote stacked tree → new HEAD gen |
| 12 預算結束 | stop when budget spent and queues empty |

Default matches the flowchart (**merge batch**). Contract M0 is available as
`max_batch_size=1` with `remasure_stale=True` (apply onto current HEAD and
re-measure; stale must not silently overwrite).

Smoke (CPU):

```bash
PYTHONPATH=tools python -m continuous_lane.cli smoke --campaign-dir /tmp/cl-smoke --budget 6
PYTHONPATH=tools python -m unittest continuous_lane.tests.test_continuous_lane -v
```

`smoke_proof.no_barrier_observed` must be true (a sibling lane's `lane_result`
timestamp precedes the slow lane's first result).

## Suggested harness map (after contract stamp)

| Piece | Likely home |
| --- | --- |
| Reference runtime (this PR) | `tools/continuous_lane/` |
| Ledger + ticket/merge receipts (production) | `src/inferrsi/harness/manager/_continuous_lane.py` (new) |
| Offline CLI bind | thin wrapper next to `tools/parallel_round.py` calling the package |
| Apps bind / platform qualify | `src/inferrsi/apps/workflows/continuous_lane.py` (new); Ascend qualification noted as dependency where CUDA-only qualify is insufficient |
| Replay helper | next to existing joint close replay |
| Tests | package unit tests + interleaved two-lane CPU fixture for M0 |

## Open items for maintainer stamp

1. Accept **separate offline primitive** placement (this doc).
2. Accept **M0 = single-ticket merge + mandatory stale re-measure** as the
   first `status:accepted` harness slice (`max_batch_size=1`).
3. Confirm **directory digest substrate** for v1 (this doc).
4. Confirm budget table (this doc).
5. After M0, schedule M1 batch stack with binary shrink (flowchart default;
   already sketched by the reference runtime).

Until those are stamped, do **not** move Continuous Lane into
`src/inferrsi/harness/manager/` or change managed-session paths. The
`tools/continuous_lane/` reference may land with this contract so reviewers can
run the flowchart end-to-end on CPU.
