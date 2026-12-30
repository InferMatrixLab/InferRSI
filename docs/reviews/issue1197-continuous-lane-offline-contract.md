# Continuous Lane (offline) — what we are building (#1197)

**Goal:** ship an offline **Continuous Lane** path beside sync `parallel_round`:
lanes keep claiming tickets with **no round barrier**; PASS tickets drain into a
**merge batch** that stacks once and measures once; only a winning close
advances Trunk HEAD. Caller stays director; InferRSI supplies the primitives.
Online managed session is **out of scope**.

This document is the **acceptance contract** for that goal (Issue
[#1197](https://github.com/InferMatrixLab/InferRSI/issues/1197)). It answers
maintainer review questions and freezes M0 / M1 slices. It does **not** change
existing sync `parallel_round` prepare / submit / serve / close semantics.

This PR lands the acceptance contract **and** a **#268-shaped** offline
Continuous Lane primitive (caller-driven `open` / `claim` / `serve` /
`status` / `drain` — not a monolithic toy `run()`):

| Piece | Path |
| --- | --- |
| Primitives | `src/inferrsi/harness/continuous_lane/primitives.py` |
| Manager surface | `src/inferrsi/harness/manager/_continuous_lane.py` (not imported by `harness.manager`) |
| Apps bind | `src/inferrsi/apps/workflows/continuous_lane.py` |
| Offline CLI | `tools/experiments/continuous_lane.py` (`open|claim|narrow|serve|status|drain|cancel`) |
| Tests | `tests/test_continuous_lane.py` |

CPU / directory-digest substrate proves no-barrier interleaving, claim-bound
measure, `measure_budget_started` attempt charge, and receipt-before-HEAD
drain. Device-lease / confinement / Ascend qualify bind in a follow-up.

Intent diagram (author-maintained):
https://numberwan.github.io/campaign-continuous-lane-flow.html

Sync baseline for contrast:
https://numberwan.github.io/campaign-round-flow.html

## Placement decision

| Question | Decision for this contract |
| --- | --- |
| New mode inside `parallel_round`? | **No.** `parallel_round` freezes `incumbent_tree_digest` across prepare → close and keys replay on `close.json`. Mutating a trunk `HEAD` mid-run does not fit that ledger. |
| Separate offline API? | **Yes.** Introduce a sibling offline primitive family (working name `continuous_lane`) next to `parallel_round`, callable from an external orchestrator the same way today's Ascend image campaigns call `tools/experiments/parallel_round.py`. |
| Online managed session? | **Out of scope** for #1197. Session plan / state / final / export remain unchanged. |

The existing sync round remains the default parallel campaign path. Continuous
Lane is additive.

## Invariants carried over from sync `parallel_round`

These do not change:

1. **Frozen measurement gate** — size / prompt / seed / repeats / aggregate /
   digest stay fixed for the campaign (see also gate-digest practice used by
   image e2e callers).
2. **Live path ownership** — plan / recommended globs may overlap. A
   no-argument `narrow` stays dynamic until the first successful charge: it
   follows the ticket's actual changed or deleted paths inside the
   recommended set. Only an explicit allowlist restricts that scope. The
   first charge freezes the paths owned at that moment. The harness refuses
   an uncharged serve at 0 attempt when two live tickets own the same path.
   An unbound in-flight claim is not live ownership, including for the
   ticket being narrowed, served, or charged. A charged ticket that later
   sees a live overlap stays retryable; the uncharged ticket is the one
   refused, and that uncharged lane reverts or cancels before the charged
   ticket retries. A legacy narrowed ticket without `allowed_globs` keeps
   its recorded paths as literals. Callers still serialize same-path edits
   with a file lock.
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
| `merge_seq` | Monotonic counter for **every** merge-close attempt (promote, retain, discard, `apply_failed`); the merge-budget charge still applies only on `verdict: promote` |
| `budget` | See Budget |

### Ticket

| Field | Meaning |
| --- | --- |
| `attempt_id` | Monotonic id (`attempt_seq`) |
| `lane_id` | Logical lane that claimed it |
| `globs` | Recommended globs at claim; narrowed ownership paths before serve |
| `recommended_globs` | Claim-time recommended globs; unchanged by narrow |
| `base_digest` | HEAD digest **at claim time** (required; claim-bound measure baseline) |
| `work_tree` | Lane fork directory |
| `status` | `claimed` / `measuring` / `pass` / `retain` / `failed` / `queued_merge` / `merged` / `discarded` / `apply_failed` |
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
| `stack_digest` | Digest of the stacked tree (absent on `apply_failed`) |
| `pre_metrics` | Per-ticket metrics vs their own `base_digest` (informational) |
| `close_metric` | Measurement used for the promote/retain decision vs `target_head` |
| `close_metric_source` | Always `stack_measure` in **M0** (see Merge policy; no ticket-metric reuse) |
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
2. **Claim ticket** — idle lane gets a new `attempt_id` and the lane's
   recommended globs; fork from **current** HEAD; **bind** `base_digest`
   (+ claim-time HEAD tree snapshot) on the ticket at claim. This claim
   snapshot is the only baseline the lane may use for PASS / RETAIN.
   Claim reads HEAD under the campaign lock so a concurrent drain cannot
   bind a stale baseline.
3. **Edit, optional compile check, narrow** — claim / edit / cancel /
   compile check / same-ticket repair stay **0** attempt. A required
   compile check that fails must not call serve. A no-argument `narrow`
   records the currently changed (and deleted) recommended paths and stays
   live until first charge. An explicit allowlist restricts later scans to
   that allowlist, including a wider set than the recommended globs. An
   unchanged work tree is `no_edit` at 0 attempt: `narrow`, serve, and
   `mark_measure_budget_started` all refuse it.
4. **Serve + measure** — under device lease, against the frozen gate vs the
   **claim-bound** baseline (`base_digest` / claim snapshot), never against a
   newer Trunk HEAD that advanced after claim. Persist the metric on the
   ticket receipt. Charge happens here. The first successful charge also
   freezes ticket globs to the paths owned at that charge, including after
   an earlier narrow, so later writes outside that set cannot join drain.
   Frozen ownership is persisted before the durable budget write. After
   that charge, `narrow` refuses even if the ticket flag is still missing.
5. **On RETAIN / fail** — mark terminal; lane may claim the next ticket
   immediately (no barrier).
6. **On PASS** — enqueue into the merge queue; lane may claim the next ticket
   immediately (does not wait for merge). Lane PASS is **queue admission
   only** (beat claim baseline); it is **not** a promote.
7. **Merge worker** — see Merge policy below; only this path mutates HEAD
   (always close-measure vs **current** HEAD).
8. **Stop** when budget is exhausted or caller stops claiming.

On caller restart, adopt open tickets before new claims: cancel empty
uncharged tickets; finish serve for charged or edited tickets. Do not settle
`measuring` by reading a leftover metric file. A charged ticket whose claim
lease is gone and whose `base_digest` was never bound is settled as failed:
the attempt stays charged, ownership is released, and nothing is measured or
promoted.

There is no round-wide sync barrier. Completion times across lanes may skew.

**Why claim-bound measure:** if HEAD advances after claim, comparing the
forked work tree to the newer HEAD at lane-measure time can false-RETAIN a
diff that would still win a later close, or false-PASS relative to a trunk
the ticket never forked from. Admission stays tied to the claim snapshot;
truth for promote stays with merge close.

## Merge policy

### Milestone M0 (MVP acceptance)

As requested in maintainer review: keep attribution simple.

- Merge queue is **strictly one ticket at a time**.
- Apply the ticket onto **current** HEAD first. On text / overlay conflict
  before any close measurement exists: settle the ticket as `apply_failed`
  (terminal), append a merge receipt with `verdict: discard_members` and no
  `new_head_digest`, and return the conflict paths to the caller. The merge
  worker does **not** auto-retry that ticket.
- A queued ticket without a durable frozen literal ownership set is also
  settled as `apply_failed` with `verdict: discard_members` before applying
  any worktree content; ownership is never re-derived from a legacy glob.
- **Always** boot + measure once on the applied tree under the frozen gate
  (`close_metric_source: stack_measure`). M0 does **not** reuse the ticket's
  pre-metric even on a true fast-forward (`base_digest == head_digest`), so
  replay can always tell that `close_metric` came from the close path. The
  ticket pre-metric remains informational on the receipt.
- If `ticket.base_digest != current head_digest`, the same apply + measure
  path is mandatory; narrowed ownership does **not** waive it (runtime
  interaction is possible).
- **Winning close durable commit point (M0):** after a winning
  `stack_measure`, the worker must (1) persist the measured stack as a **new
  immutable snapshot** (new path or content-addressed object — **never**
  mutate the current HEAD tree in place), then (2) append the merge receipt
  keyed by `merge_seq` with `verdict: promote`, `new_head_digest`,
  `close_metric_source: stack_measure`, and the merge budget charge. That
  receipt is the **sole** durable commit for the promote. (3) Trunk HEAD is
  then **derived / restored** from campaign-open genesis (initial
  `head_digest` / `head_tree` in the ledger) plus the latest durable promote
  receipt (readers must not observe a HEAD advance that lacks a matching
  receipt). Storage implementation is free; the contract requires this
  ordering and idempotency by `merge_seq` / `attempt_id`.
- Failed / regressing tickets (including close that does not beat HEAD) are
  marked `discarded` and do not mutate HEAD.
- An unreadable metric or invalid close comparison is a non-promote
  `discard_members` receipt and `apply_failed` ticket, not a `RETAIN` result.

MVP empirical acceptance (CPU, two lanes) follows the reviewer sketch:

- Lane A finishes and may claim again without waiting for B.
- Lane B later enqueues a ticket whose `base_digest` is older than current HEAD.
- Close against **current** HEAD + the same frozen gate; a stale ticket must
  not overwrite the newer HEAD without winning the re-measure.
- Fail, timeout, and duplicate submit each settle **at most once** in the
  budget ledger.
- **Recovery fixture (split at the durable receipt):**
  - **Pre-receipt:** interrupt after measure returns but before the promote
    receipt is durable, then recover twice. Assert HEAD and merge budget
    unchanged, no receipt for that `merge_seq`, ticket still
    `queued_merge` / retryable with the **original** attempt count (no
    extra attempt charge). An explicit retry that **re-measures** is
    permitted here — there is no durable verdict yet.
  - **Post-receipt:** interrupt after the promote receipt is durable but
    before the HEAD pointer refresh, then recover twice. Assert exactly one
    winning receipt (`close_metric_source: stack_measure`), one merge
    charge, `merged` ticket status, **zero** new measurements, and the same
    derived HEAD on both recoveries.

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
- **M0 default (anti-starvation):** while the merge queue is non-empty, the
  merge worker acquires leases **ahead of new ticket claims**. Callers may
  still pin a free device group as `merge_slot` for stronger isolation; that
  is optional on top of the default.
- Equal-priority acquisition (merge competing with new claims with no
  preference) is **not** the M0 default, because lanes may claim the next
  ticket immediately and would otherwise keep the pool busy while HEAD stays
  stale under mandatory close re-measure.
- Deadlock avoidance: a lane must release its lease before its ticket enters
  `queued_merge` wait (measure is already done). Merge never waits on a lane
  that still holds devices for that same ticket.

## In-flight lanes when HEAD advances

- In-flight measure **finishes** against the **claim-bound** `base_digest`
  (see control flow). HEAD advances do not rewrite that baseline mid-measure.
- The in-flight ticket is **not** cancelled by a HEAD advance.
- If it PASSes (admission vs claim baseline), merge M0/M1 close rules apply
  against **current** HEAD at drain time.
- Optional caller cancellation is outside the harness contract.

## Close crash / recovery (M0 unique settlement)

A merge close that starts for `attempt_id` (or a batch `merge_seq`) must
settle **exactly once**. HEAD, the merge receipt, and the merge budget charge
are one recoverable settlement keyed by `merge_seq` (and member
`attempt_id`s). On restart the worker must look up that key:

- If a receipt for `merge_seq` **exists**, return that result — **no**
  re-measure and **no** double charge (the no-remeasure rule applies **only**
  when a durable result already exists).
- If **no** receipt exists yet, the close has not committed; retry is a new
  close attempt under the same `attempt_id` membership and **may** re-measure
  (still **no** extra attempt budget charge).

**Durable promote order:** new immutable measured snapshot (not in-place on
the current HEAD tree) → promote receipt (`merge_seq`) → HEAD pointer derived
from campaign-open genesis + that receipt. Until the promote receipt is
durable, trunk HEAD must still equal the pre-close digest; therefore a
pre-receipt crash cannot leave “HEAD already contains the winner” while the
retry path thinks the ticket is still pending.

| Failure mode | Settlement |
| --- | --- |
| Crash / kill **before** a merge receipt is durable (including after measure, before receipt) | No promote has committed. Ticket(s) stay / return to `queued_merge`; retry same `attempt_id` / members. **No** extra attempt. Re-measure on retry is allowed. Safe because HEAD cannot have advanced without a receipt. |
| Close measure fails (boot fail, timeout, infra) with a non-promote receipt | `verdict: discard_members` (or `retain`); tickets terminal; attempt already counted; **no** second attempt. Receipt still uses a `merge_seq` for idempotent lookup. |
| Promote receipt durable; crash before / while refreshing a cached HEAD pointer | Replay: restore HEAD from the receipt's `new_head_digest` / snapshot; tickets → `merged`; merge charge already in the receipt. **Do not** re-close or re-measure. |
| Duplicate close submit after a receipt for that `merge_seq` exists | Idempotent no-op (**0** additional attempt / merge); return the existing receipt / HEAD. |

Forbidden / undefined under M0: publishing a new HEAD digest (or mutating the
live HEAD tree in place) that readers can observe without a matching durable
promote receipt, then retrying the same ticket into `apply_failed`. That hole
is closed by making the receipt the commit point and HEAD a projection of
campaign-open genesis + promote receipts.

There is no second “shadow” close path and no silent metric reuse on recovery:
any successful promote still requires a receipt with
`close_metric_source: stack_measure` (M0).

## Budget accounting

Budget units replace "outer rounds".

**Attempt charge point (single durable event):** an attempt is charged
**exactly once** when the ticket enters `serve+measure` — i.e. after the
device lease is acquired and the worker records a durable
`measure_budget_started` (or equivalent) event for that `attempt_id`,
**before** the first serve/boot request is issued. Until that event exists:

- claim + edit + compile check + repair + narrow + cancel / release without
  starting serve+measure → **0** attempt
- crash before `measure_budget_started` → **0** attempt (retry may start
  fresh)

After `measure_budget_started` exists, boot fail / timeout / infra fail /
RETAIN / PASS / later merge discard all stay **1** attempt for that
`attempt_id` (no second count).

| Event | Counts as |
| --- | --- |
| Durable `measure_budget_started` for `attempt_id` (lease held, about to serve/boot) | **1 attempt** |
| Boot fail / timeout / infra after that event | **1 attempt** (already charged; no second count) |
| Compile check / repair / narrow / `no_edit` serve or charge refuse / cancel / crash **before** `measure_budget_started` | **0** attempt |
| PASS enqueued then discarded on merge re-measure | **1 attempt** (no extra); merge re-measure wall time is recorded but not a second attempt |
| Apply conflict on merge (`apply_failed`) | **1 attempt** (already charged at measure start); merge receipt with `verdict: discard_members`, no `new_head_digest` |
| Successful HEAD promote | **1 merge** |
| Duplicate submit of the same `attempt_id` | **0** additional (idempotent settle) |

**CPU fixture:** recover twice after boot fail that follows
`measure_budget_started` → assert attempt count **1**; cancel after lease
but before `measure_budget_started` → assert attempt count **0**.

Discarded post-rebase candidates therefore still consume attempt budget
once they burned devices under `measure_budget_started`. This keeps the
ledger comparable to today's "every closed outer round counts" practice.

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

## Implementation map (this PR)

| Piece | Home |
| --- | --- |
| open / claim / narrow / serve / drain | `src/inferrsi/harness/continuous_lane/primitives.py` |
| Manager surface (like `_parallel_round`) | `src/inferrsi/harness/manager/_continuous_lane.py` |
| Offline CLI | `tools/experiments/continuous_lane.py` |
| Apps bind | `src/inferrsi/apps/workflows/continuous_lane.py` |
| Tests | `tests/test_continuous_lane.py` |

`drain` is **M0-hard** (`max_batch_size` must be `1`); plan or caller values
greater than 1 are refused until M1. **M0 also refuses managed path deletes**
(in-glob files removed on the work tree): serve fails closed instead of
silently keeping HEAD copies through overlay apply. Promote writes
`merges/<merge_seq>.json` **before** projecting `head.json`.

```bash
PYTHONPATH=src python -m unittest tests.test_continuous_lane -v
PYTHONPATH=src python tools/experiments/continuous_lane.py open --spec camp.json --seed ./seed --campaign-dir /tmp/cl
```

## External orchestration (reference)

InferRSI ships **offline primitives** (`open` / `claim` / `narrow` / `serve` /
`status` / `drain`). The **caller remains director** (external driver, watchdog,
measure/serve helpers). Campaigns add a **three-role** pattern on top. Planning
and babysit stay outside `src/inferrsi/harness/continuous_lane/`.

| Role | Typical actor | Responsibility |
| --- | --- | --- |
| **Planning brain** | Separate LLM worker on a home with no NPU | Each tick: read campaign `knowledge/` (`promotes.md`, history, lane lessons) → update **`knowledge/lane_plan.json`** with per-lane **direction** and **recommended globs** |
| **Lane editors** | One LLM worker per lane | Edit the work tree per direction; stay inside the edit allowlist |
| **Babysit / infra** | Watchdog + optional human operator | API/relay health, driver liveness, stale tickets, adopt after restart, curate **`knowledge/promotes.md`** |

**Ticket path the caller must run:**

1. Read current direction and recommended globs (they may overlap).
2. Optionally take file locks on the recommended HEAD files.
3. Claim; bind `base_digest`; open an independent work tree.
4. Edit. Revert paths outside the allowlist and file-lock clashes. Unchanged
   allowlist is `no_edit`: cancel at 0 attempt.
5. Optional pre-serve compile check. Failure must not call serve. Same-ticket
   repair stays 0 attempt. Stop repair on a repeated build error, no edit, a
   repair cap, or a wall clock; then cancel at 0.
6. Narrow ticket globs to the changed paths. A no-argument `narrow` stays
   dynamic until first charge; an explicit allowlist restricts scope; serve
   auto-narrows within that current scope. Unchanged trees refuse as
   `no_edit` at 0 attempt. Then serve. Charge happens here and freezes the
   owned paths.
7. PASS tickets enqueue. Release locks and claim again.

**Invariants for orchestrators:**

- Recommended globs may overlap. Live tickets must not keep conflicting edits
  to the same path. A no-argument narrow stays dynamic until first charge;
  only an explicit allowlist restricts scope.
- Serve refuses overlapping live paths at 0 attempt. An unbound in-flight
  claim is not ownership. A charged ticket that later sees a live overlap
  stays retryable. Drain still applies only frozen-path diffs, so a caller
  that wants allowlist edits outside the recommended set must pass that
  allowlist to `narrow`.
- Planning ticks may change **direction** and **recommended globs** in
  campaign-local overlay files. A new claim copies the harness plan globs
  frozen at `open`; overlay recommended globs are a caller hint unless the
  caller also updates the opened plan.
- Lane PASS is not a promote. Only drain `stack_measure` can advance HEAD.

**Reference implementation (host paths, read-only citation, not vendored):**
AddRmsNorm Continuous Lane `lanes4_cl` driver (file locks, compile smoke,
same-ticket repair, glob narrow) and `brain_tick.py` +
`knowledge/lane_plan.json`.

Playbook `skill_library/playbooks/planning/continuous-lane-campaign` must
**defer to this contract** for acceptance wording.

## Open items for maintainer stamp

1. Accept **separate offline primitive** placement (this doc + code).
2. Accept **M0 = single-ticket merge + mandatory stale re-measure**.
3. Confirm **directory digest substrate** for v1.
4. Confirm budget table (`measure_budget_started` charge point).
5. Follow-up: device lease / confinement / Ascend qualify on `serve`/`drain`.
6. Accept overlapping recommended globs. A no-argument narrow is dynamic
   until first charge; only an explicit allowlist restricts scope; first
   charge freezes the actual owned paths. Live ownership must stay disjoint.
