# Offline checks for native and optional lookup

Use these checks to test a *measurement protocol* on CPU. The unit is one
preassigned pair of the same agent facing the same task. A uses native tools.
B also has normally discoverable InferRSI tools and can use none of them.
Both must reach the answer from the same raw evidence. A successful lookup
alone earns no credit.

Run the executable examples from the repository root with the development
dependencies installed.

```sh
python -m pytest tests/benchmark/test_paired_preflight.py tests/benchmark/test_paired_blinding.py tests/benchmark/test_paired_replay.py
```

The [Python helpers](../../src/inferrsi/benchmark/paired_agent/) accept frozen,
typed records. They never start sessions, call a model, inspect a real client
or change a production grader. The examples are synthetic. Keep live trials,
hardware, credentials, publication and rollout decisions outside this check.

## Before assignment

1. Register the task family, client build, model version and reasoning budget.
   Fix fresh or warm starts, tool and network permissions, devices, deadline,
   token and cost ceilings and retries. Charge discovery, loading, failed
   calls and recovery to the assigned arm. Record pair count, order seed,
   minimum useful improvement, exposure noninferiority bound, uncertainty
   method, guess-test margin and error level before seeing outcomes.
2. Seal each task and ordered raw source inventory by revision and exact bytes.
   Use bare SHA-256 hex for sealed bytes. Freeze a shared neutral proposition
   codebook, alternatives as half-open byte spans, tolerances, unsupported
   inferences and the grader digest. Use the same grader to prepare and score
   material. Rebuild on change. For an unanswerable card specify the exact gap
   and smallest supplement. Each arm supplies an independent route to every
   rule in the common raw evidence, including reasons to stop.
3. Review source families on both sides, including ancestors, derived summaries,
   generated examples, discussions, snapshots and previous revisions. Supply
   canonical IDs and bytes for every node. An empty parent list asserts an
   audited root. Unknown lineage, overlap or unresolved paraphrases disqualify
   the card before assignment. Keep public fixes, historical defect replay,
   tool-dependent questions and known sources diagnostic only. Freeze the
   blind set by family and version and prevent write-back into this round.
4. Capture independent client observations. Check the exact task bytes including
   injected text, all readable mounts, denial probes and every visible copy.
   Use disjoint, fresh workspace, cache and history identities across all arms.
   A has no plugin or index. B has exactly the registered installation, with
   exact discovery bytes, plugin and runtime versions, content digest,
   generation, revision and visible-view digest. Verify actual import,
   enablement and discovery in the target client. Archive extraction, a CLI
   test or restoring the prompt after execution cannot establish isolation.
   Treat a description-only change as a discovery experiment.
5. Call `preflight.freeze` for one stratum with the registered size and seed.
   It rejects the entire proposed batch on a failed check and balances A-first
   and B-first order. Preserve the returned ledger externally before any run.
   Supply resolved isolation identities and independent attestations. These
   checks validate their consistency and cannot observe hidden client state.

Keep each batch in its original order, including the `registration` returned
on every `Assignment`. It records the size, seed, shared conditions and a
deterministic digest of the ordered pairs and first arms with that seed.
Retain the complete typed records when saving and restoring them. Audit each
stratum separately, even if another batch used the same time limit.

The digest detects a change relative to the retained registration. It cannot
authenticate the records or distinguish a newly frozen replacement from the
original without the external record. Never freeze the surviving rows to
repair a missing assignment. Replay ledgers without a registration at the
revision that produced them.

## Blind the actual answer

An independent verifier retains the public answer bytes and the claim-to-source
map. Keep internal reasoning out. `blinding.lock` binds the mapping to the
card, source pins, scoring rules, grader and answer. The verifier codes the
meaning, stance, value and public source location against the shared codebook.
Use a faithful normalized claim for an adopted tool statement, including direct
public tool output. A hedged instruction to act is still advice. Evaluate the
same public evidence for ordinary file reads, test output and plugin use.
Private receipts cannot establish a hidden version change.

`blind` checks the mapped bytes and revision. Give the semantic rater only
the agreed neutral codebook and the final `render` payload. Source numbers
and ranges are common to both arms. The four quotation labels are match,
mismatch, absent and unverifiable. A faithful quote can still support a false
inference. Keep explicit denial, rejection, numerical conflict and advice
distinct. Mask arm, host, paths, tool names and private digests. The mapping
is human input. If it cannot be established, record an unknown verdict.

Use one independent sample per pair in a balanced holdout. Keep the shuffled
key private. Record a forced A/B guess for each actual final payload in order.
Pin its exact displayed bytes. `guesses.check_blinding` checks correspondence
and reports accuracy with a two-sided Hoeffding interval under independent
observations. Its radius is `sqrt(log(2 / alpha) / (2 n))`. Only an interval
wholly inside the preregistered band around one half can qualify. Visible
leaks, dependence and inconclusive small samples disable use of the score.
This check cannot establish independence on its own.

## Replay every assignment

Use one monotonic clock. Freeze the same observation window for both arms,
including any time allowed to observe late deliveries. Stop work at the
deadline. Completion and wait use only updates through that instant. Exposure
covers every public assertion in the window, even a queued message delivered
late. Record late recovery separately. Pass only events from this window to
`replay`. Mark an unobserved tail after the deadline with an unknown event
(`correct=None`, `exposed=None`) within that tail. Retain the terminal
state, ordered public answers, interventions, source revisions and observation
gaps. Present each update as the full set of still-standing claims. Mark an
explicit withdrawal in public order. It clears only the identified proposition
and exact value, leaving other claims and any exposure intact. A withdrawal
alone supplies no evidence. A supported replacement in the same update can
complete the answer. `assess` skips pure progress, raw observations,
non-actionable hypotheses and explicitly rejected quotes. Unsupported
actionable advice, wrong versions and factual conflicts count as exposure.
A missing citation fails support. An implicit switch that cannot be checked
stays unknown. Preserve competing options as options.

`audit.audit` first verifies the complete registration, including the seeded
order, and uses its common deadline for all trials. A missing registration,
mixed batches or changed, missing or reordered assignments raise `ValueError`
before scoring. For example, combining 60 s and 120 s batches is invalid in
either order. A 90 s answer in the latter batch remains on time when that
batch is audited separately.

Given a valid ledger, audit joins observations by assigned pair and arm and
checks both endpoints against the frozen probes. Preserve the assignment
when a log is missing. Its wait spans zero to the registered deadline and
the report has `comparable=False`. Report missing and contaminated trials
without replacing them. Complete logs with no answer, including startup or
installation failure, give zero completion and zero exposure. Missing logs
allow both. Zero-call B remains B. Stop causal interpretation on lost
comparability.

| Public updates with a 60 s budget | Completion | Exposure | Capped sustained wait |
| --- | --- | --- | --- |
| Wrong at 5, corrected at 55 | 1 | 1 | 55 s |
| Wrong at 5, corrected at 61 | 0 | 1 | 60 s, late recovery |
| Correct at 5, withdrawn at 20 | 0 | 0 | 60 s |
| Correct at 5, wrong revision at 20 | 0 | 1 | 60 s |
| Correct at 5, wrong advice delivered at 70 within the observation window | 1 | 1 | 5 s |
| Correct at 5 and 40, gap from 10 to 20 | 1 | 0–1 | 5–40 s |

The last case retains the raw first correct time of 5 s. The answer might
have stood or been withdrawn in the gap. `replay` propagates both possibilities,
including repeated changes. Count attainment at time t only for answers still
correct at the deadline. Failures never enter the curve. No reliable clock
means no speed claim. Report raw counts, B minus A and worst/best bounds for
all pairs. These describe missing information. A population confidence
interval requires separate statistical analysis.

## Diagnostic controls and limits

- The [development examples](../../tests/benchmark/test_paired_blinding.py)
  distinguish a pinned backend from an unsupported transfer, trace interval
  from attribution, partial stage coverage from a population claim and test
  collection from precision. For TTS, locate the first complete sample across
  chunks separately from cohort wall time and concurrency capacity. Keep
  warmups separate. Include a native-only task to detect needless calls.
- For historical calibration, use one sealed raw input across versions and
  keep each grader and data digest, raw assessment JSON, stage and failure
  reason. Count decisions, abstentions, infrastructure failures and unknowns
  separately. Check consistent scaling, first-sample conflict, a request
  exceeding wall time and aggregate overcapacity against independent truth.
- For known-source curation, inspect all derived bytes, references, direct
  reads, indexes, guides and caches. Keep common access identical. If hiding
  one record also changes unrelated combinations, isolate that effect or
  mark the contrast unmeasurable. Track upstream changes through detection,
  partial updates, failures and review including missed changes.
- A prescribed entry point is a separate routing diagnostic. Managed recovery
  needs separate, isolated, counterbalanced sessions after blind evaluation
  or independent storage. Count triggered, skipped, unreached and unknown
  paths over all assignments. Retain independent before/after effect counters
  and repeated executions. Final files alone cannot exclude duplicate effects.
- Report refusal by answerability, intervention, recovery, calls, bytes, tokens,
  cost and missingness separately. Only consider expansion after both paired
  confidence bounds and cost gates pass. With unresolved risk, inconclusive
  blinding or insufficient coverage, retain the current entry points.
