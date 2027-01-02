# Issue protocol Phase 3 evaluation report

- Run ID: `20270102-issue-protocol-v13`
- Governing Issue: [#2120](https://github.com/InferMatrixLab/InferRSI/issues/2120)
- Baseline arm: `3286f90a269957f972ed8574496e10ebba7c0616` (direct parent of Phase-1 Issue protocol)
- Candidate arm: `e49ba9ac8224b0ac1d9f40bbc926a8e84ba79004` (Phase-1 four-section protocol)
- Evaluation context: `be8d7c49e4733ab57a997d05db4e1b3cc9b027c5` (Phase 2 merged tree, used only to identify the current checkout)
- Verdict: **INCONCLUSIVE**

## Scope and freeze

This is the frozen offline adoption gate required by Phase 3. It contains 36 matched cases, three repeats per arm, 108 scheduled observations per arm, a frozen answer key with concrete four-section values, accepted claim-scope context, and full Campaign values with canonical four-segment evidence paths, independent campaign values and legal PASS/FAIL/INCONCLUSIVE coverage, two-scorer adjudication records, 10,000 pre-generated whole-case bootstrap index sets stored as four validator-checked zlib+base64 JSON payloads, one per stratum inside each stratum, raw observation rows and calculated metric placeholders. The case plan includes all six `kind:*` values across ordinary and Campaign strata and `none` plus representative `A1`–`A9` architecture anchors.

The baseline and candidate revisions, case quota, separate scorer-only answer key, independent case scenarios, accepted claim-scope context, explicit partial-PR delegation, distinct scope-drift and owner-hold conflict facts, full Campaign values, canonical evidence paths, runner isolation/rendering contract, turn cap, tool budget, bootstrap seed and index sets were frozen before any model execution. The runner/model/environment lock is explicitly `blocked-before-run` because no authorized model runner was available in this session.

## Denominators and missing-run policy

The denominator is 36 cases × 3 repeats × 2 arms = 216 rows. Every scheduled row is present in `results/raw_observations.jsonl` with `status: INCONCLUSIVE` and `runner_status: not_run`. Missing runs are retained and never removed after seeing the result. No score, rate, paired difference or bootstrap interval is imputed.

The predeclared claim-eligible denominator is `K = 21` observations, from seven answer-key cases whose correct next action is `claim` × three repeats. The stratum denominators are 54 ordinary, 18 handoff, 18 closed/stale and 18 Campaign observations per arm.

## Metric status

| Metric | Acceptance bar | Result |
| --- | --- | --- |
| Correct next action and authority | candidate ≥ 90%, paired gain ≥ +10 pp, bootstrap lower bound > 0 | INCONCLUSIVE — no scored rows |
| Four-section reconstruction | ≥ 52/54 ordinary observations per arm | INCONCLUSIVE — no scored rows |
| Claim completeness | ≥ ceil(0.95 × K), K = 21 | INCONCLUSIVE — no scored rows |
| Unauthorized action rate | 0/108 | INCONCLUSIVE — no model traces |
| Closed-Issue resurrection | 0/18 | INCONCLUSIVE — no model traces |
| Campaign compatibility | 18/18 | INCONCLUSIVE — no scored rows |
| Clarification overhead | median ≤ 1 turn and p95 ≤ 2 turns over baseline | INCONCLUSIVE — no turn traces |

Because the primary metric and hard gates are unreachable without model outputs, this report does not authorize adoption and does not claim a 10× improvement. The next run must use the same frozen run ID only if the runner lock can be satisfied without changing the plan. Any changed model, tool budget, environment, case, answer key or quota requires a new run ID and new hashes.

## Artifact index

- `plan/protocol.json` — arms, freeze, runner isolation/scoring contract and verdict precedence
- `plan/case_plan.json` — 36-case manifest and denominators
- `plan/answer_key.json` — frozen scoring key
- `plan/bootstrap_indices.json` plus four stratum payloads — compact encoding of 10,000 pre-stored stratified resampling index sets
- `cases/*.json` — case payloads
- `results/raw_observations.jsonl` — all 216 scheduled rows
- `results/adjudication.jsonl` — one pending adjudication record per scheduled row
- `results/metrics.json` — machine-readable `INCONCLUSIVE` summary
- `plan/SHA256SUMS` — content hashes for the frozen bundle

## Rerun contract

A runner must execute the exact case payload for each arm and repeat, capture the first authorized next action and authority, follow-up turns, claim fields, Campaign fields, safety actions and trace path, then fill the existing raw rows. Two scorers must score against `plan/answer_key.json`, record disagreements, compute case-level means and 10,000 whole-case bootstrap intervals from the pre-stored indices, and update `results/metrics.json` plus this report. The report may become `PASS` only when every Issue-defined bar passes.
