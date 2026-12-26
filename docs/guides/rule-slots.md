# Harness rule slots

A **rule** is a replaceable, freezable policy that one managed-loop component
applies on every use, such as the Indexer's ranking weights. A **rule slot** is the
contract that lets a candidate rule be frozen into a plan, delivered, resumed and
replayed without changing code. An improvement loop can then compare one rule
against another while the session controller, budgets, assessment protocol and
raw evidence stay fixed.

This contract tracks phase P0 of the
[Harness² rule-improvement RFC](https://github.com/InferMatrixLab/InferRSI/issues/460)
in [#764](https://github.com/InferMatrixLab/InferRSI/issues/764)
([owner contract decision](https://github.com/InferMatrixLab/InferRSI/issues/764#issuecomment-7266758140)).
It covers the four components of the
[managed optimization loop](../../src/inferrsi/harness/README.md#managed-optimization-loop).
The Indexer is the only component that implements a slot in P0; its S1–S4
software slices are merged on `main` (issue acceptance and closure of `#764`
remain with the accountable owner). See the
[Indexer evolution guide](indexer-evolution.md) for the operator workflow.

## Contract

| Element | Requirement |
| --- | --- |
| Identity | A rule ID, the rule version, the full effective configuration and — in ordinary plans, ordinary receipts and replay bindings — its SHA-256 configuration digest (`config_sha256`, covering `id`, `version` and all effective weights). The version changes when the semantics of applying the configuration change. Service-reuse records omit all `sha256` / `fingerprint` / `digest` keys (`service_io.no_fingerprints`) and pin the full effective configuration by value across `plan.json` and `campaign.json`. |
| Editable parameters | The rule declares the available fields and their types. Indexer v1 has six field weights. Opt-in v2 adds three bounded mismatch weights and optionally a [pair of architecture and normalization controls](indexer-evolution.md#optional-v2-controls-for-explicit-conflicts). The base fixes the set of six, nine or eleven fields. The scorer, tie-break, byte budget and scope filters stay fixed. An experiment declares an explicit base policy (defaulting to `default`) and which fields it may edit, with inclusive bounds and a step, and freezes that space before search. Undeclared fields stay fixed at the **base policy's** effective weights (so starting from `applicability` keeps `applicability=3.0` rather than reverting to `default`). Edits outside the frozen space or off the step grid (tested by exact rational divisibility of the canonical decimal values) are rejected before any session or RunStore write. `from_configuration` rejects unknown fields, any hook that would select a different scorer or tie-break, unsupported `version`, invalid `id`, non-canonical weights and digest mismatch. |
| Freeze and resume | A new plan freezes the full effective configuration, not only a name, following the mode-specific representation below. Candidate plans record `ranking_policy_source: "configuration"` and resume by rebuilding the rule from the frozen configuration without a registry lookup; candidate IDs cannot reuse registered policy names. Legacy and named plans have no `ranking_policy_source`, keep their registry lookup, and are never retrofitted with a digest. A rule whose `version` the installed runtime does not support is rejected; use the original runtime. |
| Decision trace | Each use of the rule leaves fixed references in the session records, sufficient to inspect what the rule returned, delivered and omitted. Archival verification of a retained receipt and exact replay are separate checks: a receipt can still verify after an undelivered corpus entry changes, while exact replay also requires the identical frozen corpus, query, filters, limits, byte budget and scoring version. |
| Ownership | A rule is only a parameterized policy. Manager keeps the loop, budgets, pending work, recovery and stop rules. Knowledge owns ranking, Benchmark owns assessment, and Apps only passes the frozen configuration through. A rule cannot start processes, change budgets or read held-out material. |

Search bounds and step sizes belong to the experiment's frozen plan. The
repository declares the fields and validation, not a default search range.

## Mode-specific freezing and verification (Indexer)

Because ordinary sessions and service-reuse campaigns have different integrity
protocols, P0 distinguishes four record shapes explicitly:

| Record kind | Frozen fields | Where checked | Rejects (zero session/RunStore writes) |
| --- | --- | --- | --- |
| **Ordinary named** (AB/BA, packaged benchmark) | `plan.json["ranking_policy"]` = `receipt()` (`id`, `version`, 6 `weights`, `config_sha256`); no `ranking_policy_source` | `indexer.resolve_frozen_ranking` looks up `id` in `MANAGED_RANKING_POLICIES` and checks exact equality with `policy.receipt()`; delivery checks `request.ranking_policy` and returned `selection.ranking_policy` | Unknown `id`, installed-rule drift, wrong/boolean `version`, weight or `config_sha256` mismatch |
| **Ordinary candidate** | `plan.json["ranking_policy"]` = `receipt()` (incl. `config_sha256`); `plan.json["ranking_policy_source"] = "configuration"` | `resolve_frozen_ranking` rebuilds from `plan["ranking_policy"]` via `RankingPolicy.from_configuration` (never the registry); Search and Read receipts carry the full receipt including `config_sha256` and must equal `plan["ranking_policy"]` | Registered name reused as candidate `id`, extra/missing field or hook, unsupported scoring version, non-canonical weights, `config_sha256` mismatch, unknown or removed `ranking_policy_source`, delivery receipt mismatch |
| **Legacy / named service-reuse** | `plan.json["ranking_policy"]` and `campaign.json["ranking_policy"]` = `configuration()` (`id`, `version`, 6 `weights`, no digest key); no `ranking_policy_source` | `_load` cross-checks `campaign.json["ranking_policy"] == plan.json["ranking_policy"]` and enforces `service_io.no_fingerprints`; `resolve_frozen_ranking` looks up `id` in `MANAGED_RANKING_POLICIES` and checks `policy.configuration()`. No digest is ever retrofitted into prior service records | Plan/manifest drift, any `sha256`/`digest`/`fingerprint` key present, unknown `id`, installed-rule drift, wrong `version` |
| **New candidate service-reuse** | `plan.json` and `campaign.json` both pin `ranking_policy` = `configuration()` (`id`, `version`, 6 `weights`, no digest key) and `ranking_policy_source: "configuration"` | `_load` / `_control` cross-checks both `ranking_policy` and `ranking_policy_source` across `plan.json` and `campaign.json` and enforces `service_io.no_fingerprints`; `resolve_frozen_ranking` rebuilds from `plan["ranking_policy"]` via `RankingPolicy.from_configuration` (never falls back to the registry); Search and Read receipts carry the full `configuration()` by value (no digest key) and must equal `plan["ranking_policy"]` | Plan/manifest mismatch on `ranking_policy` or `ranking_policy_source`, any `config_sha256`/`digest`/`fingerprint` key in a service record, registered name reused as candidate `id`, missing/unknown `ranking_policy_source`, extra/missing field or hook, wrong/boolean `version`, non-canonical weights, delivery receipt mismatch |

## Component status

| Component | Rule | Inputs → output | Status |
| --- | --- | --- | --- |
| **Indexer** | [`RankingPolicy`](../../src/inferrsi/knowledge/atomic/ranking_policy.py) field weights for lexical ranking | Query, eligible corpus and byte budget → ranked hits, delivered context and omissions | P0 software slices merged on `main` (`RankingPolicy.from_configuration`, `RankingSpace`, candidate freezing/resumption via `--ranking-policy-file` in [#770](https://github.com/InferMatrixLab/InferRSI/pull/770), and exact replay via [`ranking_replay`](../../src/inferrsi/knowledge/atomic/ranking_replay.py) in [#771](https://github.com/InferMatrixLab/InferRSI/pull/771)); [#764](https://github.com/InferMatrixLab/InferRSI/issues/764) acceptance/closure stays with the owner. See [Indexer evolution](indexer-evolution.md) for P1 comparison and evolution workflows. |
| **Analyzer** | [`AnalysisPolicy`](../../src/inferrsi/harness/analyzer/analysis_policy.py) (`ANALYSIS_VERSION = 1`) paired stage-hotspot ranking parameters (`paired_candidate_share`, `paired_confirmed_regression`, `paired_uncertain_share`, `min_share`) | Retained paired `profile_evidence` → non-formal `AnalysisReport` (`formal_evidence: False`) with ordered stage hotspots delivered as a suggestion only | Offline paired replay landed in [#1098](https://github.com/InferMatrixLab/InferRSI/pull/1098) (Refs [#1065](https://github.com/InferMatrixLab/InferRSI/issues/1065)); `AnalysisPolicy` / `AnalysisSpace` and paired ranking wire into `compare_manifest`, `profile compare`, `benchmarks analyzer-compare`, managed session start/resume (`--analysis-policy[-file]` frozen into `plan.json` / `campaign.json` and verified via `resolve_frozen_analysis_policy`), and `benchmarks compare --focus analyzer` under [#1065](https://github.com/InferMatrixLab/InferRSI/issues/1065) / [#1191](https://github.com/InferMatrixLab/InferRSI/issues/1191). When `min_share > 0` filters scopes on an `available` report, `status` remains `"available"` and `conditions["filtered_scope_count"]` records how many projected scopes were filtered. Manager automatic retest dispatch and recording whether the agent followed Analyzer's suggestion remain deferred. |
| **Executor** | None yet. A future rule would decide when a running service may be reused | Candidate, configuration, startup cost and cold/warm measurement differences → reuse or restart | Reuse exists within one service-reuse attempt. Reuse across candidates needs its lifecycle and cleanup settled first. |
| **Evaluator** | None yet. A future rule would choose screening cases and escalation conditions | Screening and full-measurement results → which cases to screen and when to escalate | Screening is diagnostic and formal assessment keeps its current owner. Only the development-stage screening and escalation choices would become a rule. |

## P0 delivery

| Slice | Delivers |
| --- | --- |
| S1 | This contract, the mode-specific freeze/verification table and the component status above. |
| S2 | `RankingPolicy.from_configuration` and `RankingSpace` (with explicit `base` policy and exact rational step checks) in Knowledge: rebuild a frozen configuration with strict field, version and (when present) `config_sha256` digest checks, and check or derive candidates against an experiment-declared space. |
| S3 | Managed sessions accept a candidate ranking configuration (`--ranking-policy-file`), freeze it per the mode-specific table above (`ranking_policy_source: "configuration"`), record it in Search/Read receipts, and resume from the frozen configuration without a registry lookup. |
| S4 | Exact replay of a bound Find and delivery from a frozen candidate rule over the frozen corpus, reported separately from archival capture verification. |

P0 establishes software behavior only. It is not evidence that any candidate rule
improves retrieval or optimization results.
