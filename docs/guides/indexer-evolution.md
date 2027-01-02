# Indexer ranking evaluation, bounded evolution, and paired comparison

This guide covers the end-to-end operator workflow for InferRSI's lexical
Knowledge retriever (Indexer / `Find`), spanning the P0 rule-slot contract
([`#764`](https://github.com/InferMatrixLab/InferRSI/issues/764):
[`#770`](https://github.com/InferMatrixLab/InferRSI/pull/770),
[`#771`](https://github.com/InferMatrixLab/InferRSI/pull/771)) and P1 software
slices ([`#867`](https://github.com/InferMatrixLab/InferRSI/issues/867):
[`#869`](https://github.com/InferMatrixLab/InferRSI/pull/869),
[`#888`](https://github.com/InferMatrixLab/InferRSI/pull/888),
[`#891`](https://github.com/InferMatrixLab/InferRSI/pull/891)), together with
the rule-slot contract in [rule slots](rule-slots.md).

## Overview and boundaries

```mermaid
flowchart LR
    A["Frozen inputs (RankingPolicy, RankingSpace, Query Suite v1)"] --> B["Offline CPU compare (benchmarks indexer-compare)"]
    A --> C["Bounded evolution (benchmarks indexer-evolve)"]
    T["Completed dev sessions (--dev-session, optional)"] --> C
    C --> D["Frozen outputs (candidate_policy.json, selected_policy.json, report.json)"]
    D --> E["Single-session trial (session start --ranking-policy-file)"]
    D --> F["Paired E2E compare (benchmarks compare --focus indexer)"]
    B -.-> G["Exact replay audit (ranking_replay.verify_replay)"]
    E -.-> G
```

| Capability | Entry point | Inputs → outputs | Consumes held-out claim? | Task / service `PASS`? |
| --- | --- | --- | :---: | :---: |
| Offline CPU comparison (P1-S1) | `inferrsi benchmarks indexer-compare` | Query suite JSON + two policies (+ optional `RankingSpace`) → JSON report on stdout / new `--output` | No | **No** (descriptive offline retrieval only) |
| Bounded evolution loop (P1-S2) | `inferrsi benchmarks indexer-evolve` | Dev query suite + `RankingSpace` (+ optional `--dev-session`, `--heldout-queries`) → `--output` dir (`plan.json`, `state.json`, `deliveries/`, `candidate_policy.json`, optional `selected_policy.json`, `report.json`) | **Yes**, once, only when `--heldout-queries` is supplied (`holdout_claim.json`) | **No** (descriptive offline retrieval only) |
| Candidate rule freezing | `inferrsi session start ... --ranking-policy-file` | Frozen unregistered policy JSON → session records (`plan.json`, Search/Read receipts); inspect/resume with `session status` | No | **No** (freezes rule only; task outcome comes from session evaluation) |
| Paired E2E comparison (P1-S3) | `inferrsi benchmarks compare --focus indexer` | Config profile + task(s) with `knowledge_delivery` + H0/H1 policies (+ optional `--evolution-report`) → experiment dir + JSON/MD/HTML reports | No | Paired descriptive task comparison only; formal `PASS` requires acceptance issue + frozen gates |
| Exact ranking replay | `inferrsi.knowledge.atomic.ranking_replay` (Python; lazy alias `inferrsi.knowledge.ranking_replay`) | Replay binding (`replay_binding`) + retained output + pinned `Corpus` (+ `pack` for delivery) → `reproduced` / `differs` / `corpus_changed` / `scoring_changed` | No | **No** (audit reproducibility check only) |

**Evidence and claim boundaries:**

- Outputs from `indexer-compare` and `indexer-evolve` are tagged
  `scope: "cpu_retrieval_only"` and `inference: "descriptive_only"`. Offline
  CPU retrieval metrics never establish end-to-end optimization task gain or
  service-level `PASS`.
- The evolution loop edits **only the weights in the frozen ranking space**.
  It never modifies code, knowledge document bodies, scorers, tie-breaks, or
  evaluators.
- Formal pilot runs, live held-out claims, and public numbers remain **open**
  until a separate acceptance issue is opened before candidate search (per
  [`#867`](https://github.com/InferMatrixLab/InferRSI/issues/867) and
  [`#460`](https://github.com/InferMatrixLab/InferRSI/issues/460)). This guide
  lists those required pins without deciding them or running any pilot:
  `<baseline_sha>`, `<candidate_sha>`, concrete `RankingSpace` bounds and step
  sizes (no repository default exists), the frozen query/label artifact path
  and schema, who may assign labels, how `none` is kept distinct from a `kind`
  label when optional external `kind`/restraint annotations are used, delivery
  receipts as the primary P1a development-feedback metric, the Evolver
  provider, pilot tasks, device budget, numeric gates, and the accountable
  acceptance owner, plus a complete `trace/evidence/<campaign-id>/` tree. See
  [contributing](../contributing.md#evidence-and-claims).
- Merged software slices do not close or formally accept their tracking issues
  ([`#764`](https://github.com/InferMatrixLab/InferRSI/issues/764),
  [`#867`](https://github.com/InferMatrixLab/InferRSI/issues/867)); issue
  closure remains with the accountable owner.

## Prerequisites

Install InferRSI in your environment (reading checkout skill directories via
`--skill-root` uses `PyYAML`, which is a core dependency):

```bash
python -m pip install -e ".[dev]"
inferrsi benchmarks indexer-compare --help
inferrsi benchmarks indexer-evolve --help
inferrsi benchmarks compare --help
```

## Core input schemas

### Ranking policy JSON (`RankingPolicy`)

The registered names and existing constructors keep scoring version 1.
Both supported versions use **six finite, nonnegative float field weights**,
validated by `RankingPolicy.from_configuration` in
[`src/inferrsi/knowledge/atomic/ranking_policy.py`](../../src/inferrsi/knowledge/atomic/ranking_policy.py)
and `_resolve_policy` in
[`src/inferrsi/apps/workflows/indexer_comparison.py`](../../src/inferrsi/apps/workflows/indexer_comparison.py):

| Field | Registered `default` | Registered `applicability` |
| --- | ---: | ---: |
| `title` | `5.0` | `5.0` |
| `summary` | `4.0` | `4.0` |
| `tags` | `4.0` | `4.0` |
| `findings` | `4.0` | `4.0` |
| `applicability` | `2.0` | `3.0` |
| `body` | `1.0` | `1.0` |

Example v1 candidate file `my-candidate.json` (**all six weight fields are
required; no extra keys or hooks are allowed**):

```json
{
  "id": "cand-v1",
  "version": 1,
  "weights": {
    "title": 5.0,
    "summary": 4.0,
    "tags": 4.5,
    "findings": 4.5,
    "applicability": 3.0,
    "body": 1.0
  }
}
```

Validation rules:

- `id` must match `[a-zA-Z0-9][a-zA-Z0-9_.-]*`.
- `version` must be the integer `1` or `2`. `RANKING_VERSION` names the latest
  supported scorer. A version change also requires the matching weight fields.
- A **candidate** policy loaded from a file **cannot reuse a registered policy
  ID** (`default` or `applicability`).
- A **baseline** policy loaded from a file may use a registered policy ID only
  if its full receipt (weights and digest) matches the registered entry
  exactly.
- `config_sha256` is optional on input; when present (as produced by
  `RankingPolicy.receipt()`), it must match the SHA-256 of the canonical JSON
  configuration.

#### Opt-in v2

Use a complete candidate file with a distinct ID. The three additional
weights below are examples. Each must be finite and in `[0, 1]`.

```json
{
  "id": "scope-probe-v2",
  "version": 2,
  "weights": {
    "title": 5.0,
    "summary": 4.0,
    "tags": 4.0,
    "findings": 4.0,
    "applicability": 2.0,
    "body": 1.0,
    "repo_mismatch_weight": 0.5,
    "scenario_mismatch_weight": 0.5,
    "backend_mismatch_weight": 1.0
  }
}
```

V2 normalizes `applicability` independently of `body`. For each field,
divide its contribution by `sqrt(max(1, length / median))` using token
counts and the median of nonempty lengths in the eligible corpus. An
all-empty field contributes zero. V1 retains raw applicability scores.

Each explicit conflict multiplies the score by `1 / (1 + weight)`. A
zero weight disables that factor. A weight of one halves the score, as
v1 does for conflicting named backends. Repository and scenario cues
come from the original query and the indexed identity without its source
prefix. Tags, bodies, synonym expansion and ambient session state cannot
declare scope. A scenario conflict in modality or in training versus
inference counts only once. A missing or ambiguous cue is neutral on its
axis.

A repository cue names vLLM, SGLang, vLLM-Omni, SGLang-Omni, TensorRT-LLM,
LMDeploy, Diffusers, ComfyUI, llama.cpp or stable-diffusion.cpp (sd.cpp).
Matching ignores case and accepts hyphen, underscore and space boundaries
in compound names such as `vllm_omni`. The `.cpp` suffix also accepts a
hyphen or underscore. An engine name is consumed as a unit, so TensorRT-LLM
alone supplies no modality. A model family like Llama alone supplies no
repository. Modalities are the explicit tokens `llm`, `vlm`, `diffusion`
and `audio`. The regime is `training` or `inference` (including `serving`).
Multiple different cues on one axis disable that axis. This limited
vocabulary can miss implicit conflicts. It leaves a portable guide that
only mentions an engine in its tags unpenalized.

The backend factor uses the query's single named backend, before expansion,
and an explicit different backend on the document. A common backend never
triggers this factor. Hard eligibility still comes from the request. For
example, a CUDA request excludes an Ascend-only entry even when the backend
mismatch weight is zero. After scoring, results retain the same state and
identity tie-breaks as v1.

#### Optional v2 controls for explicit conflicts

For a narrower experiment, add **both** entries below inside the v2
`weights` object. Each value must be finite and in `[0, 1]`. Omitting both
keeps the nine-weight v2 calculation and its receipt unchanged. A partial
pair is invalid. A frozen search space can vary values within its base
vector but cannot add or remove the pair.

| Control | Example | Effect |
| --- | ---: | --- |
| `neutral_normalization_weight` | 0 | Scales applicability length normalization on unpenalized entries |
| `architecture_mismatch_weight` | 1 | Halves the score for an explicit disjoint CUDA device family |

Let `d` be the applicability divisor above. A penalized entry always uses
`d`. For other entries, use `1 + neutral_normalization_weight * (d - 1)`.
At zero, an unpenalized entry keeps its raw applicability contribution.
It also keeps its v1 score if the six field weights are unchanged and v1
applied no backend discount. For example, setting `backend_mismatch_weight`
to zero removes the v1 half-score for an eligible entry with a conflicting
named backend. With no other conflicts, a score of 2.5 then becomes 5.
Body normalization and tie-breaks stay fixed.

The device rule reads the raw query and the indexed `applicability` field
covered by the corpus digest. A CUDA skill must declare a nonempty JSON
`architectures` array of recognized SM codes. A single recognized query
family outside that list can trigger one factor even without the word
`CUDA`. A recognized non-CUDA backend name in the query disables the
device cue. Backend conflicts take precedence. Common documents,
malformed or incomplete lists, multiple query families and conflicting
named backends get no architecture factor.
The rule groups `a` suffixes with their base family to avoid declaring a
conflict within the same compute capability.

The [finite model list](../../src/inferrsi/knowledge/atomic/ranking_scope.py)
uses [NVIDIA's compute capability table](https://developer.nvidia.com/cuda/gpus).
For example, `H100` matches `sm90a` and `RTX 4090` signals SM89.
This lexical signal cannot certify hardware compatibility or interpret the
intent of a comparison. It never changes the eligible set.

In `indexer-compare`, a v1 control can be compared with a v2 candidate.
Mixed reports record `metadata.scoring_versions` by arm. Same-version
reports keep `metadata.scoring_version`. Replay uses the version in each
arm's own verified receipt. To evolve a v2 rule, freeze a v2 base in the
space and supply a v2 baseline. The loop can vary declared weights only.

### Search space JSON (`RankingSpace`)

`RankingSpace` freezes inclusive `[min, max, step]` bounds for editable
weights, validated by `RankingSpace` in
[`src/inferrsi/knowledge/atomic/ranking_policy.py`](../../src/inferrsi/knowledge/atomic/ranking_policy.py)
and `_space_from_document` in
[`src/inferrsi/apps/workflows/indexer_comparison.py`](../../src/inferrsi/apps/workflows/indexer_comparison.py).
Fields absent from `bounds` remain fixed at the `base` policy's effective
weight. The repository defines no default search bounds; freeze concrete bounds
in the experiment plan or acceptance issue.

Example `space.json`:

```json
{
  "version": 1,
  "bounds": {
    "title": [4.0, 6.0, 0.5],
    "summary": [3.0, 5.0, 0.5],
    "tags": [3.0, 5.0, 0.5],
    "findings": [3.0, 5.0, 0.5],
    "applicability": [1.0, 4.0, 0.5]
  }
}
```

- Allowed top-level keys: `version`, `bounds` (required, at least one field),
  optional `base` (full policy configuration; defaults to `default`), optional
  `fixed` (checked against `base` and `bounds`), and optional `space_sha256`
  (checked against the canonical digest).
- The version and weight fields must match the base policy. The v2 mismatch
  and neutral normalization bounds also require `max <= 1`.
- Each bound requires `0 <= min <= max` and `step > 0`. Grid membership is
  verified by exact rational divisibility over canonical decimal values, so
  values like `0.3` fall cleanly on a `0.1` grid without binary float rounding
  drift.

### Query suite JSON (`schema_version: 1`)

Validated by `validate_query_suite` in
[`src/inferrsi/benchmark/indexer_comparison.py`](../../src/inferrsi/benchmark/indexer_comparison.py)
(and `validate_disjoint_query_suites` in
[`src/inferrsi/benchmark/indexer_evolution.py`](../../src/inferrsi/benchmark/indexer_evolution.py)
when comparing development and held-out suites). See the small source-reviewed
fixture at
[`tests/fixtures/indexer/development.json`](../../tests/fixtures/indexer/development.json)
(8 partial-positive queries; see its
[README](../../tests/fixtures/indexer/README.md) for label scope limits). Custom
suites follow the same format:

```json
{
  "schema_version": 1,
  "label_scope": "Partial source-reviewed positives; not exhaustive relevance ground truth.",
  "cases": [
    {
      "id": "dev01",
      "split": "development",
      "query": "",
      "relevance": "cgroupv2 cpu quota",
      "filters": {},
      "limit": 5,
      "context_bytes": 262144,
      "relevant_ids": [
        "inferrsi.common.skills.cgroup_resource_controls"
      ],
      "forbidden_ids": [],
      "required_resource_suffixes": [
        "/hardware/host/cgroup-resource-controls/SKILL.md"
      ]
    }
  ]
}
```

Validation rules:

- `split` must be `development` or `heldout`.
- Provide **exactly one** nonempty question string per case: either `query` or
  `relevance` (not both, not neither).
- Allowed `filters` keys: `backend`, `repo`, `tier`, `scenario`, `kind`,
  `kinds`.
- Defaults: `limit = 5` (positive integer), `context_bytes = 262144`
  (nonnegative integer).
- `relevant_ids` must be nonempty and disjoint from `forbidden_ids`. Labels
  carrying an authority prefix (`package:`, `checkout:`, `store:`) require
  exact prefixed matching; unqualified labels match after stripping the prefix.

## Offline CPU comparison (`benchmarks indexer-compare`)

Run a deterministic CPU comparison of baseline vs candidate ranking and
byte-budgeted delivery over a pinned corpus and frozen query suite.

```bash
# Compare two registered policies
inferrsi benchmarks indexer-compare \
  --queries tests/fixtures/indexer/development.json \
  --baseline default \
  --candidate applicability \
  --allowed-split development \
  --installed-library

# Compare an unregistered candidate checked against a frozen RankingSpace and write JSON
inferrsi benchmarks indexer-compare \
  --queries tests/fixtures/indexer/development.json \
  --baseline default \
  --candidate-file my-candidate.json \
  --space-file space.json \
  --allowed-split development \
  --metric delivery_rate --metric hit_at_1 --metric mrr_at_k \
  --tolerance 0.0 \
  --installed-library \
  --output compare-report.json
```

| Flag | Required | Default | Description |
| --- | :---: | --- | --- |
| `--queries <PATH>` | Yes | — | Frozen `schema_version: 1` query suite JSON |
| `--baseline <NAME>` / `--baseline-file <PATH>` | No | `default` | Registered baseline policy or baseline policy JSON (mutually exclusive) |
| `--candidate <NAME>` / `--candidate-file <PATH>` | Yes | — | Registered candidate policy or unregistered candidate policy JSON (mutually exclusive) |
| `--space-file <PATH>` | No | — | Optional frozen `RankingSpace` JSON; candidate weights must lie inside it |
| `--context-bytes <INT>` | No | Per-case | Uniform context byte budget override applied to both arms |
| `--allowed-split <SPLIT>` | No | Any | Restrict allowed case splits; repeatable |
| `--metric <METRIC>` | No | Default 4 | Select metrics for descriptive conclusion; repeatable |
| `--tolerance <FLOAT>` | No | `0.0` | Finite nonnegative neutral band for descriptive conclusion |
| `--installed-library` / `--skill-root <DIR>` | No | Default source | Select bundled library or checkout skill root (mutually exclusive) |
| `--store <DIR>` | No | — | Open an existing knowledge store read-only |
| `--output <PATH>` | No | stdout only | Write the JSON comparison report to a **new** file path (refuses overwrite) |

Supported metrics (`INDEXER_METRICS` in
[`src/inferrsi/benchmark/indexer_comparison.py`](../../src/inferrsi/benchmark/indexer_comparison.py)):

1. `delivery_rate` *(default; open P1a primary delivery pin in `#867`)* — fraction of known positives actually delivered into context within `context_bytes` (backed by delivery receipts)
2. `hit_at_1` *(default)* — Top-1 hit rate
3. `hit_at_k` *(default)* — Top-`limit` hit rate
4. `mrr_at_k` *(default)* — Top-`limit` mean reciprocal rank
5. `complete_delivery_rate` *(optional)* — fraction passing full delivery completeness verification

Per [`#867`](https://github.com/InferMatrixLab/InferRSI/issues/867), making
delivery receipts (`delivery_rate` under the byte budget) the primary P1a
development-feedback metric is an open pin to freeze in the pilot acceptance
issue; `hit_at_1`, `hit_at_k`, and `mrr_at_k` alone do not confirm that a hit
survived context packing. Any
increase or decrease in `forbidden_ids` hits or deliveries also affects
conclusion polarity. `conclusion.kind` reports one of `improved`, `no_change`,
`regressed`, `tradeoff`, or `insufficient_evidence`. Top-level report fields
include `summary` (`baseline`, `candidate`), `delta`, `case_changes`
(`improved`, `regressed`, `tradeoff`, `unchanged`), `conclusion`, `cases` (with
per-case `delivery_difference`), and `metadata` (policy receipts, per-scope
`corpus_sha256`, `query_set_sha256`, and `knowledge_generation`).

Python API:

```python
from pathlib import Path
from inferrsi.apps.workflows.indexer_comparison import compare_indexer_policies

report = compare_indexer_policies(
    queries_path=Path("tests/fixtures/indexer/development.json"),
    baseline_name="default",
    candidate_file=Path("my-candidate.json"),
    space_file=Path("space.json"),
    allowed_splits=("development",),
    installed_library=True,
)
print(report["conclusion"]["kind"], report["delta"])
```

## Bounded evolution loop (`benchmarks indexer-evolve`)

Search for a candidate policy `H1` inside a frozen `RankingSpace` under fixed
round and budget bounds, followed by a mandatory rerun agreement check and an
optional single-use held-out gate (`accept_h1` or `retain_h0`).

### Deterministic control mode (`--mode deterministic`)

Uses deterministic coordinate search with no external LLM dependency:

```bash
inferrsi benchmarks indexer-evolve \
  --mode deterministic \
  --dev-queries tests/fixtures/indexer/development.json \
  --space-file space.json \
  --baseline default \
  --max-rounds 4 \
  --budget-units 10.0 \
  --call-reservation-units 1.0 \
  --installed-library \
  --output evo-det-run
```

### External provider mode (`--mode provider`)

Calls an OpenAI-compatible `<base_url>/chat/completions` endpoint through
Harness session accounting:

```bash
export OPENAI_API_KEY="replace-with-api-key"
MODEL_ID="replace-with-model-id"
DEV_SESSION_DIR="completed-dev-session"
HELDOUT_QUERIES="frozen-heldout.json"

inferrsi benchmarks indexer-evolve \
  --mode provider \
  --provider-base-url https://api.example.com/v1 \
  --model "$MODEL_ID" \
  --effort medium \
  --api-key-env OPENAI_API_KEY \
  --dev-queries tests/fixtures/indexer/development.json \
  --dev-session "$DEV_SESSION_DIR" \
  --heldout-queries "$HELDOUT_QUERIES" \
  --space-file space.json \
  --baseline default \
  --max-rounds 4 \
  --budget-units 10.0 \
  --call-reservation-units 1.0 \
  --evolver-context-bytes 65536 \
  --installed-library \
  --output evo-llm-run
```

Repeat `--dev-session` to ingest completed development optimization session
directories (supports both standard sessions and `service_reuse` sessions).
Harness verifies retained knowledge captures, `rounds`, `optimization_trace`,
`final`, and `timing` records before serializing them under
`--evolver-context-bytes`.

**Provider security and network rules (`make_openai_compatible_provider` in
[`src/inferrsi/apps/workflows/indexer_evolution.py`](../../src/inferrsi/apps/workflows/indexer_evolution.py)):**

- Remote endpoints **must use `https://` (TLS)**. Bearer credentials are read
  at request time from `--api-key-env` (default `OPENAI_API_KEY`) and are never
  written to prompts, receipts, or state files. A preflight check verifies the
  variable before `plan.json` is created, failing with zero writes if unset.
- Plaintext `http://` is permitted **only for loopback hosts** (`localhost`,
  `127.0.0.1`, `::1`), **disallows** `--api-key-env` / `Authorization` headers,
  and bypasses system proxies (direct-only).
- HTTP redirects (`301`, `302`, `303`, `307`, `308`) are blocked.
- `base_url` must not embed `user:pass@` credentials, query parameters, or
  `#fragments`.

### Provider proposal JSON contract

Requests use `temperature: 0.0` and `response_format: {"type": "json_object"}`.
Validated by `validate_proposal_envelope` in
[`src/inferrsi/benchmark/indexer_evolution.py`](../../src/inferrsi/benchmark/indexer_evolution.py),
`choices[0].message.content` must parse as a JSON object with **these exact
seven keys**:

```json
{
  "parent_rule_id": "default",
  "parent_config_sha256": "<64-hex-sha256-of-parent-policy>",
  "candidate_id": "cand-r1",
  "weight_overrides": {
    "applicability": 3.0,
    "tags": 4.5
  },
  "hypothesis": "Raise applicability and tags weights to promote target skills under the byte budget.",
  "cited_evidence": [
    {
      "evidence_id": "<id-from-delivered_evidence>",
      "sha256": "<64-hex-sha256-from-delivered_evidence>"
    }
  ],
  "applicability": "General lexical ranking across development queries"
}
```

- `cited_evidence` must be nonempty, and every `{evidence_id, sha256}` must
  match an entry in that round's `deliveries/round_NNN_receipt.json`
  `delivered_evidence`. Citing an item truncated into `omitted_evidence` or an
  unverified digest is rejected.
- `candidate_id` cannot reuse a registered policy name (`default`,
  `applicability`).
- `weight_overrides` must satisfy the frozen `RankingSpace` grid.

### Options and output layout

| Flag | Required | Default | Description |
| --- | :---: | --- | --- |
| `--dev-queries <PATH>` | Yes | — | Frozen development schema v1 query suite JSON |
| `--space-file <PATH>` | Yes | — | Frozen `RankingSpace` JSON |
| `--output <DIR>` | Yes | — | New output directory (refuses existing path) |
| `--dev-session <DIR>` | No | None | Completed development session directory; repeatable |
| `--heldout-queries <PATH>` | No | None | Optional frozen single-use held-out query suite JSON (must be disjoint from dev) |
| `--baseline` / `--baseline-file` | No | `default` | Baseline H0 ranking policy |
| `--mode` | No | `deterministic` | `deterministic` or `provider` |
| `--max-rounds <INT>` | No | `4` | Frozen maximum evolution rounds |
| `--budget-units <FLOAT>` | No | `10.0` | Frozen total Evolver budget units |
| `--call-reservation-units <FLOAT>` | No | `1.0` | Hard upper bound reserved per Evolver call (preserved on interruption) |
| `--evolver-context-bytes <INT>` | No | `65536` | Byte cap on serialized verified context delivered per Evolver call |
| `--dev-split` / `--heldout-split` | No | `development` / `heldout` | Split names for dev and held-out suites |
| `--allow-case-regressions` | No | Off (zero regressions) | Allow individual case regressions when aggregate selected metrics improve |
| `--context-bytes <INT>` | No | Per-case | Uniform retrieval context byte budget override |
| `--metric <METRIC>` | No | Default 4 | Metrics for descriptive comparison; repeatable |
| `--tolerance <FLOAT>` | No | `0.0` | Neutral band for descriptive comparisons |
| `--provider-base-url` / `--model` / `--effort` / `--api-key-env` | First two in `provider` mode | `api_key_env`: `OPENAI_API_KEY` (`https://` only) | External LLM provider settings |
| `--installed-library` / `--skill-root` / `--store` | No | Default source | Knowledge corpus source |

```text
<output-dir>/
├── plan.json                      # Frozen plan plus query-suite, corpus, and space digests
├── state.json                     # Controller state machine, budget ledger, and round records
├── deliveries/
│   └── round_001_receipt.json     # Per-round delivery-boundary receipt (delivered vs omitted)
├── frozen_candidate.json          # Selected dev candidate H1 after mandatory rerun check
├── candidate_policy.json          # Candidate H1 JSON ready for --candidate-ranking-policy-file
├── holdout_claim.json             # Single-use held-out claim lock
├── holdout_result.json            # Held-out evaluation output and gate verdict
├── selected_policy.json           # Final selected policy (accept_h1 -> H1; retain_h0 -> H0)
└── report.json                    # Top-level indexer_evolution_report (pass to --evolution-report)
```

Built-in controls:

- **Dev / held-out disjointness** is checked before writing `plan.json`,
  normalizing default `kinds=("case","record","skill")`, `SCENARIO_ALIASES`,
  and installed skill aliases.
- **Suite and corpus digests** are pinned before search and re-verified on
  every round and during held-out evaluation.
- **Mandatory rerun agreement** re-evaluates the winning development candidate
  (`check_rerun_agreement`).
- **Single-use held-out gate** writes `holdout_claim.json` before evaluating,
  returning `accept_h1` only when `conclusion.kind == "improved"` and (by
  default) zero per-case regressions occur; otherwise it returns `retain_h0`.
  Post-claim evaluation errors durably record `holdout_evaluation_error` and
  retain `H0`.

## Single-session candidate trial (`--ranking-policy-file`)

Freeze any unregistered candidate policy JSON into a managed session without
modifying `MANAGED_RANKING_POLICIES` (for example `my-candidate.json`,
`evo-llm-run/candidate_policy.json`, or `evo-llm-run/selected_policy.json`
**only after verifying `holdout_decision["decision"] == "accept_h1"`**, since
`retain_h0` writes `H0` into `selected_policy.json`). Does not consume a
held-out claim and does not establish a task or service `PASS`. See
[rule slots](rule-slots.md) for ordinary vs `service_reuse` freezing shapes:

```bash
TARGET_REPO="path/to/target-repo"
TARGET_INCLUDE="path/to/target_module.py"
PROTOCOL_JSON="protocol.json"
INSTRUCTIONS_MD="instructions.md"
CANDIDATE_POLICY="accepted-h1-policy.json"

# Project optimization session (requires --repo, --include, --protocol, --instructions)
inferrsi session start project \
  --repo "$TARGET_REPO" \
  --include "$TARGET_INCLUDE" \
  --protocol "$PROTOCOL_JSON" \
  --instructions "$INSTRUCTIONS_MD" \
  --session ./my-session \
  --rounds 4 \
  --max-minutes 30 \
  --evaluation-timeout-seconds 300 \
  --knowledge on \
  --ranking-policy-file "$CANDIDATE_POLICY"

# Inspect / resume the existing session: resolves the frozen candidate by value
# from plan.json (ranking_policy_source: "configuration") with no registry lookup
inferrsi session status --session ./my-session

# Packaged benchmark task session
inferrsi session start benchmark qwen21-denoise-npu \
  --session ./my-bench-session \
  --condition candidate-h1 \
  --rounds 8 \
  --max-minutes 60 \
  --evaluation-timeout-seconds 1200 \
  --evaluation-args "--pairs 2 --samples 3 --warmups 1" \
  --knowledge on \
  --ranking-policy-file "$CANDIDATE_POLICY"
```

## Paired end-to-end comparison (`benchmarks compare --focus indexer`)

Use `--focus indexer` to compare a frozen candidate policy (`candidate`, H1)
against a baseline policy (`baseline`, H0) across complete Agent optimization
sessions. Both arms keep the full Knowledge corpus enabled and vary only the
frozen ranking policy. See
[benchmark comparison](../benchmarks/benchmark-comparison.md) for the full
native host handoff protocol.

**Check the held-out gate before treating `selected_policy.json` as H1:**
- **`accept_h1` (`report["holdout_decision"]["decision"] == "accept_h1"`):**
  `selected_policy.json` holds the accepted candidate `H1`; proceed with the
  paired `H1` vs `H0` comparison below.
- **`retain_h0` (`report["holdout_decision"]["decision"] == "retain_h0"`):**
  `selected_policy.json` holds **`H0`**, not `H1`. **Stop at `H0`** — do not
  present `selected_policy.json` as an `H1` arm (and note that passing a file
  whose `id` reuses a registered name such as `default` to
  `--candidate-ranking-policy-file` is rejected by `_verify_registered_identity`).
  If you intentionally run an `H0`-vs-`H0` sanity diagnostic, label it
  explicitly as an **A/A diagnostic** (passing `--candidate-ranking-policy <h0>`
  for a registered baseline) rather than an `H0`/`H1` comparison.
- **No `--heldout-queries` supplied:** `selected_policy.json` is not written;
  `candidate_policy.json` holds the development-selected candidate `H1` (note
  that `--evolution-report` still checks `selected_rule` equality against the
  supplied candidate policy).

**Packaged task and profile requirements:** every selected task must declare
`knowledge_delivery` in its `task.json` (`qwen21-denoise-npu` declares it;
`moe-forward-npu` and `qwen3-tts-npu` do not and are refused at `prepare` with
zero writes). The `--config <bench-profile.json>` profile (or
`--environment-id` CLI flag / `.inferrsi/benchmarks.json`) must set a nonempty
`environment_id`; otherwise `prepare` returns `configuration_required` without
creating an experiment directory.

```bash
BENCH_PROFILE="bench-profile.json"
COMPARE_OUTPUT="indexer-compare-e2e"
# Replace the per-trial placeholders below with actual values returned by
# status/dispatch and your native host tool at each manual handoff step.
TRIAL_ID="replace-with-trial-id"
HOST_NAME="replace-with-host-name"
SESSION_ID="replace-with-unique-session-id"
HOST_RECEIPT="host-receipt.json"
HOST_OBSERVATION="host-observation.json"

# 0-1. Gate prepare AND all downstream handoff commands on BOTH accept_h1 AND
#      successful creation of a new experiment directory. On retain_h0 (or null),
#      zero commands run. On a rerun where $COMPARE_OUTPUT already exists,
#      prepare exits nonzero and status/dispatch/bind/record/collect/report do
#      not touch the previous experiment.
if python3 -c '
import json, sys
r = json.load(open("evo-llm-run/report.json"))
d = (r.get("holdout_decision") or {}).get("decision")
if d != "accept_h1":
    sys.exit(f"Stop at H0 (holdout_decision={d!r}); do not run selected_policy.json as H1.")
' && inferrsi benchmarks compare \
  --focus indexer \
  --action prepare \
  --config "$BENCH_PROFILE" \
  --task qwen21-denoise-npu \
  --baseline-ranking-policy default \
  --candidate-ranking-policy-file evo-llm-run/selected_policy.json \
  --evolution-report evo-llm-run/report.json \
  --output "$COMPARE_OUTPUT"; then
  # 2. Drive each trial via native host handoff (each step runs only if the
  #    previous step succeeds; fill TRIAL_ID, SESSION_ID, and receipts from the
  #    real host output between manual steps).
  inferrsi benchmarks compare --action status --output "$COMPARE_OUTPUT" &&
  inferrsi benchmarks compare --action dispatch --output "$COMPARE_OUTPUT" --trial "$TRIAL_ID" &&
  inferrsi benchmarks compare --action bind --output "$COMPARE_OUTPUT" --trial "$TRIAL_ID" \
    --host "$HOST_NAME" --session-id "$SESSION_ID" --receipt "$HOST_RECEIPT" &&
  inferrsi benchmarks compare --action record --output "$COMPARE_OUTPUT" --trial "$TRIAL_ID" \
    --observation "$HOST_OBSERVATION" &&
  inferrsi benchmarks compare --action collect --output "$COMPARE_OUTPUT" --trial "$TRIAL_ID" &&
  # 3. Render JSON / Markdown / offline HTML report ("Indexer ranking comparison")
  inferrsi benchmarks compare --action report --output "$COMPARE_OUTPUT"
fi

# Optional explicit retry ONLY after collecting an unsuccessful/incomplete attempt
# (never valid on a collected eligible completed result):
# inferrsi benchmarks compare --action retry --output "$COMPARE_OUTPUT" --trial "$TRIAL_ID"
```

Key `--focus indexer` flags and checks:

- `--baseline-ranking-policy <NAME>` / `--baseline-ranking-policy-file <PATH>`
  (mutually exclusive; default `default`).
- `--candidate-ranking-policy <NAME>` / `--candidate-ranking-policy-file <PATH>`
  (mutually exclusive; one is required).
- `--evolution-report <PATH>` (optional): validated before creating `--output`
  by `_validate_evolution_overhead` in
  [`src/inferrsi/apps/workflows/benchmark_compare.py`](../../src/inferrsi/apps/workflows/benchmark_compare.py)
  for `kind == "indexer_evolution_report"`, `schema_version == 1`, exact
  `h0_receipt` match with the baseline policy, exact `selected_rule` match with
  the candidate policy, and whitelisted finite budget fields
  (`evolver_calls_submitted`, `spent_units`, `reserved_units`,
  `usage_tokens_known`, `total_input_tokens`, `total_output_tokens`). Search
  overhead is displayed separately from execution-arm token usage.
- Passing any of these flags under `--focus knowledge` is rejected.
- Per-workspace `ranking_policy.json` copies are verified as regular,
  non-symlink files matching the frozen digest across `status`, `load`, and
  `retry`.
- Pairs missing verified Find/Read delivery receipts yield
  `insufficient_evidence`.

## Exact replay of retained `Find` rankings (`ranking_replay`)

[`ranking_replay.py`](../../src/inferrsi/knowledge/atomic/ranking_replay.py) keeps two
checks distinct:

- **Archival verification (`verify_capture`)** proves retained delivered bytes
  are intact and still passes when an undelivered corpus entry changes.
- **Exact replay (`verify_replay`)** reproduces the returned, delivered, and
  omitted order under the identical query, backend filter, limit, byte budget,
  frozen rule receipt (including `config_sha256`), `scoring_version`, and
  `corpus_sha256`.

```python
from inferrsi.knowledge.atomic.knowledge_find import find, load_corpus
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY
from inferrsi.knowledge.atomic.ranking_replay import (
    delivery_difference,
    replay_binding,
    verify_replay,
)

corpus = load_corpus(skill_root, include_package=False)
policy = DEFAULT_RANKING_POLICY
binding = replay_binding(
    query="cgroupv2 cpu quota",
    limit=5,
    ranking_policy=policy.receipt(),
    corpus=corpus,
    backend=None,
    context_bytes=None,  # Pass an integer byte budget for delivery replay
)
result = find(
    binding["query"],
    corpus,
    limit=binding["limit"],
    pin_material=True,
    ranking_policy=policy,
)
retained = {"items": result["items"]}

# Pass pack=... whenever context_bytes or delivered/omitted refs are bound
check = verify_replay(binding, retained, corpus)
diff = delivery_difference(retained, check["replayed"])
print(check["state"], check["mismatches"], diff)
```

`verify_replay` states:

| `state` | Meaning |
| --- | --- |
| `reproduced` | Scoring version and corpus match, and every checked rank, delivery, and omission is identical |
| `differs` | Scoring version and corpus match, but ranked/delivered/omitted entries differ (`mismatches`) |
| `corpus_changed` | Current `corpus_sha256` differs from `binding` (unreadable hits are surfaced in `replayed["unreadable"]`) |
| `scoring_changed` | Runtime no longer supports the scoring version in the verified binding |

## End-to-end quickstart

```bash
HELDOUT_QUERIES="frozen-heldout.json"
BENCH_PROFILE="bench-profile.json"

# 1. Baseline CPU retrieval check (read-only; no held-out claim; not a task/service PASS)
inferrsi benchmarks indexer-compare \
  --queries tests/fixtures/indexer/development.json \
  --baseline default \
  --candidate applicability \
  --allowed-split development \
  --installed-library

# 2. Bounded CPU evolution (consumes the single-use held-out claim when --heldout-queries is set;
#    replace --mode deterministic with --mode provider for an LLM; not a task/service PASS)
inferrsi benchmarks indexer-evolve \
  --mode deterministic \
  --dev-queries tests/fixtures/indexer/development.json \
  --heldout-queries "$HELDOUT_QUERIES" \
  --space-file space.json \
  --baseline default \
  --max-rounds 4 \
  --installed-library \
  --output evo-run &&
# 3. Inspect gate decision and proceed to H1 vs H0 compare ONLY when step 2 succeeded
#    and decision is accept_h1 (on retain_h0, selected_policy.json holds H0: stop at H0;
#    label any H0/H0 check as A/A)
python3 -c '
import json, sys
r = json.load(open("evo-run/report.json"))
decision = (r.get("holdout_decision") or {}).get("decision")
print(r["status"], r["stop_reason"], decision)
if decision != "accept_h1":
    sys.exit(1)
' && inferrsi benchmarks compare \
  --focus indexer \
  --action prepare \
  --config "$BENCH_PROFILE" \
  --task qwen21-denoise-npu \
  --baseline-ranking-policy default \
  --candidate-ranking-policy-file evo-run/selected_policy.json \
  --evolution-report evo-run/report.json \
  --output e2e-compare
```

## Troubleshooting

| Error or symptom | Cause | Resolution |
| --- | --- | --- |
| `Candidate ranking policy cannot reuse a registered policy id` | Candidate policy file uses `default` or `applicability` | Use an unregistered `id` (for example `cand-v1`) |
| `Ranking configuration must list every weight field` | Incomplete or unexpected weight set | Supply six fields for v1. For v2 add the three required mismatch weights and either both [optional controls](#optional-v2-controls-for-explicit-conflicts) or neither. |
| `Ranking weight for <f> must lie on [low, high] in steps of step` | Weight falls outside bounds or off the rational grid | Align the value to `min + k * step` from `space.json` |
| `supply one Find question (either query or relevance)` | Both `query` and `relevance` are nonempty | Populate one and leave the other empty (`""`) |
| Disjoint query-suite error | Overlap between `--dev-queries` and `--heldout-queries` after normalizing default `kinds` and aliases | Ensure the two suites are strictly disjoint |
| `Remote provider base_url must use https://` | Remote endpoint uses plaintext `http://` | Use `https://`; plaintext `http://` is loopback-only |
| `Plaintext loopback http:// endpoints cannot send Bearer credentials` | `--api-key-env` supplied with a loopback `http://` URL | Omit `--api-key-env` or switch to `https://` |
| `Missing required environment variable for Evolver API` | Env var named by `--api-key-env` (default `OPENAI_API_KEY`) is unset | Export the variable before running |
| `Cited evidence ... was omitted at the delivery boundary` | Proposal cites an evidence ID truncated out of context | Cite only `{evidence_id, sha256}` entries from `delivered_evidence` or increase `--evolver-context-bytes` |
| `--focus indexer requires task manifest knowledge_delivery target` | Selected task lacks `knowledge_delivery` (such as `moe-forward-npu`) | Pass `--task qwen21-denoise-npu` or declare `knowledge_delivery` in the task manifest |
| `--evolution-report selected_rule` / `h0_receipt` mismatch | Report receipts disagree with baseline or candidate policy | Pair `selected_policy.json` and `report.json` from the same evolution run |
| Output path already exists | Target file or directory for `--output` already exists | Choose a new path; resume existing comparisons with `--action status` |

## Related references

- [Operation guide](operations.md)
- [Benchmark comparison workflow](../benchmarks/benchmark-comparison.md)
- [Harness rule slots](rule-slots.md)
- [`src/inferrsi/knowledge/atomic/ranking_policy.py`](../../src/inferrsi/knowledge/atomic/ranking_policy.py)
- [`src/inferrsi/knowledge/atomic/ranking_replay.py`](../../src/inferrsi/knowledge/atomic/ranking_replay.py)
- [`src/inferrsi/benchmark/indexer_comparison.py`](../../src/inferrsi/benchmark/indexer_comparison.py) and [`src/inferrsi/apps/workflows/indexer_comparison.py`](../../src/inferrsi/apps/workflows/indexer_comparison.py)
- [`src/inferrsi/benchmark/indexer_evolution.py`](../../src/inferrsi/benchmark/indexer_evolution.py), [`src/inferrsi/harness/manager/search/indexer_evolution.py`](../../src/inferrsi/harness/manager/search/indexer_evolution.py), and [`src/inferrsi/apps/workflows/indexer_evolution.py`](../../src/inferrsi/apps/workflows/indexer_evolution.py)
- [`src/inferrsi/apps/workflows/benchmark_compare.py`](../../src/inferrsi/apps/workflows/benchmark_compare.py) and [`src/inferrsi/apps/views/comparison_report.py`](../../src/inferrsi/apps/views/comparison_report.py)
