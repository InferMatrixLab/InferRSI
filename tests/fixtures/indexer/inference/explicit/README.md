# Explicit device and workload conflicts in inference retrieval

**Regressed.** Forbidden hits did not decrease. Paired Hit@1 and MRR@5 fell.
The [first comparison](../scoped/README.md) regressed. This narrower sample
does not replace it. Both are released and spent. Keep the repository's
original holdout sealed.

**Sampling correction.** Two of the 240 cases share public sources with
the additional pilot cases I8 and I9. The [source audit](../scoped/README.md#source-audit)
recounts both comparisons from saved observations. Excluding these two cases
leaves forbidden hits and deliveries at 3 → 3 of 238 and paired Hit@1 at
74 → 73 of 205. The original comparisons remain spent.

## What was fixed before retrieval?

The [pre-ranking lock](https://github.com/InferMatrixLab/InferRSI/issues/932#issuecomment-8091987341)
binds one opt-in candidate to the inventory, sources, two sets of blind
judgments and scoring program. There was no development split, grid or
selection on this sample. Compare default v1 to the attached receipt using
the same field weights. The four conflict weights are 1. The neutral
normalization weight is 0. Only penalized documents receive applicability
length normalization. See the [version contract](../../../../../docs/guides/indexer-evolution.md).
The runtime still defaults to v1.

The scorer at `0534b98d` used 86 distinct entries from the same post-Phase-A
corpus as the first comparison, 70 eligible on CUDA and 67 on Ascend.
Both arms have an explicit backend, no implicit session or external
sources, five results and 262,144 bytes per query. The study tests
retrieval and context delivery. It does not test hardware or task success.

Require strictly fewer forbidden-hit cases among all queries and among
queries with a shared positive, with no increase in actual forbidden
deliveries on either denominator. On shared positives, require no loss in
Hit@1, Hit@5, exact MRR@5, positive delivery or complete positive delivery.
Missing support gives no evidence of a gain. Report individual strata
and both label sets even when the aggregate looks favorable.

## Where did the cases and judgments come from?

A separate Codex sampler screened 2,048 distinct public sources. It excluded
reports screened earlier and checked an incomplete list of prior fingerprints.
Each of four strata contributed 60 cases. Public runtime incidents from
2024-01-01 through 2026-12-25 were paraphrased in English with a device,
framework, operation and symptom. These are proxies for real sessions.
There are no private transcripts, human labels or new device measurements.
Quota sampling, search order, English terminology and uneven project
coverage limit generalization. Reposts in different words may remain.

Two isolated Codex annotators used their existing rubrics on the unranked
inventory before results were available. They could select multiple
diagnostic leads. A forbidden item requires a conflicting prerequisite
without a transferable lead. Unlabeled entries are unknown. Intersect
positive and forbidden sets separately, without adjudicating differences.
The two agents share a model family and can share errors.

Positive sets matched exactly on 88/240 cases, forbidden sets on
218/240 and both on 85/240. Counts include empty sets. There were
33 cases without a shared positive, 7 with a shared forbidden entry
and 6 with both. In 3 cases a document was positive for one
annotator and forbidden for the other. Both separate verdicts were regressions. The second annotator saw fewer forbidden hits but lost first-place hits and reciprocal rank.

## What changed?

Values show v1 → v2. A single number means no change. F counts queries with
at least one forbidden hit. Sent F counts queries that received one.
All queries count for F all. The other denominator requires a positive
for the indicated judgment set. A miss contributes zero to MRR@5. A
complete delivery requires a verified, revision-matched entrypoint.
No additional resource suffix was required.

| Sample | All / paired | F all | F paired | Sent F all / paired | Hit@1 | Hit@5 | MRR@5 | Misses | Delivered / complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 240 / 207 | 3 | 2 | 3 / 2 | 74 → 73 | 157 | 0.5113 → 0.5083 | 50 | 157 / 157 |
| CUDA text | 60 / 37 | 1 | 0 | 1 / 0 | 17 → 15 | 26 | 0.5230 → 0.4847 | 11 | 26 / 26 |
| Ascend text | 60 / 57 | 1 | 1 | 1 / 1 | 24 | 38 | 0.5146 | 19 | 38 / 38 |
| CUDA image | 60 / 55 | 1 | 1 | 1 / 1 | 24 → 25 | 46 | 0.5945 → 0.6052 | 9 | 46 / 46 |
| CUDA video | 60 / 58 | 0 | 0 | 0 / 0 | 9 | 47 | 0.4216 → 0.4253 | 11 | 47 / 47 |
| Rater 1 | 240 / 214 | 6 | 6 | 6 / 6 | 87 → 86 | 177 → 176 | 0.5724 → 0.5686 | 37 → 38 | 177 / 177 → 176 / 176 |
| Rater 2 | 240 / 214 | 10 → 7 | 9 → 6 | 10 / 9 → 7 / 6 | 78 → 77 | 163 | 0.5158 → 0.5129 | 51 | 163 / 163 |

Exact shared MRR@5 was 635/1242 → 6313/12420. In better / worse / tied order,
forbidden-hit transitions were 0 / 0 / 240 and paired
first-positive rank transitions were 8 / 4 / 195.
The order or membership of 69/240 top-five lists changed.

| Stratum | Changed lists | Shared positives | Shared forbidden | Both nonempty | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| CUDA text | 16 / 60 | 37 | 1 | 0 | regression (paired.hit1, paired.mrr5) |
| Ascend text | 0 / 60 | 57 | 1 | 1 | inconclusive |
| CUDA image | 36 / 60 | 55 | 4 | 4 | inconclusive |
| CUDA video | 17 / 60 | 58 | 1 | 1 | inconclusive |

Returned entries were 1200 → 1200, delivered contexts 1200 → 1200,
missing entrypoints 0 → 0 and omitted optional resources
3241 → 3512. All 1,200 entrypoints in each arm were verified. CUDA text regressed. No Ascend order changed. Neither visual stratum reduced forbidden hits. Only seven cases had a shared forbidden item.

### Where did the loss occur?

All three queries that returned a shared forbidden entry kept their entire
top five in order, including that entry at ranks 5, 1 and 2. The two largest
losses were CUDA text cases `iab4a376acb21` and `i16c91204c044`. Both named
the same GPU and engine. Both lost `reason-moe-kernels` from first place
and their next shared positive ranked fourth. Its declared architectures
exclude the queried family, but both annotators marked the diagnostic
lead relevant. A scope mismatch can coexist with transferable guidance.
These two changes cost 3/2 in summed reciprocal rank, more than the net
loss of 37/60. This is a post-hoc observation from the saved lists, not
a new ablation or a claim of independent hardware failures.

## Audit from saved observations

```bash
python -m pytest -q tests/benchmark/test_indexer_scope_fixture.py
```

The offline test checks the two samples for overlap, verifies file
digests, maps qualified IDs to material references, intersects the two
judgments and checks saved ranks and deliveries with the paired scorer.
It does not execute retrieval.

- `audit.jsonl` includes all 240 source URLs, fingerprints, votes and ordered
  observations. Each fingerprint binds the UTF-8 title, LF and opening
  body at collection time. Public issues can change. Missing `delivered`
  means every ranked entry was delivered in order. Missing `complete`
  means every delivered entrypoint passed verification.
- `released.json` contains 207 paired cases in native suite format. The
  historical split name `heldout` identifies the original role only.
  Cases with no agreed positive have `unscored_query` in the audit.
- `manifest.json` binds the input and output digests, policies, corpus and
  backend-specific aliases. `candidate.json` is the immutable v2 receipt.
  Use a fresh, independently judged sample for any future evaluation.
