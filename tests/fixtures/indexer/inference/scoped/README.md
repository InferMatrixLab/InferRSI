# Scoped inference queries for the opt-in v2 experiment

[Study protocol](https://github.com/InferMatrixLab/InferRSI/issues/932#issuecomment-8089926515)
and [candidate freeze](https://github.com/InferMatrixLab/InferRSI/issues/932#issuecomment-8090650608)
preceded the one-shot comparison. **Both splits are public and spent.** Use a fresh
sample for any further evaluation. This study did not open the original repository
holdout or change the runtime default.

**Sampling correction.** One of the 96 held-out cases shares a public source
with the pilot. See the [source audit](#source-audit) for both comparisons.

## Question and decision

On the post-Phase-A inventory, does v2 reduce the number of queries returning
a forbidden item without reducing positive retrieval or delivery?

**No. The frozen candidate regressed.** The minimum bar was strictly fewer
forbidden-hit cases across all queries and on the paired subset, no increase
in forbidden deliveries on either population, and no loss in paired Hit@1,
Hit@5, MRR@5, delivered or completely delivered cases. Forbidden hits and
actual deliveries rose from 2 to 3 overall and from 0 to 1 on paired queries.
Exact MRR@5 fell from 2117/4680 to 419/936. This result cannot support
promotion or closure.

## Sampling and labels

One isolated Codex agent screened 918 public incident reports in recency
order, checking an incomplete development-source list and repeated questions.
It rewrote 120 runtime symptoms in English. These are proxies for real inference
sessions. We have no private transcripts, human gold labels, or hardware results.
The quota sample favors explicit platform information. It cannot estimate a
population-wide error rate.

Each stratum has 30 cases. In ascending order of SHA-256 of the UTF-8 string
`rsi932-independent-20261226-v1|` followed by the case ID, the first six went
to development and the other 24 to the held-out split. Two other isolated Codex
agents independently reviewed the unranked eligible documents before seeing
any rankings. They could select multiple diagnostic leads. A forbidden item
needs a materially conflicting prerequisite without a transferable lead.
Unlabeled items are unknown. We intersect positive and forbidden labels
separately. Cases without a shared positive still count in all-query forbidden
rates. The annotators used the same model family. These labels need independent
review.

Positive sets matched exactly on 14/24 development and 48/96 held-out cases.
Forbidden sets matched on 22/24 and 87/96, with only 1 and 5 shared nonempty
sets respectively. Both sets matched on 13/24 and 44/96. No document was
positive for one annotator and forbidden for the other. The held-out sensitivity
checks also regressed. Scoring against each annotator separately gives 3 → 4
and 4 → 6 forbidden hits overall, 1 → 2 and 1 → 3 paired, and 55 → 54 of
78 and 58 → 56 of 82 paired hits at five.

## Comparison

The two arms used identical checkout content (70 eligible CUDA and 67 Ascend
entries, 86 distinct), an explicit effective backend, no session defaults or
external stores, K = 5 and 262,144 bytes per query. We compared the default
v1 against the attached v2 receipt. Only development and previously published
cases informed selection. The grid varied repo mismatch weights over 0.25,
0.5, 0.75 and 1 with scenario and backend weights at 1. All six field weights
retain their v1 values. The protocol fixed the candidate before held-out access.

Changes show v1 → v2. Single values are unchanged. F counts queries with a forbidden hit, first for all
queries, then the paired subset with a shared positive. Positive metrics use
the paired denominator. MRR@5 counts a miss as zero. A delivered positive
requires a complete, readable, revision-matched entrypoint for the complete
delivery metric. No extra resource suffix was required.

| Split | All / paired | F all | F paired | Hit@1 | Hit@5 | MRR@5 | Misses | Delivered / complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 24 / 20 | 0 | 0 | 5 | 13 | 0.3850 → 0.3933 | 7 | 13 / 13 |
| Held out | 96 / 78 | 2 → 3 | 0 → 1 | 24 | 54 | 0.4524 → 0.4476 | 24 | 54 / 54 |
| CUDA text | 24 / 13 | 2 | 0 | 2 → 3 | 9 | 0.3487 → 0.3936 | 4 | 9 / 9 |
| Ascend text | 24 / 22 | 0 | 0 | 12 → 11 | 17 | 0.6129 → 0.5902 | 5 | 17 / 17 |
| CUDA image | 24 / 20 | 0 → 1 | 0 → 1 | 4 → 3 | 9 | 0.2950 → 0.2408 | 11 | 9 / 9 |
| CUDA video | 24 / 23 | 0 | 0 | 6 → 7 | 19 | 0.4942 → 0.5217 | 4 | 19 / 19 |

For each arm all 480 held-out and 120 development entrypoints were verified
and delivered. All forbidden hits reached the reader. Extra resources omitted
were 1,449 → 1,076 held out and 373 → 275 in development. Seven held-out
first-positive ranks improved, six worsened and 65 stayed unchanged. Ascend
text and CUDA image lost Hit@1 and MRR@5. CUDA image also gained a forbidden
hit. On development, Ascend text lost one top-five hit and CUDA text lost MRR.
No change here measures task completion or performance on a device.

## Source audit

The original exclusions missed the 12 additional cases in [review.json](../review.json).
Comparing the 360 sampled queries with 507 public inputs (8 development, 24
pilot, 12 additional and 463 expanded) found no repeated text after NFKC
normalization, case folding and removal of non-alphanumeric characters.
Matching repository and issue number across the 499 public reports and 463
linked pull requests found three shared sources, all in the held-out splits.
The two studies themselves share no source.

- V9 and `i2fcde8ff7f9d` use [Omni #11013](https://github.com/vllm-project/vllm-omni/issues/11013).
- I8 and `i60085e45f39a` use [Omni #10238](https://github.com/vllm-project/vllm-omni/issues/10238).
- I9 and `ie01bc784df26` use [Omni #9707](https://github.com/vllm-project/vllm-omni/issues/9707).

Each shared case has an agreed positive, no agreed forbidden item and the
same top five in both arms. The table recounts saved observations after
excluding these sources. Arrows go from v1 to the respective candidate.
Forbidden counts apply equally to hits and deliveries. Hit and MRR columns
use only the paired rows.

| Study | All / paired | Forbidden (all) | Forbidden (paired) | Hit@1 | Hit@5 | MRR@5 |
| --- | --- | --- | --- | --- | --- | --- |
| Scoped | 95 / 77 | 2 → 3 | 0 → 1 | 24 → 24 | 53 → 53 | 0.4517 → 0.4470 |
| [Explicit](../explicit/README.md) | 238 / 205 | 3 → 3 | 2 → 2 | 74 → 73 | 156 → 156 | 0.5138 → 0.5108 |

Both comparisons still regress. This post-hoc check cannot restore
independence from development. The original results and frozen inputs
remain unchanged. No queries were reranked.

## Audit without reranking

The fixture test joins both blind reviews, checks split membership and input
digests, maps checkout IDs to the actual delivered material references, and
passes recorded observations to the repository's paired scorer.

```bash
python -m pytest -q tests/benchmark/test_indexer_scope_fixture.py
```

- `audit.jsonl` retains source URLs, source fingerprints, both votes, and
  ordered observations for all 120 cases. A fingerprint hashes the original
  UTF-8 title, LF and opening body at collection time. Public issues may change.
  Missing `delivered` means all ranked items were sent in that order. Missing
  `complete` means all sent entrypoints passed verification. `resource_omissions`
  counts extra resources excluded by the byte limit.
- `development.json` and `released.json` contain only paired cases in native
  suite format. The latter retains its historical split name `heldout` for
  auditing. Queries with no agreed positive are in `audit.jsonl` under
  `unscored_query`.
- `manifest.json` records the locks, file digests (LF), policy and inventory
  digests, and per-backend eligibility. Aliases are scoped to this inventory.
  Cases keep their qualified checkout IDs. Skill bundles use package IDs.

To exercise the live CLI on development only, install this revision in an
editable checkout. The result depends on the exact installed library.

```bash
D=tests/fixtures/indexer/inference/scoped
python -m inferrsi benchmarks indexer-compare \
  --queries "$D/development.json" --allowed-split development \
  --baseline default --candidate-file "$D/candidate.json" --installed-library \
  --output development-result.json
```

The CLI covers paired queries only. Its built-in conclusion does not
enforce this study's additional requirement to reduce forbidden hits
strictly in both populations.
