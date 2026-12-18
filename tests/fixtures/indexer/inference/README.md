# Indexer ranking on public inference issues

This CPU experiment measures where Harness Find puts a known diagnostic lead.
From an editable checkout with the development dependencies installed, run

```bash
python -m tools.experiments.indexer_replay
```

Add `--json` to get the ordered results, source links and score contributions for
each question. No model, GPU, repository access token or external search is needed.
The command uses the checkout's installed library. If it has changed, use the
revision of this PR that produced the report in a separate editable checkout.
The reference library and default policy come from
[69613ae0](https://github.com/InferMatrixLab/InferRSI/commit/69613ae0aa67edbc059a5b8602d330860c00e27c).
The manifest pins the input files, document revisions, corpus digests and policy.
The runner checks those inputs locally and never fetches the reference commit.

To verify the reference scores and per-query ranks across all 36 questions, run

```bash
python -m pytest --runxfail tests/benchmark/test_indexer_replay.py
```

If the library or default policy changes, this strict check fails. A normal
pytest run reports the replay as XFAIL only after verifying that the runner
rejected the specific input mismatch. Unexpected failures still fail the test.

Use [the separate issue-title set](expanded/README.md) with `--expanded` to replay
463 additional queries. Only 130 have shared diagnostic leads. Scores stay
separate because the sampling and labeling procedures differ.

## What is measured

Each request uses the English symptom description and the reported backend.
Of 94 local entries, 74 are available on CUDA and 79 on Ascend, including common
documents. The JSON report lists the eligible IDs per backend in `scopes` and
their revisions in `manifest.revisions`. Hardware, modality and issue links in
the fixture add no hidden filters or keywords.

The scored list is the first five items in the order returned by `prepare_find`
before packing. An unreadable item occupies a slot and earns no credit. A readable
hit must match the frozen material reference, revision and local source arguments.
An audit reference alone cannot earn a hit. A second call with explanations and a
larger limit must reproduce the first five slots, including ties. Its extra results
only locate missed positives. Context delivery and downstream task success are
outside this experiment.

A question contributes to the denominator if both reviewers selected at least one
**same eligible document**. Only its first readable match counts. A match at rank
2 earns Hit@5 and reciprocal rank 0.5, but no Hit@1. A first match at rank 6 earns
zero on all three metrics. Unreadable positives stay in the denominator. A group
with no eligible labels has no MRR. Counts, denominators and miss reasons are
available even when a group has no score.

## Two versions of the labels

The [original pilot](https://github.com/InferMatrixLab/InferRSI/issues/1459)
uses the 24 descriptions in [cases.json](cases.json). Codex and Claude Fable
judged the catalog entries before retrieval. [votes.json](votes.json) stores
one character per document in ascending order of the 94 IDs in
[manifest.json](manifest.json). P is a positive, X is inapplicable, N is neutral
and U is uncertain. Disagreement becomes U. The offline test reconstructs the
original label file and checks its published digest.

The separate [reviewed sample](review.json) keeps those queries and adds 12
manually selected issues with merged PRs. C and A cover CUDA and Ascend text
inference. I and V cover CUDA image and video generation. Each group grows from
six to nine queries. The two reviewers considered upstream evidence and relevant
passages. A D vote identifies a specific matching mechanism and action. R identifies
an actionable diagnostic lead. Other documents are omitted from that ballot.
The reviewed score accepts a D or R from both reviewers for the same document.
The direct subset requires two D votes and upstream support.

The evidence field distinguishes a reporter observation (`report`), an associated
merge (`merged`), both, partial evidence and no confirmed outcome (`open`).
A merge can concern a test or dependency. It does not prove the reported setup
recovered. These are public development examples with partial judgments.
The second review had access to follow-up evidence and the original pilot was
already known. This sample is unsuitable as a blind test of generalization.

## Reading the misses

In the reference run, the pilot has 8 scorable queries out of 24. The reviewed
version has 16 out of 36. The other 20 comprise 16 disputed queries, two possible
coverage gaps and two with insufficient evidence. Only C7 and A8 have a shared
direct match. Both versions use the same ranks for shared queries.

| Sample | Hit@1 | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| Pilot | 2/8 | 5/8 | 0.400 |
| Reviewed | 4/16 | 12/16 | 0.442 |
| Direct subset | 0/2 | 1/2 | 0.250 |

For each reviewed top-five miss, inspect `results.<id>.top` for the leading
documents, scores and matched terms, then `diagnostic` for later positives.

| Query | First readable match | Leading terms on the first result |
| --- | --- | --- |
| I2, tiled VAE streaks | 6, video-diffusion-optimization | qwen, image, turbo |
| C7, host buffer reuse | 13, host-memory-management | vllm, qwen3, cuda |
| A6, weight loading OOM | 15, torchnpu-device-memory-lifecycle | loading, npu, device |
| I7, startup timeout | 42, weight-loading-optimization | omni, h3, vllm |

A6 illustrates label sensitivity. One reviewer also accepted the model adaptation
guide at rank 4. The shared label rule does not count it. V2 lost its old positive
after [the dependency fix](https://github.com/vllm-project/vllm-omni/pull/3030).
V3 now accepts the VAE and offload diagnostic guides. I2, V1 and V4 gained shared
diagnostic leads. Differences between the two rows reflect these label changes
and the extra questions, with no change to the retrieval algorithm.
