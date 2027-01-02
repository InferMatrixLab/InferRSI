# DeepSeek-V4.1-Flash adaptation on eight Ascend 950DT devices

[Issue #1655](https://github.com/InferMatrixLab/InferRSI/issues/1655) tracks this
retrospective covering October 31 to November 26, 2026. The campaign verdict is
**INCONCLUSIVE**. There was no common pre-experiment freeze, complete runtime
identity or joint acceptance run. The recorded results below answer different
questions.

## Archive decision

The [maintainer decision](https://github.com/InferMatrixLab/InferRSI/issues/1655#issuecomment-7864301762)
accepts this compact repository record independently of any later v2 Release.
@syy-hw prepared the record and retains the underlying evidence. @amy-why-3459
is the independent verifier and decides whether the archive is complete.
[The initial review](https://github.com/InferMatrixLab/InferRSI/pull/1689#issuecomment-7864007680)
confirmed the public counts. Verification and acceptance of this revision
are pending.

## Recorded outcomes

| Question | Historical observation | Where to look in the index |
| --- | --- | --- |
| Did the final GPQA run finish? | All 198 items stopped normally. EvalScope credited 179 (90.4%) in one pass with DSpark 5. No retry answers were substituted. | `eval-20261125_145626`, `topic-r100` |
| Did the service reach 128 simultaneous requests? | A separate non-benchmark load test reached 128 in 920 of 1,577 server samples. Its workers differed from the GPQA workers. | `load-v21` |
| Did a request use the whole context? | Two requests reached 1,048,400 input plus 176 output tokens with DSpark off, at scheduling limits of 2,048 and 4,096. Both stopped at the length limit. | `history-E022`, `history-E029` |
| How far did DSpark 5 get? | A later build completed 231,216 plus 9 tokens. A separate stream with 1,048,567 measured input tokens lacked final usage and a finish reason. Its completion is unknown. | `history-I073`, `history-I074` |

## What the records cover

Start with [the final evaluation settings](plan/effective.json) and
[the summary](results/summary.json). The [index](results/trials.jsonl) uses
one JSON object per source observation or group. The 361 rows include 108
engineering questions covering 710 unique note IDs, 30 service launches and
57 EvalScope directories. These counts retain failed and corrected records.
One experiment may appear in multiple views. Row counts cannot be added to
estimate the number of independent trials.

- Read `topic-r015` for a workaround that dropped activation quantization,
  `topic-r050` through `topic-r055` for shared KV and prefill allocations,
  and `topic-r084` through `topic-r100` for sampling, launch and scoring issues.
  Each topic includes its original observation IDs. The English descriptions
  summarize retained notes. The notes themselves remain controlled.
- The [source history](patch/lineage.json) links launches to reconstructed
  file trees. The two upstream commits are pinned. The 22 candidate digests
  identify file sets reconstructed from one base and 21 deltas. Locally,
  5,304 files per snapshot matched historical manifests. Selected worker
  checks cannot establish complete runtime or binary identity. The v21
  worker record reports PyTorch `2.10.0+cpu` and torch-npu `2.10.0.post4`.
- The 57 evaluation directories include partial and configuration-only
  attempts. All lack a dataset-wide revision. The retained ModelScope GPQA
  file has a specific revision and checksum. No final OCRBench result is
  established for the GPQA configuration.

## Reading the scores

In 17 early evaluations, the grader credited 568 explicit request failures.
The index preserves the reported counts in `reported_correct` and the original
score in `recorded_metric`. These credits are included in `failure_text_credited`
and classified as failed in `outcomes`. Unscored records remain unscored.
The 361 entries, 710 observation IDs and 108 topics include the corrections.
No trial was removed. The 568 failures may include repeated questions. None occur in
the final run. The v15, v16 and v17 service failures each left 198 unusable
responses. Their reported zeros say nothing about model quality.

An earlier 170/198 run and a 21-item retry appear separately. Replacing
four credits with nine would give 175, a composite across runs. The final
v21 result uses its own 198 items. Its four output-length groups retain
aggregate credit counts. They allow arithmetic checks without exposing
individual answers. Only one full pass was measured for v21.

## Timing observations

The four short-load runs below used 128 requests of 64 output tokens each
on November 23, separately from GPQA. A used the full index width and B
switched width based on history. The service ran them in A/B/B/A order.

| Record | Configuration | Median TTFT (s) | Median TPOT (ms) |
| --- | --- | ---: | ---: |
| F099.1 | A | 3.025 | 309.47 |
| F099.2 | B | 4.275 | 195.89 |
| F099.3 | B | 1.829 | 264.62 |
| F099.4 | A | 2.940 | 339.69 |

F099.5 pools F099.1 and F099.4 (A, `full_width`). F099.6 pools F099.2
and F099.3 (B, `history_switch`). They add no requests. Each median averages
the two middle samples of the sorted measurements. Across 256 requests per
configuration, median TPOT went from 321.81 to 244.64 ms (−77.17 ms) and
median TTFT from 3.02 to 4.27 s (+1.25 s). These are descriptive measurements
of the short requests. The GPQA run used a separate service.

The client measured TTFT to the first nonempty stream text, including reasoning.
TPOT in ms was 1,000 times (elapsed seconds minus TTFT) divided by (output
tokens minus one). The recorded p95 used sorted index floor(0.95 × N) from
zero. Historical warmup and wall-clock timestamps are insufficiently documented
to reconstruct all timing conditions.

## Verification and limits

Run from the repository root with Python 3.10 or later.

```sh
python evidence/dsv41-flash-ascend950-history-20261126/validator/recompute.py
python tools/evidence/validate_evidence.py
```

The first command checks the retained accounting, source references, GPQA
arithmetic and separate input and output counts against the retained summary.
The second checks the inventory and [file digests](results/core-integrity.json)
for the public bundle. Both work offline. The [redaction record](results/redactions.json)
describes what each check can establish. The public index cannot regrade
answers, reproduce individual timings or run inference.

The preparer summed the 198 recorded GPQA verdicts locally. The index
publishes four group totals. Neither the index nor the local v2 preview
contains the gold choice letters or the extracted option letters. Independent
regrading would require controlled materials. No v2 asset is published or
required for this record. The [two baseline commits](plan/effective.json) and the reconstructed
v21 tree digest identify different objects. The local preview uses the tree
digest in its draft source revision field. A later Release must document
its source revision and independently verify the published bytes.

An authorized reviewer with the normalized inputs can additionally run
`python evidence/dsv41-flash-ascend950-history-20261126/validator/check_controls.py <inputs>`.
It compares the 57 retained EvalScope directories, pairs final item IDs and
credits with the v21 scoring export, recomputes request timings and checks
the eight per-replica counters. It reads JSONL files from `evaluation/`,
`perf/` and `v21/` under the supplied directory. This optional local check
also relies on historical grader verdicts. It cannot decide whether the
extracted options were correct.
