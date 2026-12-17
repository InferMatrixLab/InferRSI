# Expanded Indexer development set

Use an editable checkout with the same [library and scoring contract](../README.md)
as the original replay. The default command still runs the original 36 questions.
The following command runs only this set. It needs a CPU and the local checkout.
It makes no network, GPU or model calls. Allow several minutes for the full replay.

```bash
python -m tools.experiments.indexer_replay --expanded
python -m tools.experiments.indexer_replay --expanded --json > expanded.json
```

## Reference results

Find sees the symptom and backend. It returns five ordered slots before context
packing. A query earns one hit if any readable slot contains a reference shared
by both reviewers. A second call checks the prefix and locates later matches.
It cannot change the score.

| Workload | Scored / total | Hit@1 | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| CUDA serving, including multimodal serving | 77/290 | 30/77 | 60/77 | 0.545 |
| Ascend serving | 24/73 | 6/24 | 19/24 | 0.463 |
| Image generation and diffusion | 18/68 | 3/18 | 6/18 | 0.210 |
| Video generation | 11/32 | 2/11 | 6/11 | 0.318 |
| All | 130/463 | 41/130 | 91/130 | 0.464 |

All 39 top-five misses had a readable shared reference deeper in the same list.
19 first appeared at ranks 6–10. For instance, [T58726](https://github.com/vllm-project/vllm/issues/58726)
concerns slow host-to-device weight copies. Find put `weight-loading-optimization`
first. The shared reference `host-memory-management` came sixth. The alternative
may itself be useful. These partial judgments cannot prove the first five
documents irrelevant.

To inspect all 39 misses, run this from the directory containing the JSON report.
Each result also includes the five scores and matching terms in `top`.

```bash
python - <<'PY'
import json
with open("expanded.json", encoding="utf-8") as stream:
    rows = json.load(stream)["results"]
for key, row in rows.items():
    grade = row["grades"]["expanded"]
    if grade["eligible"] and not grade["rank_at_k"]:
        print(key, grade["first_readable_rank"], grade["expected"], row["source"])
PY
```

## Sources and labels

[The frozen rows](cases.jsonl) contain short English symptom queries derived from
public issue titles, with repository and platform context. Each row credits its
original issue (`url`) and records the associated PR, merge commit and change
title. There are 199 vLLM, 110 SGLang, 73 vLLM-Ascend, 54 Diffusers and 27
vLLM-Omni issues. Two manually screened batches of 252 and 211 exclude the
original issues and cover issues closed by a same-repository merge by
2026-12-09. We removed issue references and shortened long titles. Platform
hints select the scope. Similar symptoms and titles that hint at a fix remain.

We checked both catalogs and all 94 frozen Markdown documents for each issue
and PR URL, owner/repository plus number, and the first seven hex digits of
each merge commit. None matched. This literal check cannot exclude paraphrases,
unlinked copies or model familiarity with public issues.

Codex and Claude Fable 5.2 independently nominated up to three documents using
the symptom, change title for corroboration and preselected library passages.
Each nomination maps a document to a source line and diagnostic action.
A lead must provide a concrete test or operation relevant to the symptom.
Titles, links to other documents and generic profiling advice alone do not count.
A reviewer could miss a useful document outside those passages. The change title
and ballots are withheld from Find. A merge does not establish a successful fix.

Only the intersection of the two ballots supplies references. No agreement on
a document leaves 166 queries disputed. Two empty ballots leave 150 without
nominations. Another 17 Ascend questions have a missing second ballot (null).
All 333 appear in the output with their own reasons and receive no score.
Keep this set separate from the original evidence review and from held-out tests.

The 130 scored queries have 139 query–document pairs but only 20 distinct
references. One article, `audit-vllm-kv-lifetimes`, occurs in 36 queries.
Excluding these queries leaves 62/94 hits at five. As another sensitivity check,
compute each article's own hit rate across the queries naming it, then average
the 20 rates equally. This gives 30.8% at one and 59.2% at five. Here another
shared article does not earn credit for the article being measured.

## Spot check against complete articles

[The audit](audit.jsonl) records a later check and has no role in scoring.
Within each workload we selected three hits, three misses, two disputes and
two cases with no nominations, plus two incomplete Ascend cases overall.
Within each stratum take the lowest SHA-256 values of `1459-audit-v1:` plus
the query ID. The strata use the reference run.

Each fresh Claude Code session saw one query, its PR title and three complete
articles in shuffled order, without previous votes, ranks or stratum.
The pool included the shared articles, or a single nomination if there was no
agreement and at least one nomination. We filled remaining places by term
overlap with catalog titles and summaries. This checks proposed leads within
a small pool. It does not measure independent search over the entire library.
D denotes a specific mechanism and action, R an actionable lead, N neither.

Of 24 scored cases, 23 returned a usable assessment and all 23 retained at
least one shared article (25 of 27 shared pairs). A24308 returned no usable
assessment. Of 18 unscored cases, seven had a candidate judged useful in this
check. They remain unscored. Of the 41 usable responses, 39 used Opus 5.5 and
two used Opus 5 after an automatic switch. This check provides no independent
human or end-to-end validation.
