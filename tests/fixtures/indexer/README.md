# Small frozen retrieval assessment

- `development.json`: 8 source-reviewed partial-positive queries, visible before the candidate.
- `heldout.json`: 4 independently source-reviewed unseen queries/labels, released only after runtime candidate freeze.
- Reproduce the historical comparison with the runner, source revisions and
  protocol pinned in [the campaign evidence](../../../evidence/indexer-255-20261029/).
  Current text retrieval uses Find. Use the pinned runtime to reproduce the
  recorded ranking and output digests.

These are not an exhaustive question bank or complete relevance ground truth. Partial-label Hit@5/MRR@5 measure whether a known positive appears, not full Recall/Precision or an agent's task success. Explicit-ID/resource-budget/no-match/stale-projection contracts are checked separately.

Known label qualifications are retained rather than silently repaired after seeing results: dev02 mixes KV-transfer intent with an AFD hidden-state skill; heldout02 shares a target skill family with dev08. The latter tests unseen natural wording, not family-disjoint generalization. See the evidence's independent label review and per-case table.

For the separate pre-packing Harness ranking replay, see
[fixed inference queries](inference/README.md). These development examples do not enter
either split above.

The [scoped inference study](inference/scoped/README.md) records a separate
paired comparison, including the failed candidate and both blind judgments.
Its released splits are spent.

The [explicit conflict study](inference/explicit/README.md) narrows the
question to incidents with a named device and workload. Its separately
sampled cases are also spent. Audit the saved observations offline.
