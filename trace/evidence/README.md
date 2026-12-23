# Evidence tree

[Update Knowledge](../../docs/guides/knowledge/knowledge-contribution-workflow.md)
and cite a pinned upstream source. Keep raw inputs upstream.
Share a [redacted run](records/README.md) only on request with user approval of each file.

[Frozen links](../README.md#frozen-archive-links)

For approved campaign archives, follow the [claim rules](../../docs/contributing.md#evidence-and-claims),
[template](_template/README.md) and [archiving contract](../../docs/guides/evidence-archiving.md).
Cite the decision covering `trace/evidence/<campaign-id>/` and its trials.

| Path | Contents |
| --- | --- |
| `plan/` | Hypothesis, RunSpec snapshot, frozen gates |
| `results/` | Metrics, all trials, archive references, verdict rationale |
| `patch/` | Candidate diff or pinned revision |
| `validator/` | Frozen validator and inputs |

Keep large raw data, logs, profiles and generated inventories in versioned external
archives. The inventory references `results/artifacts.json`, the authoritative manifest.
Check metadata offline with `tools/evidence/validate_evidence.py` and archive bytes with
`tools/evidence/verify_evidence_archive.py`. Preserve hashed READMEs, inputs and hashes.
Replay at the pinned revision.

For approved [retrieval audits](../../docs/dashboard.md#archive-evidence-for-readers-outside-the-session),
add `--archive-review review.json` to `inferrsi evidence import-search`.
Copy v2 `search/archive/round-<n>.json` to `search/round-<n>.json` in the bundle.
Keep the v1 window `search/round-<n>.json` local. Preserve relative artifact paths.
