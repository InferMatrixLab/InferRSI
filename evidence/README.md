# Evidence tree

For a reusable finding, [update Knowledge](../docs/guides/knowledge/knowledge-contribution-workflow.md)
and cite a pinned upstream source. Keep raw inputs upstream.
Share a [redacted run record](records/README.md) separately only if the user requests it
and approves the files for publication.

## Convention

For approved campaign archives, follow the [contribution guide](../docs/contributing.md#evidence-and-claims),
[bundle template](_template/README.md) and [archiving contract](../docs/guides/evidence-archiving.md).
Cite the decision covering `evidence/<campaign-id>/` and its trials.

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
Use the [command map](../tools/README.md#evidence) or replay at the recorded revision.

For approved [retrieval audits](../docs/dashboard.md#archive-evidence-for-readers-outside-the-session),
add `--archive-review review.json` to `inferrsi evidence import-search`.
Copy the portable v2 `search/archive/round-<n>.json` to
`evidence/<campaign-id>/search/round-<n>.json`.
Keep the v1 window `search/round-<n>.json` local. Preserve relative artifact paths.
