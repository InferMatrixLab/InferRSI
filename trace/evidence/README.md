# Evidence tree

For a reusable finding, [update Knowledge](../../docs/guides/knowledge/knowledge-contribution-workflow.md)
and cite a pinned upstream source. Keep raw inputs upstream.
Share a [redacted run record](records/README.md) separately only if the user requests it
and approves the files for publication.

[Frozen link index](../README.md#frozen-archive-links)

## Convention

Follow the [contribution guide](../../docs/contributing.md#evidence-and-claims),
[bundle template](_template/README.md) and [archiving contract](../../docs/guides/evidence-archiving.md).
Cite approval for `trace/evidence/<campaign-id>/` and its trials.

| Path | Contents |
| --- | --- |
| `plan/` | Hypothesis, RunSpec snapshot, frozen gates |
| `results/` | Metrics, all trials, archive references, verdict rationale |
| `patch/` | Candidate diff or pinned revision |
| `validator/` | Frozen validator and inputs |

Keep large raw data, logs, profiles and generated inventories in versioned external
archives. The inventory references `results/artifacts.json`, the authoritative manifest.
[Verify the archive](../../tools/README.md#evidence) and preserve hashed files.
Replay older commands at their recorded revision.

For approved [retrieval audits](../../docs/dashboard.md#archive-evidence-for-readers-outside-the-session),
add `--archive-review review.json` to `inferrsi evidence import-search`.
Publish v2 `search/archive/round-<n>.json` as the campaign’s `search/round-<n>.json`.
Keep the v1 window `search/round-<n>.json` local. Preserve relative artifact paths.
