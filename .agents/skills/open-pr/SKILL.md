---
name: open-pr
description: Open or update an InferRSI pull request for a claimed slice with local checks, DCO, agent attribution, and a complete PR body. Use for independent pre-review of AI-authored changes.
---

# Open an InferRSI pull request

Follow [contributing](../../../docs/contributing.md#development), the
[records rules](../../../docs/agent-collaboration.md#records) and the
[knowledge authorship declaration](../../../docs/knowledge-model-policy.md#one-pr-body-declaration).
Claim the work first with the [claim-work skill](../claim-work/SKILL.md).

## Branch and commit

1. Fetch and branch from current `main` in a separate worktree:

   ```bash
   git fetch origin main
   git worktree add -b <branch> ../<dir> origin/main
   ```

2. Keep the PR one coherent delivery slice with a minimal diff.
3. Commit with `git commit -s` under your real identity. Add
   `Agent-assisted-by: <tool> / <model-id> [effort=<level>] (<role>)` for each
   material agent contributor. Keep Issue references out of commit subjects,
   bodies and trailers.

## Run the local checks

Run them on the content you will push and record the actual results:

```bash
ruff check src tests tools
pytest
```

If the skill library changed, also run
`python tools/build_skill_index.py --source-revision <source-commit> --check`.
Check every new or changed artifact against the
[privacy and security rules](../../../docs/privacy-security.md).

## Write the PR body

Start from the [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md):

- The first line of the governing section is `Refs #<issue>`. Never write a
  closing keyword before an Issue reference, even in a negated sentence.
  Leave GitHub Development closing links off the PR and its branch.
- Add `Anchors touched: none` or list the
  [architecture anchor IDs](../../../docs/architecture.md#architecture-anchors)
  and the governing Issue that accepted the change.
- Fill the `knowledge-model-policy` block with the current full head SHA and
  every material AI author's actual tool, model and effort. Changes to
  [protected paths](../../../docs/knowledge-model-policy.md#rollout-and-scope)
  fail the required check without it; after every push, update `head_sha`.
  #518 stalled because its declaration check stayed red on the final head.
- Report checks actually run, and failed, skipped or not-run ones, separately.
  Report PR readiness and Issue completion separately.
- Select areas from the current diff using the [classification examples](../../../docs/agent-collaboration.md#classifying-a-change).
  Keep kind and decision labels on the governing Issue. For an unattended
  reviewer, @-mention them on the ready PR with the revision to review.
- If a revert cannot undo the change's external effect (credentials,
  published assets, access), add one line
  `recovery: owner=@<account>; containment=<steps>`.
- Do not prefill an independent approval or claim an authorized merge.

## Independently score AI-authored changes

Before opening an AI-authored PR, updating its head, or marking a draft
ready, start a separate subagent that did not contribute to the change.
Give it the accepted Issue, full base and committed candidate head SHAs,
draft PR body, and check and artifact evidence. Ask it to use [review-pr candidate
scoring](../review-pr/SKILL.md#score-an-unpublished-candidate) and return
findings, dimension ratings, and a total.

Proceed when the subagent scores the candidate **at least 80/100** and
blocking findings are resolved. If the score is lower or withheld, address
the findings, refresh evidence, and request another review. Before
submission, confirm the current target base and outgoing head still match
the review. Rescore if either SHA or any material claim or evidence
changes. When no subagent is available, keep submission pending and
report the blocker.

Record the subagent's score, reviewed base and head, and any material
validation gaps in the PR body. Formal review and merge still follow the
[collaboration rules](../../../docs/agent-collaboration.md#pr-review-and-merge).

## Publish

Run the [stop check](../../../docs/agent-collaboration.md#human-stop)
immediately before each push.

Open the PR with `gh pr create --base main` and show it on the Issue as the
claimed artifact. Review goes to an independent reviewer using the
[review-pr skill](../review-pr/SKILL.md).
