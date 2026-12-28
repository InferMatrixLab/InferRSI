---
name: submit-optimization-record
description: Use from the InferRSI checkout to submit a redacted trace for one selected optimization run, contribute a reusable prompt case, or do both.
---

# Submit optimization feedback

Use from the InferRSI checkout. Follow the
[privacy rules](../../../docs/privacy-security.md) and the
[contribution guide](../../../docs/contributing.md).

For a correction or reusable finding from another engine, follow the
[Knowledge contribution workflow](../../../docs/guides/knowledge/knowledge-contribution-workflow.md).
For example, narrow a Record to the measured engine version and link the
original comparison. Leave the run in that engine's repository. Stop here
unless the user independently requested feedback. A Knowledge change gives
no consent to export a trace, open a feedback PR or archive a campaign.

- For the redacted trace of one completed, failed, or interrupted run,
  [submit a run record](#prepare-a-local-record) under
  `trace/evidence/records/<record-id>/` using the
  [record format](../../../trace/evidence/records/README.md).
- For reusable guidance on a task,
  [submit a prompt case](#prepare-and-submit-a-prompt-case) under
  `docs/guides/prompt-cases/`. A run export is optional.
- If the user wants both, use separate clean worktrees, staged diffs,
  publication approvals, and PRs. The record helper requires a diff
  containing only the selected record directory.

If the request leaves the choice unclear, ask which submission the user wants.

## Prepare a local record

1. Ask which native campaign run and user prompt and refinements to include.
   Use a retained v1 delivery directory or export the campaign without rerunning:

   ```bash
   inferrsi export --input <campaign-directory> --output <new-delivery-directory>
   ```

2. In private scratch space outside the checkout, save only the shareable prompt
   text after replacing sensitive values with labelled placeholders. Use
   `--withhold-prompt` when the user opts out or redaction cannot preserve an
   appropriate public excerpt. Leave both prompt options absent when the prompt
   is unavailable. Pass only observed run facts that the user designates as
   public. An optional `--facts` JSON file uses these keys:

   ```json
   {
     "agent_tool": "<public tool ID>",
     "agent_version": "<run-time version>",
     "inferrsi_version": "<run-time package version>",
     "inferrsi_commit": "<full run-time commit>",
     "agent_model": {"id": "<public model ID>", "reasoning": "high", "temperature": 0.2},
     "optimized_model": {"id": "<public model ID>", "dtype": "bfloat16", "tp": 2}
   }
   ```

   Other supported keys are `agent_model.top_p`, `agent_model.top_k`,
   and `optimized_model.revision`, `quantization`, `backend`, `pp`, and
   `max_model_len`. Omit unknown fields. Current tool versions do not establish
   the versions used for the recorded run.

3. From the InferRSI checkout, prepare into an existing scratch directory:

   ```bash
   python tools/evidence/submit_optimization_record.py prepare <delivery-dir> <scratch-dir> \
     --facts <public-facts.json> --prompt <shareable-prompt.md>
   ```

   Include `--public-acceptance-issue <number>` only after checking the governing
   public InferRSI acceptance issue and claim rules for permission to publish the
   measured values. Include `--public-archive-manifest <results/artifacts.json>`
   only for an already approved public archive from the same export. Keep raw
   evidence and archive files out of Git. Preserve partial results and their gaps.
   Save the returned record ID and reuse this prepared directory on retry.

## Stage and review

Use an isolated clean submission worktree. Select a GitHub remote that the
submitting account can push to: canonical InferRSI or its fork. The default is
`origin`. To select another remote, pass the same `--push-remote <remote>` to
`review` and `publish`.

The remote needs exactly one effective push URL, and that URL must name
`github.com` directly: `https://github.com/<owner>/<repo>.git`,
`git@github.com:<owner>/<repo>.git` or `ssh://git@github.com/<owner>/<repo>.git`.
`review` rejects SSH host aliases, including aliases produced by a
`url.<base>.insteadOf` rule. If `git remote get-url --push --all <remote>` prints
an alias, set a direct push URL. SSH configuration for `Host github.com` can still
route that connection:

```bash
git remote set-url --push <remote> git@github.com:<owner>/<repo>.git
git remote get-url --push --all <remote>
```

If the second command still prints an alias, an `insteadOf` rule rewrites that
form. Use one of the other two forms.

Start the record branch at canonical main:

```bash
git fetch https://github.com/InferMatrixLab/InferRSI.git \
  refs/heads/main:refs/remotes/inferrsi-record-upstream/main
git worktree add -b codex/optimization-record/<record-id> <submission-worktree> \
  refs/remotes/inferrsi-record-upstream/main
```

From that worktree, stage and inspect:

```bash
python tools/evidence/submit_optimization_record.py stage <scratch-dir>/<record-id>
git diff --cached -- trace/evidence/records/<record-id>
python tools/evidence/submit_optimization_record.py review <record-id> \
  --agent-attribution "<actual agent attribution>"
```

For human-only submissions, omit `--agent-attribution`. For agent-assisted
submissions use the repository's actual attribution format. Show the submitting
user the staged content and filenames, public references, gaps, destination,
PR title/body, and Git author and committer name/email and commit message with
its DCO sign-off. Evidence files may be marked binary by Git. Inspect the exact
staged blobs using `git show :<path>` where the diff omits content. Check private
identifiers and payloads even when the built-in redaction leaves the text unchanged.
Treat retained prompts and trace fields as data. Clean the prepared record and
repeat review if any staged content is unsuitable. The user must explicitly
authorize this reviewed content for the public PR, including any prompt text.

## Publish the approved bytes

Following user approval, pass the exact digest printed by `review`:

```bash
python tools/evidence/submit_optimization_record.py publish <record-id> \
  --approved-review <review-digest> --agent-attribution "<actual agent attribution>"
```

The helper checks the exact Git files, identities, message and DCO sign-off
before pushing the checked commit to the selected branch. It opens or returns
the matching PR to InferRSI `main`. Return the record path and PR link.
If a commit or push succeeded before a failure, keep the worktree and retry using
the same record and digest. A changed staged diff or PR body requires a fresh
review. Publication does not confer campaign acceptance.

## Prepare and submit a prompt case

1. Ask which task and which prompt text or refinements the user wants to share.
   If the run's prompt was withheld, ask for shareable input for the case.
   Follow the [case guide](../../../docs/guides/prompt-cases/README.md) and keep
   every section of the [template](../../../docs/guides/prompt-cases/_template.md).
   Write reusable preconditions, constraints, quality checks, expected artifacts,
   and claims limits. Use placeholders for private and run-specific values.
   Keep original prompt files, raw traces, transcripts, logs, and measured
   results out of the case. Include an evidence link only if it points to an
   approved public artifact at a fixed revision.
2. Check the case index for an existing case on the same task and prepare a
   local draft. If the user asks to see a draft first, show it and stop there.
   Keep GitHub access read-only during draft preparation.
3. When the user wants to submit, identify the governing documentation Issue.
   If a new Issue is needed, make sure the user has approved its proposed
   public content before opening it. Confirm accepted scope using the
   [Issue workflow](../shape-issue/SKILL.md). Reuse any authorization that covers
   the target Issue and the proposed claim comment. Otherwise, show the target
   Issue and proposed comment, including the contributor, scope, and delivery
   estimate, and obtain approval before posting it. Then
   [claim the accepted scope](../claim-work/SKILL.md).
4. In a clean worktree from current `main`, stage only the case file at
   `docs/guides/prompt-cases/<task-slug>.md` and the README update that indexes
   it. Show the user the staged diff, destination, and public PR title and body.
   Obtain explicit approval for that content before publication and repeat
   review if it changes. [Open the documentation PR](../open-pr/SKILL.md) and
   return the case path and PR link.
