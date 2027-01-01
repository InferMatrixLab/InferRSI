### Record research and campaign evidence

When contributing a finding from another project, keep the raw run there.
For example, correct the affected Record's scope and cite the fixed upstream
comparison. An ordinary contribution needs no campaign or `trace/evidence/` PR.
Keep dashboard capture local. Sharing a selected round or redacted run
requires specific consent and review. A formal archive needs its own
authorization and complete trial index, including unsuccessful attempts.
For this checkout, use `trace/evidence/` where a retained Skill names the
repository's former `evidence/` tree. Use historical paths at their pinned revision.

When the requested deliverable includes an optimization dashboard or a
replayable campaign trace, record the research as the work happens. Preserve
the selected queries, exact revisions, source order, omissions and the complete
assembled knowledge context actually prepared for the agent. Do not substitute
a list of source names or a later reconstruction for the original context.
Inspect and remove credentials and private material before recording any
snapshot; mark it as redacted or partial and explain the gap when the recorded
copy differs or is incomplete. A prepared context alone does not prove that a
model consumed it.

Record the declared search space separately from attempts, and keep each
observation, attempt and decision in order with its reason and result. Include
failed, skipped and rolled-back work. At review time, record successes,
failures and remaining limitations, linking them to the run artifacts where
available. If the context or reasoning was not captured, state that it is
missing instead of inferring it from a verdict. The optional campaign trace
format and association workflow are documented in `docs/dashboard.md`.

For a manual campaign, use `find "<question>" --session <dir>` and the returned read
command. After each manual round, use `evidence log` to record the
hypothesis, why this optimization was chosen, which
knowledge it relied on, the search options tried, pruned or left untried and
why, the decision and its reason. At the end, write success and failure
summaries that cite `candidate:<id>` evidence and name the failing stage.
Resolve every **Narrative vs evidence** warning the dashboard shows, or explain it.

When recording search attribution, keep line counting, Find and each read in
separate tool calls. Pipes, redirections and compound shell commands can leave
the archive partial. After the round response, run `evidence import-search`
with the inclusive line range and corpus root. For standard capture receipts
with a `sha256`, pass
`--context-id <find-id> --context-id <read-id>`, repeating the flag for each
additional receipt. A returned `reference.path` of `knowledge/<id>.json`
supplies the ID between the slash and the suffix.
If the rollout is available only after interruption,
the host can import the same range later. Keep private raw traces outside the
campaign. The round-import section of `docs/dashboard.md` describes how to
distinguish observed reads, explicit use and missing capture.
Supply the reviewed corpus version with `--archive-review`. Managed round
citations resolve from the submitted hypothesis and tool returns. In a manual
campaign, state the cited reason while deciding and retain it in the log.
Check the saved passages and decision excerpts before sharing.

For a bilingual dashboard, prepare and review a translation overlay for the
recorded narrative, including the knowledge context, search space, decisions,
benchmark and quality descriptions. Supply it to `dashboard --translations` as
documented in `docs/dashboard.md`. Keep the recorded context, commands and
identifiers intact; a translation is not the original evidence. Explicitly leave
unsupported or unavailable translations in their original language.

#### For managed rounds

For project and benchmark sessions, share the local `trace/dashboard.html`
link with the user when the CLI reports it at start or final. If a refresh
failed, say that the snapshot may be stale. Record actual choices with
`--strategy`, `--alternative` and `--selection-reason` when the round command
supports those flags. A search hit alone does not establish use. Keep the
trace private and obtain approval before sharing even the counts in
`trace/feedback.json`.

When the frozen knowledge condition allows retrieval, follow the
[service rules](../SKILL.md#service-sessions) for per-attempt services.
Use `find "<question>" --session <dir>` for ordinary projects and benchmarks.
Find records the returned hits. Follow the selected hit's
scoped `read` command to receive the material and its delivery receipt. Use a
pinned `read --resource` for a particular attachment. If the result includes
`next_read_args`, run those arguments to continue the same resource, revision
and search. Each receipt covers the bytes returned on that page. Read all
needed pages before treating a file as fully received.

For an AB/BA project or a packaged benchmark, pass the used read's
`reference.path` with `session round --knowledge-ref`.

With a per-attempt service instance, InferRSI retains prepared contexts
automatically. Citations are optional. To cite a local Read, pass its
`reference.path` with `--knowledge-ref`. The Read must match this session
and the current reference epoch. In staged campaigns, it must also match
the current evaluation stage. Find, external and stale receipts do not
qualify. Each attempt records its own citations. To reuse a valid receipt
on a retry, pass its path again with `--knowledge-ref`.

If a passage influences the candidate or check, explain the choice in
`--hypothesis` and append
`[use REF | EXACT SOURCE EXCERPT]` on one line, with the read result's
material `ref` and a verbatim excerpt. When the read had no effect on the
choice, record the reason alone.

For a Codex rollout, record the start line in a separate tool call before the
first `find`. Run each Find and each returned `read_args` or `next_read_args`
as a simple command in its own tool call, with the full output visible.
After an asynchronous AB/BA or benchmark round completes with a clipped
response, run `session status --session <dir> --round-receipt <round>`.
Include the original round call, the status call and its return in the same
import window.

At round close, wait for the round response or short receipt to appear in the
rollout. Run `evidence import-search` with the inclusive line range, the corpus
root and the standard Find and read capture IDs as described above.
See [Import one round's searches](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/dashboard.md#import-one-rounds-searches)
for the command and how to verify the saved passages and citations.
