# Case Trace Dashboard

Choose a **Case** at the top of the page to review its attempts and controls.
The same selection opens Search Path when decisions are recorded, Task Profile
when timing data is available, and request details when the profile includes
request spans. You can review a decision even if no timing was captured.

## Automatic Search Path

After a managed project or benchmark starts, open the local
`<session>/trace/dashboard.html` printed by the CLI. Reload the file after a
round to see new decisions. The CLI prints the path again at finalization.
No server or upload is required.

Use **Search Path** to follow a query to the Skill revision returned by Find.
Check which material Read delivered, which receipts a submission cited and what
the evaluator recorded. A hit alone cannot establish use. A selected candidate
can still fail its independent final evaluation. **Task Profile** shows recorded
CLI intervals. Gaps between commands remain unknown. Use measured request
spans to inspect service latency.

The adjacent `trace.json` contains the private review. The separate
`feedback.json` contains counts only. Review it before sharing. Set
`INFERRSI_AUTO_TRACE=0` to disable automatic refresh. The CLI still records
command intervals privately in `<session>/command-timing.json`. Regenerate
the Dashboard from the session directory to see them even after removing a
stale view. Task Profile lets you inspect distinct clock windows separately.
See the [trace guide](../trace/README.md#default-session-artifacts) for
capture limits and legacy sessions.

## Generate and open

After [installation](quickstart.md), point the CLI at a run with
`run.lock.json` or a campaign with `campaign.json`, including a managed
session. Supply the original directory even if it already has a `trace/`
subdirectory.

```sh
inferrsi dashboard --input <RUN_OR_CAMPAIGN_DIRECTORY> --output <OUTPUT_HTML>
```

Open the self-contained HTML file locally. Omitting `--output` writes
`dashboard.html` in the input directory. Regenerate the file to update a static
snapshot. Both this export and the live view open with the Case Trace Dashboard.
Follow **实验与原始证据 ↓** to the detailed experiment review below it. For a
single archived attempt, [`--record-ref`](guides/operations.md#inspect-a-fixed-attempt--status---record-ref)
retains its own fixed-revision report.

### Live observation

To observe a run or campaign while its records are being written, start the
optional read-only server on that machine:

```sh
inferrsi dashboard --input <RUN_OR_CAMPAIGN_DIRECTORY> --live --port 8765
```

Open the printed URL in a browser. The page checks for changes about every
three seconds and keeps the selected case and tab when available. The detailed
review also preserves filters and expanded sections where possible. If a
refresh fails, the last view remains visible while the page retries. Press
Ctrl-C to stop the server. The native review also accepts `--translations`
in live mode.

The server always binds to `127.0.0.1`, with no non-loopback binding option,
and serves only the dashboard and its view data, not the experiment directory.
For a remote machine, use an SSH local port
forward, for example `ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 <remote>`.
The server has no authentication: other users on the same host can access its
loopback port. Review recorded context before exposing a forwarded port or
sharing a snapshot.

Live mode reads the same records as the static export. Viewing them does not
launch an experiment, change a verdict or approve a campaign. Files can change
between reads. A running result can be incomplete. Record alternatives and
selection reasons as you work so reviewers can distinguish an actual decision
from a gap in the record.

## Review several cases

From a [development checkout](contributing.md#development), export the
[case catalog](../trace/README.md) and optionally include a managed session
or reviewed campaign. Repeat
`--search-campaign` for additional cases. Choose a new output directory.

```sh
python -m tools.evidence.trace_view --search-campaign <SESSION_DIRECTORY> --output runs/case-review
```

Open `runs/case-review/index.html` and switch cases with the same **Case**
selector. The adjacent `trace.json` contains the review data. Use
`--task-profile` to add a standalone timing case. The exporter keeps it
separate from a search even when both share a label or round number.

Each tracked `trace/<case_id>/case.json` declares `schema_version` 1, the
matching directory ID in `case_id`, a display `name`, a `kind`, an
`entrypoint` and a list of `artifacts`. File names are relative to the case
directory. For example, [Qwen-Image A2](../trace/qwen_image/case.json)
identifies a protocol with an empty artifact list. Listing the protocol
does not run it or establish a result. The [inventory](../tools/evidence/evidence_inventory.json)
continues to identify the original bundles under [evidence](../trace/evidence/).

### Read the review data

The root object has `kind` set to `trace_review` and `schema_version` set to
`2`. Each entry in `cases` follows the [Case Trace v1 schema](../trace/case_trace.schema.json)
with `kind` set to `case_trace` and a unique `case_id`. This is the shared
format for managed sessions, native runs, campaigns and checkout exports.

| Field | What to inspect |
| --- | --- |
| `cases[].search_path` | Retrievals, recorded alternatives, hypotheses, decisions and explicit citations. A partial search space can omit unrecorded options. |
| `cases[].profile` | Measured or simulated spans and timing windows for this case. |
| `cases[].feedback` | Review counts, including gaps and unresolved citations. |
| `cases[].attempts` | One entry per recorded occurrence. Use `attempt_id` to distinguish retries of the same round or candidate. `controls` holds comparison records separately. |

If a proposal matches multiple evaluations, a run is shared or its ID is
missing, the dashboard keeps the recorded results as independent rows with
`phase=evaluation` and `extensions.binding=ambiguous`. Their metrics and verdicts
stay on those rows. The proposal keeps its decision and is the only destination
of the corresponding Search Path link. The attempt count includes both the
proposal and those evaluation rows. Use `coverage.measured_attempts` to count
rows with measurements.

Missing search, timing and feedback sections are `null`. Check `coverage`,
`verification` and `verdict` independently. A missing verdict stays unknown.
The review is marked `allowed_use=review_only` and
`eligible_for_evolver=false`. Exporting it does not admit cases for training
or change the original evidence.

## Inspect the native evidence

For existing Ascend experiments, see [external optimization records](dashboard/dashboard-external-records.md)
to connect protocol-specific measurements, verdicts and events without fabricating a harness run.

The overview groups candidate/run records by their recorded performance verdict.
The ring total includes records without a verdict. Expand the overview statistics
for gain, target gap and missing evidence. The performance chart has its own
workload and metric filters. When more than two measurement axes are available
across all workloads, expand **More measurement axes** to see the rest.
Select a workflow stage and follow **View matching candidates** to its rows.
Open a candidate or measurement to inspect its run and source evidence.

### Follow one round

In **Round decisions** for a managed benchmark or AB/BA campaign, **01 Bottleneck analysis**
shows the recorded bottleneck and measurement summary for the selected round.
**02 Retrieval results** shows **Snapshot available at submission** on each
round whose submission retained a matching older capture, including a pending
round. When the capture has no recorded retrieval round, the panel says
**Retrieval round unknown**.
**03 Alternatives** shows the submitted option and any other options the caller
declared. **04 Final selection** shows the chosen candidate, its hypothesis,
strategy and recorded selection reason as soon as evaluation starts.
**05 Execution results** shows the assessment when it arrives.

Use the optional `--alternative` once per other option considered and
`--selection-reason` for the reason behind the choice. This round compares two
ways to reuse a position table.

```sh
inferrsi session round --directory <CAMPAIGN_DIRECTORY> --candidate <CANDIDATE> \
  --hypothesis 'Reuse the position table across decoder layers' \
  --strategy 'Compute the table once per forward pass' \
  --alternative 'Cache tables across requests' \
  --selection-reason 'Positions match within a forward pass but vary between requests'
```

Older submissions still show the candidate and its recorded hypothesis and strategy.
Their shortlist and selection reason remain unknown where the caller omitted them.

Select a candidate to open its **Run review**. The first four sections show
the initial assembled context, the options considered, the recorded selection
rules and the path taken. Each round has its own hash-bound trace. In the
search path, an event link opens the matching source record in a dialog.
The Markdown feedback export includes the selected round's inputs and path.

Before starting a candidate, save the final assembled context verbatim. Freeze
its options and rationale in the trace template, then use
`evidence assemble-trace --context-file <FILE>` as shown below. Record a new
snapshot for each round and retain the initial one when appending results.
The optional `search_space.selection_rules` array holds the criteria in order.
For example, a lossless image campaign might require identical decoded RGB
pixels before ranking latency. Missing historical fields display as unrecorded.

The native runner records phase starts for source snapshots, measurements and
validation. The dashboard checks the source snapshot and each command's
`execution.json` for completion. The latest start matching the running phase
in `status.json` identifies the open step. A recorded command duration excludes
the runner's surrounding source probes. The phase finish time stays unknown
unless the log contains a matching `_end` event. Paired events can also show
the full phase duration and wall-clock span. Service latency comes from the
measured request metric.

Performance progress counts completed baseline and candidate trial commands.
Accuracy progress counts the validator command by default. A validator that
knows its own workload can atomically replace `validation/progress.json` in
its run with `{"unit":"cases","completed":4,"total":10}`. A single writer owns
the absolute count. Units are `cases`, `samples` or `manifests`; use null for
an unknown total. The Qwen image validator writes each checked manifest count
beside the executor's `RUN/validation/result.json`, including failed checks.
A missing or malformed counter leaves the command-level progress and verdict
intact.

Run directories separate repeated attempts. Duplicate edges within one run
count once; conflicting observations or older starts with no finish leave the
count unknown. Agent events still need the campaign correlation fields. Codex
turns, command completions and errors and Anthropic request, tool and completion
events have readable labels. The raw event type and source line remain available;
command output and message content stay in the original trace.

### Language

The native evidence header switches its interface, chart labels and review export
between English and Chinese. The language choice is saved in browser storage when
available. Filter and candidate selections stay in place when switching.

Recorded narratives are caller-provided text; the dashboard does not send them
to a translation service or infer translations. To include reviewed translations,
pass `--translations <FILE>` when exporting. The UTF-8 file maps the exact
recorded text to its translation in each target language:

```json
{
  "schema_version": 1,
  "zh": {"Reduce launch overhead": "减少启动开销"},
  "en": {"减少启动开销": "Reduce launch overhead"}
}
```

Both language maps are optional. Each key must match the complete original
field, including whitespace; the file is limited to 2 MiB and duplicate keys
are rejected. The overlay applies only to explicitly marked caller-authored
narrative fields; verdicts, quality, evidence states and other fixed UI labels
use code-owned translations even if the overlay contains the same text.
Untranslated text remains in the original language. Commands, identifiers,
structured event fields and chart labels other than the recorded chart title are kept as recorded. When a knowledge
context has a supplied translation, the page labels it as a translation and
offers the complete original separately. The overlay is supplied and reviewed
by the caller, not verified by InferRSI; review it for accuracy and sensitive
content before exporting or sharing. It is embedded in the resulting HTML.

Existing runs need no migration. Missing events, validation, traces and
metrics stay unknown. The dashboard never fills a missing metric with zero.

## Campaign integration

For [evaluations with a per-attempt service instance](guides/service-reuse-campaigns.md),
the dashboard reads the control record and displays per-objective values, stage verdicts,
selections, repairs, references, reminders and final prerequisites. It uses the
same navigation, filters, language controls and local review export. The live
view refreshes its records while preserving the selected candidate and expanded
details. Objective trends use recorded values and keep reference epochs separate.
Registered knowledge captures that cannot be read appear as unavailable with
their recorded locator. Older service captures show the number of retained
contexts where a returned-item count was never recorded.

The following optional layout associates multiple runs with candidate and round
records. Create the manifest and supply your own campaign ID and optional target:

```sh
inferrsi evidence init --directory <CAMPAIGN_DIRECTORY> --id <CAMPAIGN_ID> \
  --target-pct <TARGET_FROM_ACCEPTANCE_ISSUE>
```

Use `inferrsi run --output-dir <CAMPAIGN_DIRECTORY>/runs` to produce the existing
run directories. After a run ID exists, associate it with a candidate and round:

```sh
inferrsi evidence record --directory <CAMPAIGN_DIRECTORY> --candidate <CANDIDATE_ID> \
  --run-id <RUN_ID> --round <ROUND_NUMBER> --title '<CANDIDATE_TITLE>'
```

Optional `--agent-trace` and `--profile` arguments point to existing,
campaign-relative files; the recorder hashes them and does not copy them. The
caller assigns IDs and must serialize evidence record updates. Neither command
starts an agent or validates the experiment.

### Import one round's searches

A search import writes `search/round-<n>.json` inside an existing campaign.
The record can exist before a candidate or run. Read it directly with a JSON
viewer. The agent or host selects the trace for its own session and keeps the
original private. When the Desktop host exposes `CODEX_THREAD_ID`, the agent
can locate its own rollout by matching that exact thread ID in the filenames
under the local Codex sessions directory. A host can also supply the trace
path directly. The import command only opens the supplied file.

For example, set `campaign` to the campaign directory, `trace` to the local
Codex Desktop rollout JSONL and `corpus` to the absolute skill-library path
**as it appeared in that session**. The importer normalizes path components
such as `.` and `..` lexically. Use the root spelling recorded in the trace,
including any symlink names, so replay also works after the checkout is gone.
In the agent's first shell call of the round, save the next line number.
In separate shell calls, use the knowledge
directory normally. Once the completed tool events are visible in the rollout,
run the import from the agent's closing shell call:

```sh
# Start of round 1. Save the printed value as FIRST for the closing call.
awk 'END { print NR + 1 }' "$trace"

# Separate agent shell calls. Run the open command returned by Find.
inferrsi find 'cache per-step masks ran out of device memory' --kinds case --limit 1
inferrsi read checkout:case.qwen-ascend-rejected-directions \
  --material --omit-resources --installed-library

# End of round 1. FIRST is the value retained at the start of this round.
LAST=$(wc -l < "$trace")
inferrsi evidence import-search --directory "$campaign" --round 1 \
  --trace "$trace" --lines "$FIRST" "$LAST" --knowledge-root "$corpus" --complete
```

For round 2 take a new first/last pair, even in the same session. Windows are
one-based and inclusive. If the host buffers events, import after they have
flushed. After an interruption the host can do the same handoff. For scoped
Find and read receipts with a `sha256`, add
`--context-id <find-id> --context-id <read-id>` to the import.
Take each ID from the respective `reference.path` (`knowledge/<id>.json`).
A manual campaign creates each search receipt with `find QUERY --session DIR`.
On a sealed installation this uses the pinned generation. For a Record decision,
add `--purpose` and any known `--conditions`. Explicit local sources stay separate
from the sealed catalog. Follow the hit's scoped `read` to retain the selected
body. For an inventory, use `knowledge read --archive DIR --capture-id ID`.
To assemble known items, add `--id REF` for each one. With installed Knowledge,
captures require a local source. Add `--skill-root PATH` for a skill library or
`--store PATH` for a local store. Captures can be imported with a rollout or on
their own. Each verified capture supplies the recorded request,
returned refs, revisions and resource paths. A tool return with the body
establishes visibility. A later decision citation identifies declared use.

The importer reads Desktop `CommandExecution` events. Run `find` and `read` in
separate simple tool calls, apart from line counting, pipes and redirections.
Retain both call/return pairs in the selected
window. It accepts Find's default text and `--json` output. Find records result
references in returned order, including separately qualified external hits.
When an installed Skill links to its package projection, `read_ref` gives the
identity in the open command. Read records the resolved reference and
returned revision. For a standalone read, `--material` or `--resource`
returns a body. In a session, the emitted `read_args` include `--search-ref`
and bind the read to the hit in the saved search. A metadata-only read records
a visible reference.

The importer verifies direct CLI delivery against the agent-facing tool
response. Missing, clipped or uncorrelated outputs leave coverage partial
even with `--complete`. Historical traces may contain `collect`, `knowledge search`, `knowledge research`
or `context` text queries. Their results require the original capture evidence.
A standalone legacy call without that evidence remains unresolved.
Remote tools and external card reads also require their own evidence.

For file searches the importer supports text and filename matches with `rg`
and literal `cat`, `nl -ba` and `sed -n N,Mp` reads. Use `rg -Hn` for
unambiguous filenames and matching lines. File results
are corpus-relative. `-H` / `--with-filename` establishes the filename prefix,
including for numeric filenames. Without it, nonempty text output is attributed
only when the recorded scopes establish directory search or multiple operands.
If a single operand's file/directory type is unknown, the event stays incomplete;
the importer does not infer its format from text that resembles a path or number.
Without a line-number option, a numeric prefix such as
`42:` remains part of the matched text, with no source line number inferred.
Drive-qualified `rg` paths retain their drive prefix when parsed. Unnumbered
Windows output that could also be a single-letter filename plus text is attributed
only when the recorded scopes establish one interpretation; otherwise it stays partial.
Source lines are counted at LF or CRLF boundaries; form feeds remain within
their source line.
In shell commands, an unquoted `#` starts a comment only at a word boundary;
`guide#v2.md` remains one filename.
A shell event establishes the command's recorded output;
the outer agent tool may have displayed a shorter excerpt. The default local
record keeps locators and omits source text, output and assistant replies. Multiline
retrieval scripts, unsupported pipelines and unparseable output leave
unresolved event line numbers. Other tools and scripted/remote
retrievals require separate evidence. Review query text and paths before sharing.

- `observed` counts recognized searches, distinct materials per search (hits),
  distinct hit refs across searches, and distinct refs with supported use.
  Later reads are separate events. File paths, qualified CLI refs and
  versioned Indexer entries keep their recorded identities.
- `adoption` splits `used` by the observation that its use evidence cites.
  Each part has its own denominator. `search_hits.adopted /
  search_hits.unique_hits` counts distinct search-hit refs with supported use
  over distinct hit refs. `direct_reads.adopted / direct_reads.read_only`
  counts refs with an observed read at a revision that no search in the
  round returned. A direct read is not search conversion. A trace command
  records its own read. A capture's explicit-ID selection counts as a read
  only when its return of that ref was observed. Otherwise the ref is counted
  under `unverified_reads.adopted / unverified_reads.refs`, which has no state
  or rate. This applies even when a search returned the same revision; the
  hit stays in the search-hit denominator. An observed read is a read of a
  hit of the same ref when it records that hit's revision, or when neither
  the read nor any hit of the ref records a revision, as in a file trace.
  It is a direct read when every hit of the ref records a revision and none
  is the read's. Otherwise only one side records a revision, as when an
  unversioned CLI Find is followed by a versioned Read. Such a read is
  neither the hit's read nor a direct read. The hit stays in the search-hit
  denominator and the read joins no denominator. `other_adopted`
  counts adopted refs seen only through other
  operations, such as an inventory, and has no denominator. Use evidence
  is bound to the event it names: an archive review's `event_id`, an
  optimization log's capture `context_id`, or the observations before a
  caller-reviewed decision line. Evidence without such a locator matches
  every observation of the ref. Evidence whose locator names no
  observation of the ref counts under `attribution_unknown`. An observed
  hit or delivered read outranks an
  unverified read, which outranks other operations. If the cited
  observations include both a search hit and a direct read, or include a
  read whose revision relation to the hits is unknown, the ref
  counts under `attribution_unknown` and is credited to neither. All
  counts are deduplicated by ref. One ref can appear in more than one
  denominator when the round observed different revisions of it. Use is
  recorded per ref, not per revision.
  `unique_hit_revisions` counts distinct `(ref, revision)` pairs among
  search hits. It is null when coverage is not complete or any hit has no
  recorded revision; `rg` hits carry none. The `state` of the search-hit
  and direct-read parts is `unknown` when coverage is not complete or
  `attribution_unknown` is nonzero, `not_applicable` when its denominator is
  zero, and otherwise `complete`. The record stores no rate. The
  dashboard derives a percentage only for a `complete` part, never shows 0%
  for a zero denominator, and shows "Not recorded" for earlier records without
  this block. These figures are associations; they do not establish causal or
  performance credit.
- In **Knowledge trace**, **Managed search attempt tokens** shows the input,
  cached input, uncached input, output and total from each retained caller usage
  export. The round filter includes each settled attempt, including separate
  service retries under the same round number. Follow the receipt path in the
  session directory to inspect the recorded source. Verified counts stay visible
  when a receipt has missing fields. Missing or unverifiable values show
  **Unknown**, and a recorded zero shows **0**. Total requires both input and
  output. Uncached input requires input and a valid cached subset.
- Supply `--complete` only when the selected inputs cover every in-scope
  retrieval for the round. Otherwise only observed counts are known and
  `counts` is null. A complete round without a search has zero searches.
  With no inputs the command records missing coverage. A failed query or
  unresolved supported command also makes totals unknown. For example,
  `rg -C 2` without line numbers cannot reliably separate context text from
  matching filenames. A failed multi-file `cat` may have read only some
  operands. These commands retain an unresolved trace locator.
- Use and rejection apply to materials observed in the imported round.
  A decision based only on a previous round's material is outside this
  record's scope. The existing optimization log can supply evidence when
  its iteration references the exact verified capture. If that log claims
  use of a selected item whose text was omitted, the record retains the
  claim under `conflicts`. Counting it as used requires separate evidence.
  For a decision recorded
  in an assistant message, a reviewer can pass `--used REF LINE` or
  `--rejected REF LINE` with the actual material ref and the JSONL line of
  the relevant message. This explicitly attributes use; the importer validates
  the locator and requires a material observation before the decision. A flag
  referring only to an unordered capture stays under the material's
  `declarations`, with `reason: observation_order_unknown`; it does not count
  as adopted. Use archive review with a verified capture return to establish
  that ordered passage-to-decision link. Unattributed use stays unknown.
  Distinct use and rejection decisions for the same ref are both retained
  and it counts once as used. Candidate links carry the recorded evaluation verdict
  when present. `evaluation_state` reports the source file's status, including
  `missing` for an absent file and `corrupt` for invalid JSON.
- Serialize imports along with other campaign updates. Repeating an import
  rebuilds the snapshot without adding events. To attach a later decision or
  run, retain the same trace, start line, capture IDs and scope, and extend the
  end line if necessary before the next round starts. Separate rounds cannot
  claim overlapping windows or the same command event ID from one session,
  even when duplicate events appear in disjoint windows.
  Saved `--used` / `--rejected` claims survive reimport without repeated flags.
  An explicit flag for the same material and decision line replaces the saved
  status; claims at different decision lines remain distinct.
  An accepted declaration stays uncounted if an extended window only adds
  ordered observations after its decision; it does not block the closing import.
  Its reason becomes `no_prior_ordered_observation`: none of the currently
  orderable observations precedes that decision. This does not establish the
  order of a capture whose return is still unknown. With no orderable
  observations, the reason remains `observation_order_unknown`.
  If correcting the corpus root reveals an observation before that decision,
  reimport can establish adoption and clears the declaration's old reason.
  A newly supplied decision that precedes every observation is still rejected.

#### Cite a passage in the round reason

If a delivered passage changes a candidate or validation choice, explain that
choice in the round's existing reason and append `[use REF | EXACT SOURCE EXCERPT]`.
Use the material `ref` from `read` or the reference in the delivered context.
The read's `reference.path` is the receipt for `round --knowledge-ref`.
Pick a short verbatim excerpt on one source line that identifies the
passage. If a compact record includes a URL or private path on that same line,
the archive can retain just the cited excerpt when it survives redaction.
A round whose choice did not depend on a passage needs no citation.

For managed project and benchmark rounds, use the existing `--hypothesis`.
A local mask-memory experiment submitted this hypothesis.

> Sum the visible interval for each row as it is scored. The reported mask-retention failure made me choose immediate scoring over a cache of mask rows [use checkout:case.qwen-ascend-rejected-directions | NPU OOM.].

At round close, after the completed round response is in the rollout, run
the existing `evidence import-search` over that round. Use the start boundary
captured before retrieval and the end of the flushed rollout. A review file
with `task`, `corpus` and `"decisions": []` is enough for automatic alignment.
Include a `--context-id` for each standard Find and read capture returned in the round.
The importer locates matching managed JSON returns within the window for those
captures. It locates the submitted hypothesis from the round call and verifies
the round receipt. The return containing the source passage must precede the
round call. If the round ran asynchronously and its final output was clipped,
read its short receipt after completion and include that call and its return
in the same window:

```sh
inferrsi session status --session "$campaign" --round-receipt 1
```

Both session modes accept the same options. The
receipt identifies the original submitted observation by its path and digest.
The original round call still determines when the decision was made. A receipt read
after a historical window supplies no evidence inside that window.
Evaluations with a per-attempt service instance retain knowledge in their own records.
See the [record formats](guides/service-reuse-campaigns.md#records-compatibility-and-validation).

For a manual campaign, put the citation in the existing log's round
`rationale` or `decision.reason`. State that same reason in the conversation
when making the choice, then retain it with `evidence log` before closing the
round. The log receipt binds the reason to the round and the assistant message
establishes its position.

The importer saves a verified match as the usual passage-to-decision
association. It leaves unverifiable citations as declarations with a reason.
A Find hit, a read without an explicit citation, an ambiguous excerpt or a
missing or truncated return cannot establish this association. This evidence
documents how a choice was explained. Evaluation evidence governs results and
improvement claims separately.

#### Archive evidence for readers outside the session

Use `--archive-review review.json` on the same import when a campaign calls
for independently readable evidence. Use the historical knowledge directory
as `--knowledge-root`. In the review file, identify the repository, revision
and repository-relative directory from the experiment's frozen inputs. These
are caller-declared source coordinates. The importer obtains the passages
from the recorded tool return, so it can also handle a corpus that the host
copied into a temporary directory.

For example, this reviewer input links a visible match to a passage of the
agent's actual decision. The line numbers for the event and decision locate
records in the private input. The `passage_line` field locates a line in the material.
Use a verbatim, contiguous decision excerpt. The importer checks the cited
event, passage and message before recording the reviewed relation.
For a direct `read`, use its command event line as `event_line`, its returned
qualified `ref`, and the entrypoint or `content_resource` as `passage_path`.
Count `passage_line` from the first line of the decoded resource body. Find
hits alone provide no passage for a reviewed decision.

```json
{
  "task": "Decide what to check before combining three Qwen Ascend optimizations.",
  "corpus": {
    "repository": "InferMatrixLab/InferRSI",
    "revision": "f6d200775d554d08fb73673833611dd6ac02d14b",
    "root": "src/inferrsi/data/skill_library"
  },
  "decisions": [{
    "use": "used",
    "ref": "casebooks/inference/inference-optimization-casebook/cases/qwen-ascend-rejected-directions.md",
    "event_line": 73,
    "passage_line": 18,
    "decision_line": 108,
    "decision_quote": "报告称 **RoPE + VAE fastpath + 融合 attention 在初始化时 OOM**，并建议先盘点初始化驻留。因此这是这次组合的首要风险，应先做资源检查，再决定是否进入组合试验。"
  }]
}
```


The `root` in this example is the path that existed at the pinned revision
`f6d200775d554d08fb73673833611dd6ac02d14b`. A post-K02 revision of the same
repository uses `src/inferrsi/knowledge/data/skill_library`. The importer
still takes the readable corpus from `--knowledge-root`, not by opening that
recorded path.

```sh
inferrsi evidence import-search --directory "$campaign" --round 1 \
  --trace "$trace" --lines "$FIRST" "$LAST" --knowledge-root "$corpus" \
  --archive-review review.json --complete
```

The command keeps `search/round-1.json` as the local window record and
returns the portable file `search/archive/round-1.json`. The latter embeds
the evidence selected by this review. Supply all intended decisions on each
archive import. Existing `--used`, `--rejected` and optimization-log claims
retain their local meaning. In the portable record they appear under
`declarations`, including saved flags restored from the local round record.
They do not count as reviewed adoption in the archive. Reviewed passage-to-decision
links appear under `materials[ref].evidence` and contribute to its adopted-material count.
If a source excerpt was redacted, its root normalized, or its text shortened,
the adoption entry also carries `passage_redacted`, `passage_root_normalized`,
or `passage_truncated`, respectively. Its `passage_text` is then a transformed
display excerpt, not an unchanged quotation of the source line. The decision
quotation must still match the assistant message exactly.

In the portable file, inspect the model-visible tool return and its
passages before the adoption entry. A search can match three lines of one
file and still count as one material hit. A reviewed decision can use one
of those lines. Hit counts include references the command matched or the Indexer
selected. Use each event's `delivery` to see which of those references can
be placed in the agent's return. A material marked `ref_visible` has a
confirmed reference but no archived content excerpt for that material. A zero `observed.used` means there were no
reviewed positive uses. Each unattributed material retains `use: unknown`.
Runtime truncation describes what the agent received. Archival omissions
describe what the reader can inspect. An ambiguous host
return leaves delivery unknown. A verified Indexer capture establishes what
the Indexer prepared. Its campaign-relative source is the evidence for that
preparation. When a tool actually returned its rendered context, the review
file can also supply `"capture_returns": {"r1-diagnosis": 52}`, where 52 is
the line of the model-facing tool response in the round. Pass the corresponding
`--context-id r1-diagnosis`. Only complete resource blocks with matching
owner, revision, path and body count as visibly delivered. A return that just
names the capture file or prints its digest leaves delivery unknown.
To review the use of a delivered Indexer passage, use its return line as
`event_line`, the entry ID as `ref`, and its capture resource path as
`passage_path`. The one-based `passage_line` selects a line within that
resource. Cite the later assistant decision in the same way as for a file.

To include a round in repository evidence, copy the portable file to
`trace/evidence/<campaign-id>/search/round-1.json`. Retain the campaign-relative
paths to cited `knowledge/`, candidate and run artifacts, or document which
are unavailable in the published bundle. Review the generated text,
commands and referenced artifacts under the [privacy rules](privacy-security.md).
The raw Codex rollout stays local. A missing candidate is expected for a
decision-only exercise. See the [Qwen round archive](../trace/evidence/search-attribution-qwen-s2-b1-20261110/README.md)
for the generated evidence and its interpretation. To follow one material across
events and then see its reviewed uses, set `record` to the portable JSON:

```sh
ref=casebooks/inference/inference-optimization-casebook/cases/qwen-ascend-rejected-directions.md
jq --arg ref "$ref" '{
  returns: [.events[] | {event: .id, action, query,
    passages: [.delivery.passages[]? | select(.ref == $ref)]}
    | select(.passages | length > 0)],
  decisions: .materials[$ref].evidence
}' "$record"
```

### Record the optimization story (campaign trace)

Use `evidence init --profile-first` for a new profiled campaign, or set
`"review_layout": "profile_first"` in an existing `campaign.json`.
To revisit an optimization, pass its original campaign directory to
`inferrsi dashboard --input`. In both the live page and the offline export,
follow **实验与原始证据 ↓** to the campaign details.
**Profile captures** (`#profiles`) opens the request timeline, **Experiment
trace** (`#trace`) opens the timestamped steps, and **Knowledge trace**
(`#knowledge-navigation`) opens the retrieval history. Select a capture to see
its query, returned items and recorded use. The experiment trace includes model
calls when their boundaries were recorded.

The profile review groups absolute candidate measurements by workload, metric, scope
and statistic. The axis follows the observed candidate values. Baseline and target values
are available in the point evidence. Select a round beside the chart to open that run’s
changes and measurements. Each profile has separate disclosures for its prior searches
and timeline. Open the review sections for the acceptance criteria, baseline
breakdown, target gap, per-round measurements, and adoption decisions. The expandable paired
reference chart uses native runs with paired medians. Adding external candidates leaves this
chart in place; their protocol-specific measurements appear in the absolute measurement view.
For example, a target latency reduction of 50%
is a 2× speedup. When there is one verified baseline profile, only runs
with its measurement signature share the speedup line and compete for its best
result. The round list identifies runs with different measurement conditions.
Cancelled runs retain their records in the round list.

Attach a complete, reviewed worker trace before the first trial. Store a
Chrome Trace Event JSON (plain or gzip) directly in the campaign's `profiles/`
directory. Write a small UTF-8 review, for example:

```json
{"title":"Warm worker request","phase":"baseline","round":null,"workload_id":"fixed-image",
 "comparison_key":"same-card-input-and-capture-boundary","takeaway":"Denoising dominates.",
 "next_action":"Measure the chosen kernels separately, then repeat the same request."}
```

```sh
inferrsi evidence attach-profile --directory <campaign> --id baseline \
  --source profiles/baseline.chrome.json.gz --review baseline-review.json
```

A reviewed profile can also include these optional fields:

```json
{"started_at":"2026-01-20T10:00:00Z","context_ids":["choose-scope"],
 "timing":{"basis":"CUDA events on the pipeline stream",
           "stages_ms":{"worker":51.4,"encode":7.1,"denoise":42.8}}}
```

Use `YYYY-MM-DDTHH:MM:SS[.fraction]` followed by `Z` or a numeric UTC offset
such as `+08:00` for profile and ledger timestamps. Fractions have one to six
digits. The reader also accepts the compact legacy form `YYYYMMDDTHHMMSS`
with the same fraction and timezone rules.

Use the caller-recorded profile start and only the IDs of knowledge
captures relevant to this profile. The reader shows a search as prior evidence
only if its capture verifies and its timestamp precedes the start time supplied
by the caller. The search view shows the
query, selection method, ordered results, what was loaded or used, omissions
and the original assembled context. A missing link stays explicit.

The stage history reads the reviewer’s `timing.stages_ms` values and clock
description (`basis`). The importer checks that each duration is finite and
nonnegative. The verified baseline breakdown stays visible alongside this
history. The table compares columns only within the same
workload, comparison key and timing basis. It leaves absent measurements blank,
preserves nested stages, and does not sum them or substitute HTTP medians.
Command durations for the experiment itself appear separately in round details.
Older captures without these optional fields retain their timelines.

The timing panel also orders experiment steps on a UTC clock. It reads InferRSI
run boundaries, per-trial measurement commands, validation, profile starts,
saved knowledge searches and review log versions. In a linked agent trace,
an `agent.request` and `agent.response` with a unique matching request number
in the same run and source produce a client-side call duration.
The headline span uses the earliest and latest bounds from execution tasks,
runs, runner steps, model calls, operations and profile requests. The full
timeline also includes search and review saves. Set
`provider_model` on the response to label the model. Concurrent calls may
overlap each other and the benchmark. Missing boundaries stay unmeasured.

For an external controller, save a reviewed UTF-8 `experiment-timing.json`
in the campaign root and place its SHA-256 in `campaign.json` as
`experiment_timing_sha256`. The document has this shape:

```json
{"schema_version":1,"campaign_id":"example","steps":[
  {"kind":"model_call","actor":"experiment agent","model":"example-model","label":"#1",
   "start":"2026-01-20T10:00:00Z","end":"2026-01-20T10:00:03Z",
   "basis":"Client send to completed response","round":1}
]}
```

Supported kinds are `experiment`, `operation`, `profile_request` and `model_call`.
Supply either or both timestamp bounds with timezone. The actor and timing
basis identify the observer and clock boundary. Include only additional
observations that are absent from native events. The file accepts up to
5,000 steps and 2 MiB. Keep raw prompts and transport logs local.


Repeat after a measured change, with a new ID, `"phase":"candidate"` and the
actual round number. Use the same comparison key only for the same hardware,
input, execution boundary and profiler configuration. Run ordinary validation
without the profiler. On attachment, the importer reads complete Chrome `X`
events with positive durations. Zero-duration events and other phases are
skipped. It records the source digest and writes a compact event table. Its fields
are lane, event name, start and duration; raw event arguments are not served.
Trace labels themselves can identify a workload: review them before sharing.

A campaign accepts up to 16 captures. Each source file may occupy at most
64 MiB on disk (compressed size for `.json.gz`). The importer limits the
decoded stream to 2³⁰ characters and accepts up to 2,000,000 input events
and 512 distinct duration-event lanes. The uncompressed compact event table
is limited to 128 MiB.

The compact table preserves each complete event name. Overview labels longer
than 220 characters are shortened, and GPU statistics use the original name
for aggregation and matching across captures. To recover names truncated by
an older importer, reattach the original trace under a new capture ID.

When Chrome trace captures are present, the timeline covers the capture's full
time range on its recorded stage, CPU and GPU tracks. The initial view shows
one representative track per type, selected by summed event counts across
the full time range. The track toggle reveals the remaining lanes. Each track shows the
density of overlapping timed events and a selection of long events. Drag over
a range to zoom, pan with the slider, or select an event to inspect its timing.
Captures with the same comparison key report their individual spans.
In a live dashboard, **Expand full timeline** loads the capture's complete
event table on demand. Live overview refreshes reuse verified source hashes
while file identity, size, mode and timestamps match. Opening the full event
table rechecks the selected source and the compact table against their recorded
SHA-256 digests. Under **Capture scope and source files**, the offline
view accepts either the saved event table or the original Chrome trace.
The browser verifies the file's SHA-256 and renders every timed `X` event.
The file stays local. Use the compact event table or open the source in
Perfetto if the source exceeds the browser's 384 MiB decompression limit.

In the round trace, `applied_skills` records the name and takeaway of each
skill actually used. Verified retrievals, original inputs, hashes and events
open under round details. A `diagnosis` with scope `baseline_request` or
`denoiser_step` supplies the profile table when its `source_sha256` matches
the attached profile artifact. The gap uses the acceptance baseline measurement.

The shared **Knowledge retrieval and evidence navigation** panel explains actual
entry points, recorded ranking and assembly, and local v1/portable v2 search
records. It links explicit round/candidate/run identities in both layouts and
preserves active selections during live refresh. See the [retrieval contract and
integration guide](guides/knowledge/knowledge-retrieval-trace.md) for standalone captures,
compatibility, historical gaps and the offline synthetic example.

The **Optimization story** section is the campaign-level trace a reviewer reads
to understand the whole optimization: what knowledge was retrieved and why, the
declared search space and how it was narrowed, each round's hypothesis and
reason, the decision, and the success and failure summaries. It has two parts.

**1. Capture the knowledge context while working.** Run Find in the manual
campaign. Give the search a fresh ID, then run the scoped read returned for
the hit whose body you need.

```sh
inferrsi find '<WHAT_THE_PROFILE_SHOWED>' --session <CAMPAIGN_DIRECTORY>
```

The search record identifies the hits. The read records which revision and
resource were returned. Use `--knowledge-ref` when a managed round actually
uses a delivery. In a manual campaign, enter the read and its use in the
optimization log below. The dashboard verifies retained resources and assembled
text against their recorded hashes. A hash establishes byte consistency.
The campaign root and its `knowledge` directory must remain trusted and stable
while reading or writing. Captured text comes from the selected knowledge
sources; review it before sharing if a store or checkout source was added.

**2. Record the optimization log.** Write a JSON log (`schema_version: 2`) and
record it with `evidence log`. Every call adds a numbered version
(`optimization-log-vN.json`) and an entry in `optimization-log.jsonl`; earlier
versions remain. The latest version is shown only when its hash matches;
otherwise the dashboard reports the problem instead of silently falling back.

```sh
inferrsi evidence log --directory <CAMPAIGN_DIRECTORY> --file <LOG_JSON>
```

To show a retrieval in **Run review**, list its ID in the matching iteration's
`context_ids` and its capture hash in `knowledge`. Record this log as soon as
the candidate is registered. The round then shows the search request, hits,
files included, omissions and declared uses above the assembled round input.
If the round input quotes a skill directly from a checkout, include its
`SKILL.md` path, line locator and revision in the trace's context sources.

| Field | Content |
| --- | --- |
| `goal` | `statement`, `metric`, optional `baseline`, `target`, `constraints` |
| `knowledge[]` | `context_id` and `sha256` of a capture, `stage`, `purpose` (why it was retrieved), `used_refs`, `takeaways`, optional `rejected_refs[]` with `ref` and `reason` |
| `search_space` | `state`, `missing_reason`, `dimensions[]` with `id`, `name`, optional `rationale`, and `options[]` (`id`, `description`, `status` = `tried`/`pruned`/`untried`, `reason`, optional `source_refs`) |
| `iterations[]` | `round` (increasing), `hypothesis`, `rationale` (why this optimization), `knowledge_refs`, optional `context_ids`, `observations`, `next_step`; `candidates[]` with `candidate_id`, `option_ids` (`<dimension>.<option>`), `why`, optional `expected`; `decision` with `outcome` (`adopted`, `rejected`, `rolled_back`, `no_gain`, `noise`, `pending`), `reason`, optional `candidate_id` |
| `summary` | `state`, `missing_reason`, `successes[]` and `failures[]` with `text` and `evidence` (`candidate:<id>` or a knowledge ref), failures may name a `cause_stage`; `lessons`, `limitations` |

Set `reviewed_by_caller` to true only after reviewing the text for private
values. Validation errors name the offending field.

The narrative is caller-authored. The dashboard does not verify reasoning; it
resolves every reference and lists each disagreement under **Narrative vs
evidence**:

- a cited knowledge ref that no capture retrieved, or that search selected but
  whose text was omitted from the context;
- a decision that differs from `rounds.jsonl`, or an adopted candidate whose
  recorded outcome is not an improvement;
- a search option marked `tried` that no round tried, or the reverse;
- a candidate whose run evidence is missing or unreadable, and a summary that
  cites a run before its outcome is recorded; candidate metadata alone is not a run;
- a success whose evidence did not improve, and a recorded failure, regression
  or rollback that no failure summary cites;
- a capture that is missing, edited or fails its hash checks (its text is withheld).

A recorded iteration indicates available run evidence, not a completed result.
For example, an in-progress run may have no recorded outcome; a success or
failure summary citing a run with no recorded outcome is flagged.

### Per-candidate narrative (schema version 1)

The dashboard can show the assembled knowledge text and the caller's account of
the search and optimization process for each candidate. Collect this while
performing the work; old run logs and request hashes cannot reconstruct an
unrecorded context or reasoning. The runtime does not intercept an unrelated
agent or prove that a model received a prepared context.

First save the exact assembled context that was prepared for the agent. For
example, `inferrsi knowledge read --format markdown ... --output <CONTEXT_FILE>` writes the text
produced by that operation; a host agent that combines other material must save
its own final assembly. Inspect the complete file and the narrative for
credentials, private values and unrelated material **before** recording. If a
safe copy omits or redacts anything, mark its state and explain the gap; do not
call it the complete original. Public source attribution may be retained.

Create a UTF-8 JSON template like the following. Every field shown is required
except `round`, `run_id`, and `event_ref`. Values below are illustrative; record the actual search,
attempts and conclusions, including failures and omissions. Set
`reviewed_by_caller` to true only after reviewing the template and context.

```json
{
  "schema_version": 1,
  "reviewed_by_caller": true,
  "campaign_id": "<CAMPAIGN_ID>",
  "candidate_id": "<CANDIDATE_ID>",
  "round": 1,
  "run_id": "<RUN_ID>",
  "context": {
    "state": "complete",
    "text": "",
    "queries": ["<ACTUAL_QUERY>"],
    "sources": [
      {"ref": "<SELECTED_REFERENCE>", "revision": "<REVISION>", "locator": "<RESOURCE>"}
    ],
    "missing_reason": ""
  },
  "search_space": {
    "state": "partial",
    "selection_rules": ["<CRITERION_USED_TO_CHOOSE_AN_OPTION>"],
    "items": [{"id": "option-a", "description": "<CONSIDERED_OPTION>"}],
    "missing_reason": "<WHAT_WAS_NOT_RECORDED>"
  },
  "steps": {
    "state": "partial",
    "items": [
      {"sequence": 1, "kind": "attempt", "action": "<ACTION>",
       "motivation": "<WHY>", "outcome": "inconclusive", "result": "<RESULT>",
       "search_id": "option-a",
       "event_ref": {"source": "events", "line": 1, "sha256": "<EVENT_FILE_SHA256>"}}
    ],
    "missing_reason": "<WHAT_WAS_NOT_RECORDED>"
  },
  "summary": {
    "state": "partial",
    "successes": ["<SUCCESS_OR_OBSERVATION>"],
    "failures": ["<FAILURE_OR_ROLLBACK>"],
    "limitations": ["<EVIDENCE_LIMITATION>"],
    "missing_reason": "<WHAT_WAS_NOT_RECORDED>"
  }
}
```

Each section state is `complete`, `partial` or `redacted`; partial and
redacted sections require a nonempty `missing_reason`. The context text must
be nonempty when complete. Empty lists indicate no entries were supplied.
Source revisions and locators are caller-provided; use an empty string when
unknown. Search-space entries describe options, not necessarily attempts.
Steps have increasing sequence numbers, kinds `observation`, `attempt`, or
`decision`, and outcomes `succeeded`, `failed`, `inconclusive`, `skipped`,
or `not_recorded`. The `search_id` field is required; leave it empty when
there is no linked option. An optional `event_ref` names the `events` or `agent_trace`
source, its one-based line number and the source file's SHA-256; a jump is
offered only when that exact linked event and hash are present. Narrative
conclusions are not experiment verdicts. If `run_id` is omitted, the snapshot
is candidate-level and is not asserted to describe the selected run.

Insert the complete, reviewed context file without manually escaping or
truncating it; this creates a **new** snapshot and never overwrites an existing
file:

```sh
inferrsi evidence assemble-trace --directory <CAMPAIGN_DIRECTORY> \
  --template <TRACE_TEMPLATE_JSON> --context-file <REVIEWED_CONTEXT_FILE> \
  --output optimization-v1.json
```

Use `--optimization-trace optimization-v1.json` with `evidence record`.
An existing candidate record may instead contain an explicit
`optimization_trace_ref` with the snapshot filename and SHA-256:

```json
{"path": "optimization-v1.json", "sha256": "<SNAPSHOT_SHA256>"}
```

The CLI does not update an existing candidate's reference; use a new campaign
record or explicitly update the record and its hash. Preserve earlier snapshots.
After modifying a referenced file its hash no longer matches, so it is
withheld rather than silently displayed.
Alternatively, a caller may create the complete JSON itself. The entire JSON
snapshot is limited to 2 MiB; larger snapshots are rejected, never silently
truncated. Trace snapshots must be single files directly in the campaign root.
Treat the campaign root itself as a trusted directory that is not concurrently
replaced. IDs, optional round/run, filename and SHA-256 are
checked before the content is shown. Source references in the narrative remain
caller assertions; inspect the separate evidence artifacts for measured claims.

To explain a candidate, pass `--details-json <FILE>` to `evidence record`.
Supported fields are filtered and saved in the candidate record. The JSON can
contain these optional fields (text is caller-supplied, not inferred or verified
by the dashboard):

```json
{
  "change_kind": "code",
  "summary": "Reuse a recorded decode path",
  "hypothesis": "Reduce launch overhead",
  "benchmark": "Describe the workload and measurement method",
  "accuracy": "Describe the dataset, checks and recorded result",
  "commands": [
    {"label": "Candidate server", "argv": ["python", "-m",
     "vllm.entrypoints.openai.api_server", "--speculative-config",
     "{\"method\":\"mtp\",\"num_speculative_tokens\":1}"]}
  ],
  "code_locations": [
    {"scope": "engine repository", "path": "src/example.py",
     "line_start": 10, "line_end": 15, "revision": "abcdef1234567",
     "note": "Recorded change location"}
  ]
}
```

`change_kind` may be `code`, `configuration`, `mixed`, or `other`. Locations
must be relative to the caller-described scope; optional line numbers and
revision are not independently checked against a repository. A configuration
change may have no code location. Existing candidate records can include the
same `details` object. The recorder stores supplied commands only after
conservative argument filtering; their displays are not runnable commands.
Text fields receive basic redaction, which is not a general anonymizer, so
callers must still supply only information safe to retain and share. Additional
commands and their labels are caller-supplied and do not prove execution.
Missing notes or locations are shown as not recorded.

Record one decision for a round with `inferrsi evidence decide --directory
<CAMPAIGN_DIRECTORY> --candidate <CANDIDATE_ID> --round <ROUND_NUMBER>
--outcome <OUTCOME>`. Existing decisions are not overwritten.

```text
<CAMPAIGN_DIRECTORY>/
  campaign.json
  rounds.jsonl
  summary-chart.json                 # optional, explicitly recorded chain
  optimization-v1.json               # optional, reviewed narrative snapshot
  candidates/<candidate_id>/
    candidate.json
    agent_trace.jsonl                # optional, explicitly referenced and hashed
  runs/<run_id>/                     # existing InferRSI run artifacts
```

`campaign.json` may include `campaign_id`, `synthetic`,
`goal.target_improvement_pct`, `noise.band_pct`, and `stages_declared`. The goal is supplied by the
campaign's acceptance issue, not a dashboard default. Mark demonstrative data
with `"synthetic": true` so the page displays its synthetic-data banner.
An undeclared stage is marked `not_applicable` when `stages_declared` is supplied;
otherwise a stage with no recorded events is marked `stage_not_recorded`.

Each `candidate.json` may provide `candidate_id`, `title`, `round`, `run_id`,
`agent_trace_ref`, `optimization_trace_ref`, and `profile_ref`. An explicit reference is an object with a
campaign-relative `path` and the file's SHA-256 in `sha256`. Missing references
can instead specify `state: "missing"` and `missing_reason`. Paths escaping the
campaign, including through symlinks, are rejected. A missing hash or hash
mismatch is shown as missing, and its file is not read as a trace.

`rounds.jsonl` contains one JSON object per round with an integer `round` and
may include a `decision` object with `candidate_id` and `outcome` (including
`rolled_back`).
Agent trace JSONL can contain the existing `agent.*` event types and the
optional `stage` field (`diagnosis`, `knowledge`, `search`, `execution`,
`validation`, or `review`). An agent integration can pass an opt-in
`inferrsi.harness.records.campaign_trace.CampaignTrace` instance as its existing event
callback; it appends the original event with time and caller-supplied IDs. The
caller associates the completed trace with `agent_trace_ref` using its SHA-256.
The dashboard links a pre-run event when its campaign and uniquely identified
candidate match; any supplied run and round must also match. Events with
incomplete or ambiguous identity remain visibly unlinked and do not count as
stage coverage or tool calls. Explicit mismatches are not attributed.
The callback does not allocate IDs or intercept unrelated agents. It writes the
event object supplied by the caller verbatim: callers must remove secrets and
private material before invoking it, and protect the trace file itself.
Existing runner phases are mapped to execution and validation. The dashboard
reads allowlisted event metadata, including recorded request counters, token
usage, tool names, file manifests, hashes and selected check/benchmark receipt
fields; it does not independently verify a receipt or include raw agent
requests, arbitrary event messages, environment data, or raw logs. Runner and
agent events retain their source and line number. The review export orders event references by timestamp, with untimed records last.
For recorded execution events it identifies expected logs and their hashes,
without embedding their contents. Trace line numbers and artifact references
can be included in a local review export, including references attached to
visible events. Missing agent tool-call events and
corrupt round-record line numbers are also shown explicitly.

The performance overview and **Successes and failures** share the
[experiment measurement projection](dashboard/dashboard-experiments.md), chart renderer,
filters and selected identity. They show absolute metrics by recorded round,
explicit order or real timestamp. Compatible configurations connect; unknown
comparability, repeated runs and missing measurements are kept explicit.
Events occupy their own lane and never become zero measurements. Original
summary text, limitations, lessons and partial state remain expandable.

The dashboard also plots recorded terminal events and stage events on a shared
UTC time axis. Results without a terminal timestamp are omitted from that plot;
failed runs without a measurement appear in a separate no-value row. Stage dots
mark events, not inferred durations. A common recorded noise band and target
are shown when available, with distinct quality-failure, failure and rollback
markers. Unrelated candidate measurements are not joined into a cumulative line.

## Interpretation and limits

- Best gain includes only completed runs with a PASS or FAIL verdict, a supplied
  quality command with a recorded zero exit code, verified source integrity,
  and no recorded rollback. Successful validation
  covers only that command, not untested quality properties.
- Multiple measured runs are summarized together only when their declared model,
  model revision, workload, scenario, backend, verified physical CUDA device,
  driver, host platform, target Python/packages, baseline source snapshot,
  baseline and validation commands, comparison scope, metric, unit and direction
  agree. Otherwise the aggregate is withheld. Experiment curves retain separate
  compatible groups and independent points with explicit reasons. Private device
  identity is used only for the comparison and is not included in the export.
  Cross-run comparison for other device backends is currently withheld.
- Noise uses the campaign's declared band, or the larger recorded trial range
  when no band is supplied. It is descriptive; statistical significance is not
  established.
- Diagnostics currently cover recorded execution failures, rollbacks, noisy or
  regressed measurements, and a quality failure accompanying a positive
  measurement. Missing stages are not diagnosed as
  successful. Profiling interpretation, automatic root-cause attribution,
  automatic capture of unrelated agents and framework write-back are not implemented.
- The time chart does not infer durations or result timestamps when they are
  missing. Noise bands that
  differ across candidates are not represented as one shared band.
- The review button creates a local Markdown download and displays its content
  for copying if a browser blocks downloads. It does not send or publish it.
- The selected candidate shows the recorded baseline, candidate and validation
  command argument structure from `run.lock.json`, with its source hash. Unknown
  options and argument values, directories, credential-like options, inline
  shell scripts and environment assignments are deliberately hidden. Python
  script basenames may remain visible. Numeric `--gpu` ordinals and
  `--candidate` values matching a displayed campaign candidate ID may also be
  shown. Review these identifiers before sharing. These displays are not runnable
  commands. Caller-supplied benchmark and accuracy descriptions state what was
  measured; they are not independently verified. A validation exit code does not
  establish an accuracy result when no result was recorded.
- Overview statistics show all candidates. Experiment workload/metric/axis filters
  are shared between the overview curve and summary. The candidate, run and stage
  filters select the run review and candidate rows.
- Existing non-dashboard files and symbolic-link outputs are never overwritten.

## Privacy

The exporter does not traverse and link the entire run tree. It reads known
records and explicit references, escapes data before embedding it in HTML, and
withholds raw logs, environments and arbitrary command arguments. Explicitly
reviewed optimization trace snapshots are embedded with their supplied text;
the exporter does not automatically sanitize that text. Common addresses, URLs, paths and
credential-shaped strings in displayed labels are replaced, but this is not a
general anonymizer. IDs, relative artifact names and review text can still
identify a person or contain secrets. Inspect and sanitize the actual HTML,
screenshots and exported Markdown before sharing them; follow
[privacy and security](privacy-security.md).
