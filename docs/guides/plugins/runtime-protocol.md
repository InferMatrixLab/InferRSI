# Plugin runtime protocol

Native plugins enter the bundled runtime through its CLI. Query its supported
operations before choosing a versioned operation:

```text
python -X utf8 <installed-launcher> plugin capabilities --json
```

Source and wheel installations also support `inferrsi plugin capabilities --json`.
Discovery needs no project configuration, network, remote connection or execution
authorization. It inspects the current runtime's installed YAML dependency and
does not start a task. `--plugin-info` retains its existing launcher/interpreter
and bundle information; capability discovery is a separate command.

```json
{
  "protocol_major": 1,
  "protocol_minor": 0,
  "runtime_version": "<runtime-version>",
  "content_sha256": null,
  "operations": [{
    "id": "task.preview",
    "effect": "read_only",
    "input_schema": "inferrsi.task.v1",
    "output_schema": "inferrsi.task-preview.v1",
    "available": true,
    "reason_code": null
  }]
}
```

All shown fields are required. `protocol_major` is integer 1 and `protocol_minor`
is a nonnegative integer. The runtime version is a nonempty string. A bundled
launcher supplies the version and content identity from its runtime manifest:
`content_sha256` is then 64 lowercase hexadecimal digits. Source/wheel invocations
without a bundle identity report `null`. A missing or malformed bundled digest,
or a runtime version mismatch, fails with exit 2; it does not fall back to a
source identity. The digest identifies bundle content, not project authorization
or a fresh integrity audit of all installed files.

Operation IDs are unique. Each operation's ID, input/output schema identifiers
and effect are nonempty strings. `available` is boolean; an available operation
has `reason_code=null`, while an unavailable one has a nonempty machine code.
Without importable PyYAML, discovery still exits 0 and reports preview as
`available=false, reason_code="missing_pyyaml"`.

The initial operation list contains only `task.preview`, using file or
[stdin task input](../task-input.md#preview-inline-input). Runtime availability
is only one prerequisite: the host must support the operation and input location,
and the current session must authorize access. In particular, this local runtime
response does not grant DSH SSH support or task cancellation.

Adapters must reject an unknown major, and call only recognized operation IDs,
schemas and effects. Compatible minor versions may add fields and operations
that older adapters ignore. Unknown-command errors from old bundles may select
their existing file preview; malformed responses and unknown delivery state are
not evidence of an old bundle. Native adapter integration and host acceptance
are tracked separately from these runtime contracts.

## Opt in to Find and Read

Ordinary local Find and pinned Read still work without a session or a new
approval. The `local_library` requirement includes a source checkout. Only
condition-aware record decisions (`--purpose`) need an installed
knowledge generation. Building a plugin with only the runtime does not create
one. Use the same approved execution location throughout a lookup.

```text
inferrsi plugin capabilities --operation-modes --json
inferrsi plugin invoke standalone_local find "CUDA graph replay" --limit 3
inferrsi plugin capabilities --operation-modes --session DIR --json
inferrsi plugin invoke session_bound find "CUDA graph replay" --session DIR --limit 3
```

For a bundled Codex or local DSH launcher, replace `inferrsi` with
`python -X utf8 <installed-launcher>`. Send arguments as a vector. To open an
item, prepend the same three arguments (`plugin`, `invoke`, the selected mode)
to its entire `read_args`. Do the same for `next_read_args` when present.
Keep the revision, budget and binding intact. No command strings or secrets
are needed. DSH SSH has no discovery or invocation route for these modes.
Keep the existing remote allowlist even if a local bundle supports a mode.

The opt-in v1.2 response adds `operation_modes_schema=1` and an
`operation_modes` array. Each group has one stable `id` (`knowledge.find`
or `knowledge.read`) and a `modes` array. The runtime generates and checks
both from [one contract](../../../src/inferrsi/apps/cli/operation_modes.py).
The legacy `operations` IDs are disjoint. The separate guidance switch and
`knowledge.directory` do not enable either operation.

| Mode | Input and output | Effect and requirements |
| --- | --- | --- |
| `standalone_local` | A local query returns pinned matches. Read takes a pinned target and returns a material slice. | `read_only` against the current local library. No session creation. |
| `session_bound` | A scoped query returns matches with a search receipt. Read also needs the current search reference and retains its own receipt. | `session_write` subject to the session's source policy, diagnosis, generation and remaining budget. |

Discovery with `--session DIR` selects a context without opening that directory.
`available` describes the handler in that context. It grants no access.
Hosts with a task must suppress standalone actions and supply the actual
session. An unrelated CLI process cannot infer another process's restrictions.
Use environment isolation when required. Both modes disable external search.
For a new task, repeat Find and Read inside it. An old reference, including
one from an earlier condition epoch, cannot authorize a new read.

Each invocation discovers and validates again at the selected launcher. Do
not reuse discovery across installs, locations or reconnects, even for equal
versions or null digests. To require a particular bundle, insert
`--expect-runtime VERSION SHA256` before the mode. An unknown digest cannot
satisfy a pin. Require major 1, minor at least 2, schema 1, unique IDs and
modes, and the selected mode's exact effect, schemas and versioned
`requires` list. Ignore additive fields. A missing session reports
`session_required`. Unknown requirements disable the affected mode.
On rejection (exit 2), stop. Never retry through the directory, v1 or a
different location. If delivery is uncertain, inspect existing receipts first.

An explicit local Find can include `scope_hints`. These summarize only
warnings already released on this page. Single known conflicts indicate
evidence outside scope. Unverified fields can reflect a range, a missing
declaration or incomplete input. Mixed or unfamiliar causes only advise
checking sources. No hint identifies a filtered item, asserts applicability
or asks the caller to change facts. No hint also proves nothing about coverage.

## Optimization components

The default response above remains protocol 1.0. A host that understands
the extension can select `INFERRSI_AGENT_GUIDANCE=1` for each invocation of
one task. The Codex `inferrsi-autonomous` Skill sets it on its own launcher.
Keep it unset for legacy clients. The runtime never saves the preference.

`plugin capabilities --json` then reports protocol 1.1, a `skill_reference`
relative to the installed `skills/inferrsi` directory and a `cli_actions`
array. Each action describes its component, stable ID, command, purpose,
effect, prerequisites (`requires`), input synopsis and result (`returns`).
These are CLI bindings, separate from the versioned adapter `operations`.
Inspect command help for the full argument contract. The runtime still checks
task permissions, frozen inputs, budget and current state on every operation.

| Component | Purpose | Possible effects |
| --- | --- | --- |
| Session | Inspect status or a verified round, wait, recover, refresh or resume | Observation, local CPU replay for status hints, session writes or device work |
| Knowledge | Expose authorized text files and cite individual selections | Session writes |
| Profiler | Summarize an existing capture or request a permitted capture | Offline CPU or device work |
| Analyzer | Compare profiles and retain a measured diagnosis | Offline CPU or session writes |
| Evaluation | Measure the baseline, screen or evaluate candidates and independently retest | Device work |

With guidance alone, `session start` and `session baseline` preserve all original
top-level fields and may add a sibling `agent_guidance.performance_diagnostics`
when a managed baseline becomes available. With Trace also enabled, look for
the same optional field in the existing guidance envelope beside `receipt`.
See [baseline interpretation](../../../src/inferrsi/optimization/README.md#baseline-diagnostics).
The view uses the current search summary and never initiates a capture.

With guidance enabled, `session diagnose` can attach an
[assessment before editing](../../../src/inferrsi/optimization/README.md#before-the-first-edit)
at `agent_guidance.optimization`. An authorized session-bound decision Read
can attach a check at `agent_guidance.advice` with its `item_revision`. Both
commands preserve the original top-level fields with either trace setting.
The Read keeps its original content and byte count. Omit the hint if the
remaining view budget cannot cover it. Delivery audits reconstruct the
canonical Read only when the optional field exactly matches the check derived
from the actual item. This records visibility, never adoption.

Keep the same host settings throughout a task. With both settings, the first
qualifying check reserves a guidance event in the existing local journal
before presentation. A repeat under the same diagnosis, target, knowledge
generation, item revision, round and reference consumes no new reminder.
A busy or full journal may suppress the check. A broken output stream can
lose a reserved hint. Deleting the journal also removes the deduplication
record. Guidance alone writes no marker. It considers only the first eligible
delivery of the material within the proposal using retained Read receipts.
Consequently, switching settings mid-proposal can suppress or repeat a check.

After a [settled attempt](../../../src/inferrsi/optimization/README.md#after-settlement),
a host with `INFERRSI_AGENT_GUIDANCE=1` and Trace off can request
`agent_guidance.optimization` beside the original fields. Set
`INFERRSI_AGENT_SETTLEMENT_ADVICE=1` in the environment of the individual
`session round` command. The setting has no effect without guidance and
is never saved in the plan. Omit it for the original untraced response.
With guidance and Trace both enabled, a settling round or an authoritative
`session wait` can carry the assessment beside `receipt` automatically.
Only a committed, current result qualifies. A submission,
timeout or measurement preview can still carry normal progress. A request
for a measurement may already return a settled result. Check `reached` and
`authoritative`. With or without an explicit `--attempt`, the returned
attempt must match the current settled record. An explicit ID must also match.
An asynchronous round can settle during its first poll. That round uses
the same checks as a settled wait and can deliver the assessment immediately.
A later traced wait cannot repeat an admitted action. A multistage
pre-check can also commit a rejection before launching the worker. In that
case the round returns the assessment directly and no wait is required.
Feedback requires an active session. After a reference refresh, a failed
attempt may leave `submit_current_conditions_candidate` as the next action.
The assessment can suggest a check while both time and rounds remain.
The service still requires acceptance under the current conditions.

The Read journal also deduplicates settlement offers per attempt and reference.
A result without a search step can appear once. If profiling credit restores
time, one subsequent action is possible. An admitted action blocks both kinds
of later offers. If the action becomes stale after admission, the optional
`optimization` object keeps the assessment with `action_withdrawn: true`,
`search_available: false` and `advice: null`. Follow the current session
before acting. Missing, truncated or busy journals and changed host
settings have the same limitations. A first eligible wait after enabling the
switches may be the first recorded offer. Guidance alone adds no wait marker
and leaves wait output unchanged. Reading status, old rounds and earlier
reference epochs cannot cause a new settlement recommendation. A wait on a
different runtime retains the recorded result without a new assessment.
The first eligible benchmark wait checks installed sources against the frozen
runtime identity, then checks that the session is still current. This local
scan can take longer than displaying the receipt. A recorded offer that
blocks the current request skips the scan on repeat. A missing marker never
grants permission to issue a suggestion.

For `session status --session DIR`, read the original status in `receipt` if the
wrapper is present. The adjacent `agent_guidance` object carries `schema_version: 1`,
evidence sources and optional suggestions. A missing hint returns the original
status unchanged. A pending attempt has no new hint. Device availability stays
unknown. A summary suggestion requires replaying the retained profile with
its pinned decoder on the local CPU. The receipt alone is insufficient.
Guidance does not change exit codes, authorization or verdicts.
`status --round-receipt N`, `round`, `wait` and `final` keep their original
results with either setting.

The `observe` effect for `session.status` applies to the exact invocation
`session status --session DIR`. If frozen inputs change during a pending
attempt, this command reports an error and preserves the session files.
The legacy `benchmarks session status --session DIR` can instead settle that
attempt as `INCONCLUSIVE` and block the session. Both commands can exit 2.

`observe` means the query leaves session files unchanged. CPU time can vary.
With guidance enabled, a status query can decode the latest capture or replay
all baseline and candidate captures in a comparison. Cost grows with trace
count and size. Use guided status at decision points. For frequent polling,
use the regular CLI with `INFERRSI_AGENT_GUIDANCE` unset to skip hint replay.

For `profile compare --directory DIR --manifest FILE --bindings-sha256 SHA256`,
use the comparison manifest as `FILE`. Obtain the SHA-256 of
`profile-evidence/diagnostic-bindings.json` from an independently frozen
workload record. Do not derive the expected digest from the files under test.
The host can supply this trusted value to status via
`INFERRSI_PROFILE_BINDINGS_SHA256`. A `compare_profiles` hint lists
`env:INFERRSI_PROFILE_BINDINGS_SHA256` in `sources` without exposing its value.
This identifies the input channel. Status cannot verify how the caller obtained
the digest. The comparison command still requires the explicit flag for
available evidence. Check `evidence.status` even on exit 0.

In an eligible session, `knowledge directory --session DIR` materializes
read-only local copies of authorized catalog text under the session. It
returns a directory ID, path, counts and inventory reference. File permissions
discourage edits. Integrity is checked again when a file is cited. Use your
own local search tools. Both commands below register evidence in the session.

| Command | `reference.kind` | How to use the result |
| --- | --- | --- |
| `knowledge directory --session DIR` | `knowledge_directory` | Search under `path`. A round rejects the inventory's `reference.path` before execution. |
| `knowledge directory --session DIR --cite ID/FILE` | `delivered_context` | For a file that influenced the candidate, pass this `reference.path` to `session round --knowledge-ref`. |

Use the returned `id` for `ID` and the file path relative to `path` for
`FILE`. In the `candidate.evaluate` input synopsis, `RECEIPT` is the
`reference.path` from the citation. Repeat `--knowledge-ref RECEIPT` for
each file used, or omit it when no files were used. The inventory alone
does not establish that a file was read.
Search terms remain local. A new diagnosis requires a new directory.
Knowledge-off sessions, pending attempts and all service sessions (including
attempt-scoped services) cannot use this entry and receive no directory hint.
The session lock protects registration of both references. Files
become visible at the returned path after registration. If the process exits,
the next eligible directory or citation request reconciles the pending capture
with the registered path and digest before cleaning up or finishing publication.
While an evaluation is pending, both requests leave the recovery marker and
files untouched. Recovery checks every inventory entry even if the directory
has already been renamed. Missing, modified or linked files leave the pending
marker and registration intact.
Status does not perform this recovery. Existing Find and Read commands retain
their own rules.

The directory response's `omitted` count matches the retained inventory's
`omissions` list. Each skipped catalog entry or resource has a reason code
and, when safe, its catalog reference and relative path. This includes
duplicates and file name collisions. If one entry needs a file where another
needs a directory, the first keeps its place. The later entry is skipped with
`path_collision`, including when the names differ only in case. Other files
remain available. The list excludes skipped content, private paths and
diagnostic details. Only files in `items` can be cited.

## Autonomous orchestration and Trace

The [inferrsi-autonomous Skill](../../../plugins/inferrsi/skills/inferrsi-autonomous/SKILL.md)
selects both `INFERRSI_AGENT_GUIDANCE=1` and `INFERRSI_AGENT_TRACE=1` for
each call. Set the latter to `0` on that launcher for just the component view.
Source and wheel hosts must explicitly set both to `1` to opt in. Trace alone
does not enable guidance or automatic writes. Existing guidance-only callers
keep the original component catalog and read-only status behavior.

Look for `trace.report` in `cli_actions` and load the
[companion guide](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md)
named by `skill_reference` relative to `skills/inferrsi/`. The primary task
instructions stay unchanged. With both flags, Trace adds five commands and
best-effort writes to `agent_trace.jsonl` alongside the listed command effects.
These include a summary when status or wait returns guidance. The summary
alone contributes no work time. Use short, non-sensitive codes for manual
IDs and reasons. The writer and reader share the same code format. They
cannot determine whether a valid code contains sensitive information.
The report excludes work spans when clock IDs disagree. Matching IDs alone
cannot prove clock synchronization. Use the regular CLI for observation without automatic writes.
Never treat observations as managed evidence or a result.

With both flags enabled, `plugin invoke session_bound` records the validated
inner `find` or `read` once, under the same name as the direct CLI command.
Discovery, rejected mode or runtime checks and `standalone_local` do not
start a session call. A dispatched operation that fails retains its error
status. Neither the working directory nor a work ID selects a session.

Writers lock the open trace descriptor across the size check and append.
On Windows they lock one byte at the 1 GiB offset, outside even buffered reads
of the 8 MiB trace. This does not extend the file. Closing the descriptor releases the lock.
If another process holds it, automatic observations skip that event and manual
writes report a busy trace. Neither waits for the session lock.
Automatic records can be missing, so a blank interval cannot establish idleness.
Reports flag malformed lines and unpaired endpoints. They cannot count events
that never reached the file. A missing execution start leaves elapsed time unknown.

The CLI attempts to record the end of an observed call before publishing its
Case Trace. A failed write can leave an unmatched start. The original operation
runs once and keeps its exit code. If the activity report is unavailable or
makes the case too large, publication can omit `extensions.agent_trace` and
retain the case and feedback. Disabling Trace affects newly rendered views.
It does not rewrite previously saved offline pages.

The report uses attempts referenced by `state.json`. A process window uses
the launch receipt. A measurement window uses recorded step times or the
corresponding project measurement launch receipt. A deadline, elapsed
duration or file modification time cannot establish either endpoint.

Box observation starts at `install_check` and ends at `settled`, excluding
admission and queue time. Each following marker names the preceding stage,
even if that stage's trace write failed. The worker saves progress before
attempting to append the stage marker. On restart it reads the saved stage
from `progress.json` for the same attempt. Using the last visible Trace
marker instead would hide a gap. If the trace lost `measuring` after `warming`,
`measured` still names `measuring`. The report flags `incomplete_box` and
excludes the whole attempt. Independently recorded work stays visible, but
its overlap with that attempt is unknown.

Older workers either omitted all links or omitted the link on the first
progress update after `install_check`. Gaps in those prefixes can escape
detection. Once links start, a missing or incorrect predecessor invalidates
the chain in both formats.

Within each scope, overlapping work spans count once. A wait by the main
agent suppresses its own work during the wait. A subagent can still contribute
work at the same time. The report never reassigns explicitly bound work to a
different attempt. If the detail budget runs out, `overlap_segments_omitted`
flags missing interval details and the aggregate totals remain available.

When guidance applies, Apps returns `{"receipt": <original>, "agent_guidance":
{"schema_version": 1, ...}}` after normal validation. Without guidance the
original result is returned directly. The opt-in host can consume hints on
start, status, diagnosis, baseline, round and wait. Only eligible resident Box
sessions advertise async submission. Recheck admission on each call.

For eligible rounds, `agent_guidance.before_wait` reports
`while_evaluating` restrictions and `delegation_allowed`. The Skill raises
the option of independent work once. The host decides how to use the time.
The optional `before_wait.evaluation_window` has the following fields.

| Field | Meaning |
|---|---|
| `sample_count` | Up to five recent completed comparable rounds in this session. |
| `typical_seconds` | Median evaluator runtime. Null without usable history. |
| `elapsed_seconds` | Age since the attempt's local execution marker. Null before a matched start. |
| `remaining_seconds` | Positive difference between typical and elapsed time, otherwise null. |
| `past_estimate` | Present and true when execution has reached or exceeded the estimate. |
| `caution` | Indicates that the estimate uses a single sample. |

Only complete evaluations count. A speed target miss can count if the
quality check passed. Ignore different stages, reference epochs and
conditions. Queue time, model latency, budgets and final tests stay separate.
An opt-in `trace span-end` can wrap its original event receipt with fresh
guidance during a matched pending round. Pair the original IDs, including
`--attempt ID` for async Box. A synchronous caller may learn the ID only
after the command returns. Without an ID, the span must start on the same
host at or after the pending attempt's start. Both timestamps are compared
at microsecond precision. There is no extra submission, polling timer
or scheduling permission. For split hosts use the
[remote timing guidance](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md#decide-before-waiting).
Trace reports measure observed intervals only.

In an ordinary project, the host can attest explicit assignment permission with
`INFERRSI_AGENT_TASK_DELEGATION=1` and actual subtask isolation with
`INFERRSI_AGENT_ISOLATED=1`. Both are required for `delegation_allowed` to be true.
These are advisory inputs only. They do not grant access, start processes or
relax managed knowledge checks.

Packaged benchmarks default to a single execution agent. An explicitly
authorized, isolated host can freeze a narrower assignment using
`session start benchmark --research-subagents` with both attestations and
the two autonomous flags. Missing prerequisites reject that option before
creation. The optional `research_subagents: true` is part of the digested plan.
Existing sessions cannot opt in later. Dropping either host attestation
withdraws the offer. Host isolation and authorization must still hold at use.

Only use a read-only research offer together with its
`before_wait.delegation.scope == "read_only_research"` and task allowlist.
`performance_analysis` uses delivered evidence and approved target excerpts.
`knowledge_research` additionally requires knowledge enabled and a directory
already delivered for the current diagnosis. The list describes permissible
work, not the presence of those inputs. No helper may control the session,
edit the owner's candidate, contact devices, retrieve new material or delegate.
The CLI does not launch a provider. The host must enforce these restrictions
and retain usage and dispatch receipts. See the [handoff guide](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md#benchmark-research).

For an ordinary file benchmark, the independent `--candidate-subagents`
start flag freezes `candidate_subagents: true`. With both autonomous flags,
both delegation attestations and `INFERRSI_AGENT_DRAFT_ISOLATED=1`, discovery
also lists four Candidate commands. The host must actually isolate writes.
Check the session's `before_wait.candidate_draft` offer separately from
read-only research. Neither grant implies the other. An absent grant, expired
assignment or missing host capability cannot authorize applying a draft.

The owner uses `session draft prepare|review|accept|discard` with a session
and unique work ID. Prepare stages a copy of `work/candidate.py` for host
handoff. Review returns a local diff and a digest over the work ID, base,
current, proposed and merged bytes. Synchronous evaluation holds the session
lock. Prepare, review and discard use a separate draft lock so they can
operate on snapshots during evaluation. Accept requires that preview and the
same inputs under the session lock after settlement. An independent owner
edit invalidates the preview and requires another review of the merged diff.
Conflicts and a changed assignment base block acceptance. The submitted
snapshot stays frozen. Only the working copy changes, and the next round still
requires normal admission. Drafts are UTF-8 files up to 1 MiB. The CLI
never launches a helper. See the [owner procedure](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md#candidate-drafts).

Trace records the offered `research_scope` and `candidate_scope` as codes.
The latest draft preview time and `reviewed_during_evaluation` reflect
observed review activity only. Without matching windows or a common clock
the overlap field is null. The activity report
groups delegation decisions with unique work IDs under `delegations`.
`observed_spans` counts paired helper work intervals. `accepted` and
`discarded` count recorded artifact outcomes, independent of a verdict.
Ambiguous work IDs remain in the raw events only. No activity is inferred
from a delegation decision.

Unset `INFERRSI_AGENT_GUIDANCE` or set it to `0` to return to the default
procedure, responses and Dashboard without Agent activity. The ordinary
Case Trace still follows `INFERRSI_AUTO_TRACE`. Neither a
previous trace nor `INFERRSI_TRACE_WORK_ID` enables this mode. Explicit trace
events and read-only `trace report` remain available in either mode. Never parse
`agent_trace.jsonl` as a result, proof of permission, or publication criterion.
