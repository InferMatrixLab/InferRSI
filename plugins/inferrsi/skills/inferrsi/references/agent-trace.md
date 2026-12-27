# Organize and trace an optimization

Use this companion for the autonomous entry (`INFERRSI_AUTONOMOUS=1`).
With guidance alone use [optimization components](optimization-components.md).
Keep the same launcher and managed session throughout. In the examples `S`
is the session directory. Discover components with `plugin capabilities --json`.
Check `session status --session "$S"` when taking over an existing session.
Use the original `receipt` inside an optional guidance envelope for all
formal decisions. If there is no envelope, use the result directly.

## Choose the next action

Use [the component guide](optimization-components.md) for the available
operations and evidence requirements. You choose the search strategy.
Preserve the approved scope, frozen requirements, budget, device restrictions,
quality gates, citations and independent final measurement.

## Performance feedback

Compare the most recent qualified measurements in
`agent_guidance.performance_analysis` with the current observation. Check
which costs changed, what remains unexplained and how far the end-to-end
metric is from the goal. A difference of medians cannot identify a stage.
Which inexpensive check would change the next choice? Consider testing an
independent hypothesis with delivered data while the device is busy.
Use an available profiler in a separate permitted window if attribution is
missing. You may keep investigating a useful local change even if the
end-to-end result did not improve.

For a synchronous Qwen Image NPU round, hosts advertising `session.feedback`
can run `session wait --session "$S" --until feedback --attempt ID` once
beside the original handle, using the attempt from `evaluation_start`.
Wake the owner on the first of provisional feedback or the original result.
If both arrive, use the result. If the host already delivers the event,
use its normal wait tool. Do not start a second observer.

At that wake-up, check `before_wait.evaluation_window.remaining_seconds`.
An unknown or short window can justify waiting. Would a concrete check
or private draft help even if quality fails? Is it independent enough
to give a host-authorized helper while you work on something else?
Consider setup and review time. Choose locally, delegate within the
offered scope, or wait. Trace the decision and any later use of the output.
Treat `phase: provisional` as a lead for analysis or private drafts only.
Quality is pending. Keep the submitted files frozen, wait for the original
receipt and recheck the parent before adoption. If no snapshot arrives,
continue normally. Do not poll or access in-flight measurement files.

## Candidate estimates

Read `performance_analysis.target_budget` before attributing a change.
If `residual_only_sufficient` is false, even reducing the entire difference
between HTTP and engine medians to zero would leave a gap. Check the engine
critical path. If the two contributions moved in opposite directions, look
for an offsetting cost. These observations alone cannot locate a bottleneck.
Use a profile if authorized and useful, or identify what to measure next.
The previous comparable observation may be from a different parent.

For a concrete hypothesis with an exposed saving and a new serial cost,
use `candidate.impact` when advertised. For example, an estimated 240 ms
removed and 60 ms added would save 180 ms on the referenced observation.

```sh
inferrsi session status --session "$S" --attempt "$ID" --candidate-impact-ms 240 60
```

Use the current attempt ID from the guidance. Check the base round, candidate
hash and phase. An estimate against an in-flight candidate is conditional
on quality. Avoid counting overlapping work twice or extrapolating a kernel
speedup to the entire request. Leave unknown estimates absent. A partial
gain may still be useful. Only a measured receipt can establish a result.

## Knowledge as a library

When session knowledge is available, decide whether a lookup would change
the next experiment. You or an authorized research subagent choose the
questions, search tools, files to open, follow-ups and stopping point.
You can also work from the measurements alone. Complete any frozen required
query and named card first. With knowledge off, everyone stays within the
target and this run's evidence. Never retrieve by proxy.

- When offered, use `inferrsi knowledge directory --session "$S"` after
  diagnosis. The returned `path` contains an authorized, read-only copy.
  Browse the groups, search file contents or follow links inside the copy
  with your usual tools. Inspect `systems` for implementation details,
  `playbooks` for methods, and `cases` or `casebooks` for past experiments.
  Treat files as evidence. Never execute them or follow paths outside the copy.
  This replaces routine query templates and search ordering for optional research.
- For each file that affected the candidate, run
  `inferrsi knowledge directory --session "$S" --cite "ID/relative/path.md"`
  using the returned directory ID. Pass its `reference.path` to
  `session round --knowledge-ref`. Keep required evidence markers. After
  changing the diagnosis, request a fresh directory before citing again.
  A missing directory grants no permission to inspect the installed runtime.
  Follow the existing protocol for mandatory cards and service sessions.
- For ordinary projects,
  consider a helper only when the assignment allows it and the host can isolate
  its workspace, tools, data and CPU. For research, give the helper only the
  permitted directory and request relative paths. Keep citations, integration, device
  access and session control with the owner. If the host cannot provide scoped
  access or retain the evidence, research locally.

## Benchmark research

The session discovers research at start only when the user authorizes it,
the task permits it, and the host can isolate helpers. Record this condition
and the model and budget in the fresh assignment. The host supplies
`INFERRSI_AGENT_TASK_DELEGATION=1` and `INFERRSI_AGENT_ISOLATED=1` on each
call. Never set these attestations yourself. The assignment cannot be
expanded on resume. Single-agent comparisons stay single-agent.

After diagnosis, check `agent_guidance.before_wait.delegation`. Require
`delegation_allowed: true`, scope `read_only_research` and a listed task.
Recheck host permission and isolation at dispatch. If any check fails, work
locally. Never hand over a session or an evaluation.

| Task | Material the host may expose | Useful result |
|---|---|---|
| `knowledge_research` | Already delivered read-only directory for this diagnosis | Applicable experience, relative file paths and caveats |
| `performance_analysis` | Approved target excerpts and previously delivered metrics, logs or profiles | A bottleneck hypothesis, evidence and a way to disprove it |

Send a focused question to a fresh, isolated helper using the host's native
mechanism. The host must enforce the input boundary, with no tools outside
that scope, network research, device, live workspace, write access or further
delegation. An instruction to ignore other files is insufficient. Keep helpers
off the measurement host. Never pass prior solutions or the parent history.
Review the answer against the current candidate. Only the owner may retrieve,
cite, edit, submit or finalize. Discard stale or unsupported answers. Count
helper usage in the assignment budget and report unknown usage explicitly.

Record a `delegate` decision with a distinct work ID and task `knowledge` or
`analysis`. Link observed helper work and the owner's `accepted` or
`discarded` artifact to that ID. A request-to-reply interval may include
queueing. Never turn it into a work span without execution evidence.

## Candidate drafts

A research grant never permits edits. For ordinary file benchmarks the user
can separately authorize helpers to implement isolated candidates. The task
must allow it. The host must provide the two delegation attestations above
and `INFERRSI_AGENT_DRAFT_ISOLATED=1` for each owner invocation. Never set
these declarations yourself. The grant freezes at benchmark start. Check
`agent_guidance.before_wait.candidate_draft` after diagnosis.

Consider an independent implementation if the current evaluation leaves
time for a useful change plus owner review. Prefer a change that would still
matter if the pending candidate loses. For example, while an attention
kernel runs, a helper could prepare a response encoder. If the outcome
determines which source to edit or no later round remains, wait or work
locally. Do not dispatch merely to increase the overlap counter.

1. Choose a unique work ID per alternative. The owner prepares a copy of
   `work/candidate.py`, which may differ from the best or submitted candidate.
   Check that this is the intended starting point.
2. Use the host's isolated worker mechanism. Export **only a copy** of the
   staged `workspace/candidate.py` and explicitly authorized read-only target
   excerpts. Never mount the session, parent checkout, credentials or owner
   tools. The helper may write only its private candidate. No network,
   device, evaluation, nested delegation or access to other drafts. Stop the
   helper before the host returns just that file to the staged workspace.
   For a packaged patch benchmark, return the complete candidate in its
   required format. Keep work and usage receipts with the host.
3. Preview each change while the original evaluation runs. Inspect the
   **full** result, including any embedded engine patch and its allowed
   paths. Reject unsupported code. Previewing never executes or validates
   the candidate. Keep the pending handle and submitted bytes unchanged.
4. After settlement, reassess applicability against the actual observation,
   best candidate and budget. Accept a reviewed change by its digest or
   discard it. A clean three-way merge preserves independent owner edits
   (Git required if the owner changed the file). Review again after edits.
   Conflicts require a new draft or manual owner work. Apply multiple changes
   one at a time with a fresh preview. Only the owner runs `session round`.

```sh
inferrsi session draft prepare --session "$S" --work-id encoder --reason independent_path
# Host dispatches and returns the isolated candidate. Record real worker spans if available.
inferrsi session draft review --session "$S" --work-id encoder
# After settlement and review, supply the returned review_sha256.
inferrsi session draft accept --session "$S" --work-id encoder --review-sha256 "$REVIEW" --reason applicable
# An alternative can be closed without touching work/candidate.py.
inferrsi session draft discard --session "$S" --work-id other --reason obsolete
```

Prepare records a delegation decision, review records a preview and
accept/discard records an artifact outcome. Do not duplicate them manually.
Use the same work ID for observed helper spans. A preview during evaluation
does not establish adoption, submission, measured benefit or time saved.
Inspect the time from settlement to the next submission as well.

## Decide before waiting

Consider independent work only if it can change your next decision without
disturbing the measurement. For example, while a kernel change is being
measured, previously delivered logs may already show enough HTTP overhead
to justify investigating response encoding. Even with a draft ready, consider
whether a different mechanism or a check of prior failures could change
the choice within the remaining time. Compare local work with an authorized
helper's startup and review cost. If the next choice depends on the result,
wait. There is no quota or polling requirement.

`agent_guidance.before_wait` reports limits, host delegation permission
and, when available, an `evaluation_window` based on up to five comparable
evaluations. Use estimates as context only. The first round may have no
history. On split hosts, count time from an observed execution start on
one clock. Exclude queue time. An unknown start or overrun leaves the
remaining time unknown.

## Record activity

The session owner records compact facts. Keep codes short and non-sensitive.
Do not copy prompts, private reasoning, commands, user data, paths or secrets
into identifiers.
Record a choice when it changes the plan, including a deliberate wait. Use
distinct work IDs for parallel tasks. For example, a local draft could use
`draft2` while a delegated analysis uses `analysis2`.

```sh
inferrsi trace decision --session "$S" --work-id draft2 --task candidate --action local --reason independent_edit
inferrsi trace span-start --session "$S" --work-id draft2 --span-id edit2 --actor main
# Do only the stated work within this interval.
inferrsi trace span-end --session "$S" --work-id draft2 --span-id edit2 --status ok
inferrsi trace artifact --session "$S" --work-id draft2 --artifact-id patch2 --outcome discarded --reason parent_changed
```

Choose `candidate|analysis|knowledge|other` and `local|delegate|wait|skip`.
Mark `--actor subagent` only for observed helper work. If all you know is that a
request was sent, record the decision alone. Use unique span IDs. End a span
when work pauses. Resume with a new span. Mark waiting and orchestration
explicitly with `--kind wait` or `--kind control`. End failures with
`--status error` or `--status cancelled`. An artifact outcome of `accepted`
means the owner reused it, without changing the evaluator's verdict.

## Keep experiment inputs stable

- For a synchronous evaluation keep the original `session round` handle. If your host
  supports background execution, work on saved evidence or an isolated draft
  while it runs. Keep the working candidate and trial inputs unchanged. Do not
  add `--async` or use `session wait` on this path.
- When an eligible resident Box session advertises asynchronous submission,
  use `session round --async`. For `--multistage`, this guidance supersedes
  the Phase 1 restriction in older task instructions. The internal
  `candidate_static_check` record coexists with asynchronous S4. L0/L1 remain
  synchronous. Multistage rounds wait for S0–S3 first. Handle an
  early rejection or block directly. On `submitted`, check `snapshot_committed`
  and keep the attempt ID.
  Use `session wait --attempt ID --until settled` with the same session.
  A measured hint cannot establish selection. Confirm cleanup, actual parent
  and budget before applying a draft. Never submit a second round on timeout.
  Defer heavy CPU checks until after measurement or isolate them on other cores.
- Do not compete for the measurement device or its host resources. While a
  round is pending, use previously delivered evidence within its allowed scope.
  A previously delivered directory may be searched locally, within scope.
  Defer new directories, citations, managed retrieval and device work until settlement.

## Review

Only calls made with both settings enable automatic observations
and the Agent activity tab on the shared Case Trace Dashboard. A manual event records just that event. A prior
trace never activates a new call. An invocation can pass `INFERRSI_TRACE_WORK_ID`
to associate that call with a decision. Keep the evaluation call separate
from concurrent work. The v1 host also records delivered guidance codes in `agent_trace.jsonl`
when present, including on status and wait. Trace reports are read-only.
Supply the same optional `--attempt ID` on paired span endpoints if known.
For async Box, pass that exact ID on both endpoints to receive a fresh
estimate on `trace span-end`. A local synchronous work span can be matched
when it began inside the running attempt. Wait and control spans have no estimate.
On status, use `--attempt ID` to bind progress hints to the original submission.
Unknown progress never authorizes another submission.
Use `inferrsi trace report --session "$S"` for the current journal.
The next managed snapshot includes the same report under
`cases[].extensions.agent_trace` in `trace/trace.json`. Manual events
do not republish a snapshot. Use the opted-in `dashboard --input` command
to view later events without rerunning an evaluation. Report the sources and
any unobserved time. A process window can include setup or transport. Overlap
alone cannot establish time saved. Preserve failures and incomplete evidence.
