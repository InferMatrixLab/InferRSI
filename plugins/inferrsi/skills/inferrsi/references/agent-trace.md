# Organize and trace an optimization

Use this companion only when the host explicitly sets
both `INFERRSI_AGENT_GUIDANCE=1` and `INFERRSI_AGENT_TRACE=1` for this task.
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
- The packaged benchmark execution chat never delegates. For ordinary projects,
  consider a helper only when the assignment allows it and the host can isolate
  its workspace, tools, data and CPU. For research, give the helper only the
  permitted directory and request relative paths. Keep citations, integration, device
  access and session control with the owner. If the host cannot provide scoped
  access or retain the evidence, research locally.

## Decide before waiting

Consider independent work only if it can change your next decision without
disturbing the measurement. For example, while a kernel change is being
measured, previously delivered logs may already show enough HTTP overhead
to justify investigating response encoding. If the next choice depends on
the result, wait. There is no quota or polling requirement.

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
  use `session round --async`. Check `snapshot_committed` and keep the attempt ID.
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
