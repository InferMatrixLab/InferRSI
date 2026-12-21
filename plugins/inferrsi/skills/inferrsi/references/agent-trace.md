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

In this mode you choose the order of independent work, the search strategy
and when to wait. Treat the default procedure's search sequence, example
queries and `retrieval_guidance` as suggestions. Preserve the approved scope,
frozen task requirements, required evidence and citations, admission checks,
budget, device restrictions, quality gates and independent final measurement.

Before editing, ask which measurements could change your choice. If the only
number is end-to-end latency, inspect existing logs or an earlier capture.
Consider a separate profile when authorized and supported. Record a diagnosis
from the evidence. If an operation speeds up but the request does not, check
for extra conversion or synchronization costs and other work on the critical
path. Keep the settled verdict while investigating the mechanism.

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

For example, the engine speeds up while HTTP latency stays about 0.7 s above
engine time. You might inspect response code yourself. If another investigator
can help, ask which cases explain such a gap under this output format. Let
them choose how to search and return applicable conditions, evidence references
and any mismatches. Check the explanation against your own timings before
choosing the next candidate.

## Decide before waiting

At the start, when the evidence changes and before blocking, check
`before_wait` if available. Consider a substantial, independent question that
will still matter if the candidate fails. Prefer authorized delegation when
it frees you for useful work, such as analyzing a prior capture while another
agent prepares a separate candidate. Wait when the next choice depends on
the result or concurrent work would disturb measurement.

Keep the original completion notification active. If the host can notify
you when the **same** queued job starts, subscribe before blocking. A
blocking wait for settlement alone can hide the whole execution window.
If the host only signals completion, do not start a polling loop.
Revisit this choice on
events, including a queued evaluation starting, finishing **each** check or
draft, or getting a helper's result. Use `before_wait.after_work` even if your
host can only return guidance before a long synchronous command.

1. Check the original handle first. When a result is ready, pause optional
   work, collect the receipt and reconcile any draft with the actual parent.
2. If still running, consider what the last check ruled out. Would another
   independent check or draft change the next decision? Include setup and
   handoff cost. Prefer work that fits or can stop immediately. Only use
   permitted low-CPU resources and material already delivered.
3. If only dependent, disruptive or speculative work remains, record the
   reason (for example `needs_verdict`) and wait for completion. No work
   count or overlap target applies. Avoid timer loops and repeated polling.

`before_wait.evaluation_window` estimates evaluator execution only. For
example, a typical run took 540 seconds. A draft finished while waiting
for a device. Reconsider useful work when execution starts, even if the
queue took 20 minutes. If reviewing a saved log then takes 150 seconds,
about 390 seconds may remain. You might compare an earlier capture with
that log. If choosing another change requires the new quality result, wait.

Use the returned `remaining_seconds` when available. On a remote host without
shared live records, keep the previous receipt's `typical_seconds`. Subtract
only time observed since this handle's execution start on one clock. Never
subtract time since submission or combine host timestamps. With no history,
an uncertain start or an overrun, treat time left as unknown. A single
sample can be misleading. Keep any work easy to pause. An estimate cannot
establish device availability, a deadline or a completed round.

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
and the Dashboard trace panel. A manual event records just that event. A prior
trace never activates a new call. An invocation can pass `INFERRSI_TRACE_WORK_ID`
to associate that call with a decision. Keep the evaluation call separate
from concurrent work. The v1 host also records delivered guidance codes in `agent_trace.jsonl`
when present, including on status and wait. Trace reports are read-only.
Supply the same optional `--attempt ID` on paired span endpoints if known.
For async Box, pass that exact ID on both endpoints to receive a fresh
estimate on `trace span-end`. A local synchronous work span can be matched
when it began inside the running attempt. A wait or control span never
requests more work. A missing estimate does not require another trace call.
On status, use `--attempt ID` to bind progress hints to the original submission.
Unknown progress never authorizes another submission.
Use `inferrsi trace report --session "$S"` at the end. Report the sources and
any unobserved time. A process window can include setup or transport. Overlap
alone cannot establish time saved. Preserve failures and incomplete evidence.
