# Trace optimization work

Use the same launcher and managed session throughout. Only compatible hosts
should set `INFERRSI_AGENT_GUIDANCE=1`, scoped to the intended task. Read the
unmodified `receipt` inside the optional envelope. If there is no hint, process
the original result directly. Use `plugin capabilities --json` to discover the
CLI actions. For session tasks look at `before_wait` before a blocking call.

The packaged benchmark execution chat never delegates. On ordinary projects,
only consider a subtask when the assignment allows it and the host can isolate
its workspace, tools, data and CPU use. With knowledge off, restrict everyone
to the target and this run's evidence. Never send an agent to retrieve by proxy.

In the examples `S` stands for the session directory. The session owner records compact facts.
Keep codes short and non-sensitive. Do not copy prompts, private reasoning,
commands, user data, paths or secrets into identifiers.

## Decide before waiting

Consider a substantial, independent question that will still matter if the
candidate fails. Prefer authorized delegation when it frees you for other work.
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

- For a normal benchmark keep the original `session round` handle. If your host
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
  Do not issue a managed Find/Read or bypass the session's knowledge restrictions.

## Review

The first explicit trace write opts the session into observation of supported
managed CLI writes. A single invocation can pass an `INFERRSI_TRACE_WORK_ID`
to associate that call with a decision. Keep the evaluation call separate
from concurrent work. The v1 host also records delivered guidance codes in `agent_trace.jsonl`
when present, including on status and wait. Trace reports are read-only.
Supply the same optional `--attempt ID` on paired span endpoints if known.
On status, use `--attempt ID` to bind progress hints to the original submission.
Unknown progress never authorizes another submission.
Use `inferrsi trace report --session "$S"` at the end. Report the sources and
any unobserved time. A process window can include setup or transport. Overlap
alone cannot establish time saved. Preserve failures and incomplete evidence.
