# Choosing optimization components

Use the existing task and session entry points. Read `plugin capabilities --json`
to discover CLI operations, their inputs, effects and prerequisites. Inspect
command help for task-specific options. Discovery grants no permission.

Read `session status --session DIR` before deciding what to do next. Use
that exact command for observation. The legacy `benchmarks session status`
can settle a pending attempt if frozen inputs change. If the
result contains `agent_guidance` version 1, use the original `receipt` for
budget, pending work, the current best and eligibility. A plain result is
already the original status. Ignore unknown or missing suggestions. Leave
in-flight work and recovery to the existing session protocol. An empty
pending field says nothing about device availability.

Use guided status at decision points. Avoid polling it in a loop. Each query
can replay multiple retained profiles on the local CPU, and larger or more
numerous traces take more work. For a pending attempt, use the session's
wait command when available.

- If only the end-to-end latency is known, inspect logs and existing
  measurements first. Use `profile summarize` for a verified capture and
  `profile compare --directory DIR --manifest FILE --bindings-sha256 SHA256`
  for a comparable pair. Supply the independently frozen workload record's
  digest for `profile-evidence/diagnostic-bindings.json`. If that record is
  missing, skip comparison. Request `session profile` only
  if the session supports it and the task permits another device run.
  Save the measured bottleneck with `session diagnose` when needed.
- If the measurements support a hypothesis, test it directly. If uncertain
  about operator support or previous outcomes, inspect permitted material.
  Keep all mandatory knowledge steps. For sessions with knowledge enabled
  and no service reuse, check the active launcher. With
  `INFERRSI_AGENT_GUIDANCE=1` (or `inferrsi-autonomous`) and
  `plugin capabilities --json` advertising `knowledge.directory`, run
  `knowledge directory --session DIR` once. Search the returned text files
  with your usual tools. For each file that influenced a candidate, pass
  `--cite ID/FILE` to the same command with the directory ID and relative
  path. Check for `delivered_context` and pass its `reference.path` to
  `session round --knowledge-ref`. Reopen after a diagnosis change.
  If the directory is unavailable, follow pinned Find and Read in
  [knowledge-search.md](knowledge-search.md) where retrieval is allowed.
  Skip the directory when knowledge is disabled or a service is in use,
  including one scoped to a single attempt.
- If a kernel got faster but the full request did not, check for conversion
  costs or a different critical path. Use evidence to decide whether to
  revise the idea, change direction or stop. A quality failure needs
  investigation before using a timing result.

Submit candidates and run the independent final through the existing task
commands. Only the evaluator decides acceptance. Do not infer a verdict
from a suggestion or change who can submit or delegate.
