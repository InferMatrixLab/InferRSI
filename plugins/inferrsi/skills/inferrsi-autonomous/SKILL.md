---
name: inferrsi-autonomous
description: Use only when the user explicitly asks for InferRSI autonomous orchestration, 自主编排模式 or inferrsi-autonomous for this optimization. Use the regular InferRSI Skill for ordinary requests, original mode or questions about modes.
---

# InferRSI optimization components

Use [InferRSI](../inferrsi/SKILL.md) for setup, intake, task selection,
evidence requirements and final acceptance. Keep approvals, resource limits,
required checks, benchmark isolation and task restrictions intact.

For this assignment only, run each command with Python 3.10+ and `-X utf8`
through this Skill's `scripts/inferrsi.py`. The launcher selects
`INFERRSI_AUTONOMOUS=1` for that invocation, including components, guidance
and Trace. Pass the same entry to the fresh benchmark execution session.
Source CLI hosts set this variable per call. Keep global settings unchanged.

One owner retains review, integration, citation, measurement and reporting.
At session start the host supplies only authorized, isolated capabilities.
Use `agent_guidance.before_wait` to decide whether [read-only research](../inferrsi/references/agent-trace.md#benchmark-research)
or [candidate implementation](../inferrsi/references/agent-trace.md#candidate-drafts)
is worth delegating. If a capability is unavailable, work locally.
The owner may request a bounded task through a host that explicitly
authorizes that role. Keep the optimization session with the owner.
Never start an extra session outside that host or delegate recursively.

Check `plugin capabilities --json` for protocol 1.1 and the recognized
`cli_actions` before using the [component guide](../inferrsi/references/optimization-components.md).
If unavailable, report the missing capability. For default runs, use the
regular entry with the variable unset.

If discovery advertises `trace.report`, use the
[activity guide](../inferrsi/references/agent-trace.md) to record decisions,
work, waits and outcomes. While an evaluation runs, is there an independent
check or draft worth doing even if it fails? Choose whether to work or wait.
Use [performance feedback](../inferrsi/references/agent-trace.md#performance-feedback)
when available. Keep the original handle and follow the settled receipt.
When the host offers a feedback wake-up, wait for the first of feedback
or settlement. On early feedback, compare the remaining window with the
cost of useful independent work, including review. Record the choice and
reason even if waiting again. Do not poll for more previews.

When the hint includes a latency budget, compare the target gap with
the cost the next change could actually remove from the critical path.
Include new serial work. Check the evidence behind your estimate, especially
if engine and end-to-end times move in opposite directions. You may still
test a small step that enables a larger follow-up. Use the optional
[candidate estimate](../inferrsi/references/agent-trace.md#candidate-estimates)
only when the inputs are supportable.
