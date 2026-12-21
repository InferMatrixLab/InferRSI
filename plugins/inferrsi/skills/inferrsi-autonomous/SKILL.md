---
name: inferrsi-autonomous
description: Use only when the user explicitly asks for InferRSI autonomous orchestration, 自主编排模式 or inferrsi-autonomous for this optimization. Use the regular InferRSI Skill for ordinary requests, original mode or questions about modes.
---

# InferRSI optimization components

Use [InferRSI](../inferrsi/SKILL.md) for setup, intake, task selection,
evidence requirements and final acceptance. Keep approvals, resource limits,
required checks, benchmark isolation and delegation restrictions intact.

For this assignment only, run each command with Python 3.10+ and `-X utf8`
through this Skill's `scripts/inferrsi.py`. The launcher selects
`INFERRSI_AGENT_GUIDANCE=1` for that invocation. Do not change global settings.
The launcher also enables `INFERRSI_AGENT_TRACE=1` for autonomous work.
Set `INFERRSI_AGENT_TRACE=0` to request only the original component view.
Pass the selected mode to the fresh benchmark execution session. For source
CLI calls set the corresponding variables on each invocation.

Check `plugin capabilities --json` for protocol 1.1 and the recognized
`cli_actions` before using the [component guide](../inferrsi/references/optimization-components.md).
If unavailable, report the missing capability. For default runs, use the
regular entry with the variable unset.

When discovery also advertises `trace.report`, follow the
[orchestration guide](../inferrsi/references/agent-trace.md) for independent
work and observation. Keep the original completion handle. When a queued
evaluation starts, a check or draft finishes, or a helper returns, apply
`before_wait.after_work` again. Read a ready result first. Otherwise decide
whether another independent task fits the estimated time. Wait on the
original handle when the next decision depends on the result.
