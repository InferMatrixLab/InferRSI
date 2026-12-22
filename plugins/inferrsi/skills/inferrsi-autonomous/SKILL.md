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
`INFERRSI_AGENT_GUIDANCE=1` for that invocation. Do not change global settings.
The launcher also enables `INFERRSI_AGENT_TRACE=1` for autonomous work.
Set `INFERRSI_AGENT_TRACE=0` to request only the original component view.
Pass the selected mode to the fresh benchmark execution session. For source
CLI calls set the corresponding variables on each invocation.

Use the regular single-agent benchmark procedure by default. For an
explicitly authorized research run, check the
[research requirements](../inferrsi/references/agent-trace.md#benchmark-research)
before preparing the execution prompt. If the task permits it and the host
can isolate helpers, specify this autonomous entry and
`session start benchmark --research-subagents` in the fresh assignment.
Only in that assignment may the execution agent delegate a listed read-only
check. It still owns all edits, citations, measurements and final reporting.
If the requested isolation is unavailable, disclose it and work alone.

Check `plugin capabilities --json` for protocol 1.1 and the recognized
`cli_actions` before using the [component guide](../inferrsi/references/optimization-components.md).
If unavailable, report the missing capability. For default runs, use the
regular entry with the variable unset.

If discovery advertises `trace.report`, use the
[activity guide](../inferrsi/references/agent-trace.md) to record decisions,
work, waits and outcomes. While an evaluation runs, is there an independent
check or draft worth doing even if it fails? Choose whether to work or wait.
Keep the original handle and follow the settled receipt.
