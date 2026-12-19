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
Pass the explicit mode to the fresh benchmark execution session.

Check `plugin capabilities --json` for protocol 1.1 and the recognized
`cli_actions` before using the [component guide](../inferrsi/references/optimization-components.md).
If unavailable, report the missing capability. For default runs, use the
regular entry with the variable unset.
