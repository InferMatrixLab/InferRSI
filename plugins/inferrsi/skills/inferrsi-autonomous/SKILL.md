---
name: inferrsi-autonomous
description: Use only when the user explicitly requests InferRSI autonomous orchestration, 自主编排模式 or inferrsi-autonomous to optimize an inference workload. Ordinary optimization requests, 原版模式 and questions about modes use the regular InferRSI Skill.
---

# InferRSI autonomous orchestration

Confirm the request is for this mode in the current assignment. For a default
or original-mode run, use [InferRSI](../inferrsi/SKILL.md) directly with
guidance unset or disabled. Never set a global preference.

For an explicit autonomous run, use the regular Skill for setup, intake,
task selection, evidence requirements, benchmark isolation and acceptance.
Run every task command through this Skill's `scripts/inferrsi.py` with
Python 3.10+ and `-X utf8`. It selects `INFERRSI_AGENT_GUIDANCE=1` for that
invocation. For a source CLI use the same process-local flag. Propagate this
selection to the fresh benchmark execution chat and its actual runtime.

First run `plugin capabilities --json` and check for protocol 1.1 and
`knowledge.directory`. If unavailable, report the missing mode before
starting the experiment. Read the [orchestration guide](../inferrsi/references/agent-trace.md)
as the optimization procedure. It replaces the default sequencing of optional
research and blocking waits. Preserve the assigned knowledge condition,
required cards, approvals, measurement rules and independent final test.

Keep the original completion handle. When a queued evaluation actually
starts, a check or draft finishes, or a helper returns, apply
`before_wait.after_work` again. Read a ready result first. Otherwise decide
whether another independent task is useful and safe in the estimated time.
Wait on the original handle when the next decision needs the result.
