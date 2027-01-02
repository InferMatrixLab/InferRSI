---
name: claim-work
description: Claim an InferRSI Issue or fix before starting it, state when the next artifact will appear, and release the claim if nothing appears. Use before starting a fix, opening a PR or taking over a delegated slice.
---

# Claim work on an InferRSI Issue

Follow the [identity and authority](../../../docs/agent-collaboration.md#identity-and-authority)
rules and working rules 1, 7 and 8 in
[agent collaboration](../../../docs/agent-collaboration.md#working-rules).

## Check before claiming

1. Run the [stop check](../../../docs/agent-collaboration.md#human-stop).
2. Read the Issue for its owner, accepted scope, delegation and live claims.
   Coordinate with any active claimant. Apply the
   [label rule](../../../docs/agent-collaboration.md#labels) and
   [route](../../../docs/agent-collaboration.md#route-a-decision) unresolved
   ownership, scope or delegation before claiming.
3. Search open Issues and PRs for duplicate work.

## Claim on the Issue

Post one comment on the governing Issue and link its acceptance and delegation.
Before claiming a new ordinary Issue, or an old Issue whose author has recorded
agreement to migrate, verify that its `Evaluation` metric block has a named
signal, baseline or comparator, target or pass rule, sampling and repetition,
validation entry and evidence path. If no baseline is available, require an
explicit reason and a substitute comparator. A legacy Issue without a recorded
migration decision uses its existing accepted criteria and validation evidence.
The claim comment names the concrete paths, reused modules, metric validation
entry and delivery time. A Campaign acceptance Issue uses its specialized metric
and evidence fields.

```text
<agent name>, acting for @<human>.
Claiming <the slice>.
Next artifact: <draft PR / branch / findings> by <date and time, with time zone>.
```

## Deliver or release

Post the artifact on the Issue by the stated time (default 24 hours). If the
claim lapses, release it in one comment and put partial findings in `<details>`.
