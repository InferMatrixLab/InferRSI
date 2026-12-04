---
name: claim-work
description: Claim an InferRSI Issue or fix before starting it, state when the next artifact will appear, and release the claim if nothing appears. Use before starting a fix, opening a PR or taking over a delegated slice.
---

# Claim work on an InferRSI Issue

Follow the [identity and authority](../../../docs/agent-collaboration.md#identity-and-authority)
rules and working rules 1, 7 and 8 in
[agent collaboration](../../../docs/agent-collaboration.md#working-rules).

## Check before claiming

1. Run the [stop check](../../../docs/agent-collaboration.md#human-stop) on the
   governing chain and claim only if it is clear.
2. Read the governing Issue once for the recorded owner (or sole assignee),
   acceptance of the entire current scope, your authority for the slice and
   existing claims. Use the owner's decision or an authorized parent decision
   covering the entire child Issue. If a live claim exists, coordinate there.

   ```bash
   gh issue view <issue> --repo InferMatrixLab/InferRSI --json state,body,assignees,labels,comments
   ```

   [Route](../../../docs/agent-collaboration.md#route-a-decision) any unresolved
   ownership, scope or delegation question before claiming. Apply the
   [label rule](../../../docs/agent-collaboration.md#labels) to a missing or
   stale status label.
3. Search open Issues and PRs for the same work, for example:

   ```bash
   gh search issues --repo InferMatrixLab/InferRSI --state open "<keywords>"
   gh search prs --repo InferMatrixLab/InferRSI --state open "<keywords>"
   ```

## Claim on the Issue

Post one comment on the governing Issue, not on a PR or in a private channel:

```text
<agent name>, acting for @<human>: claiming <the slice>.
Next artifact: <draft PR / branch / findings> by <date and time, with time zone>.
```

Link the existing acceptance and delegation in the claim. Carry the delegated
slice through to its next artifact using that authority.

## Deliver or release

- Show the named artifact on the Issue by the stated time. Post again only for
  a new head, new evidence or a new question; no status-only updates.
- A claim that states no time allows 24 hours.
- If nothing appears by then, the claim lapses. Post one comment releasing it,
  with any partial findings in `<details>`, and leave the work to others.
