<!-- Use the actual accepted scope, not just an agent-authored plan.
Use plain `Refs #N`. Leave Development closing links off this PR and its branch.
GitHub closing keywords can trigger closure even inside a negated sentence.
Close the Issue separately after checking its completion and authorization.
Conventions: docs/agent-collaboration.md -->

## Governing Issue and delivery slice

Refs #`<issue-number>`

- **Accepted scope / delegation:**
- **What this PR delivers:**
- **What it does not deliver:**

## Knowledge authorship declaration

<!-- Required for paths protected by docs/knowledge-model-policy.md. Fill the
current full head SHA and list EVERY material AI author's actual settings.
Human-only work explicitly sets human_only=true and material_ai_authors=[].
Unknown settings stay truthful and do not qualify. Update after new commits.
Mechanical/generated changes have no automatic exemption. Exceptions require
an authorized maintainer's separate exact-head approval. Other changes receive
Not applicable from the same policy status. -->

```knowledge-model-policy
{
  "schema_version": 1,
  "head_sha": "<current-full-head-sha>",
  "human_only": false,
  "material_ai_authors": [
    {
      "tool": "<actual-tool-or-agent>",
      "model_id": "<exact-model-id-or-unknown>",
      "effort": "<actual-effort-or-unknown>",
      "role": "author"
    }
  ]
}
```

## Changed artifacts and evidence

<!-- For small changes, a short paragraph is enough. For multi-requirement
work, map each requirement to the actual artifact and relevant check. -->

| Requirement | Actual change | Check / evidence and result | Remaining gap |
| --- | --- | --- | --- |
| `<requirement>` | `<path or revision>` | `<link and observed result / not run>` | `<none / pending>` |

## Checks and dependencies

- **Checks actually run (result and tested scope):**
- **Failed, skipped, timed-out or not-run checks (if applicable):**
- **Independent pre-review (AI-authored PRs)** Give the subagent score, reviewed base and head, and remaining validation gaps.
- **Dependencies / shared interfaces / integration assumptions (if applicable):**

<!-- Existing check links can identify head/base/tested content. Add an H/B/T
explanation only when a material integration identity question remains. -->

## Remaining work and Issue closure

- **Remaining Issue requirements / follow-up:**
- **Goal-acceptance owner or accepted closure delegation:**
- **Goal ready for acceptance?** Not claimed / Proposed with evidence link

<!-- Do not self-declare independent approval or authorized merge. A merged PR
need not close its parent Issue. Commits must retain DCO sign-off; agent-assisted
commits retain material Agent-assisted-by attribution per the collaboration
guide and knowledge admission policy. Keep
governing Issue references in this PR body, out of commit subjects, bodies,
trailers and the final squash message; integration is a squash merge. -->

## Handoff (only when an actual handoff or decision changed)

- **Accepted decision / status and link:**
- **Recipient and communication status:**
- **Application status and artifact/evidence:** applied / pending / unknown
- **Relevant workspace state and next action:**
