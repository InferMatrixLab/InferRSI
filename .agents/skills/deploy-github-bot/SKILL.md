---
name: deploy-github-bot
description: Set up Codex or Dot to review GitHub issues and pull requests, respond to authorized mentions, or implement explicitly delegated issues.
---

# Deploy a GitHub bot with Codex

Start with the [Codex and Dot prompts](references/client-bot.md). Bind one repository and the deploying human's authenticated GitHub account to a dedicated workspace. Run an authenticated read-only poll first. Obtain repository authorization before enabling any write mode or scheduling unattended operation.

1. Load these files from a trusted revision. Confirm the target repository, actual publishing account, authorized objects and actors, workspace and durable state. Use the same connection for identity verification and publication.
2. Follow the [operating rules](references/client-bot.md#client-operating-rules) and the repository's actual policies. For InferRSI, use the [collaboration guide](../../../docs/agent-collaboration.md), including the native ancestor stop chain and the requirement for a current-head PR invitation or recorded delegation.
3. Use the [client state protocol](references/client-state.md) for every write. Recheck the publisher, authority, current revision and stops. Reserve each effect once and reconcile against GitHub if the result is uncertain. Pause on an unverified identity, authority, event or write result.
4. Publish Issue comments and PR `COMMENT` reviews in review mode. Development also permits a claim, task branch and draft PR on an accepted, explicitly delegated Issue. This Skill never formally approves, requests changes, merges or closes.
5. Verify the [acceptance cases](references/acceptance.md) in an authorized private sandbox. Report each observed environment and any pending evidence. Pause the schedule and stop affected requests when retiring the deployment.

From this directory, run `python scripts/check_client_trigger.py` and `python scripts/check_client_state.py` for offline checks.
