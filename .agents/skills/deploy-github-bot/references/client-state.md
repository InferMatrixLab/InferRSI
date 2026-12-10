# Client state and publication

Keep one local SQLite journal per repository and verified deploying account, outside the Git checkout. Overlapping local processes must use the same journal. The journal contains no credentials. Keep the workspace, state and existing credential store accessible to later wakes.

## Route and queue

Every invocation of `python assets/client_state.py` takes `--db <absolute-path> --repository-id <id> --account-id <id> --login <login>` before its command. Supply the verified repository and actual authenticated publisher. Run `initialize` with `{"activated_at":"<UTC timestamp>"}` on stdin. Reinitializing preserves the existing activation time and binding. Use `verify` on each wake.

Use `python assets/client_trigger.py` with the following JSON on stdin:

| Field | Input |
| --- | --- |
| `route` | `first` or `mention` |
| `target` | `repository_id`, `number`, `kind` (`issue` or `pr`), `open` and `draft` |
| `activated_at`, `authorized` | Saved timestamp with offset, and a positive determination of current authority |
| First review | `first_eligible_at` with offset or null, and `prior_first_review`, which must be a verified false for automatic publication |
| Mention | Verified `login`, `development_enabled`, and `comment` with `source` (`conversation` or `inline-review`), `id`, `created_at`, `updated_at`, `body`, `rendered`, `human`, `agent_receipt` |

The result is null or a `key` and `mode`. For a qualifying explicit invitation used as a first PR review, include the object key `<repository-id>:<number>:first-review` with the mention key. A first pass and a qualifying mention from the same read round share one publication. In development mode, include the first-pass notes in the initial claim when applicable. Use only a mention key for independent later requests.

Record when the deployer enables development. Pass `development_enabled=true` only for a command created after that time while the mode is still enabled. A replay of a command from a review-only window stays disabled.

| Command | Input or result |
| --- | --- |
| `register` | JSON with `target` (`issue:<n>` or `pr:<n>`), `mode`, `keys` from the same poll and the frozen `snapshot`. Include evidence references for the triggering event, authority, Issue revision or PR base/head, native ancestors and delegating Issues. A replay reuses the original job and snapshot. |
| `pending`, `inspect <job>` | Recover active jobs and inspect saved effects. Compare the snapshot with the live target and authority. |
| `stop <job>` | Persist a terminal stop or revocation for that request. A restart cannot re-enable it. |
| `begin <job> <stage>` | JSON for the exact intended effect. Include the target, expected author ID, head, and exact payload or its digest. For a push, freeze the expected ref, old tip or absence, and intended commit. For a PR, freeze head repository and branch, head commit, base, draft state and body. |
| `finish <job> <stage>` | JSON receipt with GitHub's verified ID or branch ref and the verified author and commit where applicable. |

The review stage is `review`. Development uses `claim`, `branch` and `pr` in order. Each preceding stage needs a verified receipt.

The client reads GitHub to verify authority and traverse the live stop chain. The journal only coordinates local state and cannot decide whether a remote Issue has stopped work. On every wake and before each write, inspect the live target, governing and delegating Issues, and their native ancestors. For each pending job affected by an observed stop or revocation, call `stop <job>` even when the stopped Issue differs from that job's target. Use the saved snapshot to locate the chain and verify it live. Hold publication if any link or stop status cannot be verified. A `write-once` result reserves one writer and carries no GitHub authorization.

## Write and reconcile

1. Recheck the authenticated publisher, live authority, target state and stop chain. Run `begin` for the intended effect. Only the caller that receives `write-once` can attempt the remote effect. Recheck before sending, including that the local job remains active. Add the returned hidden marker to the Issue comment, PR review or PR body. Use the exact planned effect and make one attempt.
2. After a write, read back GitHub's result. Compare the target, authenticated author ID and login, identity line, marker, intended payload and PR head before saving a receipt. If a verified first review already exists from an authorized publisher, reserve the first-review key and record the existing result as a suppression receipt with that publisher's identity. Make no additional GitHub comment or edit.
3. A `reconcile` result permits reads only. Page through GitHub results and match the exact marker `<!-- deploy-github-bot:<job>:<stage> -->`, author, target, payload and head. For a pushed branch, read the exact remote ref and compare the expected tip. Finish only after proving the result. An absent or ambiguous result leaves the write uncertain. Pause publication for investigation and preserve the reservation. Never resend a possibly successful request.
4. A `done` receipt or `stopped` result grants no write. After a verified branch push and interruption, reuse the original branch. Verify its tip and reconcile any previously reserved draft PR before opening one. The PR stage needs its own live authorization and stop check.
5. A stop preserves prior effects. On a valid lift, accept only a newly authorized event with a different key. After state loss, pause until the operator can reconcile existing results and stop history. Pause the schedule and stop the current job separately.
