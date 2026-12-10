# Private sandbox acceptance

Use a dedicated private repository with documented permission for each writing mode. Use synthetic Issues and PRs and a bounded schedule. Keep raw repository names, login IDs and private result links within the authorized sandbox. In shared evidence, use consistent aliases and link the Issue decision or an access-controlled record the acceptance owner can verify.

| Case | Observable result |
| --- | --- |
| Bind and poll | Start from a trusted default branch in a dedicated worktree. Verify the repository and publisher, confirm the relation to the deploying human, and show a read-only poll before enabling writes. |
| First reviews | Open a compliant Issue and a draft PR with a recorded test delegation. Mark the PR Ready, then verify one Issue triage comment and one non-voting PR review at the current head. Reopen, edit, comment and push a new head. Confirm that first-result counts stay fixed. Repeat with a PR lacking delegation and deliver its first review only after its current-head direct invitation. Repeat on a target with an authorized existing first review and verify zero additional first reviews. |
| Direct mentions | Compare both GitHub configurations against separate direct mentions. Send Issue and PR conversation comments and a PR inline request. Include edits, code, quotations, normal comments, other-account mentions and a self-output. Verify that only authorized direct mentions get results and that replay and simultaneous eligibility with the first pass produce a single result. Check author and head. |
| Develop | Enable development separately. Send the exact direct command from an authorized sender on an accepted, unclaimed Issue. Verify the claim, isolated change and test result, one branch and one draft PR with `Refs #N`. Send ordinary review mentions and verify they do not claim or push. |
| Stop and revoke | Queue authorized review and development requests before their first write. Stop a governing or native ancestor Issue, or revoke specific authority, then release and replay the original requests from a fresh process. Verify no added comment, review, claim, branch or PR. Also stop development after a claim and before a push. Verify the claim remains and there is no branch or PR. |
| Recover | Interrupt development after pushing but before opening its PR. Verify the existing ref and resume with one draft PR. Run two processes on one review; interrupt the writer after publication but before recording a receipt. Verify one result with matching author and head on recovery. Where a result cannot be proven, verify that the second process leaves it pending with no repeat write. |
| Codex schedule | After a manual run, save a bounded scheduled poll in the same dedicated Codex chat. Let the scheduled trigger run, verify the wake reads the same binding and journal, and check the real GitHub result and replay count. Record scheduled run IDs or times and stop the temporary schedule. |
| Dot | Check the supplied Prompt. Before enabling Dot writes, repeat identity, state and scheduled recovery on the actual Dot execution surface. Actual Dot validation follows the first Codex delivery. |

For each executed case, record the source revision, surface (local synthetic, manual GitHub, scheduled Codex, or Dot), event and job aliases, tested authorization, observable before/after counts and result link or independently reproducible query. Mark cases without evidence as pending. Local checks of routing and journal behavior use synthetic data and do not establish the live GitHub or scheduler results.

## Delivery smoke on 2026-12-10

The following results cover the client code and prompts in this delivery. The live smoke used an authorized private sandbox and one authenticated deploying account. Repository, author and job identifiers below are aliases. An authorized sandbox operator can locate the fixture by the title `Client v1 acceptance: first-read and replay fixture`.

| Surface | Observed |
| --- | --- |
| Local synthetic routing | Eight cases passed with `python scripts/check_client_trigger.py`. They cover readiness, prior first-review suppression, two simulated logins, direct mentions, edited or quoted mentions, both comment sources, and explicit development gating. |
| Local synthetic state | Six cases passed with `python scripts/check_client_state.py`. The separate-process test reserved one write, observed the second process enter read-only reconciliation, simulated loss of the first process after publishing, and recovered one matching receipt. The checks also cover terminal stops, a stopped development claim, and branch recovery before the draft stage. |
| Manual GitHub | The read-only preflight confirmed the private repository, its trusted default-branch worktree, and the actual authenticated publisher. First review of fixture event E1, job J1, changed the Issue's visible comment count from zero to one. GitHub returned the bound author and the job marker. A fresh process reconciled the result before receipt storage. A subsequent process read the completed receipt. The GitHub count stayed at one. |
| Remaining manual GitHub | Live PR, two-account, development, revocation, and overlapping-wake cases remain pending against this delivery. |
| Scheduled Codex | Real scheduled wake and recovery remain pending. |
| Dot | Prompt delivered. Real publishing identity and scheduled recovery are follow-up checks. |
