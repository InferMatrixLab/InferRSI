# Delegate one fixed Find

A host can give an Indexer subagent one tool, `prepare_find()`. The parent
chooses the query, filters and result limit. Both delegated and direct Find use
`inferrsi.harness.indexer.find.prepare_find`. Manager owns the session and
commits the full delivery. The parent receives a count and reference.

Start with an active, diagnosed ordinary project or benchmark session and an
installed sealed Knowledge generation. The session must allow knowledge and
have a round and time left before its final reserve. This path supports local
Find, up to 50 hits and 4096 UTF-8 query bytes. The staged JSON envelope
has a 4 MiB limit. Lower the hit limit if preparation exceeds it.

1. The host issues the ticket and passes its query to the subagent.

   ```bash
   issue=$(inferrsi find 'kv cache' --session "$SESSION" --no-external --limit 5 --delegate-indexer)
   ticket=$(jq -er .ticket <<<"$issue")
   ```

2. Register the following command as a **stdio MCP server for this child**.
   Install the optional Python package `mcp>=1,<2` in the environment containing
   InferRSI. Use absolute paths for the script and session. Give the child the
   single tool from this server. The server binds the session and ticket at
   startup. Configure noninteractive hosts to permit this one tool for the child.
   The tool takes no arguments and returns a count and receipt reference.
   A host with its own tool system can wrap the equivalent CLI directly.

   ```bash
   python /path/to/workloads/delegated_indexer/worker.py --session "$SESSION" --ticket "$ticket"
   ```

   Internally the tool executes this command with the host-bound arguments.

   ```bash
   inferrsi session indexer-ticket prepare --session "$SESSION" --ticket "$ticket"
   ```

3. Once the child finishes, the host asks Manager to commit the original ticket.
   The response contains `reference.path`, `reference.sha256`, `returned` and
   `status`. The parent can open the committed JSON under the session directory
   for the complete ranked items, their sources and pinned read arguments. Only
   the Manager response confirms registration. To abandon a ticket, use
   `cancel` in place of `commit`.

   ```bash
   inferrsi session indexer-ticket commit --session "$SESSION" --ticket "$ticket"
   ```

| Actor and operation | Lock | What it writes |
| --- | --- | --- |
| Manager issues a ticket | Session | Request, context ID, frozen session/diagnosis/round/query/corpus binding |
| Host tool runs Indexer | Per-ticket worker lock; session lock only for scope checks | Staged full delivery in the ticket directory |
| Manager commits | Session | Ordinary knowledge capture and one registered session context |
| Manager cancels or rejects a stale delivery | Session | Ticket cancellation or rejection reason |

Identical requests share a ticket within a scope, including after settlement.
Cancellation is final for that ticket. Different queries get their own tickets.
A busy lock is retryable. If the worker exits before checkpointing, the same
ticket can repeat the local search. After checkpointing, retrying reuses the
same bytes. The first commit checks the installed Knowledge generation. If its
reply is lost, repeat `commit` with the same ticket. Manager verifies the saved
capture and returns the original receipt even after that generation is removed.
A stale or cancelled delivery cannot add a session context. A committed local
search registers a knowledge receipt and consumes no evaluation round.

A ticket’s `rejection.json` records the most recent refusal written there. A
late prepare can leave it beside a valid committed receipt. The session’s
registered context determines whether the commit succeeded.

The host owns the session directory and restricts the child's tools. A
subagent granted a shell or direct write access to the session has the host
user's filesystem permissions. External search and device execution need
their own recovery contracts.
