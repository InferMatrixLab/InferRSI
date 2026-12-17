# Ask a knowledge question inside one optimization session

In a project with knowledge enabled, a caller can ask a question after diagnosis. The helper proposes three distinct search queries in one model call. By default, Manager runs local Find once per query under the session’s frozen policy and merges readable hits by source and revision. The helper ranks the combined previews and returns the best five, or all if fewer are available. The caller can open any item using its original pinned `read_args`.

## Try the knowledge helper

Run the example tests after installing InferRSI's development dependencies:

```bash
python -m pytest -q tests/apps/test_session_assist.py
```

The tests create real sessions and use scripted model replies. For the default provider, sign into the Codex CLI. Point the installed InferRSI CLI at an active session. The command opts into one consultation. With no model options, it uses GPT-6.2 Sol (high) through Codex:

```bash
inferrsi session assist knowledge --session "$SESSION" \
  --question "Which cgroup v2 files show CPU quota or throttling?"
```

Each search returns at most 20 hits by default. Set `--limit N` (1–20) to reduce that per-query limit. Overlapping hits appear once in the ranked list. A `shortlist` response contains the three Find receipt references and an ordered `items` array. An empty array means the searches returned no readable hits.

To use another Codex model, pass `--model MODEL_ID`. To use a hosted model or your own inference server, supply its OpenAI-compatible Chat Completions base URL and the model ID registered there. For example:

```bash
inferrsi session assist knowledge --session "$SESSION" --question "Which source explains KV reuse?" \
  --provider-base-url "$MODEL_BASE_URL" --model "$KNOWLEDGE_MODEL" --api-key-env MODEL_API_KEY
```

The HTTPS adapter reads the credential from the named environment variable (default `OPENAI_API_KEY`). An unauthenticated loopback HTTP server also works; omit `--api-key-env` there. A compatible endpoint must return a JSON object containing the requested action. For another model, reasoning effort uses the provider's default unless the caller passes `--effort`.

The [model adapters](../../src/inferrsi/apps/integrations/session_assist.py) use a fresh ephemeral Codex invocation or a Chat Completions request per call, with a maximum of 180 seconds per model call. All calls share the session cutoff for starting final evaluation. The host stops waiting and terminates the local provider process at the earlier deadline, including when an HTTP response is still streaming. The Manager supplies each turn’s inputs and retains the search and read handles.

The two modes use the model as follows.

- **Default shortlist.** One `plan` call produces all three queries. Manager runs Find once per query. If any readable hits remain after deduplication, one `shortlist` call ranks them. With no readable hits, Manager returns an empty list after the planning call.
- **Cited advice (`--advice`).** This mode uses up to three model calls. The `query` call produces one search. If Find returns readable hits, `select` picks one preview or abstains. Manager opens the selected hit with its pinned Read. If the delivered excerpts contain text, `advise` can return a suggestion with an exact quote or abstain.

For example, an `advise` reply can cite the first excerpt.

```json
{"excerpt": 0, "quote": "cpu.max", "suggestion": "Check the CPU quota recorded for this cgroup."}
```

The CLI invokes the selected model only on an explicit `session assist` request. In advice mode an explicit abstention or empty delivery returns `no_evidence`. Manager rejects unknown indices, invented quotes and stale session scope. A provider error propagates to the caller. A knowledge consultation can leave normal Find/Read receipts, even if the model abstains or fails.

## Look for an exact identifier with ripgrep

For a traceback, function name or log marker, try the optional shortlist mode.
Install ripgrep so the `rg` executable is on `PATH`.

```bash
inferrsi session assist knowledge --session "$SESSION" --search-mode ripgrep \
  --question "Which PyTorch DCP operation waits for staging_completion.result()?"
```

The model proposes three single-line literals up front. Each search matches one
case-insensitive substring. For example, `staging_completion` matches that spelling
but skips `staging completion`. The default `--search-mode find` can match both
spellings and ranks across multiple fields. Use Find for broad questions or
`--advice`.

Knowledge sends only the session corpus's searchable body fields to `rg` on
standard input. The model cannot supply paths, flags or regular expressions.
The first `--limit` matching documents in corpus order reach the normal preview
and pin checks. A common term can exhaust that window. Manager records
`ripgrep-literal-v1`, matching counts and truncation in the search receipts.
It checks the frozen policy as usual and records `ranking_applied: false`.

The model sees each readable candidate's title, summary and matching literals.
The result includes `search_mode: "ripgrep"` and the same pinned `read_args`
for the caller to open a source. There is no automatic body excerpt or retry
with Find. A miss returns zero hits. A missing executable, invalid input,
search error or timeout fails the consultation. Each scan accepts up to 64 MiB
of framed input and has at most ten seconds within the remaining search budget.

## Scope of the draft

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
