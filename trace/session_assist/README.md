# Ask a knowledge question inside one optimization session

In a project with knowledge enabled, a caller can ask a question after diagnosis. By default, the helper proposes three distinct queries in one model call. Manager runs local Find once per query under the session’s frozen policy and merges readable hits by source and revision. With `--search-mode ripgrep`, the helper can refine its next search after seeing matching lines. The helper ranks the combined previews and returns the best five, or all if fewer are available. The caller can open any item using its original pinned `read_args`.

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

Each search defaults to 20 hits for Find or 12 for ripgrep. Set `--limit N` (1–20) to change that per-search limit. Overlapping hits appear once in the ranked list. A `shortlist` response contains one receipt reference per search and an ordered `items` array. An empty array means the searches returned no readable hits.

To use another Codex model, pass `--model MODEL_ID`. To use a hosted model or your own inference server, supply its OpenAI-compatible Chat Completions base URL and the model ID registered there. For example:

```bash
inferrsi session assist knowledge --session "$SESSION" --question "Which source explains KV reuse?" \
  --provider-base-url "$MODEL_BASE_URL" --model "$KNOWLEDGE_MODEL" --api-key-env MODEL_API_KEY
```

The HTTPS adapter reads the credential from the named environment variable (default `OPENAI_API_KEY`). An unauthenticated loopback HTTP server also works; omit `--api-key-env` there. A compatible endpoint must return a JSON object containing the requested action. For another model, reasoning effort uses the provider's default unless the caller passes `--effort`.

The [model adapters](../../src/inferrsi/apps/integrations/session_assist.py) use a fresh ephemeral Codex invocation or a Chat Completions request per call, with a maximum of 180 seconds per model call. All calls share the session cutoff for starting final evaluation. The host stops waiting and terminates the local provider process at the earlier deadline, including when an HTTP response is still streaming. The Manager supplies each turn’s inputs and retains the search and read handles.

The helper uses the model as follows.

- **Default shortlist.** One `plan` call produces all three queries. Manager runs Find once per query. If any readable hits remain after deduplication, one `shortlist` call ranks them. With no readable hits, Manager returns an empty list after the planning call.
- **Adaptive shortlist (`--search-mode ripgrep`).** The helper sees where each literal matched before deciding whether to search again. It can make up to three `literal` calls and one `shortlist` call.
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

1. The helper proposes a single literal, for example `staging_completion`.
2. Manager runs a case-insensitive literal search over the session's local Knowledge bodies. The helper sees the match count, whether results were truncated, and the titles and matching snippets of readable hits. Each snippet contains up to 240 characters from the first matching line.
3. The helper can use a name from a snippet to narrow the next search or try a different spelling after a miss. It can stop by returning `null` after any completed search. Manager permits at most three searches and rejects repeated literals.
4. Manager merges hits by source and revision. The helper selects up to five from the combined previews. With no readable hits, Manager skips selection and returns an empty list.

The caller receives `search_mode: "ripgrep"`, search references and the pinned
`read_args` for the selected sources. The matching lines stay in the search
receipts. To cite a source, use its pinned Read.

Knowledge sends only the session corpus's searchable body fields to `rg` on
standard input. The model cannot supply paths, flags or regular expressions.
The first `--limit` matching documents in corpus order reach the normal preview
and pin checks. A common term can exhaust that window. Each literal must fit
in 512 UTF-8 bytes on a single line. For example, `staging_completion` skips
`staging completion`. The default Find can match both spellings.

Manager checks the frozen policy and records `ripgrep-literal-v1`, matching
counts, truncation and `ranking_applied: false` for each search. Each scan
accepts up to 64 MiB of framed input and has at most ten seconds within the
remaining search budget. A missing executable, invalid input, search error
or timeout fails the consultation. There is no automatic fallback to Find.

## Scope of the draft

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
