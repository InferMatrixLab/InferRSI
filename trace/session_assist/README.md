# Ask a knowledge question inside one optimization session

In a project with knowledge enabled, a caller can ask a question after diagnosis. By default, the helper proposes three distinct queries in one model call. Manager runs local Find once per query under the session’s frozen policy and merges readable hits by source and revision. With `--search-mode ripgrep`, the helper can refine its next search after inspecting the previews and optionally reading one pinned passage per search. The helper ranks the combined previews and returns the best five, or all if fewer are available. The caller can open any item using its original pinned `read_args`.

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
- **Adaptive shortlist (`--search-mode ripgrep`).** Up to three `literal` calls propose searches or stop. After each search with an eligible hit, one `open_hit` call can select a bounded Read or abstain. A final `shortlist` call ranks readable hits. This takes at most seven model calls within the session deadline.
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
2. Manager searches local Knowledge bodies. Find returns bounded previews and pinned Read handles. The assistant sees titles, summaries, the literal, match counts and truncation status. The Find receipt contains no body excerpts.
3. The helper can choose one eligible hit or decline. Manager runs its pinned `read_args` with `--byte-range`. A Read starts up to 256 bytes before the match at a UTF-8 boundary and returns at most 1,024 bytes. Manager verifies the retained delivery before sharing that text with the helper.
4. The helper can use the delivered passage to refine the next literal or try another spelling after a miss. It can stop by returning `null` after any completed search. Manager rejects repeated literals.
5. Manager merges readable hits by source and revision. The helper ranks the best five, or all if fewer are available. With no readable hits, Manager skips ranking and returns an empty list.

The default window is 12 documents per literal in corpus order. Set
`--limit` to a value from 1 to 20. Only hits whose searchable text matches
the pinned material view byte for byte can supply `match_read_start`.
The assistant uses metadata alone for other hits, including sealed views
and flattened Records. The caller can still use their original `read_args`.

The result separates Find receipts in `references` from Read receipts in
`read_references`. A consultation can issue at most three searches and three
Reads. The 3 KiB cap covers text delivered by those Reads. It excludes preview
metadata and repeated model inputs. The caller retains the pinned `read_args`
for the recommended sources.

### Search limits

Knowledge sends only scoped local body fields to `rg` on standard input.
Each literal must fit in 512 UTF-8 bytes on one line. Matching ignores case
and treats punctuation literally. For example, `staging_completion` skips
`staging completion`. The default Find can match both spellings.

Manager checks the frozen policy. Each search records `ripgrep-literal-v1`,
counts, truncation and `ranking_applied: false`. Lexical ranking replay
rejects these unranked searches. Keep the original request and search receipt
together. Rebuilding a ranking request from the query and limit drops the
search mode and cannot verify a literal search.

To audit a consultation, check the mode and selection method on each original
search. Follow each Read receipt's `request.search_ref` back to the search
that supplied the pinned handle. Check the delivered UTF-8 bytes against
`context_bytes_used` for each Read (at most 1,024), then sum them across the
consultation (at most 3,072). If no hit has a verified offset, the shortlist
can still contain hits while `read_references` is empty and zero bytes were read.

Each scan has at most ten seconds within the remaining search budget. A NUL
in a searchable body or more than 64 MiB of framed input aborts the scan.
A missing executable, invalid input, search error or timeout fails the
consultation. There is no automatic fallback to Find.

## Session limits

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
