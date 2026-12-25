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
- **Public shortlist (`--search-public`).** This extends the default shortlist with at most one lookup in an [approved public source](#search-approved-public-sources). It takes three Find calls and at most three model calls.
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

## Search approved public sources

After its three local Find queries, the assistant can reuse one of them on
**one** administrator-approved source or skip the lookup. Each source is
pinned to a full commit SHA or to the SHA-256 digest of each page.

| Source | What is searched | What the source receives |
| --- | --- | --- |
| GitHub | Markdown at an approved commit | Repository, commit and file paths |
| GitLab or Gitee | Markdown at an approved commit on gitlab.com or gitee.com | Repository, commit and blob IDs |
| Official documentation | Text extracted from approved HTML pages over HTTPS after SHA-256 verification | Exact page URLs |

InferRSI scans the fetched text locally with `rg` and does not send the query
to the source. A host can still infer the topic from the requested resources.

1. Use an ordinary one-shot project session with `--knowledge on`. Add
   `--public-sources` to both the intake preview and the approved
   `inferrsi session start project` command. Omit it to stay local.
2. Check the sources, limits and grant digest under
   `campaign_launch.public_repo`. Changes require a new intake and approval.
   Intake makes no external request.
3. After diagnosis, opt in for one consultation with `rg` on `PATH`. Pass the
   Chat Completions model and endpoint approved in the grant.

```bash
inferrsi session assist knowledge --session "$SESSION" --search-public \
  --provider-base-url "$MODEL_BASE_URL" --model "$KNOWLEDGE_MODEL" --api-key-env MODEL_API_KEY \
  --question "When can a transfer buffer be reused?"
```

The model receives the question, local previews, source names and any matching
public excerpts. Codex remains available for local consultations but cannot
receive public previews.

`--search-public` requires the default Find mode. It cannot be combined with
`--search-mode ripgrep`, `--advice`, a managed vendor channel, benchmark
sessions, managed service execution, sealed Knowledge or `--knowledge off`.

### Operator approval

Before issuing a grant, a human project owner or administrator must verify and
sign off on a separate eligibility record for each source. Keep the record
outside the runtime grant JSON. The [Knowledge decision](https://github.com/InferMatrixLab/InferRSI/issues/1743#issuecomment-7987825819)
approves the lookup mechanism and leaves each source and recipient subject to
individual review.

| Record | What the reviewer verifies |
| --- | --- |
| Origin and version | Canonical repository URL and full commit SHA, or each exact HTTPS page URL and its SHA-256 digest. |
| License and scope | Location and applicable version of the license or terms, the content they cover, the approved project and checkout, and the permitted paths or pages. |
| Temporary retrieval | Evidence permitting the operator to fetch that content temporarily. |
| Local search | Evidence permitting local search of the fetched content. |
| Model previews | Separate permission to send limited excerpts to the named model at the exact final Chat Completions endpoint. |

Record who confirmed each permission and the evidence they used. Public access
and passing fixture tests establish no usage rights. The worker checks that
`license_path` names a regular file. Neither that check nor a `terms_url`
establishes that the terms apply to the selected content or allow model delivery.

Withhold the grant if any required information is missing or uncertain, or
if any permission is denied. If a permission is withdrawn or the content,
scope, terms or recipient changes, revoke the grant and stop retrieval and
preview delivery until a fresh review and intake are complete.

For public hits, v1 retains only pointers and provenance metadata, including
digests. Importing source content into Knowledge, saving it as a Skill, using
it as a managed Read or round evidence, or redistributing it requires separate
registration, a complete dependency closure and license verification under [#388](https://github.com/InferMatrixLab/InferRSI/issues/388#issuecomment-7162050237).

After this review, a human administrator provisions the grant outside the
agent workflow. On POSIX, create a root-owned JSON file of at most 8 KiB at
`/etc/inferrsi/public-repositories/<project-id>.json`. For a checkout with
resolved path `root`, the project ID is
`hashlib.sha256(os.fsencode(root)).hexdigest()`. The file and every parent
directory must be root-owned, free of symlinks and unwritable by group and
others. The designated user needs read access, for example through a group and
mode 0640. Public lookup stays disabled for root, mismatched real and effective
user IDs, and unsupported platforms.

| Field | Value |
| --- | --- |
| `uid` | Numeric non-root user ID permitted to run the lookup |
| `project` | Absolute resolved project checkout path |
| `checkout` | Object returned by [checkout_identity(root)](../../src/inferrsi/apps/integrations/project_binding.py) |
| `recipient` | Exact model and final endpoint, for example `{"adapter":"chat","model":"my-model","endpoint":"https://models.example.org/v1/chat/completions"}` |
| `allow_model_previews` | Boolean `true` after approving model access to previews |
| `allow_source_selection` | Boolean `true` after approving disclosure of the source list to the model and letting it choose one |
| `sources` | One to eight distinct entries, as below |

The example shows only the last two fields. Put them in the same JSON object as
the fields above. Keep only the reviewed entries. Replace the sample names, the
commit placeholders (40 lowercase hex digits) and the page digest (64 lowercase
hex digits over the raw body).

```json
{
  "allow_source_selection": true,
  "sources": [
    { "source": "example/engine@<engine-commit>:docs/transfer",
      "license_path": "LICENSE", "max_files": 8, "max_bytes": 524288 },
    { "source": "gitlab:example/group/runtime@<runtime-commit>:manual",
      "license_path": "LICENSE.md", "max_files": 8, "max_bytes": 524288 },
    { "source": "gitee:example/engine@<engine-commit>:docs",
      "license_path": "LICENSE", "max_files": 8, "max_bytes": 524288 },
    { "source": "docs:docs.python.org",
      "pages": {"https://docs.python.org/3/library/html.parser.html": "<page-sha256>"},
      "terms_url": "https://docs.python.org/3/license.html",
      "max_files": 1, "max_bytes": 524288 }
  ]
}
```

The positive file and byte limits across the list may total at most 64 files
and 4 MiB. A repository needs a regular file at `license_path` in the pinned
tree. For documentation, `terms_url` records the policy the administrator
reviewed. The operator is responsible for rights and provider rate limits.

A different model or endpoint at consultation time blocks public lookup and
leaves local Find available. Remove the file to revoke access, including in
resumed sessions. The grant is checked before each public request and before
excerpts are shared for ranking. An in-flight request can finish, and
revocation cannot retract text already sent to a model.

### Public lookup limits and receipts

- **Selection.** The assistant declines or returns a `source_index` and a
  `query_index`. Manager accepts only an approved source and one of the three
  local queries, on a single line of up to 256 UTF-8 bytes.
- **Repository scope.** A pinned directory limits retrieval to Markdown under
  it. Without one, only the root `README.md`, Markdown under `docs/` and any
  `SKILL.md` qualify. Files are fetched in path order, up to 128 KiB each, and
  checked against their Git blob IDs. A verified file containing NUL bytes or
  invalid UTF-8 consumes its budget and is skipped with `truncated` set.
  GitLab lists up to eight pages of 100 entries under the approved path.
  If the licence is absent from that listing, the worker checks up to eight
  pages of its parent directory at the same revision. Both listings share
  the 8 MiB metadata budget. An unverified licence blocks the lookup.
- **Documentation scope.** Pages must be exact HTTPS URLs on the named host,
  without a query or fragment. A changed page needs a newly reviewed digest.
- **Budget.** A lookup takes at most 20 seconds within the session's pre-final
  budget. The assistant receives up to 12 previews of 240 characters each, and
  document bodies are discarded after the scan.
- **Results.** The assistant recommends at most five results in total. Local
  `items` retain pinned `read_args`. Unverified `public_leads` include the
  combined rank, URL, path, revision and SHA-256. They cannot be opened by a
  managed Read. Never install or execute an upstream Skill from these results.
- **Coverage.** `public_search.source` and `public_search.selection` give the
  source and its eligible and fetched counts. Compare `matched` with
  `preview_count` and check `truncated`. A miss covers only the searched scope.
- **Receipt.** `public_search.reference` points to a record in the session's
  `knowledge/` directory with metadata, digests and links to the local Find
  receipts. It omits raw search text and snippets. Revocation before ranking
  can set `previews_withheld`.
- **State.** `ok` means the search completed, `skipped` that the assistant
  declined, `not_enabled` that the grant is missing or changed, and
  `unavailable` that the selection was rejected or the lookup failed. Local
  results remain eligible while session time remains.

## Session limits

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
