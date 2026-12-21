# Ask a knowledge question inside one optimization session

In a project with knowledge enabled, a caller can ask a question after diagnosis. The helper proposes three distinct search queries in one model call. Manager runs local Find once per query under the session’s frozen policy and merges readable hits by source and revision. The helper ranks the combined previews and returns the best five, or all if fewer are available. The caller can open any item using its original pinned `read_args`.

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

The default shortlist and cited advice use the model as follows.

- **Default shortlist.** One `plan` call produces all three queries. Manager runs Find once per query. If any readable hits remain after deduplication, one `shortlist` call ranks them. With no readable hits, Manager returns an empty list after the planning call.
- **Cited advice (`--advice`).** This mode uses up to three model calls. The `query` call produces one search. If Find returns readable hits, `select` picks one preview or abstains. Manager opens the selected hit with its pinned Read. If the delivered excerpts contain text, `advise` can return a suggestion with an exact quote or abstain.

For example, an `advise` reply can cite the first excerpt.

```json
{"excerpt": 0, "quote": "cpu.max", "suggestion": "Check the CPU quota recorded for this cgroup."}
```

The CLI invokes the selected model only on an explicit `session assist` request. In advice mode an explicit abstention or empty delivery returns `no_evidence`. Manager rejects unknown indices, invented quotes and stale session scope. A provider error propagates to the caller. A knowledge consultation can leave normal Find/Read receipts, even if the model abstains or fails.

## Check a public upstream repository when local previews leave a gap

This optional lookup is for ordinary one-shot project sessions using unsealed
Knowledge. Add the same argument to both the intake preview and the approved
`inferrsi session start project` command. Use a full lowercase commit SHA.
The optional directory narrows which documents may be fetched.

```bash
--public-repo InferMatrixLab/InferRSI@8cbfbea07c214a5d869967efd25c00f58391e0f5:docs/guides/knowledge
```

Review the source in `campaign_launch.public_repo` before approving the brief.
Starting the project makes no request to GitHub. The pin limits what a session
may request. The project operator separately controls whether a lookup can run.

### Operator approval

A system administrator reviews the licence and decides whether short excerpts
may be shared with the model chosen for each consultation. The grant binds
the checkout, runtime user and source. It does not bind a model or endpoint.
For example, a caller can switch from Codex to a compatible endpoint with
`--provider-base-url` and `--model` without changing the grant. If only certain
providers may receive excerpts, enforce that restriction on the host before
enabling public lookup.

On POSIX, provision a root-owned JSON file of at most 8 KiB under
`/etc/inferrsi/public-repositories/<project-id>.json`. Use a mode such as
0640 with a group that permits the designated user to read it. The file and
every directory from the filesystem root must be root-owned, free of symlinks
and unwritable by group and others. The application has no grant writer and
ignores `HOME`. Public lookup stays disabled for root, mismatched real and
effective user IDs, and unsupported platforms.

For a checkout with resolved path `root`, use
`hashlib.sha256(os.fsencode(root)).hexdigest()` as the project ID. The file
contains these fields.

| Field | Value |
| --- | --- |
| `uid` | Numeric non-root user ID permitted to run the lookup |
| `project` | Absolute resolved project checkout path |
| `checkout` | Object returned by [checkout_identity(root)](../src/inferrsi/apps/integrations/project_binding.py) |
| `source` | Exact approved `OWNER/REPO@SHA[:DIR]` |
| `license_path` | Repository-relative path of the licence the administrator reviewed |
| `allow_model_previews` | Boolean `true` only after approval |
| `allow_path_ranking` | Optional boolean, defaults to `false`. Set to `true` only if the administrator accepts that the requested paths can reveal the topic. |

The licence path records an attestation. Registry enforcement remains open.
If the helper reports `not_enabled`, check the file location and permissions,
then compare the UID, checkout identity and full source pin with the running
project. A missing or malformed grant also returns `not_enabled`.

Remove the file to revoke access, including in resumed sessions. The worker
checks the grant before each GitHub request and the assistant checks it before
sharing excerpts for ranking. An in-flight request can finish. Revocation
cannot retract text already sent to a model. Protect the runtime and provider
settings separately. The grant controls this lookup only.

### Run a consultation

After diagnosis, opt in for one consultation with ripgrep (`rg`) on PATH.

```bash
inferrsi session assist knowledge --session "$SESSION" --search-public \
  --question "How does CANNBot limit external knowledge to an approved checkout?"
```

After the three local Find calls, the helper checks the live grant. With a
valid grant, it can decline the lookup or supply one literal. This decision
costs one extra model call. Apps requests the pinned
commit and tree from `api.github.com` and downloads approved tree entries from
`raw.githubusercontent.com`. Apps never sends the question or literal as a
search request to GitHub. The configured model provider sees the question,
local previews and any matching upstream excerpts.

- Apps considers Markdown under the specified directory. Without a directory
  it considers the root README.md, Markdown under `docs/` and any `SKILL.md`.
  It downloads at most 12 regular files of up to 128 KiB each. By default it
  takes Skills first, then other files, in alphabetical order within each group.
  The local Find `--limit` is independent of this window.
- If more than 12 files qualify and the administrator permits path ranking,
  Apps compares the literal with eligible paths locally. It normalizes Unicode
  and case, splits on punctuation and underscores, then prefers the full word
  sequence followed by the number of distinct matching words. Ties keep the
  default order. For example, `KV cache` can bring `docs/zz-kv_cache.md` into
  the window. The download order stays fixed within the chosen set, but
  **GitHub may infer the topic from which files were requested**.
- `public_search.selection` reports `method` (`all`, `fixed` or `path_terms`),
  `eligible` and `fetched` on a completed scan. Large or excess files set
  `truncated`. A miss covers only the downloaded files. Relevant text may
  still be in a file with an unrelated name.
- One local case-insensitive literal search shows up to 240 characters from the
  first matching line per file. The assistant ranks local and public hits
  together and can return up to five in total. Local hits remain in `items`.
  Public recommendations appear separately in `public_leads` with their
  one-based rank in the combined list. Inspect each public result's pinned URL,
  path, revision and SHA-256 before relying on it. Public text is untrusted.
  Never run or install a Skill from a search result.
- `public_search.state` is `skipped` when the model declines, `not_enabled`
  when the lookup lacks a current operator grant, `ok` for a
  completed scan (including zero matches), or `unavailable` when the source
  cannot be searched. Missing ripgrep, a failed fetch, an incomplete GitHub
  tree or the 20-second lookup deadline leaves local results eligible while
  session time remains. Shared hosts can also hit GitHub's anonymous request
  limits, which return `unavailable`. The lookup also respects the final evaluation reserve.
- `public_search.reference` points to the search record in the session's
  `knowledge/` directory. It contains the search outcome and, for a completed
  scan, file digests and matching locators. Manager writes the record before
  model ranking, so a failed ranking leaves the search trace intact. If the
  grant changes after recording the search, only the response adds
  `previews_withheld`. Match text stays transient. Local hits retain their
  pinned `read_args`. Public links are discovery leads and cannot be used as
  `--knowledge-ref` evidence.

Omit `--search-public` to keep this consultation local. The public source cannot
be combined with a vendor channel, `--advice`, benchmark sessions, managed
service execution, sealed Knowledge or `--knowledge off`.

## Scope of the draft

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
