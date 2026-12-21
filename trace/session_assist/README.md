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

## Search approved GitHub documentation

When three local Find calls leave a gap, the knowledge assistant can choose an
approved repository and search its Markdown once using one of the existing
Find queries. Public lookup is optional. It is available only in
ordinary one-shot project sessions with unsealed Knowledge.

Choose one option for both the intake preview and the approved
`inferrsi session start project` command.

| Start option | What the assistant can do |
| --- | --- |
| `--public-sources` | Select one approved source and one of the three local queries, or skip the lookup. No repository argument is needed. |
| `--public-repo OWNER/REPO@SHA[:DIR]` | Search one specified pin once, using the original 12-file window. |

Check `campaign_launch.public_repo` in the brief. For a list it contains the
pins, directories, licence paths, limits and grant digest. Changing the list
or its limits requires fresh approval. Starting a project makes no request to
GitHub. A project with neither option stays local.

After diagnosis, opt in for one consultation with ripgrep (`rg`) on PATH.

```bash
inferrsi session assist knowledge --session "$SESSION" --search-public \
  --question "When can a transfer buffer be reused?"
```

Suppose the local queries are `KV transfer`, `buffer release` and
`wait_for_transfer`. If local previews leave a gap, the assistant can pick
the runtime manual and reuse `wait_for_transfer`. Only that manual's approved
scope is fetched. The assistant cannot add a source or run a second search.

### Operator approval

A human administrator reviews each source and provisions the grant outside
the agent workflow. The grant applies to one checkout and runtime user. It
also names the permitted recipient of previews. For a Chat Completions service
set `recipient` to the exact model and final endpoint including
`/chat/completions`. For Codex set `{"adapter":"codex","model":"gpt-6.2-sol"}`
only on a host where the administrator controls the CLI installation and its
routing. This trusts the local Codex adapter, not a verified downstream URL.
A missing or different recipient leaves local Find available and blocks
public lookup. Changing a list grant requires renewed intake approval.

On POSIX, provision a root-owned JSON file of at most 8 KiB under
`/etc/inferrsi/public-repositories/<project-id>.json`. Use a mode such as
0640 with a group that permits the designated user to read it. The file and
every directory from the filesystem root must be root-owned, free of symlinks
and unwritable by group and others. The application has no grant writer and
ignores `HOME`. Public lookup stays disabled for root, mismatched real and
effective user IDs, and unsupported platforms.

For a checkout with resolved path `root`, use
`hashlib.sha256(os.fsencode(root)).hexdigest()` as the project ID. The file
requires these common fields for either option.

| Field | Value |
| --- | --- |
| `uid` | Numeric non-root user ID permitted to run the lookup |
| `project` | Absolute resolved project checkout path |
| `checkout` | Object returned by [checkout_identity(root)](../src/inferrsi/apps/integrations/project_binding.py) |
| `recipient` | For example `{"adapter":"chat","model":"my-model","endpoint":"https://models.example.org/v1/chat/completions"}` |
| `allow_model_previews` | Boolean `true` after approval of model access |

**Approved list.** Add the following fields to the same object. Replace each
placeholder with a reviewed 40-character lowercase commit SHA. Use a narrow
directory when only a particular manual or Skill is relevant.

```json
{
  "allow_source_selection": true,
  "sources": [
    {
      "source": "example/engine@<engine-commit>:docs/transfer",
      "license_path": "LICENSE",
      "max_files": 24,
      "max_bytes": 1048576
    },
    {
      "source": "example/runtime@<runtime-commit>:manual",
      "license_path": "LICENSE.md",
      "max_files": 32,
      "max_bytes": 2097152
    }
  ]
}
```

Set `allow_source_selection` only after approving disclosure of the listed
pins to the model and letting it choose one. Existing experimental cache
grants do not authorize this action. Update the grant and repeat intake.
The administrator can approve one to eight distinct pins. The positive file
and byte limits across the list may total at most 64 files and 4 MiB.
At lookup the worker verifies that the selected licence path is a regular
file in the pinned tree. The administrator reviews rights and eligibility.
Enforcing a separate source-licensing registry remains open.

**Single pin.** Use `source` and `license_path` instead of `sources`. The source
must match the exact `--public-repo` argument. The optional boolean
`allow_path_ranking` defaults to false. It affects only single-pin grants.

Remove the file to revoke access, including in resumed sessions. The worker
checks the grant before each GitHub request and the assistant checks it before
sharing excerpts for ranking. An in-flight request can finish. Revocation
cannot retract text already sent to a model. Protect the runtime and provider
settings separately. The grant controls this lookup only.

### Search, limits and receipts

Only `--search-public` creates an assistant view of the existing
[channel registry](../src/inferrsi/knowledge/atomic/channels.py). Apps
registers one GitHub discovery source per approved pin. These sources are
invisible to ordinary Find and cannot be opened by a managed Read.

After local Find, the assistant can decline the lookup. In list mode it
returns only `source_index` and `query_index`, both zero-based. Manager
resolves them against the approved pins and the three queries already run.
An unknown index or an extra field such as a new query or URL prevents the
lookup. Single-pin mode keeps its existing choice of a single literal.
Both use a single-line literal of at most 256 UTF-8 bytes. Manager provides
the eligible query indices without renumbering them. If none qualify, it
skips source selection and keeps the local results. A local Find phrase
may have no exact match in upstream text.

Including planning and final ranking, a public consultation uses at most
three model calls. Omit `--search-public` to keep a consultation local.

- Apps requests pinned commits and trees from `api.github.com` and files from
  `raw.githubusercontent.com`. It sends no search text to GitHub. GitHub can
  infer the topic from the repositories accessed. The chosen model sees the
  question, local previews, approved pins and any matching excerpts.
- A pinned directory limits retrieval to Markdown under that directory.
  Without it, only the root README.md, Markdown under `docs/` and any
  `SKILL.md` qualify. Each regular file may be at most 128 KiB. The worker
  checks its size and Git blob ID before using it.
- **List mode** uses alphabetical path order independent of the query.
  Files that do not fit the remaining byte budget are skipped. The lookup
  uses at most 20 seconds within the session's pre-final budget. Document
  bodies are discarded after the scan.
- **Single-pin mode** keeps Skills first, then alphabetical paths. When more
  than 12 files qualify and path ranking is approved, Apps compares normalized
  path words to the literal, preferring a full sequence, then distinct word
  overlap. Ties and downloads retain the original order. The selected paths
  can reveal the topic. The method reports `path_terms` only when the set
  changes. A fixed window can miss a relevant document with a generic name.
- Local ripgrep checks each downloaded body case-insensitively. Each search
  offers at most 12 matching files with up to 240 characters from the first
  matching line of each file. The assistant recommends at most five results
  in total. Local `items` retain pinned `read_args`. Unverified `public_leads`
  include the combined rank, URL, path, revision and SHA-256. Never install or
  execute an upstream Skill from these results.
- Inspect `public_search.selection` for the method and eligible and fetched
  counts. In list mode `public_search.source` identifies the selected pin and
  `query_index` identifies the local Find call. Compare `matched` with
  `preview_count` and check `truncated`. A miss covers only the searched files.
- Manager writes one public lookup record in the session's `knowledge/`
  directory before ranking. It contains metadata, digests and links to the
  local Find receipts. The public record omits raw search text and snippets.
  `public_search.reference` points to this record. Revocation before ranking
  can set `previews_withheld`.
- A completed search reports `ok`. The other states are `skipped` when the
  assistant declines, `not_enabled` for a missing or changed grant, and
  `unavailable` for a rejected selection or failed lookup. Local results
  remain eligible while session time remains.

Public search cannot be combined with a vendor channel, `--advice`, benchmark
sessions, managed service execution, sealed Knowledge or `--knowledge off`.

## Scope of the draft

This synchronous prototype targets a single active caller. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../../tests/apps/test_session_assist.py)
