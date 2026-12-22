# Finding and reading knowledge

This is the K2 read slice of the [knowledge base contract](knowledge-base.md).
Existing imported engine catalog IDs remain unchanged. The unsealed source
catalog uses backend-scoped `inferrsi.<backend>.skills.*` IDs for generated
Skill records. The standalone CLI and Python reader work without a conversation
or workflow object. Run this example at the root of an InferRSI source checkout.

```python
from pathlib import Path
from inferrsi.knowledge.knowledge_operations import KnowledgeReader

reader = KnowledgeReader(skill_root=Path("src/inferrsi/knowledge/data/skill_library"))
result = reader.collect(ids=["calibrate-serving-simulation"], material=True, limit=1)
item = result["items"][0]
source = reader.resource(item["ref"], "playbooks/measurement/calibrate-serving-simulation/references/source-notes.md",
                         revision=item["revision"])
```

## CLI access

Use `inferrsi knowledge find` to discover material and `inferrsi knowledge read`
to open or write it. The Agent chooses the query, hits and files to read.
For ranked search and single reads, `inferrsi find QUERY` and
`inferrsi read` remain stable short forms. Pass a chosen hit's
`read_args` unchanged to the same launcher. For optional file browsing and
citation in a session, see [`knowledge directory`](#ranked-discovery-and-budgeted-context).

| Intent | Command after `inferrsi` |
| --- | --- |
| Browse L0 Tasks and references in a sealed release without writing a session | `knowledge find` |
| Open the full Task procedure | `knowledge read --task TASK` |
| List records in ID order or inspect one entry | `knowledge find --records --backend ascend --json` or `knowledge read ID --metadata` |
| Rank hits for a question | `knowledge find QUERY --json` |
| Request inventory for known items in caller order | `knowledge read --id REF1 --id REF2 --json` |
| Write cited Markdown for records in the current catalog | `knowledge read ID1 ID2 --format markdown --output notes.md` |
| Write exact bytes from a source bundle or Store | `knowledge read REF --resource PATH --revision REV --output FILE` |

For Markdown, use positional record IDs or supply both `--repo-type` and
`--backend` with optional filters. Omit `--output` to print the text.
For a named UTF-8 attachment, keep the reference, revision, path and source
from the read that exposed it. For raw file output use the same pins with
`--output` on a source bundle or Store.

For local Skills and Cases, `--skill-root DIR` selects a custom library.
On an unsealed installation, `--installed-library` selects the bundled Skill
tree. A read-only `--store` requires the store's recorded Skills root if one
was configured. See the [operation guide](guides/operations.md) for flags and
[knowledge README](../src/inferrsi/knowledge/README.md) for source layout.

```bash
inferrsi knowledge find 'Ascend OOM after caching per-step masks' --kinds case --no-external --json
```

Older scripts can still call `knowledge navigation`, `knowledge list`,
`knowledge show`, `collect`, `context`, `resource` and `catalog-select`.
These aliases forward to the same operations. Historical receipts can retain
the original operation names.

Direct reads of checkout Skill bodies require PyYAML, a core dependency (the
`skills` extra remains a compatibility alias). On an install without PyYAML, `find`
opens a matching indexed installed Skill through its package projection.
Package-only operations and direct Case reads also work without it.

### Reading a sealed release

Run `inferrsi knowledge find` to browse `tasks` and `materials` in the
installed generation. Use `task_read_args` for a Task. For ranked search,
this example chooses a matching Skill and opens its returned layer.

```python
import json
import subprocess

def cli(*args):
    return json.loads(subprocess.check_output(["inferrsi", *args]))

result = cli("knowledge", "find", "PyTorch", "--kinds", "skill", "--no-external", "--json")
for hit in result["items"]:
    if hit["id"] == "pytorch" and hit.get("read_args"):
        page = cli(*hit["read_args"])
        print(page["ref"], page["revision"], page["status"])
        break
else:
    print("No matching Skill in these results")
```

An ordinary Skill's L0 read opens navigation. To request the procedure,
pass its returned `ref` and `revision` to `inferrsi read REF --revision REV --layer L2`.
For a Record marked `requires_decision`, follow the scoped workflow below.
`knowledge find --records` lists Records in the current catalog. A source
Skill filter can return no rows here. Use `--metadata` with an ID from the
current Record inventory.

### Ask which Record items apply

Ask a specific question about Record v2 with `--purpose`. An inventory entry
marked `requires_decision` identifies a Record without exposing its original
text. Ordinary checkout searches exclude decision-only bodies. A v1 snapshot
cannot supply scoped decisions.

For example, save the known target facts in a UTF-8 file `target.json`.

```json
{"model":"MiniMax-H3","backend":"ascend","engine_version":"0.30.0"}
```

From the InferRSI repository root, check the local explanation of KV placement.

```bash
inferrsi knowledge find 'MiniMax-H3 reference KV placement across Ulysses ranks' \
  --checkout . --purpose mechanism --conditions target.json --json
```

Choose one use from `observation`, `mechanism`, `effect`, `quality`, `procedure`
and `action`. To ask what to do, use `--purpose action`. Omit unknown facts
or set them to null. A supplied `--backend` must agree with the file.
The reader supplies the clock. To check the installed release instead,
run the same query with the installed CLI and omit `--checkout .`.

A standalone CLI loaded from an unsealed source tree can infer that tree
for a decision. An installed release defaults to its sealed generation.
Changing the working directory leaves the default source unchanged.
Use `--checkout DIR` to select an InferRSI repository root explicitly.
The reader opens local Record data offline. A failed read never switches
sources, and a local decision grants no release or session access.

Explicit `--checkout` requires a standalone `--purpose` or a matching pinned
decision read. Keep it separate from managed sessions, plugin hosts,
generation overrides, `--skill-root`, `--installed-library`, `--store`,
external sources and historical reads.

Pass the selected hit's entire `read_args` array to the same launcher.
A checkout hit pins the absolute `--checkout` root, qualified reference,
`--revision` and `--decision-binding`. The snapshot covers the actual bytes
of the Records and their dependencies, including uncommitted edits and
untracked Records. The binding keeps the original target facts and purpose
across working directories. Repeat Find if any Record changes, the root
moves or you need different facts or a different purpose. Read rechecks
the binding, source, access and current eligibility.

With `--session`, decisions use the installed generation and the registered
search. WorkSwarm's `inferrsi_find` takes `purpose` and a `conditions` object
directly. Pass its exact `read.target` to `inferrsi_read`.

Inspect `decision_view` and `decision_receipt` together. An expired item can
disappear between calls. If a byte limit cannot fit the item with its
restrictions, the reader omits the whole item. A receipt records what was
prepared for delivery. It cannot establish that a model consumed the text.
Ordinary receipts identify source and view bytes by digest. See
[service reuse](guides/service-reuse-campaigns.md) for verification by value.

The same decision options apply to `knowledge find --records --json`,
`knowledge read ID --metadata`, batches, cited Markdown, catalog selection
and direct pinned reads. To audit an original in a sealed release with the
required authorization, use a separate standalone
`inferrsi read package:<id> --revision <revision> --layer L3 --history`.
Never substitute this historical text for a current decision.

### Read a decision card

`find --decision-cards` adds a `decision_card` to each readable Skill and Record
hit and to each displayed Case finding. For example, this query shows three
findings from the existing Sarathi Case in query-relevance order.

```bash
inferrsi find 'Sarathi chunked prefill' --kinds case --limit 1 --decision-cards --no-external --json
```

Follow the selected link's `open_argv` (executable and arguments) or pass its
`read_args` to the CLI. It specifies `read REF --revision REV --layer L1`, the
same source options, and the finding selector when needed. For the TTFT/TBT
finding the selector is `case.json#/findings/3`. The index counts from zero in
the original Case JSON at that revision. A unique authored ID yields `id:<id>`.
The usual L0 ranking, material command and hit preview are available alongside
the opt-in link.

The returned `card` identifies the qualified reference, revision and atom.
If a ranked source changes before Find can pin the decision link, the link
reports `unavailable`. Repeat Find to rank the current declaration and body.
`card.decision` exposes applicability, prerequisites, refusal or limits,
recommendation and validation. Values come from the frozen declaration.
The `refusal_or_limits` object carries each populated `refusal_point`,
`failure_modes` and `limitations` field under its original name.
A Case recommendation carries the attempted direction **with its outcome and
reason**, and its validation field gives the author's revisit condition.
`card.declared` preserves the corresponding source fields, including the original
verification, evidence state, sources and limitations when supplied.
For example, a Record can declare `verification.locally_verified: false` and
an evidence level of `guidance`. A projected field may be empty or null.

- `complete` means all decision fields have a declaration. `partial` returns
  the card and its `missing_fields`. The source's evidence state applies in
  either case.
- `card_bytes` counts the UTF-8 bytes of the canonical JSON **card object**.
  Object keys are sorted, non-ASCII characters use UTF-8, and separators are
  a comma and a colon with no whitespace. The enclosing response and CLI
  formatting are outside the count. Add `--max-bytes N` to the pinned read to
  enforce a limit. A card of exactly N bytes fits. `over_budget` returns the
  required size, missing field names and source read options, and omits the
  whole card.
- `unavailable_revision` reports the requested reference and revision when the
  selected authority lacks that snapshot. A retained Store revision can remain
  readable after its head advances.

`next_read_args` opens the original L2 body at the same revision. When the
declaration lives separately, `source_read_args` opens it (the original
`case.json`, a legacy Skill sidecar, or Store metadata). Use
`knowledge read REF --resource PATH --revision REV --output FILE` with
the same source options for the raw attachment bytes.
Python callers can use
`reader.read_decision_card(ref, revision=revision, finding=selector, max_bytes=limit)`.
For a Skill or Record omit `finding`.

A selector that already holds the result of `reader.read_resolved` can project
directly from that read. Keep the returned pair together, including its
qualified owner. The Bundle revision covers the manifest and resource bytes.
Only the reader supplies their authority. Two checkouts can use the same
`checkout:` reference, so keep the pair from the checkout that supplied the body.

```python
from inferrsi.knowledge.decision_cards import project_decision_card

held = reader.read_resolved(selected_ref, revision=selected_revision)
result = project_decision_card(
    held, reference=selected_ref, revision=selected_revision,
    finding=selector, max_bytes=remaining_bytes,
)
```

The projection checks the selected qualified reference, Bundle ID and revision
in memory. A mismatched identity raises `IdentityError`. A changed revision
raises `UnavailableRevision`. Pass `compact=True` for the compact form. A
caller that delivers bodies first can pass the remaining budget and charge
`card_bytes` only when the result includes `card`. Ordering multiple selections,
accounting for their bodies and checking catalog snapshot freshness belong to
the caller.

For a compact read, append `--compact` to the L1 link's `read_args`. For
example, append `--compact --max-bytes 4096` to request the entire decision
within 4 KiB. The caller chooses the budget. The size advertised by Find
still describes the full card.

The compact card has `view: "compact"` and retains the full `decision`,
`status`, `missing_fields`, qualified reference, revision and atom. Its
`declared` object keeps the author's origin, status, state and downstream
impact when present. `validation_evidence` keeps any original
`empirical_validation` and `verification` declarations, including an explicit
`false` for local verification. A null value means neither field was
declared. A validation plan describes what to check. Evidence of execution
comes from the source declaration. For Case findings, `finding_context`
preserves extra qualifiers such as scope. The decision already carries the
direction, outcome, reason, bounds and revisit condition when declared.

`omitted_declared_fields` names raw full-L1 fields whose original form is
available at the pin, including sources, claims or the original finding.
Use the response's `full_read_args` to open full L1 with the same source
options and selector. In Python, pass `compact=True` to
`reader.read_decision_card(...)`, then call
`reader.read_decision_card(**result["full_read"])` on that reader. Both
routes are available even when `over_budget` omits the compact card.

For the unsealed bundle reader, every item has an owning `authority`
(`package`, `checkout` or `store`) and a qualified `ref` of the form
`<authority>:<id>`. Public IDs may be used unqualified while they resolve
to exactly one authority. For an ambiguous ID, `read` names the qualified
choices. Explicit Collect reports an omission. A full Collect returns each
qualified item and lists the ID under `collisions`.

In this reader, omitting `skill_root` gives inventory and reads over the
source package, including `inferrsi.ascend.skills.ascend_graph_mode`.
It loads the catalog and complete Skill library once per snapshot.
Inventory and exact selection apply
the `repo`, `tier`, `backend` and `scenario` filters to package items.
Filters apply before output limits. Package metadata filters run before loading
resource bytes. Each item omission has a reason code such as
`unknown_identity`, `ambiguous_identity`, `invalid_identity`,
`duplicate_identity`, `unavailable_revision`, `invalid`, `filters`,
`output_limit` or `index_unavailable`. Errors also include a `detail` message.
An empty result reports `no_match`.

Per-item omissions apply after identity discovery. A checkout whose registered
names or case identities cannot be trusted fails discovery explicitly. Examples
include a skill registration whose path disagrees with its name and a missing
or duplicate Case ID.

## Ranked discovery and budgeted context
Use `knowledge find QUERY` to rank Cases, Skills and Records. Follow the
selected hit's `read_args`. A standalone source Skill read opens its body.
A [sealed Skill read](#reading-a-sealed-release) starts at L0. A decision
hit returns only the scoped view.
the primary body. A decision hit returns only the scoped view.
A linked procedure, example or data file can be read separately by its exact
resource path and revision. An ordinary search or body read does not request
the owner's attachment bundle.

To choose from a full [catalog](catalog-selection.md), run
`inferrsi knowledge find QUERY --catalog`. When selection is requested, the
Agent reviews the cards and supplies a JSON file with `snapshot_id` and
`selections`. Run `inferrsi knowledge read --catalog QUERY --selection picks.json`
with the same query, source, filters, purpose and target facts. Refresh a stale
snapshot and select again. If the catalog exceeds its input budget, follow
the returned Find fallback on the same source.

For a campaign search, set `SESSION` to the session directory.

```sh
inferrsi knowledge find "fixed seed diffusion baseline" --session "$SESSION"
```

Run the emitted scoped `read` for the relevant hit. The session records the
ordered hits, then the read it actually served. Find reports zero delivered
bytes even when it returns hits. Each operation returns its campaign-relative
receipt in `reference.path`. An empty resource produces an `empty_context`
receipt for audit. A round can cite a scoped read that returned content.
Historical captures remain available for reviewing and replaying old rounds.
For a round, pass the delivered context's `reference.path` to `--knowledge-ref`.

An Agent can also inspect authorized files directly when the session permits it.
Enable guidance for both commands and choose a file from the read-only directory.

```sh
INFERRSI_AGENT_GUIDANCE=1 inferrsi knowledge directory --session "$SESSION"
INFERRSI_AGENT_GUIDANCE=1 inferrsi knowledge directory --session "$SESSION" --cite "$ID/$FILE"
```

Set `ID` to the returned directory ID and `FILE` to the selected file's
path relative to that directory.
Register only files actually used. Cite the resulting `delivered_context`
via its `reference.path`. The directory inventory and search receipts alone
cannot serve as delivered material.

To follow a link in the primary body,
append the path as printed, for example `--resource references/benchmark-commands.md`,
to the hit's read arguments. Keep the original `--session` and `--search-ref`.
Read resolves the link inside the pinned bundle and the receipt names the full
resource key in `content_resource`. A file link with a section fragment opens the entire file.

Each read records the actual UTF-8 bytes it returned at the hit's revision.
Large resources return a page with `content_range` and executable
`next_read_args`. Run those arguments to continue the same resource, revision
and search reference. Pages limit their JSON content string to 6 KiB so the
normal Agent tool response can carry the content and its receipt together.
This is a per-response size limit; it does not limit how much of the file you
can read. `next_byte_range` also exposes the continuation coordinates for
callers using `--byte-range START LENGTH`. Use `--byte-range 0 3900` to
request at most the first 3,900 UTF-8 bytes. Each receipt identifies the
bytes in that page. A scoped read serves one selected body or linked resource.
For an exact L1 decision card, follow the card's pinned `read_args`.
For the unsealed bundle reader, use explicit bundle assembly to deliver
files as a group. To inspect its resource inventory, run
`read ID --revision REVISION` without `--material` or `--resource`.

A benchmark plan can require a particular card under a fixed query, scenario
and byte allowance. Run its supplied Find request and open the card before
submitting round one. Reads return their content even when the allowance is
zero. The report counts the real bytes returned for that request, including
repeated reads and attachments. An over-budget delivery, a late read or a
retry with a larger allowance excludes the pair from card-effect conclusions.

For [service reuse](guides/service-reuse-campaigns.md) on a sealed installation,
specify a Record `--purpose` with the session search. Include `--conditions` for
known facts. The service verifies the retained sources by value on Read.
The unsealed checkout's legacy Find retains the hit's actual body and supporting
files before returning the search receipt. Reads and continuations use this
retained source, including after the installed package changes. The source
commit remains provenance. Each read retains its own content, resource path
and search reference under that campaign’s fingerprint-free protocol. Historical
receipts remain readable; a search made before source retention must be repeated
before it can supply new reads.

### Inventory and batch reads

**Sealed release.** For ordinary Skills, `knowledge read --json` returns
inventory. You can narrow it with `--id`, `--revision REF=REV`, `--kind`,
`--limit` or `--max-bytes`. Use the returned pins for each selected item.
This example opens up to two Skills from the current installation.

```python
import json
import subprocess

def cli(*args):
    return json.loads(subprocess.check_output(["inferrsi", *args]))

inventory = cli("knowledge", "read", "--kind", "skill", "--limit", "2", "--json")
for item in inventory["items"]:
    page = cli(*item["read_args"])
    print(item["ref"], item["revision"], page["status"])
```

This inventory has no `--context-bytes` or `--material` mode. Keep the
returned references and revisions together. If a pin is unavailable,
repeat Find. For Record decisions, use the [scoped query](#ask-which-record-items-apply).

**Unsealed source checkout.** Use `knowledge read --id REF` to assemble a
batch of known materials. Pin an item with `--revision REF=REV`. Without IDs,
`knowledge read --json` enumerates items in qualified identity order.
Explicit IDs retain caller order, subject to filters, revision availability
and `--limit`. Use `--relevance` with explicit IDs to prioritize optional
files within those bundles. A Store can supply retained revisions under
the [store read and revision rules](knowledge-store.md). This example uses
two Skill records generated from the source registry.

```sh
inferrsi knowledge read --id package:inferrsi.ascend.skills.ascend_graph_mode \
  --id package:inferrsi.ascend.skills.ascend_device_health \
  --context-bytes 65536 --json
```

A Harness candidate generator can request a reproducible input file for a
question. It selects pins with Find, packs the primary bodies in rank order up
to the input limit, then uses any remaining bytes for supporting resources.
Its manifest identifies the bytes delivered and the omissions.

For a manual capture in a directory initialized by `inferrsi evidence init`,
use `inferrsi knowledge read --archive DIR --capture-id ID --id REF`.
Supply both archive flags and a fresh capture ID. Add `--revision REF=REV`
to pin the requested bundle. Use `--skill-root` or `--store` for manual
capture when a sealed generation is installed. Checkout decisions cannot
be archived this way.

This explicit bundle operation has its own byte cap. The published context
for an indexed Skill includes its declared references, notices and licenses.
If the body and required files together exceed the cap, the batch reports
`context_limit` for that bundle. Its `record.json` package entrypoint remains
available with `--material`.

| Additional result | Meaning |
| --- | --- |
| `retrieval` | Recorded entry, filters, ranking execution, returned-item scores and budget counts; outside budgeted item/resource payloads. See [retrieval observations](guides/knowledge/knowledge-retrieval-trace.md#execution-observations) |
| `selection` | Method, cue, scope and whether discovery ranking was applied |
| `contexts` | Selected owner views, each with `ref`, exact Bundle `revision`, resources, `content_bytes`, resource omissions, sources, attribution and limitations |
| `context_omissions` | Owner context unavailable: `unsupported_context`, `index_unavailable` or `context_limit` |
| `context_bytes`, `context_budget` | Used body bytes, requested ceiling and accounting method |

Each context resource reports its canonical `path`, `role`, UTF-8 `content` and
the SHA-256 of those delivered bytes. A `whole-resource` locator covers the
entire file. A `skill-procedure` locator delivers the complete procedure and host
frontmatter, omitting the structured `metadata.inferrsi` block from prompt
context. Its `source_sha256` covers the entire file, and `source_byte_ranges`
lists the half-open byte ranges whose concatenation reproduces the projection. Use the parent ref,
revision and path with `knowledge read REF --revision REV --resource PATH --output FILE`
to reproduce the source bytes. The skill procedure, declared references,
provenance readsets and owner licenses are mandatory.
Licenses are retained along each required resource's skill/repository/framework
directory ancestry inside the packaged library, including cross-skill prerequisites.
Owner-local named license/notice files (including retained `*-LICENSE.md` and
`THIRD_PARTY_NOTICES.md`) and explicit `skill_metadata.sources[].third_party_notices`
paths are mandatory as well. Declared notice paths use the same boundary and
existence checks as declared references. These resources never depend on a
relevance match; their delivered bytes count toward the mandatory set.
If that set does not fit, the owner's entire context is omitted, with required
and available bytes, and a later smaller context can still fit. The owning item
can still be returned. Mandatory instructions are never truncated.

Remaining owner-local Markdown, JSON, text and CSV resources are optional. With
a cue, Find ranks their filenames and text within the owner and only positive
matches are eligible. An empty cue uses resource path order. The context's
`omissions` list nonmatching, oversized, non-UTF-8 and ineligible resources
such as scripts. Follow links to further material through
the owning revision. Use `reader.read` in Python for the complete Bundle.

The context budget sums exact UTF-8 resource-body bytes across owners in selected
item order, counting a shared resource again if returned for another owner.
It excludes provenance, hashes, omissions and control metadata. The separate
`max_bytes/material_bytes` contract still counts serialized existing item payloads;
adding context does not change those item payloads. Use `--json` for full
provenance/accounting. CLI text mode prints complete context bodies in delimited
blocks plus resource/owner omission codes.

Collect validates a generated Skill projection against the packaged registry,
owner mapping and resource hashes when building an exact context view. Missing or stale bindings produce `index_unavailable` in
the corresponding item or context omissions. Refresh projections with the
existing `tools/knowledge/build_skill_index.py` after committing their inputs.

Offline fixtures establish compatibility and bounded deterministic selection.
Task outcomes, tokens and latency require a separately authorized comparison
through [Skill Eval](skill-evaluation/README.md), with cases, versions and budgets frozen
before agent execution. Selection scores and green software checks do not
establish skill efficacy.

## Identity and resources

The following `Bundle` examples use the unsealed source reader or a Store.
For a sealed Skill, follow the [generation's read arguments](#reading-a-sealed-release).
A `Bundle` contains normalized metadata, content bytes and dependency revisions.
Its SHA256 revision covers metadata, every included resource hash and every
resolved dependency revision. Resource-only changes change the revision.
Selected resource reads require the exact returned revision. A changed checkout
or installation rejects an old revision; it never substitutes new bytes.
This reader does not itself retain history or claim standalone exports.

`read --material --omit-resources` returns the entrypoint, provenance,
applicability and revision. For skills with embedded InferRSI metadata,
`content` carries the procedure and its host header. `content_view` supplies
the delivered SHA-256, source SHA-256 and half-open byte ranges in the source.
The explicit resource read at the same revision returns the original bytes,
including the annotation. Older sidecar-backed procedures retain their
original entrypoint content. Use `read --resource <key>` to display a specific
UTF-8 resource in `content` and its key in `content_resource`. Read accepts an
exact key or a path relative to the primary body. Exact keys take precedence.
Use `./` to select a body-relative path if the two names overlap.
A Markdown link with an anchor, such as `note.md#setup`, opens the file
relative to the body when that file is in the bundle. Follow
`next_read_args` to finish a paged read. To list resource paths and digests,
run a standalone `inferrsi read <ref> --revision <revision>` with the same
source flags. Leave out `--material`, `--resource` and `--omit-resources`.
These views use the same full-bundle revision.

- Local skills include their complete owner folder (except incidental
  `__pycache__`, `*.pyc` and `.DS_Store`) and declared cross-skill references,
  whether declared in skill frontmatter or a legacy checkout sidecar. Other links remain navigation in the required full checkout.
- Local structured cases keep their own identity, observation and source limits.
  A case bundle holds its record, content and any `required_resources` declared
  relative to the record; missing, unsafe or escaping resources fail. Case
  `references`/`dependencies` declarations are rejected rather than ignored;
  external evidence stays a source pointer.
- Every declared `skill_documents` edition must be present in the retained
  library; a missing target fails the read instead of leaving a dangling link.
- Existing imported engine catalog records retain IDs/tiers/state. Records with `skill_documents` include the
  entire packaged library as one conservative dependency closure: languages,
  manifests, licenses, helpers and transitive references are preserved. This is
  intentionally broader than one procedure; an unrelated library edit changes
  that dependency revision. It is not a duplicate editable authority.
- All included paths are relative POSIX resource keys. Absolute paths, traversal
  and symlinks are rejected. Missing declared resources/dependencies fail visibly.

Git commits (including explicitly partial historical prefixes), paper versions,
document snapshots and internal artifact identities are distinct source types.
Legacy unnormalized provenance remains `unknown`; an unrecognized legacy type such
as `upstream_report` is kept as `original_type`, with pointers in the original
material; no SHA or source verification is invented. Content revision is neither
an upstream source pin nor an experimentally tested engine revision.

Both adapters are read-only: no reader call writes to the checkout, the installed
package, evidence or either matrix. The separate writer slice retains immutable
store-owned candidate bundles in one authorized store. Reading or collecting
supplied code never runs it or grants permissions.

## Retrieve diagnostic options

Use `find QUERY --kinds case` to locate rejected directions. In a sealed
release, follow the selected hit's `read_args`. In a source checkout, use
the identity and revision from that library to reopen the exact Case.

```python
reader = KnowledgeReader(skill_root=Path("src/inferrsi/knowledge/data/skill_library"))
case = reader.read("checkout:case.qwen-ascend-rejected-directions",
                   revision="<revision from read>")
```

Other example queries are `B300 RMSNorm` and `Drama3 prefix reuse`. Include the
mechanism and symptom to narrow the results. Read the Case's conditions and
limitations before applying the observation.

For explicit CLI resource-path resolution from the installed library (PyYAML, a core
dependency, required), or a custom library selected with `--root`:

```bash
inferrsi skills resource inference-optimization-casebook cases/qwen-ascend-rejected-directions.md
inferrsi skills reference optimization-search-policy ../../../casebooks/inference/inference-optimization-casebook/cases/drama3-rejected-directions.md
```

These commands return a `path` for your file reader; they do not load the body
or execute it. The Python `read` example above returns the selected case bundle.

Read observations, limitations and suggested revisit conditions before acting.
In an unsealed package, case files ship inside the library and are retained
as resources of its catalog bundles. To read an individual `checkout:case.*`
identity there, select the bundled library with `--installed-library` or a
custom checkout with `--skill-root <path>`. Cases retain their recorded
verdict and verification scope.
