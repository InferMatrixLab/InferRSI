# Select evidence from a complete catalog

Use `knowledge find --catalog` to let the Agent select from a full catalog. Load the appropriate primary
task with `read --task <primary-id>` first. The seven task routes and the default
Find command are unchanged. Knowledge builds and validates views; the current
Agent or an application callback makes the selection. No model service, model
credentials or autonomous Harness search is introduced.

## One Knowledge API

CLI and Apps call two operations on the same source-bound `CatalogSelection`.

1. `snapshot(kinds=..., backend=...)` returns `snapshot_id`, the effective `scope`
   and a card for each eligible entry. Cards carry a qualified `ref`, kind and
   source revision when available. The Agent chooses from those cards. Full and
   short prompt projections use the same snapshot ID and contain the same refs.
2. `complete(snapshot_id, selections, **scope_and_options)` reopens the same
   source with the same `kinds` and `backend`. Each selection supplies `ref`,
   `reason` and `questions`, with optional `purpose`, `revision` and L1 request.
   Knowledge returns pinned `contexts`, any requested `decision_cards`,
   `judgments`, `omissions` and the `retrieval` trace. Selected bodies get first
   claim on `context_bytes`. L1 uses the remainder. Explicit reference expansion
   uses `expansion_bytes`.

Knowledge checks the snapshot before and after assembly. `stale_snapshot`
requires a fresh catalog and selection. `outside_snapshot`, `duplicate_identity`
and a mismatched explicit `revision` fail completion for both body and L1 reads.
A valid selection that exceeds a delivery budget records an omission with its pin.
An empty selection is valid.

### Source wiring

`knowledge/atomic/catalog_selection.py` owns the snapshot, pins and delivery.
`apps/workflows/catalog_selection.py` binds the reader through
`open_catalog_selection` for both entry points and checks both selection replies
against the prepared snapshot before calling `complete`. It uses the same verified
installed generation as public Find by default and resolves explicit checkout
and read-only store inputs through the shared reader. The snapshot ID binds
the source, scope and entry revisions. Apps owns prompt token accounting and
the selector callback and passes the Agent's task conditions to `complete`.
If the chosen projection of the complete directory exceeds the input budget,
Apps returns an explicit Find fallback over the same scoped snapshot.

### Harness handoff

The proposed first slice moves existing session Find and Read execution and
delivery checks from Manager into `harness/indexer`. Manager owns the entry
point, ticket binding, lock, receipt writes and ledger. Apps supplies the bound
Knowledge operations, following the current session reader wiring.
See [RFC #924](https://github.com/InferMatrixLab/InferRSI/issues/924).

When a session opts into catalog selection, Apps supplies the same `snapshot`
and `complete` operations to Indexer with the session's frozen source and scope.
Manager binds the prepared snapshot to the current round and diagnosis/reference
epoch and supplies the delivery allowance. The Agent selects between requests.
Indexer checks the returned snapshot, pins and delivery against the request.
Manager rechecks the current binding and reserve before storing the receipt and
settles each ticket once. An over-budget directory in a session uses the session's
frozen Find policy on the same source and filters.

### Dashboard receipt

Reuse the session capture reference with its round, relative path and SHA-256.
Keep the service-reuse payload in its existing fingerprint-free format. Map
selected refs and pinned versions, including omitted selections, to the receipt
items consumed by the dashboard. Carry the catalog snapshot ID, counts and
distinct body, L1 and expansion accounting in the retrieval observation. When
Find runs as a fallback, keep its actual observation and the fallback reason.

Project the receipt in **Round decisions → Retrieval results**. Show how many
cards were considered, which entries were selected, and what was delivered or
omitted. Use the existing display redaction and treat Agent use as unknown until
it is explicitly reported. Standalone CLI and Apps results can be attached to a
round through the existing evidence archive.

### Acceptance

Compare CLI and Apps against the same installed wheel. Check the same snapshot
and pins, default body delivery, optional L1 at the exact budget and one byte
short, independent reference accounting, and rejection of changed snapshots and
cross-reader revisions. Fix the timing and model metadata in the default-delivery
fixtures and compare each entry point's complete serialized output against its
pre-L1 baseline. See [#636](https://github.com/InferMatrixLab/InferRSI/issues/636).

For #924's first slice, replay frozen Find and Read requests and compare result
order, delivered bytes, refusals, receipts and ledger changes, including
`service_reuse`. Manager rejects a stale response before writing either the
receipt or the ledger. Replaying a committed ticket returns its recorded delivery
with a single ledger charge for the ticket.

For managed catalog selection, replay a completed selection, a budget omission
and a Find fallback. Verify the same round, pins and delivery status in the
persisted receipt and dashboard snapshot. A stale ticket leaves no new capture,
and replay of a committed ticket leaves one dashboard entry.

```bash
inferrsi knowledge find 'Describe the task' --catalog --projection short > catalog.json
# Read every card in prompt.catalog.cards; write the Agent response to selected.json.
inferrsi knowledge read --catalog 'Describe the task' --projection short \
  --selection selected.json > evidence.json
```

Short cards reduce prompt size while retaining every candidate. Set
`--token-budget` to the host's context limit.
The optional `--tokenizer` requires `tiktoken`. Without it, the byte count of the
complete compact JSON model input is used as a conservative token estimate, one
UTF-8 byte per token. `--reserved-tokens` reserves conversation/output capacity;
include all other context in this allowance. Over-budget input returns an explicit
`catalog_over_budget` fallback with ordinary Find results, no truncated directory
and no selector call. Find ranks the candidates from that snapshot. If membership or
source revisions change before delivery, refresh the stale snapshot and retry.

On a `SelectionError`, the CLI exits with status 2, leaves stdout empty and
writes one JSON object to stderr. `error.code` is the same stable code as
`SelectionError.code` in Apps. Use `stale_snapshot` to refresh and reselect, and
`revision_mismatch` to check the requested revision against the catalog.
`error.message` provides the human-readable detail.
A tokenizer counter/name can also be supplied through Python.
Neither estimate nor encoding selection proves the host's actual token usage.

### Short cards and question priority

Pass `--projection short` to present every candidate as a qualified ref, kind,
summary, declared conditions, missing condition fields and a limitations preview.
Summary and limitations previews each use up to 200 UTF-8 bytes. A missing preview
is `null`. `preview_truncated` names clipped fields. Unreadable candidates retain
their error category. The default `full` projection exposes the source and reference
details at the same snapshot ID. Both formats budget the serialized prompt.

To read the timing method first when a single expansion must serve a TTS regression,
include these options on **both** CLI calls above:

```bash
--priority-question 'Which events define first audio?' \
  --priority-question 'How should complete audio quality be compared?'
```

The selector copies the applicable question strings into each selection.
In Python, pass `projection="short"` and `priority_questions=[...]` to
`select_catalog_evidence`. Direct callers pass the question list to preparation
and completion. The reader tries the earliest question without a delivered
source, prefers entries that also address other uncovered questions, and breaks
ties by qualified ref. An omission leaves its questions open for another entry.
Direct reads use complete required procedures and dependencies. After all direct
reads, explicit references share the separate expansion budget in the same
priority order. The trace records the attempted direct read order and priority
questions without a delivered source. A delivered source still needs a
claim-specific quote and applicability check. Without priority questions the
reader uses the submitted order.

An Agent response has this shape (copy the exact snapshot and qualified refs):

```json
{
  "snapshot_id": "sha256:<snapshot>",
  "model": "<actual-model-or-unknown>",
  "selections": [
    {"ref": "<authority>:<id>", "reason": "Relevant mechanism",
     "questions": ["Does the original bound include this execution stage?"],
     "purpose": "method"}
  ]
}
```

Empty selections are valid. Every selected ref must appear in that snapshot;
unqualified, outside-snapshot and duplicate identities fail. An optional
`revision` must match the selected card. Refresh and reselect
after `stale_snapshot`; there is no silent substitution. Source content and file
membership are checked before reads and again after assembly, including dependency
changes. Within one `CatalogSelection` instance, an unchanged prepared snapshot
reuses its directory, reference graph and readers. Checks hash actual file bytes,
including package records/build inputs and the declared checkout, and verify current
store revisions; matching sizes or timestamps alone do not authorize reuse. A change
invalidates the prepared view, and changes detected during construction are rejected.
Sources containing symlinks or directory redirects use fresh full snapshots rather
than reusing a prepared view, leaving target access to the existing readers.
An I/O error during the optional fingerprint scan also disables reuse. Normal
discovery and reading then determine which entries can be delivered. Completing
a selection still checks the current snapshot before and after assembly.
Completion releases the retained view, including on errors. Returned prompt dictionaries
are independent copies. Reader-local resource digest reuse is keyed by path and
immutable bytes; metadata and dependency validation still run for every manifest.
Snapshots are content identities, not an authorization credential.

### Request a decision card with a selected source

Add `"layer": "L1"` to a selection to request the decision view of its original
Skill or Record. For a Case, also supply a `finding` selector for its original
`case.json`, such as `"case.json#/findings/0"` or `"id:<unique-author-id>"`.
Both the CLI and the Apps `select_catalog_evidence` callback accept `layer` per
entry. Other entries in the same response keep the default delivery.

```json
{"ref": "checkout:case.admission-drain-occupancy", "reason": "Check the decode occupancy interval",
 "questions": [], "layer": "L1", "finding": "case.json#/findings/0"}
```

Each requested view appears in `decision_cards` in selection order, with the
catalog ref and revision. The catalog projects each card from the same resolved
bundle that supplied that entry's delivered body. A delivered view includes the
complete canonical card, its UTF-8 `card_bytes`, and the original `source_resource` and
`body_resource` locators. Store Record declarations live in the pinned bundle
manifest, so their `source_resource` is null. Reopen a selected source through
this catalog with the original snapshot, selection and revision. Catalog
checkout closures can have different revisions from ordinary Find and Read.

All selected bodies take priority. Each complete or partial card is charged once,
in full, against the remaining `context_bytes`. When a card does not fit, its
selected body stays delivered even if `expansion_bytes` has space to spare.
An `over_budget` result keeps the original pin and reports the required UTF-8
size in `card_bytes`. It charges zero bytes. Its `scope: decision_card`
omission gives the bytes available for retry.
`base_unavailable` records that the selected body could not be delivered. The
`scope: entry` omission with the same `ref` gives the cause, such as the bytes
required and available for that body.
If the requested finding is missing or its author ID is ambiguous, its card
returns `unavailable` with reason `unknown_or_ambiguous_finding`. The omission
identifies the selected ref, revision and finding.
The response still contains the selected bodies and other available cards.
Both `unavailable` and `base_unavailable` omit `card_bytes` and charge zero
bytes. To find the total actually charged for cards, read
`retrieval.assembly.decision_card_bytes`. It is included in `content_bytes`.
Expansion has its own budget.
For a claim assessment, quote the delivered original at its ref, revision and
resource path. Card text alone cannot confirm a quote.

Python uses the same implementation:

```python
from inferrsi.apps.workflows.catalog_selection import open_catalog_selection, select_catalog_evidence

result = select_catalog_evidence(
    open_catalog_selection(), "Describe the task", current_agent_selector,
    model="<actual-model>", token_budget=128000,
    token_counter=lambda text: len(tokenizer.encode(text)), tokenizer="<encoding>",
    conditions={"backend": "ascend", "dtype": "bf16", "engine_version": None},
    read_options={"expansion_depth": 1, "expansion_items": 5,
                  "expansion_bytes": 32768, "context_bytes": 65536},
)
```

`current_agent_selector(prompt)` returns the response above. The application calls
it once only after the complete input fits. The two-command CLI lets a native
Agent do this using its own current model, without an API dependency. Its model
identity/usage fields are caller reports, not host attestations.

## Scope, cards and conditions

The source is the shared Find evidence collection: supporting Skills, Records
and Cases, excluding primary task entries and the compatibility router. Counts
are dynamic. A custom `--skill-root` selects the declared checkout as the source.
A read-only `--store` adds its qualified owners. Backend
and kind filters record every exclusion; no lexical ranking or item limit is
applied before selection. Different authorities retain different identities.

Cards derive summary, keywords, applicability, validation state and limitations
from the existing sources, following the layered disclosure direction in #500.
They retain source digests, bundle revisions and available byte sizes. Text
previews are capped with explicit truncation flags. Reference previews show three
edges; full navigation is retained internally and bound to the snapshot. This
caps card fields, never the candidate list. `read_bytes` is the complete bundle
size, not a promise about budgeted context size. Missing parsers/resources remain
visible as unreadable cards, never as successful reads.

For [scoped Record decisions](knowledge-operations.md#ask-which-record-items-apply),
pass the same `--purpose` and target facts on both calls. For source decisions use the same
`--checkout DIR` on both calls. A changed source or a different tree requires
a new selection from a fresh snapshot.
Only eligible decision text can enter the selected contexts. The following
card comparison describes the search without a decision purpose.

Pass a JSON object with `--conditions`. Supported fields are `backend`, `hardware`,
`os`, `model`, `phase`, `engine`, `engine_version`, `dependency_version`, `dtype`,
`workload`, `quality`, and `measurement`. Values are strings or explicit nulls.
Source scalar/list values compare by case-insensitive exact membership. Prose,
version ranges, unknowns and missing fields are **unknown**; no guessed SemVer
ordering or alias normalization is applied. Source content revisions never stand
in for tested engine/dependency versions. Field coverage is reported in the view.
Cards and post-read judgments use the same resolved conditions. If applicability
omits the backend, the entry's declared backend or skill registry supplies it.
The comparison locator identifies the field used. A generic `common` backend
stays unknown. Given a source list such as `["1.4.2", "2.x"]`, task version
`1.4.2` matches the explicit entry. Task version `2.3.0` stays unknown because
the wildcard would need interpretation. A conflict requires every entry to be
comparable and different from the task value.

A mismatch is **conflict** for a bounded conclusion and **analogue** for a method.
All comparable fields matching yields **match** for those fields only. No supplied
conditions yields **unknown**. These judgments do not change source lifecycle or
verification. The original source is delivered before the final structured
comparison; the Agent must read it, locate any prose-only bounds and explain
claim-specific applicability, missing evidence and minimal target validation.
A hardware-specific conflict does not reject all methods in the document.

## Reads, expansion and trace

Optional navigation follows explicit Markdown links, including owner resources;
external URLs remain pointers. Default expansion is one hop, with separate
optional item/byte limits. Cycles and duplicates, unresolved links, depth/budget
stops and actual resource deliveries are recorded. Deduplication includes revision.
The selected material has its own byte budget. Required skill procedures/resources,
source attribution and license closure are atomic: insufficient space produces an
omission, never a partial procedure marked complete. No imported code is executed.

Catalog checkout skill revisions include declared references, provenance readsets,
third-party notices and applicable ancestor license/notice files up to the
declared root. This larger closure applies only to catalog selection. For unchanged
checkout sources, `knowledge read` keeps the same revisions for both entries
and individual files (`--resource`).
A change to any required byte changes the catalog revision. Malformed optional
URLs produce an unresolved edge and allow other entries to be read. Invalid or
non-UTF-8 optional resource closures produce a resource-level omission without
discarding other selections; revision conflicts still reject the snapshot.
Within one ref/revision, shared required resources are delivered and charged once.
Each expansion checks its complete closure before budgeting the remaining unique
resources, so deduplication does not permit partial required deliveries.

`context_bytes` counts selected resource `content` plus explicitly requested,
delivered canonical cards. `expansion_bytes` counts only expanded resource
`content`. Both are measured in UTF-8 bytes. For a typed `SKILL.md`, the reader
delivers the procedure with its embedded `metadata.inferrsi` block removed,
records the original file hash and byte ranges, and charges the resulting
procedure bytes. A separately delivered `metadata.json` or `record.json`
counts in full. The output envelope, resource hash fields and retrieval trace
are outside both budgets. The selection prompt has its own serialized-input
token budget.

Top-level omissions use `scope: entry` when a whole entry could not be
delivered. Budget omissions identify the pinned primary resource and revision.
A failed optional resource expansion uses `scope: resource` and
records its path and originating edge in `via`. The owner can already have
delivered other resources. The failed expansion contributes zero bytes.

Results reuse the retrieval observation envelope: snapshot/coverage, selections,
reasons, comparisons, expansion paths, exact resource hashes, omissions, byte
counts and timings. Callback runs additionally retain model/prompt version,
call count and reported usage. Delivery is observable; model reading/adoption
remain unknown unless independently reported. This preserves the discovery,
delivery and use distinctions from #344/#379/#380. An `open` command is never
counted as a successful read.

Functional tests and a ten-query observational comparison do not demonstrate
optimization quality or serving speed. Task benefit remains **INCONCLUSIVE** until
an independently frozen evaluation establishes it. Default-entry promotion is
separate from implementing this mode.

After reading the returned sources, call
`inferrsi.apps.workflows.catalog_selection.confirm_catalog_evidence(result, assessments)` or add an
`assessments` array to the selection JSON and submit it again. Each assessment
contains `ref`, `revision`, `path`, an exact `quote`, the specific `claim`,
`verdict`, `reason`, `missing` (string list), and `validation_step`. The interface
rejects quotes not present in delivered bytes at that revision. It records a
source-grounded Agent judgment without upgrading source validation or claiming
that citation checking proves the interpretation. The application callback can
use this function after its source-reading turn.

With `--purpose`, omit `purpose` from each selection. The request already
binds it. For an assessment, copy `ref` and `revision` from the returned
context, set `path` to `"decision_view"` and quote a literal substring of its
`content`. On resubmission the CLI checks the newly delivered view. A quote
that has expired or no longer fits the budget fails even at the same Record
revision. The returned `resource_sha256` identifies the delivered UTF-8
view. The verifier never opens `record.json` or follows a link for a quote.

The CLI emits the preparation as compact sorted JSON and counts that exact
transport, including its accounting envelope. Reformatting the prompt, adding
chat framing or other history requires a corresponding host-side allowance.
Record `skill_documents` declarations are expanded as explicit resources.
Checkout deliveries include the linked procedure's owner files, declared
references, readsets, notices and ancestor licenses. Installed deliveries use
the resource closure of the selected sealed composition. For example, the
vLLM-Omni streaming measurement Record grants its linked `SKILL.md`. The
serving cookbook linked by that Skill is outside the Record's declared closure.
An increased depth follows the same declared edges. When a claim depends on an
undelivered resource, report the gap in the evidence. A missing declared resource
or unsupported version query stops that expansion with an explicit reason.
