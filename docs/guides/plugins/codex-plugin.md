# InferRSI plugin for Codex (Developer Preview)

Use InferRSI from a Codex conversation in your target repository: research a
bottleneck, prepare a comparison, or inspect an existing run. This is the Codex
implementation slice of [RFC #152](https://github.com/InferMatrixLab/InferRSI/issues/152);
DSH/openJiuwen integration and a measured usability comparison remain separate.

## Install from the Release ZIP

The [daily release guide](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/release-notes/README.md)
describes the versioned installer named
`inferrsi-codex-plugin-vX.Y.Z.zip` in
[GitHub Releases](https://github.com/InferMatrixLab/InferRSI/releases). Download
it with `SHA256SUMS` and verify the ZIP's SHA-256 before importing it. The ZIP
contains exactly one plugin directory:

```text
inferrsi/
  plugin.json
  assets/infermatrix-icon.png
  skills/inferrsi/SKILL.md
  skills/inferrsi/scripts/inferrsi.py
  skills/inferrsi-feedback/SKILL.md
  skills/inferrsi-feedback/agents/openai.yaml
  skills/inferrsi-feedback/scripts/
  skills/inferrsi-grilling/SKILL.md
  skills/inferrsi-grilling/agents/openai.yaml
  skills/inferrsi-grilling/references/grilling.md
  skills/inferrsi-grilling/references/brief-template.md
  skills/inferrsi-grilling/references/grilling-LICENSE
  runtime/manifest.json
  runtime/launcher.py
  runtime/payload.zip
  LICENSE
  README.md
```

The plugin icon uses the symbol from the
[official InferMatrix logo](https://github.com/InferMatrixLab/infermatrix.github.io/blob/b3903bdaffd4e9550263bf42791995b83f514480/assets/infermatrix-logo.png)
on its original white background.

The downloaded archive bundles the same-version InferRSI runtime and knowledge;
installation requires no source checkout, package build or separate pip install.
The runtime payload is one ZIP entry in the installation package, keeping the
outer archive within the [Codex submission limit](https://developers.openai.com/plugins/deploy/submission-errors#archive-errors).
There is no marketplace catalog, registration step or distribution branch.

If your Codex client offers **Plugins → Add → Upload plugin archive**, use it
to import the downloaded `inferrsi-codex-plugin-vX.Y.Z.zip`. If the InferRSI
detail page offers **Install plugin**, select it and follow the prompts. After
installation, enable InferRSI, open your target repository and start a new
conversation.

[Watch or download the installation guide (English narration and subtitles)](https://raw.githubusercontent.com/InferMatrixLab/InferRSI/main/docs/assets/inferrsi-codex-install-en.mp4).
The video uses English UI illustrations based on the supplied screenshots to show
the menu click order; it does not record a completed upload or installation.
Exact labels and availability depend
on the client and workspace permissions. Here, offline package describes the
included runtime and resources; it does not guarantee offline client operation.

Clients without archive import cannot install this package directly. The current
Codex CLI's `plugin add` accepts marketplace selectors, not ZIP paths; do not pass
the archive to that command. Archive ingestion and enablement must be verified
on the target host; release checks validate package contents and local execution.

Requires a local Codex client with plugin support and Python 3.10 or newer.
Git is needed for target-repository inspection and experiment source provenance.
The built plugin contains the same InferRSI core and knowledge bytes as its
source build; basic operations need no pip install, network service or API key
specific to InferRSI. Your normal Codex model connection is still required.

## First task

Open the repository you want to investigate and ask, for example:

> Use InferRSI to research this engine's memory bottleneck. Find relevant
> knowledge and explain what is needed for a controlled comparison.

Or:

> Use InferRSI to inspect the existing run I provide and explain its verdict,
> missing evidence and next action.

The default InferRSI entry checks its bundle and interpreter. For an inference
engineering task, it selects one of the seven primary task skills
and reads the procedure returned by `read --task <task-id>` before its first
supporting evidence search. It uses the current CLI's help to prepare operations. Its optional onboarding
action invokes the same entry skill. Setup does not start benchmarks.

Use the script resolved from the installed skill for manual diagnosis:

```text
python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" --plugin-info
python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" --help
```

The bundled runtime serves `read --task <task-id>`, `knowledge`, packaged
`collect/read`, `doctor`, `plan/run` and `status/report` with the base
interpreter. Commands that parse skill frontmatter, including direct reads of
checkout skills, require PyYAML in the selected interpreter.
Image validators and target engines retain their own optional dependencies.

On first use, the launcher verifies the payload and expands it into a per-bundle
cache in the system temporary directory. Later invocations verify and reuse
that directory as long as it exists. On Windows with the default profile Temp,
a read-only Codex session can use a verified cache for the installed bundle. If
the bundle has no cache yet, run InferRSI once in a writable Codex session to
initialize it.
If the launcher reports a runtime cache verification failure, stop InferRSI
invocations and remove the named cache entry. The next invocation recreates it
from the installed plugin.

## Share an optimization trace

After reporting an interactive optimization result, the agent offers a choice
once per run. **Keep private** is the default. **Preview trace** prepares a
redacted summary locally. You can also ask later in the optimization workspace.

> $inferrsi-feedback Preview the trace from this run. Keep my prompt private.

The installed plugin exports one retained native session without rerunning it.
You can review failed attempts, the result, verification status and omissions
without a separate checkout, GitHub account or network access. Prompts and
measurements are omitted by default. Keep private material out of any excerpt.

If you choose to submit, the agent uses Git and an authenticated GitHub CLI
to prepare an isolated submission checkout. Check the exact files, public Git
identity, destination and PR text before approving. Only separate approval
allows a push and public PR to InferMatrixLab/InferRSI. Declining or skipping
feedback leaves the result unchanged.

## Optional Grilling interview

Explicitly invoke `$inferrsi-grilling` to clarify an optimization task before
starting experiments. Its display name is **InferRSI-Grilling**. For example:

> $inferrsi-grilling Optimize this engine's throughput. First clarify my workload,
> quality requirements, implementation preferences, prior attempts and budget.

The entry uses a bundled grilling-style interview: the Agent inspects accessible
facts, asks independent decisions together, waits for your answers, then follows
the decisions those answers unlock. It reuses information you already supplied.
Before execution, it presents a task brief distinguishing constraints,
user-reported experience, hypotheses and unknown measurements, and asks you to
confirm it. Confirmed decisions feed the existing InferRSI task and experiment
protocol. You can correct the brief, delegate a choice, cancel or explicitly
switch to ordinary InferRSI.
Material changes to a confirmed task require confirmation of the revised brief
before handoff or execution. Frozen protocols and results retain their original
criteria; any successor protocol follows the existing InferRSI workflow.

This skill sets `policy.allow_implicit_invocation: false` in its
`agents/openai.yaml`: ordinary InferRSI requests and setup keep the original
entry. Use the explicit skill selector/mention rather than relying on a plain
text name to activate Grilling. See the
[Codex invocation policy](https://learn.chatgpt.com/docs/build-skills#optional-metadata).
The ZIP carries the interview guide, its source attribution and full MIT license
text in `skills/inferrsi-grilling/references/grilling-LICENSE`;
no separate grilling installation is needed. This optional entry is specific to
the Codex bundle and reuses its existing runtime and launcher. Grilling is an
interview entry, not an additional primary task skill; its confirmed task follows
the same seven-way primary-task selection as the default entry.

Packaging checks establish resource inclusion, invocation metadata and isolated
launcher operation. Client discovery, interview behavior and any improvement in
optimization efficiency need their own host-level validation; a passing package
check does not establish faster convergence.

## MindIE knowledge

The agent assesses each question independently and consults MindIE only when
the answer needs evidence about Ascend hardware or software, such as CANN,
torch_npu, vllm-ascend, Ascend Triton or SoC behavior. This includes research,
diagnosis, planning, implementation, review and knowledge-only conversations.
Generic framework questions use the usual sources; a search miss or an earlier
Ascend topic does not make them eligible for MindIE. Mixed questions use MindIE
only for their Ascend-dependent part, when existing evidence is insufficient.
Answers cite the delivered versioned material and its applicability limits;
candidate and campaign association applies when the task includes that work.

### Supported versions

The default `legacy` reader uses Python 3.10+ and the graded SQLite catalog
from `mindie-knowledge 0.13.13` (MindIE Codex v0.1.21). Existing grants without
`reader_backend` keep using it. The optional `unified` reader uses the public
`mindie_agent.knowledge` API of a separate MindIE-Agent installation. Both
readers require an already synced catalog.

The reader leaves catalog content and delivery/feedback counters unchanged and
rebuilds a missing derived index only in memory. Read-only does not mean zero
filesystem writes: InferRSI saves local receipts, and SQLite may create WAL
sidecars or update shared-memory (`-shm`) bookkeeping while reading a
[WAL-mode database](https://sqlite.org/wal.html#read_only_databases).
Each read runs in an empty child directory of a private temporary root, without
the inherited `MINDIE_BENCH_WORKSPACE` selection. Caller and neighboring workspace
ledgers are not implicit retrieval inputs or query-audit destinations.

### Enable and revoke

With InferRSI installed, approve a synced domain once from the target checkout.

```sh
inferrsi mindie enable --domain operators
inferrsi mindie describe
```

New sessions in that checkout reuse the grant. Use `--adapter-config <path>`
when the MindIE adapter is installed outside its default location. Run
`inferrsi mindie disable` from the same checkout to revoke the grant.

### Use a unified MindIE-Agent snapshot

Choose a trusted interpreter where MindIE-Agent is installed. After syncing
with MindIE-Agent, save a private adapter file outside the checkout. Use the
absolute interpreter path and the KB root passed to `mindie kb sync`.

```json
{"python": "/path/to/mindie-env/bin/python", "kb_root": "/path/to/synced/kb"}
```

```sh
inferrsi mindie enable --reader-backend unified --domain operators --adapter-config "$ADAPTER"
inferrsi mindie describe
```

Set `ADAPTER` to the file above. Here `describe` checks the loaded read-only
snapshot for the granted top-level domain and reports its digest and installed
component version. The worker ignores `MINDIE_KB_FEEDS_ROOT`. Only synced
feed units with all prerequisites inside that domain are eligible. Local
private units, shorthand IDs and cross-domain redirects are excluded.

The grant pins the snapshot. If it changes, inspect the new source and rerun
the same enable command to approve it. **Repeat Find after changing a grant.**
A standalone Read uses the current grant. If the same unit revision exists in
both snapshots, old `read_args` can return a body from the new snapshot.
Evidence import rejects that body paired with the old query. Managed sessions
remain bound to their original grant and reject the change.

To return to SQLite, use `inferrsi mindie enable --reader-backend legacy`
with the original domain and legacy adapter configuration. A failed enable
leaves the previous grant intact. Use `inferrsi mindie disable` to revoke
access if neither catalog is usable.

### Find navigation

To include MindIE in ordinary Find, opt in from the approved checkout after
the maintainer records verification of the authorized catalog in
[the rollout issue](https://github.com/InferMatrixLab/InferRSI/issues/711).

```sh
inferrsi mindie enable --domain operators --default-find --backend ascend
inferrsi find "Ascend operator tiling"
```

Ordinary Find returns local results and MindIE navigation, with CANNBot cards
when its own grant is enabled and eligible. `mindie describe` shows
`default_find_backend` for an opted-in grant. Re-run `mindie enable` without
the two Find options to keep the domain grant for explicit use. `mindie disable`
revokes the grant and stops default queries. Existing grants retain per-call
selection until re-enabled with `--default-find`.

To select only MindIE alongside the local corpus for one Find, use the explicit
form from the approved checkout.

```sh
inferrsi find "Ascend operator tiling" --backend ascend --external-source mindie-agent
```

Find keeps the local results and shows the approved domain's versioned MindIE
references in native order. It includes a reference only when the native card
reports `match_status="matched"`. It uses up to 8,000 native tokens and returns up
to five references by default. `--external-limit` can raise the cap to 20, and
`--external-timeout` gives both sources a shared deadline for discovery and query.
An explicit `--backend` takes precedence. Conflicting project defaults require an
explicit `--backend`. `--platform` applies to CANNBot in ordinary Find.

The MindIE section shows matched references and `withheld` counts for
`condition_unknown` and `mismatched`. Legacy counts exclusions before ranking.
Unified counts only the cards returned by the native navigation request.
For condition-dependent units, supply observed conditions through
`find --input`. Use `include_unknown` to inspect unverified cards separately.
Run a hit's `read_args` with `inferrsi` to open the exact version. Use
`--no-external` for local results alone.

Round search import recognizes local hits and versioned MindIE references in
standalone Find's text and JSON output. Managed `find --session` follows the
session's frozen external source configuration.

### MCP configuration and queries

Add the following entry to the trusted checkout's `.codex/config.toml`.

```toml
[mcp_servers.inferrsi_mindie]
command = "<absolute-inferrsi-executable>"
args = ["mindie", "serve"]
cwd = "<absolute-project-checkout>"
enabled_tools = ["knowledge_query", "knowledge_explain"]
```

For the plugin ZIP, set `command` to the Python executable and prepend the
absolute bundled launcher path to `args`.

For the native MindIE request, use Find with a JSON file that supplies the
`query` and observed `conditions`. Each returned `read_args` points to an
`explain-<n>.json` in the private local `query-*` Find receipt directory.
The file contains one versioned entry in `refs`, an empty `known_refs` list,
the query conditions, and the token budget. For a custom batch, pass relevant
versioned `ref` values as `refs` to `read --input` and inspect the returned
`units` and `requires`.
MCP clients can send the same arguments using the two configured tools.

```sh
inferrsi find --input query.json
inferrsi read --input explain.json
```

The reader automatically stores receipts under
`~/.config/inferrsi/mindie-projects/reads/<project-hash>/` and returns
`receipt_directory` on success. Stored receipts contain `input.json` and
`receipt.json`, plus `result.json` when a response was received. Keep these
receipts outside the source checkout; the caller does not select their location.
Recorded read failures report their receipt path in the error message.
Unified results preserve the hierarchical `native_ref` alongside the existing
project reference. Evidence import requires query and explain results from
the same reader, domain and snapshot for unified reads.

When importing a Codex rollout with `evidence import-search`, select the lines
containing the native Find and its tool return. The importer reads that return
offline. It counts each versioned unit displayed on the returned page once across
`cards`, `foundation_cards`, `unverified_cards` and `results`. A graded
navigation response can populate these cards while leaving `results` empty.
The event retains each unit's navigation lists, reported condition status and
readiness. It uses `mindie-agent:<domain>/units/<id>@<revision>` as the archive
material key for the native `mindie://<domain>/units/<id>@<revision>` reference.
An empty returned page has zero visible hits. A failed call or incomplete tool
return leaves coverage partial. New native Find returns include the sanitized
query. Earlier returns can identify units even when the query text is unknown.

### Associate reads with a candidate

Use the `receipt_directory` from each call. Import the `input.json` and
`result.json` files with the exit codes in `receipt.json` into an existing
campaign or one created with `evidence init`.

Exact refs from `unverified_cards` are also valid navigation hits. Check their
missing conditions before using the guidance. Import retains the original
unknown-applicability flags and only exports bodies actually delivered by explain.
Each source's existing `locator` and its exported text include the matching
query navigation lists, recorded match status/missing conditions, and the separate
caller-supplied explain conditions. These describe query-time provenance, not a
final applicability assessment; explain may have been called with additional
conditions. A navigation card alone does not become context or establish applicability.

```sh
inferrsi evidence import-mindie --directory "$CAMPAIGN_DIR" --id "$READ_ID" \
  --query-input "$QUERY_READ/input.json" --query-result "$QUERY_READ/result.json" \
  --explain-input "$EXPLAIN_READ/input.json" --explain-result "$EXPLAIN_READ/result.json" \
  --query-exit-code "$QUERY_EXIT" --explain-exit-code "$EXPLAIN_EXIT"
```

Use the exported `context.json` and `reviewed-context.txt` with the
[candidate trace template](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/dashboard.md#per-candidate-narrative-schema-version-1).
Record which versioned source informed the code change. Set
`reviewed_by_caller: true` after reviewing the trace and the retained reads.
Use `evidence assemble-trace` and `evidence record` to bind it to the frozen
candidate, round, and independent evaluation `run_id`.

## Build from the InferRSI source checkout

```text
python tools/plugins/build_codex_plugin.py
```

This writes a fresh `dist/codex-plugin/` standalone plugin directory and
`dist/codex-plugin.zip`. The ZIP always has the single enclosing `inferrsi/`
directory shown above; the output directory's name does not add a wrapper.
To rebuild, choose a new `--output <directory>`; the builder refuses to replace
an existing distribution/archive.

For release builds, first build the runtime so SCM generates `_version.py`, then
pass `--release-version <version>` and a versioned output directory. The builder
requires that version to match the generated runtime. It stamps the generated
plugin manifest and pins the bundled README's video link to the release tag.
The tracked source template remains unchanged.
Unbuilt source previews use the runtime's explicit `0+unknown` fallback.

A build without `--release-version` is a source build, not a release. Its
`plugin.json` `version` and the `plugin_version` in `runtime/manifest.json` and
`--plugin-info` are `0.0.0+source`; the `+source` suffix is SemVer build
metadata that marks the package as not released. `runtime_version` still reports
the bundled runtime (`0+unknown`, or the generated version), so in a source
build the two fields differ on purpose. The marker does not identify the source:
use `content_sha256` and the source commit to compare builds.

Only the ZIP is attached to Releases. The raw `plugins/inferrsi/` source template
does not contain the bundled runtime and is not an installation package.

The build copies the canonical Python package, its packaged knowledge/resources
and source notices, plus the repository license. It records per-file SHA-256
digests and the runtime version in `runtime/manifest.json`. Generated copies live
only in the distribution; maintain procedures and metadata in their existing
source owners. The existing builder also copies the plugin's skills tree,
including Grilling's references and full MIT notice; no builder change is needed.
No new core dependencies or CI lanes are introduced.

## Updates, disable and uninstall

Download and verify the new Release ZIP, then use the client's supported update
or replacement flow for the existing InferRSI plugin. Check the selected bundle with
`--plugin-info` in a new conversation. Do not overwrite an installed cache or
carry forward an old runtime by hand.

For older installations managed through Plugin Creator, file updates overlay
existing files. Compare the old and new runtime manifests and explicitly remove
obsolete runtime files and resources while retaining the same plugin identity
and audience, including the previous `runtime/inferrsi/` tree when switching to
the compact payload. Files omitted from that update archive remain installed. Verify
how native ZIP replacement behaves on your target client.

Disable InferRSI in the desktop plugin UI when you want to retain its installation
but stop loading it. To uninstall, remove the selected InferRSI plugin in the
client's plugin management UI. Existing marketplace-based previews are a separate
installation: disable/remove them in the client before enabling the ZIP import
so only one InferRSI entry skill is active.

Removal does not delete target repositories or experiment evidence. The plugin
registers no MCP server, hooks, daemon or scheduled task.

## Troubleshooting and limits

| Observation | Next step |
| --- | --- |
| `Plugin archive exceeds supported limits` | Use the current release ZIP or rebuild with `tools/plugins/build_codex_plugin.py` from the updated source. |
| Python cannot be found or is too old | Select/install Python 3.10+ and use its executable consistently |
| Incomplete bundle or version mismatch | Rebuild/reinstall the distribution; do not substitute an unrelated installed runtime |
| PyYAML is missing | Use `read --task <task-id>` for a primary procedure. For lookup, run `find` and follow the returned read command for the packaged Skill. Install PyYAML to open a custom checkout Skill. |
| No knowledge match | Inspect the query/source selection; no match does not establish lack of an optimization |
| Target backend unavailable | Local knowledge lookup with `find` is available while you repair the target environment. |
| Interrupted experiment | Inspect its existing status/evidence before deciding on a new run |

Execution remains local to the prepared target machine. The plugin does not
install accelerator stacks, download weights or dispatch SSH jobs. A `plan`
preview does not freeze validators or authorize execution. Preserve the user's
accepted campaign gates, evidence and authorization; completed processes do not
automatically establish PASS.

The preview's functional checks and actual host observations must be reported
separately from a usability pilot or an inference-performance campaign. Synthetic
CPU comparisons establish command/evidence wiring only.

Plugin installation and packaging follow the
[official OpenAI plugin guide](https://developers.openai.com/plugins/build/plugins).
