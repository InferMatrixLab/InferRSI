# Knowledge layout and retrieval

The diagrams and counts record the layout migration in [#516](https://github.com/InferMatrixLab/InferRSI/pull/516). The library has one physical root, one source location per registered skill and one authored file per engineering finding. Search and the catalog are two views over those sources. The migration manifest maps historical checkout paths and revisions. The [coverage guide](../../skill-coverage.md#snapshot) explains how to count the skills in this checkout. [Migration manifest](../../skill-layout-migration.csv)

To reproduce the #516 search comparison, use the baseline and candidate checkouts from that migration on the same machine. The [search comparison](../../../tools/knowledge/compare_find_layouts.py) checks ordered results across both trees and times the end-to-end CLI. The [task queries and acceptance criteria](../../../tests/fixtures/find/layout-queries.json) define the workload.

## Atomic library for domain authors and Apps

The [knowledge README](../../../src/inferrsi/knowledge/README.md) maps the
checkout and installed directories. Keep atom and composition JSON descriptors
in their respective flat directories. The recorded role, source, revision pins
and permissions travel with the descriptor. Source-retained checkout entries
with `redistribute: false` are omitted during release staging. Active entries
still require the exact references, revisions and rights in the
[release grant](../../../.github/release-knowledge/grant.json).

The atomic library accepts JSON descriptors for atoms and compositions. Pin
existing bodies from `src/inferrsi/knowledge/data/skill_library/` in `atoms/`.
Use `compositions/` to select and order the pinned atoms. For a
clean build, pass that Knowledge root and a separate, new installation directory
to `inferrsi.knowledge.atomic.build.build_generation(source, target, permits=...,
source_roots=...)`. Supply physical source snapshots keyed by the exact Git commit
or, for a content-addressed source, the complete file SHA-256. Use the original
source paths within each snapshot. A release wheel can be staged under the
corresponding repository paths after verifying its release digest.
The installed wheel and plugin load the sealed library published with their release.

Each descriptor carries normalized Bundle `metadata`, optional in-bundle
`dependencies`, and a `content` mapping. An Atom resource can use
`{"source_span": true}` to derive its bytes from the pinned source and range in
`metadata.atom.source_span`. Independently authored resources can use
`{"text": "..."}` or `{"path": "inputs/file"}` relative to the descriptor.
The default authority is `package`. An explicit `authority` preserves a different
source's identity and requires its own grants. A navigation composition can omit its
entrypoint and content. The builder derives its navigation record. A Case
provides the original `case.json` so a finding can be reopened by stable ID or
by its JSON pointer at the requested revision.

Set `register_skills: true` on the one Atom that binds the complete released
`skill-index.json`. The builder verifies the pinned L3 original and its
publication rights before using it to register the matching public Skills.

To update an Atom backed by InferRSI Git history, land the source edit on `main`
first. The release builder requires the pinned commit to be an ancestor of the
release commit. A squash merge gives the source edit a new commit SHA.

Open the Atom update from `main` and use the landed commit and the file's
SHA-256 in the selected `metadata.sources` entry. Compute it from the Git blob
at that commit so the digest matches the released bytes across checkouts.
Set the half-open byte range and slice SHA-256 in `metadata.atom.source_span`.
For a full file use `[0, size]` in bytes and the same digest for the file and
the slice. Update composition pins and the publication grant to use the new
Bundle revision. In a clean worktree at a simulated squash onto the current `main`, run
`python tools/release/stage_release_knowledge.py --commit <squash-sha> --destination <new-dir>`.
Existing revisions resolve to their original bytes in sealed snapshots.

For a Case backed by released files, `case_resources` maps each public resource
name to a pinned L3 node. The builder derives the entrypoint and required
resource order from the original `case.json`, checks relative paths against the
same source snapshot, and retains both names when the release exposed its JSON
under two names. The public L1 route takes one finding and delivers its source
span with the Case's original applicability, state, limits, credit and sources.
L0 opens the Case's navigation, L2 its guide, and L3 both complete originals.
The [Case migration tests](../../../tests/knowledge/test_atomic_casebooks.py)
replay the released Reader's decision cards through the installed public refs.

A self-contained Record derives its released JSON bytes from a pinned file under
`data/skill_library/records/`.
Its L3 descriptor can declare named `parts`, each with a layer, source JSON
pointers, a half-open byte range and a digest. The builder seals each part as
an individually addressable atom using the original source and grants. The
public Record composition pins the full original and its parts. A
`record.json` entrypoint with `{"record_node": "original"}` derives the canonical
resource from that complete L3 node. L1 routes include the Record's original
scope, limitations, verification, status, recommendations and validation plan
alongside its claims and sources. L3 reopens the original file byte for byte.
Records declaring linked skill documents need their full relative resource set.
The [Record migration checks](../../../tests/knowledge/test_atomic_records.py)
compare the candidate with decision cards captured from the released wheel.

- `metadata.atom` declares its L0–L3 layer, applicability (`when`), license,
  separate read/retain/redistribute grants, and a `source_span` with source
  index, path, half-open byte range and SHA-256. Publication checks the whole
  file against `sources[index].sha256` and compares the declared slice with the
  atom's actual bytes. A content-addressed atom containing its complete file at
  offset zero carries its own snapshot. The reader records `verified_at_build`
  for each atom whose range the build compared with a separately supplied file
  and whose installed generation matches the caller's trusted release ID.
  Without either check the receipt records `declared`. Its Bundle revision
  covers metadata and resources.
- `metadata.composition` declares named `nodes` (qualified ref, exact revision,
  required prerequisite nodes), `routes` (layer, required and optional roots,
  conditions, finding, conflicts and superseded routes), and its grants and
  license. An exportable composition adds `skill` with `name`, `description`,
  an L0 node called out by `body`, and a mapping from public relative resource
  paths to pinned nodes. For a host that loads a complete procedure, list its
  additional pinned text nodes in `skill.sections` in reading order. The
  builder appends their original bytes, including whitespace, to the L0 body.
  A Reader request for L0 still returns the composition's L0 route. Each of
  the seven public task names has one owner.
  To preserve native host fields during migration, `skill.frontmatter` can
  name a content resource in the pinned composition. The builder verifies its
  name and description, requires exactly one header with no procedure text,
  and emits its original bytes, including invocation settings and attribution.
  The [executable authoring example](../../../tests/knowledge/test_atomic_generation.py)
  builds all seven entries and a supporting skill.
- For the task-domain migration, read the [v0.3.4 owner and byte
  map](../../../tests/fixtures/atomic-reader/task-domain-v0.3.4.json). Run
  `inferrsi read --task task-debug --root <generation>/skills` against a
  built candidate to open the complete primary procedure. Use the same root
  with `resource inference-task-router references/routes/debug.json` for its
  original routing card. The card's candidate skill IDs identify owners to
  consult in the other domains.
- The installer writes `knowledge/{atoms,compositions}/`, the generated catalog
  and file digests in `knowledge/generation.json`, and `skills/<name>/SKILL.md`
  with the declared references, assets and scripts. Two builds of the same
  input yield the same generation ID. `InstalledGeneration(root)` verifies the
  complete tree against its own seal before exposing `tasks`, `skills`,
  `catalog` or `read_resolved`. To attest the build, obtain the expected ID
  independently of the installation (for example from the trusted release
  record) and open `InstalledGeneration(root, expected=release_id)`. An ID
  mismatch refuses the open. A prior generation can reopen its own receipts.
- Ordinary callers use `apps.workflows.knowledge.read_selection(source, ref,
  permits=..., revision=..., layer=..., finding=..., context=..., max_bytes=...)`.
  Managed optimization uses `apps.workflows.campaign.capture_selection(root,
  source, ref, ...)` with the same selection and the additional retain grant.
  The response binds original bytes, digests, source ranges and dependency
  paths to the chosen revision. A required-group refusal delivers zero
  bodies. Optional omissions carry a reason.

Project-service reuse has a separate receipt format that excludes content
fingerprints. The pinned-finding capture above covers ordinary managed
optimization. For `evaluation_mode=service_reuse` on a sealed release, use
[service Find](../service-reuse-campaigns.md) with `--session`, an explicit
Record `--purpose` and any known `--conditions`. Follow the returned `read_args`.
The service retains the authorized sources by value and rechecks eligibility
on Read. Without a purpose, Find refuses the request before opening any
legacy catalog. The [#709 CLI](https://github.com/InferMatrixLab/InferRSI/pull/709)
source paging path remains available for unsealed checkouts.

## 1. Task layers and evidence

```mermaid
flowchart TB
    Q["Inference goal at the main agent entrypoint"] --> P["Select and load ONE primary SKILL.md before evidence search"]
    P --> A["Day-0 model · performance · debugging · accuracy"]
    P --> B["Version alignment · derived engine · independent engine"]
    A & B --> R["Record actual vendor / device / backend / OS, model and stages, engine and revision,<br/>script and flags, benchmark and gates, diagnosis and allowed search space"]
    R --> D["Primary routine: observation → supporting skill → evidence to collect → next test"]
    D --> S["systems · 53<br/>platforms / frameworks / engines"]
    D --> M["playbooks · 17<br/>measurement / planning / optimization"]
    D --> W["workflows · 8<br/>research / governance / maintenance"]
    D --> K["casebooks · 2<br/>previous outcomes and retry conditions"]
    S & M & W & K --> V["Match the evidence to the actual run and test the goal"]
    V --> O["Gates met: cite artifacts and scope"]
    V --> N["Open question: run the smallest discriminating test or record the budget blocker"]
```

![Task layers and evidence (Chinese)](../../assets/knowledge-layout/01-task-layers.png)

## 2. One physical knowledge root

```mermaid
flowchart LR
    D["src/inferrsi/knowledge/data/"] --> L["skill_library/ · sole child"]
    L --> T["tasks/"]
    T --> P["7 primary owners: task-day-0, task-performance, task-debug, task-accuracy,<br/>task-version-alignment, task-derived-engine, task-independent-engine"]
    T --> H["inference-task-router/ · legacy card paths"]
    L --> S["80 supporting owners in systems/, playbooks/, workflows/, casebooks/"]
    P & H & S --> O["One SKILL.md owns procedure and typed fields · 88 registered IDs"]
    L --> F["records/&lt;stable-id&gt;.json · 48 authored findings"]
    L --> CFG["config/ · query aliases"]
    L --> REG["skill-index.json · stable ID → owner and backend"]
    L --> BUILD["_compiled/ · inputs.json and _provenance.json"]
    O & REG -.->|fingerprint resources and compile host headers at the source commit| BUILD
```

![One physical knowledge root (Chinese)](../../assets/knowledge-layout/02-physical-layout.png)

## 3. Search paths and evidence delivery

```mermaid
flowchart TB
    Q["Main agent receives inference task"] --> P["Choose primary by outcome; read --task loads its full procedure"]
    P --> R["Capture actual run, acceptance gates and search budget"]
    R --> D["Observation triggers a supporting question"]
    D -->|Known owner| I["Explicit read / resource / capture by ID and revision"]
    D -->|Question| F["find QUERY · add --session DIR to record the hits for a round"]
    D -->|Need inventory| B["knowledge find --records · filter catalog by repo, backend, scenario or tier"]
    F --> A["Rank the existing searchable fields and procedure text<br/>Exclude 7 primary skills and legacy router before IDF and limits<br/>default 135 evidence owners · 80 skills + 48 findings + 7 cases"]
    I -->|Authored finding| E["Validate selected record and its dependencies<br/>retain linked-library bundle and pin checks when skill documents are declared"]
    I -->|Other exact owner| V["Check revision, device, model, flags and measurement against this run"]
    A --> H["Find card · limited caveats and withheld count<br/>next_read_content_bytes measures content at Find time"]
    E & H & B --> V
    V --> Z["Run the selected read · open supporting files by resource path as needed<br/>A scoped read retains the material delivered for the round"]
    Z --> X["Meets gates → cite reproducible evidence and scope"]
    V --> G["Gap → name missing evidence; test the next distinction or record exhausted budget"]
    G -.->|budget remains| D
```

[Search and delivery diagram from the #516 snapshot (Chinese)](../../assets/knowledge-layout/03-search-and-delivery.png)

## 4. Before and after

```mermaid
flowchart LR
    subgraph OLD["main · before #516"]
        A["skill_library/<br/>hardware / frameworks / repositories / methods / workflows"]
        B["repo_packs + knowledge_packs<br/>28 contribution + 9 dependency + 11 peer findings"]
        C["A separate metadata.json beside skill procedures<br/>Generated per-skill JSON records, navigation and shared provenance"]
        D["data/query_aliases.json + research_profiles/"]
    end
    subgraph NEW["PR · knowledge/data/skill_library/"]
        N["tasks/ · 7 first-class primary owners + 1 compatibility router<br/>systems / playbooks / workflows / casebooks · 53 + 17 + 8 + 2"]
        R["records/ · 48 authored findings<br/>IDs, tiers, sources and verification retained"]
        V["Procedure and metadata in one SKILL.md<br/>88 runtime views · 1 registry + 2 generated inputs"]
        P["config/ · aliases + profiles"]
    end
    A -->|move 80 supporting owners and add primary skills| N
    B -->|retain IDs and migrate linked paths| R
    C -->|generate views on demand| V
    D --> P
```

![Before and after (Chinese)](../../assets/knowledge-layout/04-before-after.png)

## Directory contract

The [skill library](../../../src/inferrsi/knowledge/data/skill_library/README.md) owns the directory map. Each procedure and its resources live under one registered owner. Each [engineering finding](../../../src/inferrsi/knowledge/data/skill_library/records/README.md) carries its own sources, applicability and verification status.

The [Collect contract](../../knowledge-operations.md#ranked-discovery-and-budgeted-context) defines byte ranges and source identity. The [Find contract](../operations.md#find--find--inferrsiknowledgeknowledge_findfind) defines read sizes and reproducible reads.

Claude reads `disable-model-invocation` from the native YAML header. Across this migration, the 33 procedures that previously exposed that flag and `metadata.disco-role` still expose them. For 22 other procedures (nine PyTorch, nine TorchNPU and four Lithos), the old sidecar alone contained those values. Readers of imported metadata can decode the same Boolean and role from `metadata.inferrsi`; promoting them into the native header would change host invocation behavior. [Claude skill invocation](https://code.claude.com/docs/en/skills#control-who-invokes-a-skill)

### What to edit

Edit the owner's `SKILL.md` for a procedure, including its `metadata.inferrsi` fields. Keep supporting examples and scripts with that owner. For a standard candidate, follow the [contribution workflow](knowledge-contribution-workflow.md#steps). Commit only owner files. The ordinary build derives the registry entry and compiled inputs. Author a separate `records/<stable-id>.json` for an independent finding.

The MiniMax-H3 component profile now lives beside the weight inventory and worked example under the [h3.c audit's references](../../../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/references/minimax-h3-profile.json). The before-and-after diagram above describes the earlier #516 migration.

This migration folds the fields from 107 paired files into their procedures, including 19 nested procedures. The 19 remain resources of their registered parents. The 48 JSON findings each represent independently addressable evidence. Query aliases, route cards, case records and test inputs retain their own file formats.

## Seven deliverables

| Required primary skill | Inputs to distinguish | Acceptance evidence |
| --- | --- | --- |
| [Day-0 model](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-day-0/SKILL.md) | Model revision, stages, reference implementation, backend | Stage outputs, first end-to-end result, regression fixture |
| [Performance](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-performance/SKILL.md) | Target metric, workload, bottleneck, quality floor | Paired baseline/candidate runs, quality check and variability |
| [Debug](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-debug/SKILL.md) | Symptom, last-good configuration, first failing stage | Minimal reproduction, implicated boundary, regression check |
| [Accuracy](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-accuracy/SKILL.md) | Reference outputs, dtype, preprocessing, seeds | First divergence, agreed tolerance and end-to-end result |
| [Version alignment](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-version-alignment/SKILL.md) | Versions of vLLM, vLLM-Omni, vLLM-Ascend and afd-plugin as applicable | Compatibility matrix, paired versions and rollback point |
| [Derived engine](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-derived-engine/SKILL.md) | Parent revision, inherited APIs and changed paths | Upstream behavior checks and tests of the fork delta |
| [Independent engine](../../../src/inferrsi/knowledge/data/skill_library/tasks/task-independent-engine/SKILL.md) | Runtime, model format, device, OS and operator availability | Device-native first result, capability gaps and resource bounds |

The main entrypoint loads the primary that owns the user's acceptance criterion. Record hardware vendor, device, backend and OS, model specification and stages, engine and version, run script and flags, benchmark, acceptance criteria, current diagnosis and allowed search space. State unknowns and obtain the smallest missing input that affects the decision.

For example, when a Windows TTS engine still runs after an upgrade but audio quality falls, load **task-accuracy** before the first search. Fix the prompt, reference audio or codec tokens, seed, preprocessing, dtype and tolerance. Compare the last-good and target stacks on that input. When only the target stack fails, consult version alignment to isolate the changed component. When both stacks diverge, trace the model's earliest mismatching stage. An Ascend 910B1 result can suggest what to measure; verifying a Windows repair requires the original target reproducer and held-out quality checks. If the reference is missing or the allowed budget runs out, record the missing comparison and its impact.

LLM, Omni, TTS, Diffusion and RLT describe workload conditions. CUDA, ROCm, Ascend and XPU describe backends. Mobile devices and Windows add deployment constraints. Check these dimensions against evidence individually. Use only the filters supported by the chosen CLI reader.

## Search and read examples

```bash
inferrsi read --task task-accuracy
inferrsi find "TTS quality regression after engine upgrade"
```

The following examples use a release snapshot containing Ascend Qwen3 TTS
records and a FlashInfer record. For a different catalog, list its records with
`inferrsi knowledge find --records --json` and choose an ID from that list.

```bash
inferrsi knowledge find --records --tier peer --repo-type qwen3_tts_engine --backend ascend --json
inferrsi knowledge read flashinfer.cuda.llm.paged_decode_dispatch --metadata
```

For an inference task, run `inferrsi read --task <task-id>` and read its returned `instructions` before choosing the first supporting query. Its decision points specify the observation that warrants opening a supporting skill, the evidence to retrieve and the next action. A direct evidence lookup outside the main agent workflow can still use an exact ID or free text. The compatibility router retains its historical resource paths.

For an exact read of an authored finding, the reader validates the selected record and the inputs of its bundle. A stale metadata edit in an unrelated skill cannot block a standalone finding such as FlashInfer paged decode. A record that declares linked skill documents retains its library dependencies and bundle revision checks. Changes to those dependencies can invalidate a pinned read.

Find skips incidental system files such as `.DS_Store` beside the records and still validates record JSON. It ranks each eligible evidence owner once. `knowledge find --records` includes task entries in the inventory. A scoped Find records the ranked hits for the round. Execute the selected read to receive and retain its body. Exact IDs can still capture a task owner. Check revision, applicability and verification before using a result. Propose a reusable finding for human review with its source, scoped conclusion and retry condition.

## Design choices and benefits

Agent V describes Git-backed shared memory with human guidance, hard-to-rediscover facts, indexed workflows and session experience. InferRSI distinguishes a procedure, a scoped finding and a run. [Agent V](https://inferact.ai/news/agent-v-connecting-people-and-agents-for-autonomous-inference)

Ordinary findings enter through [Knowledge review](knowledge-contribution-workflow.md#choose-the-submission).
Keep raw results in the source project and link the fixed comparison. Existing
frozen materials stay in place. Only separately authorized feedback, attribution
and formal archives follow their respective `trace/evidence/` procedures.

MindIE Agent separates agent capabilities, knowledge and execution plugins. KDA specializes in kernel development. Cannbot Skills packages Ascend procedures for reuse. InferRSI needs cross-engine, cross-model and cross-platform retrieval as well as evidence qualification. It combines a task front door, technical owners, stable IDs and scoped evidence. A claim that it retrieves better than any of these projects requires a common task benchmark. [MindIE Agent](https://github.com/mindie-agent/mindie-agent) · [KDA](https://github.com/NVlabs/kda) · [Cannbot Skills](https://github.com/hicann/cannbot-skills)

For the separate question of how much the task entry helps engineers, measure three arms on the same corpus and tool budget. A uses the prior layout and search. B runs direct search on the unified layout as an evaluation-only ablation. C uses the normal main entrypoint on that same layout and loads the selected primary before evidence search. Use held-out tasks across the seven types, blinded reviewers and paired cases with an applicable answer and a similar-looking incompatible target. Use four held-out tasks for each of the seven task types. Run each arm in an isolated session and balance the order. The primary metric is the fraction of answerable tasks with an applicable, cited owner in the top three. Report top-five applicable-source recall separately. For missing evidence, score unjustified transfer, correct abstention and mistaken abstention separately. Record time to first useful evidence, files opened and maintenance effort. Compare A→B and B→C separately using the gates in the acceptance issue. Approve broader rollout only when the team meets its predeclared quality and cost targets.

Independent candidates can coexist without a shared registry edit. The ordinary build regenerates the catalog from the combined source tree. The build-time Git pin identifies source provenance. Installed material selection checks the resource hashes. Whole-library dependency revisions, checkout revisions, and hashes of individual findings have different scopes. Historical checkout pins must be replayed on the corresponding snapshot. Compared with main after #507, the full layout migration rejects 79 old checkout skill pins, retains the seven case pins from that baseline and preserves the pre-existing unavailable `husky` read. Direct callers that open old pack filenames must move to the record ID or new path.

A provenance-only refresh preserves an authored record’s bundle pin when its linked skill resources stay identical. Each registered casebook is a skill package. The seven rankable cases in the #516 snapshot were individual evidence items.

The consolidation step moved all 48 files byte-for-byte from the preceding PR layout. Compared directly with main before the layout migration, 30 are byte-identical and 18 update only the path in `skill_documents`. All 48 retain their IDs, tiers, source pins and verification state. An installed package bundle for an authored record that declares linked skill documents also includes library dependencies. Editing a referenced library file can change that bundle revision. Archive a known-good snapshot for pinned replay.
