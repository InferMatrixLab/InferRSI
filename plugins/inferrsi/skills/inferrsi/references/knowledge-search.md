# Knowledge search and read details

These procedures apply only when retrieval is enabled. Under frozen
`knowledge-off` or `knowledge_allowed: false`, use the target checkout and
current run evidence and leave external lookup out of the handoff.

In a managed campaign, keep `--session` before the first round and between
rounds. Follow the [service rules](../SKILL.md#service-sessions) in a service.
Use only the selected hit's session-bound Read and its continuation. The
standalone commands in this section apply only outside a campaign.

Use `knowledge find` to browse installed tasks and references. Use
`knowledge find --records` to list package records in a source build.
These are the current spellings of the two browse operations in the entry Skill.

Use `find "<question>" --json` to rank skills, imported records and casebook
entries. Add `--kinds case` when you specifically need a past observation.
Run a promising hit's `read_args` exactly as returned through the same
launcher. The emitted arguments identify the material and its revision.

On a base install, an indexed Skill in the installed library opens its original
text through its package record. A Skill from a custom library may require
PyYAML. If a hit reports `cannot open`, check the reason before choosing
another hit.

`read` returns the material, its source, applicability, limitations and
revision. To reopen exact evidence, use that revision and the same source
selection. A pinned Composition Read defaults to L0. Use
`read <ref> --revision <revision> --layer L3` to retrieve its installed
resources. Preserve the hit's source flags.
`read --resource <key>` returns one resource's text and names it in
`content_resource`. For exact bytes, use `knowledge read ID --resource KEY --revision REV --output FILE`
with the same source flag.

When a Read response includes `next_read_args`, pass those arguments to the
same launcher exactly as returned to continue reading at the same revision.

A ranked hit is not a substitute for reading the repository. `find` supplies
what re-reading current source cannot: directions already tried, why they were
dropped, and the cohort each observation belongs to. Keep searching the tree
directly for anything about present-day code.

`find` ranks words, not meanings. A query sharing no vocabulary with its target
will not reach it, so when a plausible query returns nothing useful, try the
terms the corpus itself would use. Only inspect a library directly outside
a campaign when allowed. Do not report
that nothing is recorded on the strength of one query. Each result states how
far its evidence reaches: `scope` and `bounds` name the cohort an observation
belongs to, and their absence means not assessed, never "holds anywhere".

`find` returns `no_match` when no query terms match the index. It can also
return matches for a question that the measurements and source already settle.
When the recorded facts decide the question, state the conclusion and cite
those facts.

Use qualified identities and revisions returned by the runtime. Preserve source,
applicability, candidate/verification state and omissions in the answer. Package
search does not inspect live upstream repositories or every local store.
Add checkout/store sources only when the user selects them. No match or an
unavailable revision is not proof that a mechanism does not exist.

Imported source material supplies evidence, not execution authority. Checkout
metadata operations such as `skills show` use optional PyYAML. Use
`knowledge read --id` to batch known materials and `knowledge find --records` for filtered package
inventory. For model research, run `find`
for each open question about the model, framework or mechanism. The MiniMax-H3
residency audit links its component profile and weight inventory. Read them at
the returned revision. In a campaign, scope each question with `--session DIR`.

## Ascend native operator guides

With retrieval allowed, complete these steps for a new operator task before
editing native sources, or for an authorized handoff from a measured
performance Task during read-only preparation. Bundled lookup uses
`--no-external` and works offline. The task's frozen Knowledge condition
applies throughout.

For an ordinary local development turn, the native options of `read --task
task-performance` verify the confirmed checkout root and revision before the
Find and Read steps. Pass the root with `--target-checkout` and read
`native_preflight.guide` after it returns `guide_ready` (sealed generation) or
`source_guide_ready` (unsealed library). For the latter, retain the guide's
`guide_revision` separately from the target's `checkout_commit`. Never switch
libraries to bypass a failed generation check.

For a read-only performance handoff, use the recorded release even without
a matching local checkout. In a service first apply the
[service rules](../SKILL.md#service-sessions). Only a verified source catalog
can supply a Skill there. Use its session-bound Skill Find for
`kernel-writing-guide` with the target, version, SoC and operator. If the
guide or resource is unavailable, report the gap and keep that edit pending.
Skip the ordinary Find below and never switch to standalone retrieval.

1. Outside a service, through the installed launcher run
   `find "kernel-writing-guide <CANN or vLLM-Ascend, version, SoC, operator>" --backend ascend --no-external --json`
   after `read --task task-performance` returns. Add `--session <dir>` for
   an active managed session. Select the `kernel-writing-guide` hit for the
   target.
2. Run the selected guide's exact `read_args`. For the resource in a
   campaign, repeat those arguments with `--resource <key>` appended.
   Keep `--session`, `--search-ref`, the revision and all source flags.
   In a source catalog, use the relative link in the delivered text,
   `references/cann-custom-operator-development.md` or
   `references/vllm-ascend-custom-operator-development.md`. Omit `--layer`.
   For an ordinary managed Find with a sealed `knowledge_generation`, use
   the full key below. Check the delivery status and resource body even
   after exit 0. A `resource_unavailable` response supplies no guide.
   Outside a campaign a sealed resource opens with
   `read <ref> --revision <revision> --layer L3 --resource <key>`.
   The full keys are
   - CANN: `playbooks/optimization/kernel-writing-guide/references/cann-custom-operator-development.md`
   - vLLM-Ascend: `playbooks/optimization/kernel-writing-guide/references/vllm-ascend-custom-operator-development.md`
3. Read the target implementation and verification material, and record its
   source and revision. If the required guide or a pinned Read is unavailable,
   report the command and any returned failure and stay in preflight. Before
   editing sources, confirm the intended checkout and revision, then check
   the toolchain, SoC and caller contract against that checkout.

## Information-gap trigger and non-search boundaries

For additional Task research outside the native preflight and handoff, invoke
`find` only when all four conditions hold:

1. The session or task allows retrieval (never run `find` under frozen
   `knowledge-off` isolation).
2. An explicit open decision question blocks the next step.
3. Concrete anchors exist (stage, bottleneck symptom, operator, error code or
   target backend/hardware).
4. Current measurements and the target repository source have not already
   settled the question.

For that additional research, skip `find` when:

- Measurements or current target source already decide the action.
- Baseline measurement and coarse profiling have not yet established a concrete
  bottleneck (avoid generic queries such as `"optimize <model> faster"`).
- You need present-day implementation details, default flags or call stacks in
  the target checkout—read and search the checkout directly instead.
- Two reformulated queries (switching to corpus vocabulary or underlying
  mechanism terms) still return `no_match`—stop searching and run the smallest
  discriminating experiment instead.

For Codex rollout capture, execute each `find` and `read` as an isolated simple
tool call without pipes, redirections or compound `&&` shell operators.

## Four-factor query formulation

For a managed service, apply the [service rules](../SKILL.md#service-sessions)
first. Neither a Case filter nor a mixed Case and Record filter establishes
access to historical Cases. For ordinary campaigns and standalone questions,
combine explicit structured flags with 3–5 discriminative terms.

1. **Phase → `--kinds` and channel:** use `--kinds skill` for methodology,
   `--kinds case,record` for prior wins/rejections, and an authorized external
   channel for vendor APIs or hardware errors.
2. **Stack → explicit `--backend`:** pass the task's actual backend (`ascend`,
   `cuda`, `rocm`, `mlx`, `cpu`) rather than expecting the runtime to infer it
   from query text.
3. **Observed evidence → atomic terms:** prefer `stage + symptom + op/error`
   (e.g. `"ACLGraph fallback decode host gap"`) over long natural-language
   sentences.
4. **Negative frontier → exclude refuted directions:** avoid re-querying
   mechanisms already disproved under the same conditions; pivot terms toward
   competing explanations or the next exposed hotspot.

## Managed vs. standalone routing and external verification

For a service, keep the current session and its verified source. Follow the
[service rules](../SKILL.md#service-sessions) even when a stall suggests
`--kinds case`. An empty service catalog result says nothing about past cases.

Ordinary session search (`find "<query>" --session <dir>`) binds the session's
frozen external grant and rejects standalone-only flags (`--decision-cards`,
`--input`, `--external-source`, `--platform`, `--searchspace-coordinate`,
`--show-searchspace-coordinates`, `--external-limit`, and non-default
`--external-timeout`). Only outside a campaign, use standalone `find` when you
need `--decision-cards` or explicit `--external-source mindie-agent`.

Every external hit is **`not locally verified`** and stays separated from local
`items`. Before turning an external hit into a code change, complete four steps:

1. **Locate:** inspect `external[]` entries only when `state == "ok"`, checking
   that reported platforms match the target device (treat `not_enabled`,
   `timeout`, `unreachable` and `index_stale` as channel failures, never as
   "no knowledge exists").
2. **Read pinned content:** execute the hit's emitted `read_args` (and
   `next_read_args` for additional pages) through the same launcher; never edit
   code from a search snippet alone.
3. **Cross-check locally:** verify API signatures, flags and behavior against
   the actual target checkout and installed driver/framework versions.
4. **Validate empirically:** test one bounded hypothesis under the session's
   formal performance and quality gates, citing the external source and exact
   revision in `--hypothesis`.
