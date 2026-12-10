# Knowledge search and read details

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
selection. To list bundle resource keys, use `read <ref> --revision <revision>`
without `--material`, `--resource` or `--omit-resources`.
`read --resource <key>` returns one resource's text and names it in
`content_resource`. For exact bytes, use `resource` with the same source flag
and revision.

When a Read response includes `next_read_args`, pass those arguments to the
same launcher exactly as returned to continue reading at the same revision.

A ranked hit is not a substitute for reading the repository. `find` supplies
what re-reading current source cannot: directions already tried, why they were
dropped, and the cohort each observation belongs to. Keep searching the tree
directly for anything about present-day code.

`find` ranks words, not meanings. A query sharing no vocabulary with its target
will not reach it, so when a plausible query returns nothing useful, try the
terms the corpus itself would use, then grep the library directly. Do not report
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
metadata operations such as `skills show` use optional PyYAML. Use `collect
--id` to batch known materials and `knowledge list` for filtered package
inventory. For model research, run `find`
for each open question about the model, framework or mechanism. The MiniMax-H3
residency audit links its component profile and weight inventory. Read them at
the returned revision. In a campaign, scope each question with `--session DIR`.

## Ascend native operator guides

When Task Knowledge is enabled, use these steps for the native preflight or
the authorized handoff from a measured performance Task.

1. Through the installed launcher, run
   `find "kernel-writing-guide <operator and target versions>" --backend ascend --no-external --json`
   after `skills enter task-performance` returns. Run the matching guide's
   `read_args` and continue at the same revision until its Ascend handoff is
   available.
2. Use that handoff's Find query for the CANN or vLLM-Ascend target, with its
   version and SoC. Run the target hit's `read_args` and any `next_read_args`
   the Read returns. If the implementation guide is a bundle resource, use
   the exact resource key listed by Read at that revision. A relative link
   in the skill body may differ from the installed resource key.
3. Read the target implementation and verification material, and record its
   source and revision. If the required guide or a pinned Read is unavailable,
   report the command and any returned failure in the preflight.
