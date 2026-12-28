# Knowledge

InferRSI releases one verified knowledge snapshot for the CLI and Apps.

## Read

- Open one of the seven runnable Tasks with `inferrsi read --task <task>`.
  The Task's `SKILL.md` starts with the entry instructions. Open its linked
  references as needed by resolving their paths with
  `inferrsi skills resource <task> <path>`.
- Use `inferrsi knowledge find --records` and `inferrsi knowledge read <id> --metadata` to inspect
  catalog records. In an installed release, use `inferrsi knowledge find`
  to browse the sealed L0 directory of Tasks and supporting material.
- For Record v2, request a [scoped decision](../../../docs/knowledge-operations.md#ask-which-record-items-apply)
  with `inferrsi knowledge find <query> --purpose action --conditions target.json`.
  The standalone source CLI reads its own checkout. Use `--checkout DIR` to select
  a particular source tree. An installation uses its sealed release by default.
  Follow the returned `read_args`. Original text requires a separate authorized
  `read` with `--history`, `--layer L3` and a fixed revision.
- For other material, search with `inferrsi find <query> --decision-cards --json`. Open a decision using
  the returned arguments, or use `inferrsi read <ref> --revision <rev> --layer L2`
  for the procedure. Use `--layer L3` for originals and evidence, and
  `--resource <path>` for a named attachment.

See the [reader operations](../../../docs/knowledge-operations.md) and
[Task map](../../../docs/guides/knowledge/knowledge-layout.md).

## Contribute

Edit the authored Skill, Case or Record and
[preview the change from your checkout](../../../docs/guides/knowledge/knowledge-contribution-workflow.md#preview-a-local-contribution).
The Skill index generator computes checksums from the source commit. Include the
applicable generated inputs and declaration in the source PR.

## Directory

- `data/skill_library/` holds the authored library. The seven real Task entry
  files are `tasks/<task>/SKILL.md`. Supporting material lives in `systems/`,
  `playbooks/`, `workflows/`, `casebooks/` and `records/`. `config/` holds
  configuration, `_compiled/` holds compiled inputs, and `skill-index.json`
  maps Skill names, paths and backends. The historical router is retained for
  compatibility.
- `atoms/` holds flat JSON descriptors and standalone bodies. `compositions/`
  holds flat JSON descriptors that pin member references and revisions and
  declare their routes. The JSON metadata carries the role, provenance,
  applicability and permissions. Registered Skill paths and pinned source
  paths supply the supporting categories used by navigation.
- `atomic/` implements the Python builder and reader. Beside this `knowledge/`
  directory, `src/inferrsi/_atomic/` in a staged or installed package contains
  the generated catalog, Skill exports and payload used by both CLI and Apps.

## Maintain and publish

Edit the body at its source. A descriptor can point to a standalone body or
derive a complete file or byte range from a verified source. Use a descriptive
filename and keep `metadata.id` stable. The qualified reference is `source:id`,
using the declared authority as `source` (`package` by default). For example,
`engine-directory.husky` is a naming prefix. The L0 Atom is
`package:engine-directory.husky.navigation`, and the public Skill composition
is `package:inferrsi.common.skills.husky`.

A Git source pin identifies the commit, path and whole-file SHA-256. An Atom
can also pin a byte range and its SHA-256. A Bundle revision covers its
normalized metadata, content and dependencies. Record the exact reference and
revision together for reproducible reads, and use the corresponding sealed
generation or retained source for historical revisions.

One released Atom descriptor carries `register_skills: true`. The builder uses
its approved, verified `skill-index.json` for release discovery. When changing
registrations, update the index at its source, pin the landed original and move
the marker to the new descriptor.

The [release grant](../../../.github/release-knowledge/grant.json) approves the
exact generation, qualified references, Bundle revisions and operations. The
three deferred Ascend originals stay under
`data/skill_library/systems/platforms/ascend/`. Git archive excludes their
Markdown, and release staging skips their checkout descriptors based on
`redistribute: false`. Review changed pins and the generation when approving
content changes, then verify the wheel, sdist and both host packages against
the staged snapshot. See the [authoring guide](../../../docs/guides/knowledge/knowledge-layout.md)
and [writable store](../../../docs/knowledge-store.md).
