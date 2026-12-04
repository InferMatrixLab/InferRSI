# Knowledge

Browse the sealed snapshot with `inferrsi knowledge navigation`. For source
builds, use `inferrsi knowledge list`. The host loads a Task procedure with
`inferrsi skills enter <task-id>`. For a supporting question, use `find` and
follow the hit's `read` command with its source and revision.

[`data/skill_library/`](data/skill_library/README.md) groups authored material by use.

- [`tasks/`](data/skill_library/tasks/) owns seven primary procedures and the
  legacy `inference-task-router` for older references.
- `systems/` documents platforms, frameworks and engines. `playbooks/` offers
  reusable engineering methods. `workflows/` documents multi-step practices such
  as research and library maintenance.
- `casebooks/` holds prior experiments with their outcomes. `records/` holds
  individual structured findings. `config/`, `skill-index.json` and `_compiled/`
  support search, registration and builds.

`atoms/` defines versioned content and `compositions/` assembles it. For
source-backed content, [land the source before updating the Atom pin](../../../docs/guides/knowledge/knowledge-layout.md#atomic-library-for-domain-authors-and-apps).
The installed snapshot provides L0 navigation, optional L1 decision cards,
L2 bodies and L3 resources. Installed Task `SKILL.md` files live under
`_atomic/skills/`.

[`atomic/`](atomic/) owns the Python implementation. CLI and Apps open the same
[catalog session](atomic/catalog.py). [Reader](atomic/reader.py) resolves fixed revisions,
[delivery](atomic/delivery.py) assembles context and trace, and [build](atomic/build.py)
seals the snapshot. Older Python imports resolve to the same implementations.

See the [directory and Task mapping](../../../docs/guides/knowledge/knowledge-layout.md),
[reader operations](../../../docs/knowledge-operations.md) and
[writable-store contract](../../../docs/knowledge-store.md).
