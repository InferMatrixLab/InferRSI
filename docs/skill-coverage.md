# Skill coverage

Run the following from the checkout you want to inspect.

```sh
python tools/knowledge/build_skill_coverage.py
python tools/knowledge/build_skill_coverage.py --check
```

Open `docs/skill-coverage.generated.md` to see each registered skill’s task,
backend, source references, coverage gaps and frozen campaign selections.
The report discovers owners using the catalog builder’s rules. A new standard
candidate appears here before a package is built. Nested skills stay with
their owners. A missing matrix entry remains a gap.
The second command compares that local report with a fresh projection in memory.
It fails if the file is missing or stale, or if a matrix link cannot be resolved.

## Snapshot

The report’s **Snapshot** section counts registered IDs, all `SKILL.md` files
and unregistered documents separately. The [historical snapshot at 7cd7254f](https://github.com/InferMatrixLab/InferRSI/blob/7cd7254f2e293ba0189d3d331a7b96ac250f9852/docs/skill-coverage.md#snapshot)
had 93 registered skills and 156 documents, including 63 unregistered documents.
Use the local report for current counts.

## SearchSpace coordinates

[Find](guides/operations.md) computes coordinates on demand when requested.
Only the numbered tables in the [SearchSpace Matrix](searchspace-matrix.md)
supply matchable resource and lifecycle pairs. An owner without a mapping
has no matchable pairs. Registering a skill adds no editorial judgment to either
that matrix or the [Reference Matrix](reference-matrix.md).

For a JSON export, run `python tools/knowledge/build_skill_coverage.py --searchspace-index`.
Find verifies any existing `docs/searchspace-index.json` against the checkout
before using it. Add `--check` to the export command to check it without writing.
Refresh stale exports locally. Both generated files are ignored by Git.
