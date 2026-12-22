# Engineering records

Keep one finding in `<stable-id>.json`. Its ID encodes repository, backend, component and entry. The tier describes the source relationship (contribution, dependency or peer). Schema-1 contribution records may omit it. A reusable procedure owns its own SKILL.md, metadata and resources.

List the current inventory with `inferrsi knowledge find --records --limit 5 --json`.
Use a returned `id` with `inferrsi knowledge read ID --metadata`. Narrow the
list with `--tier peer`, `--repo-type`, `--backend` or `--scenario`. Filters
can yield an empty list. The unsealed source inventory includes generated
Skill entries. The sealed release lists its own Records.

**Source checkout.** To check a v2 finding before packaging it, run
`inferrsi knowledge find QUERY --checkout . --purpose mechanism --conditions target.json --json`
from the repository root. The standalone source CLI can infer its own
unsealed tree. Repeat Find after a Record or dependency changes.

**Sealed release.** Omit `--checkout .` to query the installed generation
even when running inside a checkout. Use a purpose and the known target
facts for a Record marked `requires_decision`. For either source, pass the
selected hit's complete `read_args` to the same launcher. This preserves
the revision and decision binding. See [scoped decisions and source selection](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/knowledge-operations.md#ask-which-record-items-apply).

## Adding or updating a record

Update the existing finding first. Pin the source, environment and comparison. Keep limits, verification state and negative results with each claim. Separate reports from local measurements. Leave raw runs upstream. Ordinary findings need no `evidence/` change. See the [contribution workflow](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/knowledge/knowledge-contribution-workflow.md) for exceptions.
