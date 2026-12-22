# Engineering records

Keep one finding in `<stable-id>.json`. Its ID encodes repository, backend, component and entry. The tier describes the source relationship (contribution, dependency or peer). Schema-1 contribution records may omit it. A reusable procedure owns its own SKILL.md, metadata and resources.

Browse with `inferrsi knowledge find --records --tier peer --json`. Inspect one
entry with `inferrsi knowledge read ID --metadata`. For ranked search, use
`inferrsi knowledge find QUERY`. Narrow the inventory or search with
`--repo-type`, `--backend` and `--scenario`.

To check a v2 finding before packaging it, run
`inferrsi knowledge find QUERY --checkout . --purpose mechanism --conditions target.json --json`
from the repository root. Choose the purpose and supply the known target
facts. The standalone source CLI can infer its own unsealed tree. An installed
release defaults to its sealed snapshot even inside a checkout. Follow the
selected hit's complete `read_args`. Repeat Find after a Record or dependency
changes. See [scoped decisions and source selection](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/knowledge-operations.md#ask-which-record-items-apply).

## Adding or updating a record

Update the existing finding first. Pin the source, environment and comparison. Keep limits, verification state and negative results with each claim. Separate reports from local measurements. Leave raw runs upstream. Ordinary findings need no `evidence/` change. See the [contribution workflow](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/knowledge/knowledge-contribution-workflow.md) for exceptions.
