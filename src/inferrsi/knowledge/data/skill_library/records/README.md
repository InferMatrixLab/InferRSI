# Engineering records

Keep one finding in `<stable-id>.json`. Its ID encodes repository, backend, component and entry. The tier describes the source relationship (contribution, dependency or peer). Schema-1 contribution records may omit it. A reusable procedure owns its own SKILL.md, metadata and resources.

Browse with `inferrsi knowledge list --tier peer --json`. Check the reader view with `inferrsi knowledge show <stable-id>` and search by repository, backend and scenario.

## Adding or updating a record

Update the existing finding first. Pin the source, environment and comparison. Keep limits, verification state and negative results with each claim. Separate reports from local measurements. Leave raw runs upstream. Ordinary findings need no `evidence/` change. See the [contribution workflow](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/knowledge/knowledge-contribution-workflow.md) for exceptions.
