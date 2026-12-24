# Controlled comparison

## Before changing a candidate

Use `plan --help` and `run --help`. Reuse the user's benchmark and quality
scripts, workload, accepted revisions, criteria and budget. For missing criteria,
use the route for your build:

- Sealed library: run `knowledge find` without a query. Use the ref and revision
  for `checkout:performance-ceiling-analysis` in both reads. Run
  `knowledge read <ref> --revision <revision> --layer L2` for the body and
  `knowledge read <ref> --revision <revision> --layer L3 --resource
  playbooks/measurement/performance-ceiling-analysis/references/acceptance-criteria.md`
  for the criteria.
- Source build: run
  `knowledge read inferrsi.common.skills.performance_ceiling_analysis --material`.
  Reuse the returned ref and revision in
  `knowledge read <ref> --revision <revision> --material --resource
  references/acceptance-criteria.md`.

Keep the supplied criteria and derive only missing fields. Record who supplied
each criterion, calibration, uncertainty and freeze authority. Keep missing
evidence unresolved.

Before editing, record whether MindIE applies and why. For unresolved Ascend
questions, follow the [MindIE procedure](mindie-lookup.md). The same agent reads and edits.
Attribute a concrete change to the versioned material that informed it.
For campaign evidence, pass the receipt's `input.json`, `result.json` and exit
code to `evidence import-mindie`. Inspect delivered bodies and the per-candidate
trace, then associate the trace, frozen candidate and independent run with
`evidence assemble-trace` and `evidence record`. See the
[MindIE setup guide](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/plugins/codex-plugin.md#mindie-knowledge).

## Preview and execute

`plan` previews the invocation without freezing or authorizing a run. Freeze
validators, gates and the acceptance record before candidate search. Preserve
the chosen SIAS plane. Run only within current authorization.

Pass `--repo`, `--candidate-repo` and output paths explicitly. Retain a separate
source snapshot before evaluation and run commands against those bytes. Inspect
actual source hashes and quality and timing evidence. Benchmark commands are
parsed as argv. Put setup, pipelines and service lifecycle in reviewed
target-owned scripts. Use forward slashes in Windows paths in command strings.

Run through the host process tools and retain the execution identity.
In DSH, follow the [remote script procedure](dsh-remote.md#running-scripts).
Other hosts use their authorized target-execution mechanism.

Inspect recorded status during execution. Cancel through the same tool so its
executor can clean up. After timeout, interruption or reconnect, inspect the
existing process and evidence before another invocation.
