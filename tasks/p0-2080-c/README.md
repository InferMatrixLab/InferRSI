# Issue 2080 C · offline Analyzer and Knowledge replay

This task replays seven frozen historical cases through four arms using the
Analyzer already present on the selected checkout. The historical input and
the Knowledge Record snapshot are included under `inputs/` so a clean checkout
does not depend on an untracked task directory.

| Arm | Input | Purpose |
| --- | --- | --- |
| current | no candidate and no Knowledge route | current first-response baseline |
| Analyzer only | existing candidate built from frozen facts | isolate Analyzer routing |
| Knowledge only | source-backed `MethodEvidence`, no candidate | isolate Knowledge guidance |
| both | Analyzer candidate behind a Knowledge prerequisite gate | verify composition and incumbent protection |

## Result

The replay produced `four_arm_result.json`.

- 7 rows were processed with the same 30-second decision budget.
- Current produced 7 generic checks.
- Analyzer only produced 1 contradicted candidate and 6 checks. The missing
  `executed`, `editable` and `quality_compatible` facts remain unknown, so the
  historical replay has no trial.
- Knowledge only produced 7 checks. It did not invent a fact from a source
  Record.
- Both produced the same 1 contradicted candidate and 6 checks. Every row binds
  the method to one delivered Record claim and recommendation. An empty-Record
  ablation marks Knowledge-only and the combined Knowledge contribution
  `not_run` instead of silently using the file summary.
- A separate synthetic guard, with the same 30-second budget and three original
  candidates plus one challenger, records the actual top three before and after
  replacement. A quality-failed settlement then reruns the selector on the
  original pool and restores the third-ranked incumbent.
  The displaced site is computed as the set difference between the baseline and
  forced top three, then checked for return to the protected top three.
  `displaced_site` is `guard.first`, `retained_site` is the same site, and
  `retained_third_ranked_incumbent` is true. The protected top three equals the
  baseline top three.
- An ID-only Record ablation keeps claim IDs and `requires` edges but removes
  source, scope, item text and prerequisites. It is rejected as `not_run`.
  The replay also checks each claim and recommendation against its canonical
  item digest from the included snapshot, so blank or altered content cannot be
  counted as delivered.

## Evidence boundary

All 28 arm-level quality labels are unknown. No benchmark, service, device,
first-response, tail-latency, or output-quality measurement ran. The result is
therefore a routing and guard result, not a performance result. A real quality
oracle and paired held-out workload are still required before claiming a gain.

## Reproduce

```sh
PYTHONDONTWRITEBYTECODE=1 python3 compare_arms.py \
  --checkout ../<clean-InferRSI-checkout> \
  --observations inputs/observations.json \
  --knowledge-record inputs/knowledge_record.json \
  --output four_arm_result.json
```

The script imports only `inferrsi.optimization` from the specified checkout.
It does not change that checkout or invoke a target workload.

The included input hashes are `d6840a84a00866d7f03634b37da0e33d22bdb7a3f104284a5823f9adf8e4c117`
for `observations.json` and
`a14ec7bb7e2af1cdf69d2b5c074dd09da1281ee470a4644a78f40912b1760329` for
`knowledge_record.json`. The latter is the same Record reviewed in #2080 B.
