# MiniMax-H3 T2VA R1-R38 historical InferRSI record

This bundle is a compact, reviewable projection of the historical R1-R38
optimization record for MiniMax-H3 T2VA on eight logical Ascend 950PR devices.
It retains the round sequence, decisions, recorded performance/quality labels,
metric summaries, trace lineage, privacy limits, and local arithmetic checks.

The overall verdict is `INCONCLUSIVE`.

- The campaign was reconstructed after execution from reviewed local notes and
  retained profiler summaries; it was not captured as a native managed InferRSI
  run with frozen `run.lock`, status, evaluation, prompt, or search-attribution
  records.
- Historical `PASS`/`FAIL` strings are source observations, not current InferRSI
  acceptance decisions.
- R38 records 5-second and 15-second HTTP end-to-end medians of 4.075 s and
  13.407 s. Raw per-request samples are unavailable in this compact projection,
  so the validator checks retained arithmetic and accounting only.
- The R38 profiler request recorded 20.910 s with profiler overhead and is
  diagnostic evidence, not the normal-performance result.
- The R38 aligned single-step trace was historically recorded with SHA-256
  `74dfed3b159a4249ffb80da20a2ebe9b38b4e2fc6636cc38b24217b823c31c18`.
  Its original bytes and full MindStudio project are unavailable to this public
  bundle and are not verification dependencies.
- Model quality remains `INCONCLUSIVE`; retained notes report improvement and
  limited fixed-seed checks, not a frozen cross-content L3 acceptance campaign.

## Retained core

- `plan/effective.json` records scope, configuration, and identity limits.
- `results/trials.jsonl` indexes all 38 reconstructed round observations.
- `results/summary.json` preserves accounting and the R38 recorded metrics.
- `results/external_optimization_record.json` exposes the bounded external record.
- `results/trace-lineage.json` records R28/R31/R38 profiler lineage and gaps.
- `results/redactions.json` records the public projection boundary.
- `validator/recompute.py` checks row identity, label/decision accounting, and
  the retained R36-to-R38 arithmetic. It does not rerun the model or establish
  campaign acceptance.

## Repository verification

```bash
python evidence/h3-t2va-r38-inferrsi-history-20261122/validator/recompute.py
python tools/validate_evidence.py
```
