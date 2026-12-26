# Measurement history

Each row reports the original medians for a separate comparison, in generated
tokens/s. Earlier outcomes are historical controller results. R19 shows the
current review disposition. [Trial records](trials.jsonl) preserve original
controller verdicts explicitly, including earlier failed starts.

| Round | Change | Baseline | Candidate | Gain | Outcome |
|---|---|---:|---:|---:|---|
| R1 | Vocabulary mask | 43.55 | 44.11 | +1.29% | INCONCLUSIVE |
| R2 | Position handling | 40.49 | 40.26 | −0.56% | FAIL |
| R3 | Shared RoPE | 39.84 | 42.40 | +6.42% | PASS |
| R4 | Factor conversion | 42.46 | 42.34 | −0.30% | FAIL |
| R5 | Packed rotation | 42.63 | 42.92 | +0.69% | FAIL |
| R6 | Combined rotary changes | 42.38 | 44.47 | +4.93% | PASS |
| R7 | Stock comparison | 40.01 | 44.22 | +10.53% | PASS |
| R8 | Views and dispatch | 44.36 | 43.79 | −1.28% | FAIL |
| R9 | Fused rotary for small batches | 43.27 | 43.81 | +1.24% | FAIL |
| R10 | Fused rotary including prefill | 44.31 | 44.55 | +0.55% | FAIL |
| R11 | Scheduler budget 1024 | 44.80 | 38.61 | −13.82% | FAIL |
| R12 | Scheduler budget 4096 | 44.19 | 46.35 | +4.89% | FAIL |
| R13 | Prefix reuse | 44.17 | 48.12 | +8.96% | FAIL |
| R14 | FP32 routing | 42.87 | 44.99 | +4.96% | PASS |
| R15 | Stock through R14 | 39.94 | 45.40 | +13.69% | PASS |
| R16 | Decode fused packed rotary | 45.85 | 45.32 | −1.16% | INCONCLUSIVE |
| R17 | Shared-expert overlap | 45.55 | 38.20 | −16.13% | FAIL |
| R18 | Fused add-RMSNorm | 45.92 | 45.32 | −1.32% | FAIL |
| R19 | Incremental decode graph | 45.15 | 92.60 | +105.10% | INCONCLUSIVE |
| Stock vs R19 | Complete stack | 39.77 | 103.35 | +159.86% | INCONCLUSIVE |

R1 had seven failed starts. The completed comparison had one losing pair,
divergent tokens and a source snapshot change. The isolated sampler's 8.96×
improvement in rows/s excludes the transformer. R11, R12 and R13 reproduced
90, 90 and 75 of 120 reference batch sequences respectively. Their faster
configurations failed the exact-output rule.

## Audit scope

The index covers all 30 recorded controller runs for R1–R19, including three
operator comparisons, seven failed starts and both R19 comparisons. It projects
145 measurement events from controller events, execution results, source
snapshots and evaluations. The two calibration files per R19 run are controls,
outside the six timed trials. Runs after R19 are outside this comparison.

The archive ID includes `48f7d3fc` for the [historical tree](https://github.com/BLANKETusers/InferRSI/tree/48f7d3fcf12889b3601d9f733fe6c7194fa34a24/trace/evidence/hunyuan-image3-ar-a2).
All 132 previous files are represented under `history/`. The separate
`archive.source_revision` pins [the replay code and plan](https://github.com/BLANKETusers/InferRSI/tree/5169099855a9ba10db42d7c542c77e2e0929be2e/trace/evidence/hunyuan-image3-ar-a2)
at `51690998`. All six plan and validator members match that revision byte for
byte. No archive member changed when the metadata was clarified.
Two scheduling scripts replace local paths with environment variables. The
historical manifest describes the earlier tree. Use the current archive index
to check the redacted files. Old PASS labels are historical reports. Only
the two R19 comparisons have trial-level output and timing replay in this export.

Each R19 arm includes three unchanged collector results, before/after revision
fields and the five timing lines from each worker log. The export selected a
unique worker finishing after the trial result write and before the next
controller event, and checked all three timed samples against that worker.
Full logs and private paths remain restricted. The shared digest across both
comparisons comes from matching outputs across all 12 trial records and four
calibrations. Independent review of the export is still outstanding.
