# Plan — `q0-analyzer-offline-cpu-20261216`

Frozen inputs pre-registered in [#1497](https://github.com/InferMatrixLab/InferRSI/issues/1497) before search:

- `freeze_record.json` — verbatim frozen master freeze manifest pre-registered in `#1497` (SHA-256 `1854f2898fbd26a932bb8a18f9b8f3f29f515ff3b4edc447d6dbf77a50416f3f`; stored as `freeze_record.json` in-tree because `tools/evidence/validate_evidence.py` reserves `*manifest*.json` filenames for flat `bundle-sha256` / `archive-sha256` maps; byte-identical to the original `plan/freeze_manifest.json`).
- `space.json` — frozen `AnalysisSpace` (`ANALYSIS_VERSION = 1`, canonical digest `3c6a0e268c86cf28674f8657a7d6870dcafadd5890c480fe9ea108fe17e8273e`).
- `suite/development.json` — 16 cases (12 `available` across regimes D1–D3, 4 `unavailable` in D4), `top_k = 1`, `label_source = synthetic_injected_cause`, `label_author = fake0fan`.
- `suite/heldout.json` — 12 disjoint cross-modality cases (9 `available` across regimes H1–H3, 3 `unavailable` in H4), `top_k = 1`, `label_source = synthetic_injected_cause`, `label_author = fake0fan`.
- `build_q0_suite.py` — deterministic CPU materializer that regenerates the 28 synthetic `kineto-summary-v1` case directories under `plan/suite/cases/` (742 small raw/receipt files omitted from Git per `docs/guides/evidence-archiving.md`) with byte-identical `development.json`, `heldout.json`, and `space.json` SHA-256 digests.

## Exact Controller Configuration (from `results/evolution/plan.json`)

```json
{
  "schema_version": 1,
  "max_rounds": 16,
  "total_budget_units": 20.0,
  "call_reservation_units": 1.0,
  "context_bytes": 65536,
  "development_split": "development",
  "heldout_split": "heldout",
  "require_zero_regressions": true,
  "tolerance": 0.0,
  "h0_control_repeats": 3
}
```

## Exact Executed CLI Command (on `main` `6f96334a015a513cfa0a988d3a782a8b79bd7622`)

`require_zero_regressions = true` is the default when `--allow-case-regressions` is omitted. Do **not** re-run `--evaluate-holdout` on the consumed held-out suite; this command is recorded for provenance only:

```bash
PYTHONPATH=src python -m inferrsi benchmarks analyzer-evolve \
  --dev-suite <work_dir>/plan/suite/development.json \
  --heldout-suite <work_dir>/plan/suite/heldout.json \
  --space-file <work_dir>/plan/space.json \
  --baseline default \
  --mode deterministic \
  --max-rounds 16 \
  --budget-units 20.0 \
  --call-reservation-units 1.0 \
  --evolver-context-bytes 65536 \
  --h0-control-repeats 3 \
  --tolerance 0.0 \
  --evaluate-holdout \
  --output <work_dir>/results/evolution
```
