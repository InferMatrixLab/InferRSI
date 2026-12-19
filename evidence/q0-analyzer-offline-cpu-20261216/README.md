# q0-analyzer-offline-cpu-20261216

Offline CPU paired-Profile Analyzer (`AnalysisPolicy` v1) evolution and comparison
evidence bundle for Harness² P2 / Q0 closeout.

- **Acceptance issue & status:** [#1497](https://github.com/InferMatrixLab/InferRSI/issues/1497) (`status:proposed`, awaiting maintainer assignment and offline-CPU acceptance record) · implementer/report owner: `@fake0fan` · independent verification belongs to the PR review lane by an account other than `@fake0fan`
- **Governing issues:** [#1191](https://github.com/InferMatrixLab/InferRSI/issues/1191), [#1456](https://github.com/InferMatrixLab/InferRSI/issues/1456) (row 3), [#1472](https://github.com/InferMatrixLab/InferRSI/issues/1472) (Stage Q0), [#460](https://github.com/InferMatrixLab/InferRSI/issues/460)
- **Pinned InferRSI `main` revision (post-#1341 merge):** `6f96334a015a513cfa0a988d3a782a8b79bd7622`
- **SIAS plane:** `harness` only (`AnalysisPolicy` v1 four scalar parameters; `DEFAULT_ANALYSIS_POLICY` unchanged)
- **Conclusion & scope boundary:** **`PASS`** strictly for **`offline_cpu_paired_profile_only`** (`is_formal_l4_pass: false`, `formal_evidence: false`). Establishes **no** optimization task speedup, **no** L3/L4 service claim, and **no** change to repository default weights.
- **Frozen inputs & generator:** [plan/](plan/)
- **Candidate policy / patch scope:** [patch/](patch/)
- **Retained controller receipts, summary & trial index:** [results/summary.json](results/summary.json) · [results/trials.jsonl](results/trials.jsonl) · [results/core-integrity.json](results/core-integrity.json)
- **Frozen validator & verification commands:** [validator/](validator/)

## Headline Metrics (`top_k = 1`, `deterministic` coordinate control)

| Split | Cases (`avail` / `unavail`) | `H0` (`default`) | Evolved `H1` (`det-r4-paired_confirmed_regression-0.5`) | Delta | Regressions | Safety Invariants |
| --- | --- | --- | --- | --- | --- | --- |
| `development` | `16` (`12` / `4`) | `7 / 12` (`58.33%`) | `12 / 12` (`100.00%`) | `+5` (`+41.67 pp`) | `0` | `unavailable_preservation_rate = 1.0`, `exact_replay_consistent = true` |
| `heldout` (single-use) | `12` (`9` / `3`) | `5 / 9` (`55.56%`) | `8 / 9` (`88.89%`) | `+3` (`+33.33 pp`) | `0` | `unavailable_preservation_rate = 1.0`, `exact_replay_consistent = true`, `accept_h1` |

- **Equal-budget `h0_control`:** `4 / 4` consistent repeats (satisfies both code gate floor `max(1, evaluated_dev_rounds=4)` and effective floor `max(frozen_config=3, evaluated_dev_rounds=4)`).
- **Mandatory rerun:** exact agreement with Round 4 development comparison.
- **Residual miss (`1` case on `heldout`) & stopping-rule limitation:** `hold-h2-03-fp32-norm-cast-regression-tight` missed rank #1 by `-0.0092` (`0.4669` vs `0.4761`, classified `unchanged`, not a regression) because deterministic search explores single-coordinate steps from `H0` and freezes the first advancing candidate (`paired_confirmed_regression = 0.5`).
- **`#1433` / `#1434` exact sign-test reuse:** verified on all 28 cases via `validator/verify_q0_receipt_binding.py --verify-1433` (per-case counts retained in `results/dev_stability_and_1433.json`): `min_pairs` called once on each of the 21 available cases (`12` dev + `9` heldout), `_interval_bounds` called once on each of the 19 sufficient-pair cases (`11` dev + `8` heldout) and `0` times on the 2 insufficient-pair cases, and byte-identical `raw.note = 'At least 6 pairs are needed at this confidence'` observed on both splits (`dev-d3-03-uncertain-underpowered-stage`, `hold-h3-03-noisy-uncertain-vs-dominant`).

## Key Limitations & I4 Consumption Record

1. **Synthetic author-injected labels (`label_source = synthetic_injected_cause`, `label_author = fake0fan`):** This bundle validates the merged P2 software contract (`#1256`, `#1341`, `#1342`) and deterministic ranking behavior on synthetic multi-regime CPU profiles. Author-injected synthetic labels do not discharge `#1191`'s independent real-device pilot label requirement or validate live GPU `CPU+CUDA` Kineto capture.
2. **Held-out already consumed (no re-run):** `results/evolution/holdout_claim.json` and `results/evolution/holdout_result.json` record single-use consumption of `plan/suite/heldout.json` (`af0942f695bd5cadaca0bd84a1f168dbcd89f4fac7c348a731039cb453d30a88`). Runtime locking via `holdout_claim.json` is enforced per run root; across runs, this record serves as the campaign-level consumption record under Invariant I4 (barring all held-out `manifest_sha256` and `raw_sha256` digests from future Evolver search or Q3 experience ingestion by policy). Verification inspects the retained receipts read-only and never re-runs the consumed held-out gate.
