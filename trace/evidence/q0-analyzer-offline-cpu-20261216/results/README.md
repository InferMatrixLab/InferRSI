# Results — `q0-analyzer-offline-cpu-20261216`

All results in this directory are retained directly from the single executed offline CPU run on `main` `6f96334a015a513cfa0a988d3a782a8b79bd7622` (zero re-runs of the consumed held-out gate):

- `summary.json` — structured metrics, frozen config (`plan.json`), `h0_control` status, dev/heldout summaries, residual miss case, dev-only plateau summary, `#1433`/`#1434` audit, and explicit limitations.
- `trials.jsonl` — complete 10-row trial index covering all 4 `h0_control` repeats, rounds 1–4 (including retained `H0` rounds 1–3), mandatory rerun, and single-use held-out gate.
- `validator_verdict.json` — verbatim output of untouched frozen `validator/verify_q0_report.py` (see `validator/README.md` for its known `res["regions"]` nesting gap, closed read-only by `verify_q0_receipt_binding.py --verify-1433`).
- `dev_stability_and_1433.json` — development-only 189-point plateau scan (never reading `heldout.json`) and full per-case `#1433`/`#1434` audit (`contract_1433_per_case_audit`) retaining exact `min_pairs_calls`, `interval_bounds_calls`, `pairs`, `pairs_needed`, and observed `raw.note` (`At least 6 pairs are needed at this confidence`) for all 28 cases.
- `evolution/` — complete durable receipts emitted by `inferrsi benchmarks analyzer-evolve` (`plan.json`, `state.json`, `report.json`, `frozen_candidate.json`, `holdout_claim.json`, `holdout_result.json`, `selected_policy.json`, `h0_control/repeat-000{1..4}.json`, `rounds/round-000{1..4}/*`).
- `core-integrity.json` — `bundle-sha256` integrity manifest verified offline by `tools/evidence/validate_evidence.py`.
