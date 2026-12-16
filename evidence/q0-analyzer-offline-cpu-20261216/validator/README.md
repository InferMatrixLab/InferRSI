# Validator — `q0-analyzer-offline-cpu-20261216`

- `verify_q0_report.py` (frozen SHA-256 `6e05f6f224fee8b196aff64529eb9eac851eb8cf5f21287e43514ffd9ab740f7`, kept byte-identical to its pre-registered `#1497` freeze) verifies:
  1. Exact SHA-256 match of `plan/suite/development.json`, `plan/suite/heldout.json`, and `plan/space.json` against `plan/freeze_manifest.json`.
  2. Cross-split disjointness via `validate_disjoint_analyzer_suites`.
  3. Equal-budget `h0_control` consistency, mandatory rerun exact agreement, report-level `holdout_claimed`, and hard safety invariants from the retained receipts in `results/evolution/`.
  4. `#1433` / `#1434` exact sign-test reuse (`_interval_bounds` and `min_pairs` call counts) across all 28 cases.
- `verify_q0_receipt_binding.py` (supplemental read-only audit added post-freeze without altering `verify_q0_report.py` or re-running the consumed held-out gate) closes the receipt-binding check gap in the frozen validator by verifying directly against the retained archive:
  1. All pre-registered frozen anchors (`plan/suite/development.json`, `plan/suite/heldout.json`, `plan/space.json`, and `validator/verify_q0_report.py`) match `plan/freeze_record.json`.
  2. `results/evolution/plan.json` hashes to a single canonical `plan_digest` (`11b24e22...`) that matches across `state.json`, `frozen_candidate.json`, standalone `holdout_claim.json`, and embedded `holdout_result.json["claim"]`.
  3. Standalone `results/evolution/holdout_claim.json` exists, is valid, and equals `holdout_result.json["claim"]` exactly.
  4. The frozen `candidate_receipt` (with recomputed `config_sha256`) and `h0_receipt` bind identically across `frozen_candidate.json`, `holdout_claim.json`, `holdout_result.json`, round `dev_report.json` / `rerun_report.json`, `report.json`, `state.json`, `selected_policy.json`, and `results/summary.json`, along with suite/space hashes and the held-out gate/summary records.
  5. Any missing receipt or plan/candidate/suite/gate identity mismatch returns `verdict: "INCONCLUSIVE"` (exit code `1`).
- **Independence clarification:** `verify_q0_report.py` and `verify_q0_receipt_binding.py` are independent of the `analyzer-evolve` controller loop, not independent of the campaign author (`@fake0fan`). Independent review and goal acceptance are performed by `@Dong1017` (`#1497#issuecomment-7764560680`).

## Offline Receipt Verification (Without Re-Running Held-Out)

1. Check committed bundle layout and SHA-256 integrity manifest:
   ```bash
   python tools/evidence/validate_evidence.py
   ```
2. Verify read-only cross-receipt identity binding (standalone `holdout_claim.json`, embedded `holdout_result.json["claim"]`, `plan_digest`, `frozen_candidate.json`, round reports, and `results/summary.json`):
   ```bash
   python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_receipt_binding.py evidence/q0-analyzer-offline-cpu-20261216
   ```
3. Replay the untouched frozen `verify_q0_report.py` on a scratch copy with deterministically materialized synthetic `plan/suite/cases/`:
   ```bash
   python -c 'import shutil, sys; shutil.copytree("evidence/q0-analyzer-offline-cpu-20261216", sys.argv[1]); shutil.copy2(sys.argv[1] + "/plan/freeze_record.json", sys.argv[1] + "/plan/freeze_manifest.json")' <tmp_dir>
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/plan/build_q0_suite.py <tmp_dir> >/dev/null
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_report.py <tmp_dir>
   ```
   (Notice `plan/freeze_record.json` is byte-identical to the original frozen `plan/freeze_manifest.json` SHA-256 `1854f289...`; it is named `freeze_record.json` in-tree only because `tools/evidence/validate_evidence.py` reserves `*manifest*.json` filenames for flat hash manifests. `build_q0_suite.py` regenerates `plan/suite/cases/**` and verifies byte-identical SHA-256s for `development.json`, `heldout.json`, and `space.json`, while `verify_q0_report.py` and `verify_q0_receipt_binding.py` inspect the retained `results/evolution/` receipts read-only without ever re-invoking `analyzer-evolve`.)
