# Validator — `q0-analyzer-offline-cpu-20261216`

- `verify_q0_report.py` (frozen SHA-256 `6e05f6f224fee8b196aff64529eb9eac851eb8cf5f21287e43514ffd9ab740f7`) verifies:
  1. Exact SHA-256 match of `plan/suite/development.json`, `plan/suite/heldout.json`, and `plan/space.json` against `plan/freeze_manifest.json`.
  2. Cross-split disjointness via `validate_disjoint_analyzer_suites`.
  3. Equal-budget `h0_control` consistency, mandatory rerun exact agreement, single-use `holdout_claimed`, and hard safety invariants from the retained receipts in `results/evolution/`.
  4. `#1433` / `#1434` exact sign-test reuse (`_interval_bounds` and `min_pairs` call counts) across all 28 cases.
- **Independence clarification:** `verify_q0_report.py` is independent of the `analyzer-evolve` controller loop, not independent of the campaign author (`@fake0fan`). Independent review and goal acceptance are performed by `@Dong1017` (`#1497#issuecomment-7764560680`).

## Offline Receipt Verification (Without Re-Running Held-Out)

1. Check committed bundle layout and SHA-256 integrity manifest:
   ```bash
   python tools/evidence/validate_evidence.py
   ```
2. Replay `verify_q0_report.py` on a scratch copy with deterministically materialized synthetic `plan/suite/cases/`:
   ```bash
   python -c 'import shutil, sys; shutil.copytree("evidence/q0-analyzer-offline-cpu-20261216", sys.argv[1]); shutil.copy2(sys.argv[1] + "/plan/freeze_record.json", sys.argv[1] + "/plan/freeze_manifest.json")' <tmp_dir>
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/plan/build_q0_suite.py <tmp_dir> >/dev/null
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_report.py <tmp_dir>
   ```
   (Notice `plan/freeze_record.json` is byte-identical to the original frozen `plan/freeze_manifest.json` SHA-256 `1854f289...`; it is named `freeze_record.json` in-tree only because `tools/evidence/validate_evidence.py` reserves `*manifest*.json` filenames for flat hash manifests. `build_q0_suite.py` regenerates `plan/suite/cases/**` and verifies byte-identical SHA-256s for `development.json`, `heldout.json`, and `space.json`, while `verify_q0_report.py` inspects the retained `results/evolution/` receipts read-only without ever re-invoking `analyzer-evolve`.)
