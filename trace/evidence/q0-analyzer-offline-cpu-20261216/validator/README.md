# Validator — `q0-analyzer-offline-cpu-20261216`

- `verify_q0_report.py` (frozen SHA-256 `6e05f6f224fee8b196aff64529eb9eac851eb8cf5f21287e43514ffd9ab740f7`, kept byte-identical to its pre-registered `#1497` freeze) verifies:
  1. Exact SHA-256 match of `plan/suite/development.json`, `plan/suite/heldout.json`, and `plan/space.json` against `plan/freeze_manifest.json`.
  2. Cross-split disjointness via `validate_disjoint_analyzer_suites`.
  3. Report-level `h0_control` consistency, mandatory rerun exact agreement, report-level `holdout_claimed`, and hard safety invariants from `results/evolution/`.
  4. *Known frozen-script check gaps (closed read-only by `verify_q0_receipt_binding.py` below without altering frozen bytes):* (a) reads `report["holdout_claimed"]` without opening `holdout_claim.json` or binding `plan_digest` / `candidate_receipt` across receipts; (b) checks `repeats_completed >= 3` rather than both the code floor `max(1, evaluated_dev_rounds)` and effective floor `max(3, evaluated_dev_rounds)`; (c) reads `res.get("regions")` / `region.get("note")` instead of `res["evidence"]["regions"]` / `region["raw"]["note"]`, leaving `distinct_insufficient_pairs_notes` empty in `results/validator_verdict.json`, and omits per-case `_interval_bounds` / `min_pairs` call counts.
- `verify_q0_receipt_binding.py` (supplemental read-only audit added post-freeze without altering `verify_q0_report.py` or re-running the consumed held-out gate) closes all three gaps:
  1. **Default mode (pure stdlib, runs directly in-tree):** verifies all 5 frozen anchors (`plan/freeze_record.json` ↔ `development.json`, `heldout.json`, `space.json`, canonical space digest, and frozen `verify_q0_report.py`); recomputes canonical `plan_digest` (`11b24e22...`) across `state.json`, `frozen_candidate.json`, standalone `holdout_claim.json`, and embedded `holdout_result.json["claim"]`; checks exact equality `holdout_result.json["claim"] == holdout_claim.json`; recomputes `config_sha256` and binds `candidate_receipt`, `h0_receipt`, suite/space hashes, gate decision, `selected_rule` (including `holdout_result.json["selected_rule"]`), and `results/summary.json`; enforces both `h0_control` floors (`code_gate_floor = max(1, evaluated_dev_rounds)` and `effective_floor = max(frozen_h0_repeats, evaluated_dev_rounds)`); validates every nested JSON object type and numeric timestamp range before conversion and returns structured `verdict: "INCONCLUSIVE"` (exit `1`) on any missing receipt, malformed structure, or identity mismatch.
  2. **`--self-test` mode (pure stdlib, read-only via temp dir):** executes 12 negative regressions (missing `holdout_claim.json`, `plan_digest` mismatch, standalone vs embedded claim drift, malformed non-object `metadata` / `claim`, overflowing `claimed_at = 10**400`, `holdout_result.json["selected_rule"]` swapped to H0 under `accept_h1`, tampered `frozen_candidate.json`, `h0_control` under-floor, `summary.json` mismatch, and frozen validator tamper) confirming every case returns `INCONCLUSIVE`.
  3. **`--verify-1433` mode (on a scratch copy with `plan/build_q0_suite.py` materialized):** runs `compare_manifest` read-only with the retained `selected_policy.json`, asserts `min_pairs_calls == 1` on all 21 available cases (12 dev + 9 heldout), `interval_bounds_calls == 1` on all 19 sufficient-pair cases and `0` on the 2 insufficient-pair cases, and reads `res["evidence"]["regions"][r]["raw"]["note"]` to confirm non-empty byte-identical `At least 6 pairs are needed at this confidence` on both splits (per-case counts retained in `results/dev_stability_and_1433.json`).
- **Independence clarification:** `verify_q0_report.py` and `verify_q0_receipt_binding.py` are independent of the `analyzer-evolve` controller loop, not independent of the campaign author (`@fake0fan`). Independent review belongs to the PR review lane by an account other than `@fake0fan`.

## Offline Receipt Verification (Without Re-Running Held-Out)

1. Check committed bundle layout and SHA-256 integrity manifest directly in-tree:
   ```bash
   python tools/evidence/validate_evidence.py
   ```
2. Verify cross-receipt identity binding, H0 floors, and all 12 negative regressions directly in-tree (stdlib only):
   ```bash
   python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_receipt_binding.py evidence/q0-analyzer-offline-cpu-20261216
   python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_receipt_binding.py --self-test evidence/q0-analyzer-offline-cpu-20261216
   ```
3. Materialize synthetic `plan/suite/cases/` on a scratch copy and run both `--verify-1433` and the untouched frozen `verify_q0_report.py`:
   ```bash
   python -c 'import shutil, sys; shutil.copytree("evidence/q0-analyzer-offline-cpu-20261216", sys.argv[1]); shutil.copy2(sys.argv[1] + "/plan/freeze_record.json", sys.argv[1] + "/plan/freeze_manifest.json")' <tmp_dir>
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/plan/build_q0_suite.py <tmp_dir> >/dev/null
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_receipt_binding.py --verify-1433 <tmp_dir>
   PYTHONPATH=src python evidence/q0-analyzer-offline-cpu-20261216/validator/verify_q0_report.py <tmp_dir>
   ```
   (Notice `plan/freeze_record.json` is byte-identical to the original frozen `plan/freeze_manifest.json` SHA-256 `1854f289...`; it is named `freeze_record.json` in-tree only because `tools/evidence/validate_evidence.py` reserves `*manifest*.json` filenames for flat hash manifests. `build_q0_suite.py` regenerates `plan/suite/cases/**` and verifies byte-identical SHA-256s for `development.json`, `heldout.json`, and `space.json`, while `verify_q0_receipt_binding.py` and `verify_q0_report.py` inspect retained artifacts read-only without ever re-invoking `analyzer-evolve`.)
