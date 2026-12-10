# Synthetic CPU Analyzer paired-Profile fixtures

These fixtures support deterministic CPU contract tests for offline Analyzer
paired stage-hotspot comparison (`inferrsi benchmarks analyzer-compare`,
`src/inferrsi/benchmark/analyzer_comparison.py`, and
`src/inferrsi/apps/workflows/analyzer_comparison.py`).

- `development.json`: 7 synthetic `kineto-summary-v1` paired-Profile cases
  (4 `available` covering a dominant stage, an injected confirmed regression,
  an underpowered uncertain stage, and unequal per-repetition totals; 3
  `unavailable` covering a missing repetition, a frozen binding mismatch, and
  an empty scope projection yielding `status: "absent"`).
- `heldout.json`: 3 disjoint synthetic `kineto-summary-v1` paired-Profile cases
  (2 `available`, 1 `unavailable` with `bindings_sha256: null`).

Every case pins `manifest_sha256`, `bindings_sha256` (when present) and all
retained capture `raw_sha256` digests, with independent injected-cause labels
(`label_source: "synthetic_injected_cause"`). Unavailable cases always declare
`expected_hotspots: []` (no imputation).

These are synthetic CPU software contract fixtures only. They are not real
GPU/NPU campaign captures and establish no optimization task gain or
service-level `PASS`. Real paired-Profile pilot suites belong to a separate
frozen P2 acceptance issue after `#1141` and `#867` conclude.
