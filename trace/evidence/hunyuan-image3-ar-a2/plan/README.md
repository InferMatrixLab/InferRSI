# Frozen scope and replay inputs

The two [run IDs](runs.json) pin the baseline, candidate and InferRSI revisions
separately. The original plan's `c0526319` → `08ffb60c` refers to R1 only.
Use `tencent/HunyuanImage-3.0-Instruct` at
`2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`. See the [base deployment](ar-tp4.yaml),
[fixed admission](fixed_admission.py) and [measurement code and prompts](stage_fixed_admission.py).
These three files match the retained collector inputs byte for byte. For R19,
the candidate injects FULL decode graph capture for 1, 2, 4 and 8 rows with
kernel fusions off. Larger prefill stays eager. Each reference uses eager decode.

Each comparison starts with two independent A/A calibrations. Measure three
fresh process pairs in A/B, B/A, A/B order. Each process runs two warmups,
three timed batches and a separate held-out request. Require all of the following.

1. Both clean source snapshots per trial match the arm's pinned revision.
2. All five batches of eight prompts and the one held-out sequence reproduce
   both A/A controls exactly. Each sequence has 32 integer token IDs. Derive
   the digest from observed arrays and reject a conflicting declared digest.
3. Divide observed generated token counts by logged wall time for each timed
   batch. Take the median per trial and then the median per arm. Each matched
   pair improves. The percentage change in medians exceeds both 1% and the
   baseline range divided by its median, expressed as a percentage. Both
   original R19 run protocols additionally require at least 2% improvement.
   The replay enforces both rules with no threshold or revision overrides.

The original worker logged durations to four decimal places. Recomputed rates
use those durations directly. Each full-precision reported sample must imply
the same logged duration at that precision. The reported and recomputed values
are kept separately in [the summary](../results/summary.json). No trial was
rerun to prepare this export.
