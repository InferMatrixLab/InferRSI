# MiniMax-H3 Ref2VA historical Ascend 950PR record

This bundle is the compact, reviewable projection for the historical experiment
record tracked in Issue #520. It preserves searchable configuration, trial,
summary, and recomputation data while the privacy-reviewed raw material remains
in a versioned external archive.

The record covers MiniMax-H3 Ref2VA experiments collected between 2026-10-20
and 2026-11-18 on Atlas 150 / Ascend 950PR systems. The retained observations
include dense step sweeps, Cache-DiT, RainFusion, quantization, communication
probes, failures, retries, and partial VBench results.

## Verdict and interpretation

The overall performance and quality verdict is `INCONCLUSIVE`.

- Historical `PASS` strings are retained only as source observations; they are
  not current InferRSI acceptance decisions.
- The 4.2242x 50-step engine-stack observation and the 7.3747x 10-step plus
  Cache-DiT observation are separate comparisons and are not cumulative.
- The 7.3747x value is a diffusion-stage ratio. The retained end-to-end
  request ratios are different and are not represented by that value.
- Some VBench dimensions had one prompt per seed, source/runtime identities are
  incomplete, no validator was frozen before search, and the original
  containers are unavailable.
- The 448 index rows are source-derived observations, not 448 independent
  trials.
- `status` and `source_status` preserve historical source labels. They are not
  execution outcomes. When `metrics.rc` is present, it is authoritative for
  process success (`0`) or failure (nonzero); seven retained rows have nonzero
  return codes.
- Source digest equality also does not imply independent observations: 18
  repeated-digest groups cover 67 rows. The bundle retains those rows because
  distinct historical names can point to the same retained source bytes.

## Retained core

- `plan/effective.json` records the bounded historical scope and environment.
- `results/trials.jsonl` indexes all 448 structured observations, including
  failed and inconclusive records.
- `results/summary.json` preserves recorded ratios and limitations.
- `results/external_optimization_record.json` exposes the compact external
  record without promoting it into gain ranking.
- `validator/recompute.py` derives the three Cache-DiT diffusion-stage ratios
  from the retained `timings` observation, checks their mean and range against
  both result files, and checks the recorded 50-step division and index
  accounting. It does not rerun the model, VBench, or establish acceptance.
- `results/artifacts.json` is the authority for the external archive.
- `results/redactions.json` records the public projection's privacy boundaries;
  it does not prove the unavailable external archive was independently fetched.

## Archive verification

Offline metadata and repository inventory checks do not download the archive:

```bash
python tools/verify_evidence_archive.py evidence/h3-ref2va-ascend-history-20261118/results/artifacts.json
python tools/validate_evidence.py
```

Explicit archive verification authenticates the compressed bytes and bounded
members. This historical bundle deliberately does not declare the generic v2
replay contract: the 448-row index is a source-observation index, not the
generic replay projection, and the retained repository does not contain the
raw archive records needed to enumerate that projection independently.

```bash
python tools/verify_evidence_archive.py \
  evidence/h3-ref2va-ascend-history-20261118/results/artifacts.json \
  --download

python evidence/h3-ref2va-ascend-history-20261118/validator/recompute.py
```

The `v2` tarball is recorded as a recompression of the same collected
2,684-file tree described by the `v1` record. The repository retains both
compressed-byte identities in `results/artifacts.json`; equal file counts and
expanded-byte totals do not independently prove tree identity. Publication,
download, and verification of the `v2` bytes remain pending.

The public archive excludes media, model/cache payloads, the complete VBench
workspace, and unavailable live container state. Hash verification establishes
which redacted bytes were retained; it does not establish historical execution
correctness, model-quality equivalence, or a campaign `PASS`.
