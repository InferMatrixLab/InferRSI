# Omni HTTP E2E

Run an upstream vLLM-Omni HTTP benchmark against a Harness source snapshot.
The caller supplies a frozen protocol with `omni-bench.json` and the upstream
runner, plus the cached model directory in `INFERRSI_E2E_MODEL_SNAPSHOT`.
The source snapshot supplies the vLLM-Omni implementation. The upstream pytest
runner supplies the request workload and raw metrics.

```bash
inferrsi benchmarks run omni-http-e2e --help
```

`measure-snapshot` emits metrics and the configured per-scenario comparison.
`observe-snapshot` emits the benchmark metrics for one snapshot. Use it when
a caller owns the baseline comparison and independent repetitions.
`validate-snapshot` runs after sampling each side of a sequential project.
It reads that attempt's measurement receipts for the frozen number of
repetitions and verifies request completion for every case. Seed-TTS also
requires full WER and speaker similarity coverage and compares both scores
with the committed baseline. Image accuracy runs separately at final retest.
Missing evidence prevents acceptance. With a frozen
`diagnostic-profiling.json`, `profile-snapshot` runs a separate diagnostic
replay and emits an operator summary. See the
[project session integration](../../../../../tests/e2e/task/README.md) for
the Qwen-Image CI configuration.

## Iterative sessions

Prepare a clean `vllm_omni/` source snapshot, an immutable local model and the
frozen upstream runner described above. Use absolute paths. The protocol
directory contains `omni-bench.json` with `dataset_id`, `upstream_cases`,
`repetitions`, metric directions in `metrics` and a `performance_gate`. Retain
the matching `upstream-omni/` tree produced by the existing `freeze_runner`.
The configured allocation must cover every stage of every selected case.

```bash
inferrsi session start benchmark omni-http-e2e \
  --session <session-dir> --condition current-agent-with-rsi \
  --rounds <N> --max-minutes <M> --evaluation-timeout-seconds <T> \
  --evaluation-args '--snapshot <snapshot-dir> --protocol <protocol-dir> --model <model-dir> --timeout-seconds <observation-timeout>'
```

Keep the original `work/candidate.py` for a reference observation. Submit
edits as a single Python string literal, `repr(patch_text)`, containing the
cumulative Git diff from the original source. Edit existing Python files
under `vllm_omni/` only. The task checks protocol and source content digests.
It also checks resolved file identities, sizes and timestamps for cached
model files. These metadata checks require an immutable snapshot and do not
substitute for a separately verified checkpoint digest.

Each repetition runs the upstream observer separately on the reference and
candidate. The host replays the raw reports, exact workload, service source
receipts and pytest outcomes. It compares each candidate sample to the
per-metric median reference. The score is the median of the original
per-sample gate scores. All samples must meet their targets for a positive
gate verdict. Seed-TTS requires full audio coverage without regression.
Image acceptance still requires the separate image accuracy test. Retain
the original per-case records for that follow-up and keep raw logs private.
