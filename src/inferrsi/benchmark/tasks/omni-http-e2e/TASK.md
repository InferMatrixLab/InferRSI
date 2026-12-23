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
