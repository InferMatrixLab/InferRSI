# Greedy vLLM target-only vs native MTP

Compare the same target serving a fixed set of prompts with and without native
multi-token prediction. The primary metric is the unweighted mean of per-request
decode TPOT in ms/token (lower is better). The example also records client-observed
output throughput and checks the generated token IDs, in prompt order.

Use a vLLM build that supports the [timing fields](https://github.com/vllm-project/vllm/blob/main/docs/features/per_request_metrics.md)
and [per-request speculative counters](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/acceptance_metrics.md).
Record the engine version, hardware, TP, target revision, and draft settings with
your experiment. Use the same devices for both arms, one server at a time.
Choose a target checkpoint with its native MTP weights (for example, Qwen3-Next).
Run the following commands from this directory.

1. In the serving shell, set MODEL to a pinned local snapshot containing both weights and tokenizer. In the client shell set REV to its immutable revision. If the tokenizer is separately pinned, supply its own revision below. These identifiers are caller declarations; the client cannot attest the server configuration. Start the reference:

   ```sh
   vllm serve "$MODEL" --served-model-name target --enable-per-request-metrics \
     --no-enable-prefix-caching
   ```

2. After readiness, run in the client shell:

   ```sh
   python trial.py measure --model target --model-revision "$REV" --tokenizer-revision "$REV" --output baseline.json
   ```

3. Stop the reference server. Start the candidate on the same port:

   ```sh
   vllm serve "$MODEL" --served-model-name target --enable-per-request-metrics \
     --no-enable-prefix-caching --per-request-spec-decode-metrics summary \
     --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
   ```

4. Measure and check parity:

   ```sh
   python trial.py measure --model target --model-revision "$REV" --tokenizer-revision "$REV" --output mtp.json
   python trial.py check baseline.json mtp.json
   ```

Each run excludes one warmup request and uses identical greedy, length-capped
completions. Use the same `--prompts`, `--concurrency` and `--max-tokens` in both
arms. The small bundled workload is for a smoke test. For performance work, use a
representative prompt set, alternate arm order and repeat measurements. The check
exits nonzero on protocol or output mismatch and reports the first differing
request/token (zero-based). Both raw trial files remain available. A prompt ID, token ID, finish reason or stop reason mismatch precludes a speedup claim.

| Output field | Definition |
| --- | --- |
| `metrics.mean_tpot_ms` | Mean across requests with at least two tokens of (last minus first token time) / (generated tokens − 1). For 0/1 token the request TPOT is null; if none qualify the mean is null. |
| `metrics.tpot_valid_requests` | Number of requests contributing to the mean, out of `metrics.measured_requests`. |
| `metrics.output_tokens_per_second` | All measured output tokens divided by client wall time for those requests, including prefill. |
| `speculative_decoding.draft_acceptance_rate` | Total accepted draft tokens divided by total proposed draft tokens. |
| `speculative_decoding.mean_acceptance_length` | One plus total accepted draft tokens divided by total verification steps. |

Missing speculative telemetry or a missing raw counter on any request makes the aggregate `null`. A reported
zero denominator gives a `null` ratio; measured raw zeros are retained. Inspect
the candidate's counts to confirm that drafting actually occurred. Per-request
timing and generated token IDs are required on both arms.

For an [InferRSI external trial](../../docs/quickstart.md), pass the result path
to `measure --output` and select `--metric-key metrics.mean_tpot_ms --metric-unit ms/token
--direction minimize`. Keep a copy of each arm's result for the validation command
`python trial.py check baseline.json mtp.json`.
