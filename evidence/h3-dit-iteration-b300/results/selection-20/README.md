# Three search policies on the same 64 measured candidates

[Scope and protocol](https://github.com/InferMatrixLab/InferRSI/issues/1486) · [Manager at the time of replay](https://github.com/InferMatrixLab/InferRSI/blob/3ccc73f1ad7540694c17ddc8ded97101df4c772f/src/inferrsi/harness/manager/ab.py) · [All 60 decisions](steps.csv) · [Source archive](https://github.com/InferMatrixLab/omni-rsi-bench/blob/2b684874bf3dc792f49e792217a2b5832aebad08/evidence/main-8h/inferrsi/search.json)

Each arm made 20 new GPT-6.3 Astra calls at high reasoning effort. Each choice revealed the corresponding public timing from an earlier B300 run. This is an **offline selection experiment**. No candidate ran on a GPU during this replay, and there was no independent final. All three selected the exact same file, historical round 83. Differences in elapsed time include model service variability.

![Three-arm selection trajectory](trajectory.svg)

| Arm | Selected latency | Speedup | Step found | Steps | Elapsed | Input tokens | Output tokens | API equivalent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6.3 Astra | 110.03 ms | 1.5852× | 20 | 20 | 145.77 s | 320,745 | 1,662 | $2.63 |
| 6.3 Astra + InferRSI | 110.03 ms | 1.5852× | 19 | 20 | 150.41 s | 340,104 | 1,695 | $2.79 |
| 6.3 Astra + InferRSI new pr | 110.03 ms | 1.5852× | 15 | 20 | 144.42 s | 346,748 | 1,657 | $2.84 |

The selected file has SHA-256 `10cf7bd119334c3d9ce2621ca767de3fa9c0a1aa189d9d0367b026bbd83e9c82`. Its candidate medians were 24.927, 81.319, 177.828 and 406.660 ms for 1K, 4K, 8K and 16K packed tokens. The displayed latency is their geometric mean. The normalized score uses each candidate's own paired starter medians, so its maximum may occur at a different step from the lowest raw latency.

The controller took successful records from the same physical device pair (0,1) of the historical knowledge-assisted arm. It filtered timing disclosures from short descriptions, sorted by source digest and offered the first 64 distinct files to all arms. No arm was given unselected timing records. The first arm received descriptions and previous observations. The other two also received the same three frozen knowledge excerpts in rotation. The last received the starter profile and used paired lookahead, so the second decision in each pair saw only the observations available to the first. Material use is self-reported. The replay exercises scheduling and feedback, without timing GPU kernels, cache reuse or code generation.

The new policy reached this source in 102.47 s. The old policy and unassisted model reached it in 143.83 and 145.77 s. All continued to 20 steps. A single search per policy on a fixed pool does not establish a repeatable advantage. **INCONCLUSIVE for a general inference improvement.**

Cost uses [OpenAI standard short-context API rates](https://developers.openai.com/api/docs/pricing) checked on 2026-12-16. Input and output were priced at $8 and $40 per million tokens. No cached inputs or writes were recorded. Output includes reasoning. These are comparison estimates for a ChatGPT login, not account charges. Prior GPU work and prior candidate generation are excluded.

Recompute the scores, selection and cost with the pinned Omni-RSI-Bench checkout.

```bash
python evidence/h3-dit-iteration-b300/validator/selection.py "$OMNI/evidence/main-8h/inferrsi/search.json"
```
