# ReaDy — paper facts and proposed uses

Source: [arXiv 2610.20503v2](https://arxiv.org/abs/2610.20503v2), CC BY 4.0. Readset and digests: [READSET.md](../READSET.md). **F** marks a fact stated by the paper; **P** marks a proposed use of that fact. Every inference number is author-reported for one NVIDIA B200 with Qwen3.8-27B at concurrency 1 and temperature 0. Training used four GPUs, and the operator latencies are a separate microbenchmark; nothing was run.

## Setup (F)

- The target is Qwen3.8-27B, a 64-layer hybrid model whose pattern repeats three Gated DeltaNet layers and one gated full-attention layer, giving 48 recurrent layers with 128 x 128 per-head states and 16 full-attention layers. Under zero-based indexing, source layers 30 and 62 are both recurrent layers. (§D.3)
- The drafting backbone and prediction head start from the pretrained DSpark checkpoint `RadixArk/Qwen3.8-27B-DSpark`: five full-attention draft layers, hidden width 5,120, 32 query heads, eight KV heads, auxiliary target features from layers 5, 19, 33, 47 and 61, and a rank-256 Markov head. The rank-8 setting belongs to the state reader, not to the drafter. (§4.1, §D.3)
- Two-stage adaptation on Open-PerfectBlend: stage 1 trains only the state reader on 20,000 samples with the drafter frozen (peak learning rate 1e-4); stage 2 trains the reader and the drafter's LoRA parameters jointly on 50,000 samples (peak learning rate 5e-5). The target stays frozen. The loss is cross-entropy plus 0.1 times the L1 distance between draft and target distributions, with no confidence loss; draft position j carries weight exp(-j/4) for j = 0..6; sequence losses are normalized per sequence and averaged over four training GPUs. (§4.1, Appendix B, Table 8)
- The published DSpark objective combines cross-entropy, probability-distribution L1 and confidence losses weighted 0.1, 0.9 and 1.0 in that order, and its offline experiments use non-thinking mode. ReaDy's objective differs and its adaptation targets thinking-mode generation. (§4.1, Appendix B)
- Inference: SGLang, BF16 without quantization, concurrency 1, greedy decoding, thinking enabled, 1,024 output tokens, a 16,384-token context, natural EOS and a draft block of seven. The reader reads target layers 30 and 62 at rank 8 and injects one residual after attention in the final draft layer (draft layer 4). (§4.1)
- Metrics: server-side decoding throughput in tokens per second, excluding prefill; acceptance length is the total output tokens divided by verification rounds, including target-supplied tokens. Benchmarks: GSM8K, MATH-500, sanitized MBPP, HumanEval, LiveCodeBench, the first turn of MT-Bench and a fixed Alpaca subset. (§4.1)

## Main result (F)

Table 1, mean over the seven benchmarks:

| Method | TPS | Speedup over AR | Acceptance length |
| --- | --- | --- | --- |
| Autoregressive | 95.86 | 1.00 | — |
| DSpark | 280.42 | 2.93 | 4.17 |
| ReaDy | 302.78 | 3.16 | 4.53 |

ReaDy's throughput gain over DSpark is 7.97% on average and positive on every benchmark, from 6.43% to 9.83%; the acceptance-length gain is 8.50%. (§4.2, Table 1)

## Fine-tuning versus state access (F)

Table 2:

| Method | TPS | Acceptance length | Throughput vs DSpark |
| --- | --- | --- | --- |
| DSpark | 280.42 | 4.1739 | 0.00% |
| DSpark + fine-tuning without state access | 286.50 | 4.2732 | +2.17% |
| ReaDy | 302.78 | 4.5285 | +7.97% |

Against the no-state fine-tuned control, ReaDy gains 5.68% throughput and 5.97% acceptance length. The paper states that the 7.97% gain over pretrained DSpark "reflects both continued adaptation and state access". (§4.4)

## Ablations (F)

- **Reader rank** (Table 3). Ranks 8, 16, 32 and full rank 128 give acceptance lengths 4.5285, 4.5298, 4.5323 and 4.5404, with throughput gains over DSpark of 7.97%, 7.82%, 7.77% and 7.81%.
- **State source layers** (Table 4). Layer 2 alone gives +2.03% throughput, layer 30 alone +2.41%, layer 62 alone +7.06%, layers 30 and 62 +7.97%, and layers 2, 30 and 62 +6.22%.
- **Injection layers** (Table 5). Draft layer 4 only gives 302.78 tokens/s, layers 0, 2 and 4 give 299.93, and all five layers give 297.35; acceptance lengths are 4.5285, 4.5288 and 4.5284.
- **Injection position** (Table 6). Pre-attention gives 301.94 tokens/s and acceptance length 4.4993; post-attention gives 302.78 and 4.5285.
- **Operator latency** (§3.2, Figure 4). State gather falls from 16.388 to 4.622 microseconds (71.8%) and the state reader from 65.519 to 47.094 microseconds (28.1%). These are operator-level measurements, not end-to-end decoding.
- **Draft-prefix survival** at the seventh position (§4.3, Figure 5). GSM8K rises from 45.98% to 58.17%, HumanEval from 25.89% to 31.19% and MT-Bench from 12.59% to 16.11%. The curves are cumulative prefix survival, not acceptance conditional on earlier positions; terminal rounds are censored (Appendix E).

## Analysis (F)

- **Readout decomposition** (Equation 1, Proposition 1). For a fixed state and known queries, a new query's readout splits into a term determined by the exposed readouts and a term along directions outside the query span; two states can agree on every exposed readout and differ on the new one. If the query matrix has full row rank, no such ambiguity remains. The paper states that this concerns state-query readouts and does not establish that the drafter's complete multilayer features lose information relevant to drafting. (§2, Appendix A.1)
- **Committed state** (Equation 2, Proposition 2). The state j steps ahead equals the committed state times the accumulated transitions plus later writes, so the committed-prefix contribution to a future readout is a new query on the committed state, while the contribution of later writes cannot be recovered from it. The effective query depends on the continuation and is not available to the drafter. (§2, Appendix A.2)

## Boundaries stated by the paper (F)

- The throughput gain (7.97%) is smaller than the acceptance-length gain (8.50%), which the paper attributes to reader overhead. (§4.2)
- The footprint comparison (M d_v d_k state elements against M t (d_k + d_v) KV elements) concerns the context source only; actual memory traffic depends on execution and reuse. Low rank reduces the read cost without removing the full-state access needed for preparation. (§3.2)
- Rejected proposals are discarded, and later rounds read only states associated with committed tokens. (§3.1)
- Future work: training the complete drafter from scratch, and learning to allocate state access and readout capacity across draft positions. (§6)

## Proposed uses (P)

- **Attribute the gain to the right comparison.** Quote 5.68% throughput and 5.97% acceptance length against the no-state fine-tuned control as the state-access part, and 7.97% and 8.50% against pretrained DSpark as the combined adaptation plus state access. A comparison with a public checkpoint and no matched fine-tuned control measures the recipe, not the reader.
- **Budget the reader, not only the acceptance.** Relative to the selected default (rank 8, source layers 30 and 62, one injection in draft layer 4), every ablation that adds reader work lowers throughput. Higher rank gives a small acceptance increase here (4.5285 to 4.5404), while the throughput gain over DSpark falls from 7.97% to 7.82%, 7.77% and 7.81% for ranks 16, 32 and 128, which is not a monotonic sequence. Extra injection layers change acceptance negligibly (4.5285, 4.5288 and 4.5284). A third state source layer lowers both acceptance (4.5285 to 4.4614) and throughput (302.78 to 297.86 tokens/s). Neither metric is monotonic in reader capacity: adding layer 30 to layer 62 raises both. Measure the acceptance and the cost of each added read instead of assuming that more reader capacity helps.
- **Choose source layers by measurement.** Layer 62 alone supplies most of the acceptance gain; an early layer adds little, and adding it to layers 30 and 62 lowers both metrics. Do not assume that more state sources are better.
- **Keep the fixed-size argument separate from the cost argument.** A state whose size does not grow with the prefix still costs gather and preparation work per proposal; measure both before claiming an I/O advantage over token-wise KV access.
- **Transfer needs a local run.** All results are for one target model, one GPU, concurrency 1 and greedy decoding. Treat any other model, hardware, batch size or sampling setting as unmeasured.
