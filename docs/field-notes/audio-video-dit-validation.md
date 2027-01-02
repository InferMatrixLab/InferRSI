# Author-reported DiT timing curve and grouped optimization points

> **Status: proposed, pending maintainer scope decision.** These figures come from one private audio-video diffusion experiment. The model alias, weight revision, prompts, inputs, raw logs, traces, and private paths are intentionally omitted. The results are not independently reproducible from this repository.

## Scope and timing boundary

- BF16 on Ascend 910B2C; case 0; 50 actual denoising steps; both CFG branches included.
- The timer covers the DiT loop only. It excludes conditioning, VAE encoding, video/audio decoding, and HTTP or end-to-end time.
- Baseline and candidate arms used the same physical cards; table values are means across two cards.
- Retained records do not include session IDs or timestamps sufficient to establish whether each pair's arms were timed in the same session. The table therefore reports arm means only; it does not claim per-checkpoint paired percentage gains or a smooth cumulative speedup curve.

## Author-reported timing curve

| Checkpoint | Baseline mean (s/step) | Candidate mean (s/step) | Timed runs per arm per card | Observed baseline / candidate range (s/step) | Candidate revision |
| --- | ---: | ---: | --- | --- | --- |
| Round 130 | 1.2718 | 1.2227 | Not retained | Not retained | 1482ea82e236 |
| Round 155 | 1.2271 | 1.1906 | 3 | Not retained | a84ff77ec78e |
| Round 250 | 1.1972 | 1.1307 | Not retained | Not retained | 303f7904582d |
| Round 275 | 1.1460 | 1.1045 | Not retained | Not retained | 01f6c24cef96 |
| Round 282 | 1.1101 | 1.0822 | Not retained | Not retained | 46bc6d714278 |
| Round 354 | 1.0851 | 1.0493 | 3 | 1.0804–1.0904 / 1.0471–1.0520 | de5366720c0e |
| Round 496 | 1.0558 | 1.0260 | 3 | 1.0526–1.0582 / 1.0235–1.0284 | 2b1a6e0e2b78 |
| Round 544 | 1.0368 | 0.9933 | 3 after one warmup | 1.0320–1.0418 / 0.9903–0.9967 | c093fcb2a937 |

For rounds 354, 496, and 544, each range is the min–max across six timed values (three runs on each of two cards) for that arm. Round 155 has three timed runs per arm per card, but individual samples were not retained. Repeat counts and run-level samples are unavailable for rounds 130, 250, 275, and 282; no spread or gain is inferred for those rows.

Two same-revision cross-round remeasurements are available: round 354's candidate measured 1.0493 s/step and remeasured as round 496's baseline at 1.0558 (+0.0065 s/step, +0.62%); round 496's candidate measured 1.0260 and remeasured as round 544's baseline at 1.0368 (+0.0108 s/step, +1.05%). Both are descriptive cross-round variation only. They do not establish its cause or substitute for same-session paired evidence.

Full source revision pins (baseline → candidate):

- Round 130: f2aef48057eb568ea90202c936e008e01a22fc6b → 1482ea82e236ff888250da45a57703bcdff888c2
- Round 155: 1482ea82e236ff888250da45a57703bcdff888c2 → a84ff77ec78e105238f145fa190c74d8d4362428
- Round 250: a84ff77ec78e105238f145fa190c74d8d4362428 → 303f7904582dfbbaf6b96d339b48b0a12b28e611
- Round 275: 303f7904582dfbbaf6b96d339b48b0a12b28e611 → 01f6c24cef96f2831fe7b1b30f162292d3c60d73
- Round 282: 01f6c24cef96f2831fe7b1b30f162292d3c60d73 → 46bc6d714278da110ab46fb38da868bb275d4356
- Round 354: 46bc6d714278da110ab46fb38da868bb275d4356 → de5366720c0e0031d9a4715427f282783e9fe6ee
- Round 496: de5366720c0e0031d9a4715427f282783e9fe6ee → 2b1a6e0e2b788d416e5a05fcddb6201dfc836574
- Round 544: 2b1a6e0e2b788d416e5a05fcddb6201dfc836574 → c093fcb2a93771d5a0f4e9ec1c4eb565651ed3da

## Grouped optimization points

These are combined checkpoint changes; the campaign did not isolate individual operator effects.

- **Conditioning and residual dataflow:** reuse AdaLN and attention-mask construction across layers; keep modulation data contiguous; broadcast AdaLN by modality interval; fuse elementwise modulation and residual work.
- **Attention and positions:** group attention heads and execute the three streams efficiently; use the native FP32 RoPE path; fuse Q/K normalization with RoPE; reduce eligible layout conversions.
- **MoE routing and expert work:** reduce expert token-count overhead; use routing-v2 with expert probability-weighted output fusion; combine positive/negative CFG branch routing and expert work; fuse GELU with expert weighting.
- **FFN and expert weight layout:** arrange weights for the NPU matrix path and avoid repeated conversions in the integrated candidate.

These changes are model/backend-specific. This note does not recommend applying them to other models.

## Validation method and limits

Quality checks covered the original eight cases and found exact intermediate latents at every denoising step, decoded video pixels, and audio samples. Per-step synchronization and hashing were performed in separate quality runs, not in the performance timings. The comparisons use decoded arrays before file encoding; MP4 byte identity is not asserted.

This is an author-reported private experiment, not an independently reproduced benchmark. Exact inputs, prompts, seeds, driver/firmware/toolkit/runtime versions, raw logs, and profiler traces are unavailable. No claim is made about end-to-end latency, HTTP throughput, a theoretical limit, or transfer to other models or hardware. This issue and PR remain proposed/draft until a maintainer decides whether quantitative results from a private campaign fit repository policy.
