# MiniMax-H3 · What did resident evaluation change?

[Acceptance and freeze](https://github.com/InferMatrixLab/InferRSI/issues/1486) · [Measured revision](https://github.com/InferMatrixLab/InferRSI/commit/94cdd8bb32cf7da86a02721021f9ed0a3aa30d0a) · [Reproduction](../../examples/minimax_h3_iteration/) · [Every measured trial](results/trials.jsonl)

**Resident evaluation processed the same seven requests 2.94× and 3.71× as fast across the two visits. Both paths selected the same patch.** The first comparison measures developer iteration, including time to load weights. It does not imply that a model forward became three times faster. A separate comparison below measures code produced in fresh searches.

**Additional experiment.** [Three search policies, 20 decisions each](results/selection-20/) replays a shared pool of archived B300 measurements. It measures model usage and selection order separately from the live study below.

## Controls

Both arms ran on a shared Linux host with exclusive two-device allocations for measurements. The base commit had no H3 packaged case. The [control overlay](patch/README.md) adds that same task and registry entry to the base. The control starts a fresh TP2 process per executable request. The treatment serves the same task through a resident worker, queue, Box dispatch, profiler, staged numerical checks and content reuse. The resident screen runs under `torch.no_grad()` to retain weight version counters. The cold screen uses `torch.inference_mode()`. Both finalists use the same cold path. The treatment bundles changes, so a difference cannot be assigned to any one of them.

[Omni-RSI-Bench](https://github.com/InferMatrixLab/omni-rsi-bench/tree/2b684874bf3dc792f49e792217a2b5832aebad08) owns the unmodified input generator, starter, [measurement code](https://github.com/InferMatrixLab/omni-rsi-bench/blob/2b684874bf3dc792f49e792217a2b5832aebad08/tasks/minimax-h3-dit/tests/evaluate.py) and score. The reference is the first [vLLM-Omni H3 implementation](https://github.com/vllm-project/vllm-omni/commit/24741961ebdbdd0e87daf54737ceedb3d74dc1d1), using the 13 native FL2VA transformer shards with verified hashes. No external leaderboard entry changes.

Each full forward runs all 50 dense blocks, batch one, BF16 and cuDNN attention on two B300s. The four packed hidden-state lengths are 1024, 4096, 8192 and 16384 tokens. Activations are synthetic. The [plan](plan/README.md) fixes gates, repetitions and budget. The [validator](validator/sha256.json) pins the two pilot sources, starter, task, external inputs and judge. Tokens, per-client clocks, device activity and model speedups are separate quantities.

## Fixed panel · h3-dit-iteration-b300/panel

| Visit | Cold pair | Resident pair | Cold wall | Resident wall | Resident start to ready | Cold / resident |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 0,1 | 2,7 | 255.98 s | 87.08 s | 59.56 s | 2.94× |
| 2 | 2,7 | 0,1 | 239.34 s | 64.54 s | 36.93 s | 3.71× |

Across visits the cold path served 14 requests in 495.32 s and the resident path served 14 in 151.62 s (3.27×). Sustained rates were 1.70 and 5.54 requests/min respectively. The best complete seven-request visits achieved 1.75 and 6.51 requests/min. These rates include rejected requests and the explicit duplicate. They describe developer throughput, not inference tokens per second.

The visits start each arm's clock before launch and stop after the last reply and cleanup. The cold arm pays startup inside each request, so it has no separate readiness stage. Up to two clients enqueue on the accelerated path. All GPU jobs execute serially on their own pair. The workload includes a deliberate duplicate to test reuse. Removing the final duplicate's observed request duration from each total gives approximate ratios of 2.50× and 3.11×. This subtraction is a sensitivity check, not a cache ablation.

| Request | Cold 1 / 2 (s) | Resident 1 / 2 (s) | Observed disposition |
| --- | ---: | ---: | --- |
| Original block | 58.75 / 43.38 | 7.17 / 7.02 | Full check on both paths |
| Forbidden import | 0.31 / 0.31 | 0.31 / 0.31 | Rejected before GPU entry |
| Zero output | 39.57 / 38.17 | 7.63 / 7.42 | Cold full-output rejection, resident block rejection |
| Correct only at 128 rows | 34.46 / 35.02 | 1.62 / 1.67 | Passed the fast probe, failed full validation |
| Pilot patch A | 41.67 / 41.42 | 8.23 / 8.33 | Full check |
| Pilot patch B | 41.38 / 41.22 | 13.88 / 14.18 | Full check and selected |
| Patch B again | 39.82 / 39.82 | 0.46 / 0.36 | Cold remeasured, resident reused the exact earlier success |

Request durations include queue waits and client startup. Resident requests overlap, so their sum is not wall time. All 28 request classifications agreed. The two resident visits performed ten actual Box activations, two exact cache hits and two static rejections. Each activation has a rank-0 and rank-1 dispatch witness and two verified rollback flags. The four finals all used fresh cold workers. Within a visit both panel finals ran sequentially on the cold arm’s device pair. Their common selected source was `a9c900633322eee58261d7bd7f30d287b12786ddc1fbe1e9a16d5b6a9bef1d15`.

| Visit | First graded | Seed offset | Cold-selected final | Resident-selected final |
| --- | --- | ---: | ---: | ---: |
| 1 | Cold | 655000649 | 1.4723× | 1.4914× |
| 2 | Resident | 377665267 | 1.4177× | 1.4723× |

Differences of 1.30% and 3.86% arose on **identical code**. All final relative L2 errors were zero. The second visit's 1K candidate median ranged from 26.02 to 39.14 ms across the two finals. Treat small performance differences cautiously. One measured source cannot provide independent evidence of better code generation.

## Fresh search · h3-dit-iteration-b300/search

The control and treatment each ran three proposals in an InferRSI session. The model was `gpt-6.3-astra` with xhigh reasoning in Codex CLI 0.177.4. Each had a search cap of 1,800 seconds and a separate final reserve. Both finished the three rounds within the cap. No panel patches were available in their prompts. This study changes the evaluation harness and feedback while keeping knowledge available on both sides. The earlier knowledge-only comparison in Omni-RSI-Bench answers a different question.

| Observed quantity | Cold | Resident |
| --- | ---: | ---: |
| Worker ready after session launch | No shared worker | 33.08 s |
| Sum of model-call wall times | 1,125.13 s | 1,158.02 s |
| Sum of Session Round wall times | 124.82 s | 19.06 s |
| Search through freeze including setup and cleanup | 1,256.88 s | 1,211.64 s |
| Separate native Session Final | 48.63 s | 50.52 s |
| Recorded input / output tokens | 54,751 / 43,271 | 56,384 / 47,086 |
| Passing / attempted proposals | 2 / 3 | 2 / 3 |
| Winner | [Round 1](patch/cold-round-1.py.txt) | [Round 2](patch/resident-round-2.py.txt) |
| Fresh verification · score | **1.3110×** | **1.2866×** |

The treatment saved 105.75 seconds across the three round calls. Generating code dominated the run, so the search actually finished **45.24 seconds earlier (3.60%)**. Model-call times overlap evaluation by 8.28 seconds on the resident side. The 103,470 recorded treatment tokens were 5.56% above the control's 98,022. The allowance and round cap were matched. Token use varied.

| Round | Cold screen · wall | Resident screen · wall | Decision |
| --- | --- | --- | --- |
| 1 | 1.3095× · 41.73 s | 1.2776× · 8.28 s | Both fused modulation, rotation and activation operations. |
| 2 | 1.2895× · 41.97 s | 1.2938× · 7.62 s | Both tried a single-document attention path. Only the resident arm improved its incumbent. |
| 3 | Rejected · 41.12 s | Rejected · 3.17 s | Both tried broader normalization fusion. Full-output checks rejected both. |

Both sessions selected from eligible trials and finalized cold with common seed offset 751544272. The resident-selected score was **1.86% lower** in this evaluation. All 48 final output checks passed with maximum relative L2 of zero.

| Tokens | Cold reference / winner (ms) | Resident reference / winner (ms) |
| ---: | ---: | ---: |
| 1024 | 44.710 / 32.792 | 42.953 / 33.518 |
| 4096 | 127.392 / 95.429 | 127.171 / 94.941 |
| 8192 | 262.685 / 199.872 | 260.938 / 202.281 |
| 16384 | 572.463 / 463.646 | 574.214 / 464.085 |

The primary final used 0,1 for the cold finalist and 2,7 for the resident finalist. In a **supplementary** [replay](results/crossover.json) we used the same sources and seed, interchanged device pairs, and evaluated the resident finalist first. Scores were 1.3048× and 1.3148× respectively, a **0.77% advantage** for the resident finalist. The direction changed. This replay tests two frozen files, so it adds no independent search. There is no stable evidence here of an inference advantage.

### How sensitive are the final scores to individual measurements?

Following the [Ultrafast-Bench A/B analysis](https://github.com/ultrafast-bench/ultrafast-bench/tree/386cc8265c97b4a910caaf94bc313f7ede6aea7a/starter/runtime/dev), we added a [paired bootstrap diagnostic](validator/sensitivity.py) **after the experiment**. We independently resample each length with replacement, retaining three AB and three BA trials. The same indices select both candidates and their respective reference timings. Each draw recomputes the original medians and geometric means. We report 100 × (resident-selected score / cold-selected score − 1).

| Frozen evaluation | Observed | 2.5th percentile | 97.5th percentile |
| --- | ---: | ---: | ---: |
| Primary | −1.86% | −3.56% | +0.80% |
| Crossover | +0.77% | −0.59% | +2.10% |

Both ranges include zero (20,000 draws per evaluation, seed 20261216). These are within-run timing sensitivity ranges. Six paired trials per length cannot characterize between-run variance, GPU assignment, seed generalization or the distribution of independent agent searches. The diagnostic leaves the frozen score and acceptance criteria unchanged.

## Which capabilities ran?

| Capability | Evidence and limitation |
| --- | --- |
| Native task, Harness and final | `session start benchmark`, diagnosis, immutable round snapshots and fresh Session Final ran in both searches. The default control uses the same external CUDA judge on every call. |
| Resident execution and Box | Three distinct measured epochs. Thirteen real two-rank witnessed probes and thirteen rollbacks, including rejected candidates. Box replaces the dispatch function pointing to a private JIT module. The workload is an offline block task. HTTP service integration remains separate. |
| Queue and overlap | Two pending clients at most, one active GPU job per pair. The treatment started generating round two during round one. No concurrent writes to session state. No multi-cluster scheduling, automatic three-way variant combination or leave-one-change-out attribution. |
| Reuse and invalidation | Two identical public cache hits across the fixed panel, one per visit. Zero hits in the fresh search. Captured source, epoch, job and receipt identities. Every final ran uncached. The Triton cache directory is configured, but compilation hit counts were not measured. |
| Fast gate and negative controls | Two forbidden imports per arm were rejected statically. The resident path rejected zero output at block level. A variant that only behaves at the probe length reached full validation and failed in both visits. This is a small regression set, insufficient to estimate a population false-negative rate. |
| FP32 reference | Single untimed 128-row block, separately gathered TP parameters, explicit FP32 attention and RMSNorm. Rank-wise p50, p95, p99 and max errors are in `block_gate` records. Absolute FP32 distances are diagnostic. Scores still use the frozen v1 oracle. |
| Profiler and compute/bandwidth estimate | [Per-rank Kineto summaries](results/profile.json) captured the starter outside timed regions. The fresh treatment received those records. Its second and third hypotheses mention the profile. The GEMM/copy calibration estimates a roofline and omits communication and launch costs. Use by the agent of that particular number cannot be inferred. |
| Knowledge | Six scoped Find/Read deliveries and six explicit citations across three rounds per arm. The same three queries were scheduled in advance. Citations do not prove a causal effect. No automatic writing back to Knowledge. |
| Additional layer audit | [Reports](results/layers/) compare the starter and both frozen search winners on new 2048 and 6144 lengths, offset 622869996. Each ran in its own TP2 process group. All 200 intermediate BF16 digests per candidate matched (50 layers × 2 lengths × 2 ranks). Per-layer event times include instrumentation and do not affect scoring. |
| Scope and isolation | A private queue, hash checks, AST checks, immutable snapshots, cached pristine outputs, parameter-version checks and fresh finals reduce accidental contamination. The external final pairs the trusted reference and candidate inside a worker. This is not a hardened sandbox. No untrusted execution, full CUDA Graph path, real prompt capture, denoising trajectory, media quality or service test was qualified. |
| PR integration check | The optional worker launcher moved into Apps to preserve the CPU executor import closure. A [separate B300 smoke](results/launcher-smoke.json) on the updated launcher exercised dispatch, rollback and reuse. A subsequent [idle check](results/idle-smoke.json) verified submission after a 13-second pause with periodic broadcasts enabled. Both checks are excluded from the studies. |

## Reproduce and interpret

**Overall verdict: INCONCLUSIVE for improved inference quality or general speedup.** The measured turnaround improvement applies to this panel and this single pair of short searches. The workload has real weights and synthetic activations. L0–L2 evidence cannot establish L3 or L4 outcomes.

The [trial index](results/trials.jsonl) holds all 40 primary records, including failed and reused requests. The [timeline](results/summary.json) includes launch times, generation and retrieval events, prompt hashes, usage and the selected source. Worker events are time-stamped on receipt at the client. `resident_job.elapsed_s` is the worker's elapsed time. Raw private paths, transcripts, credentials, model weights and unsanitized device traces are excluded. The [validator](validator/replay.py) checks the redacted evidence without importing a candidate. The extra layer audit and order swap are diagnostic and cannot replace the primary result.

```bash
python evidence/h3-dit-iteration-b300/validator/replay.py
python evidence/h3-dit-iteration-b300/validator/sensitivity.py
python tools/evidence/validate_evidence.py
python -m pytest tests/benchmark/test_h3_trace.py
```
