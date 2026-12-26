# Hy4-Flash-FP8 · 4× NVIDIA L20X · InferRSI + Gemini 4 Neon (Arm D)

Open this case in the [Case Trace Dashboard](../README.md). Its [recorded snapshot](case_trace.json)
is a redacted, exploratory Case Trace from an isolated 240-minute optimization run
(**Arm D: InferRSI + Gemini 4 Neon `gemini-4-neon-xhigh`**) on 4× NVIDIA L20X
(SM90, NV18). It is review-only (`eligible_for_evolver: false`, `verdict: null`)
and does not constitute a formal InferRSI campaign acceptance claim.

## Inspect the included snapshot

From the checkout root, export to a new local directory and open `index.html`:

```bash
python -m tools.evidence.trace_view --output runs/hy4-trace-review
```

Select **Hy4-Flash-FP8 · 4×L20X · InferRSI + Gemini 4 Neon (Arm D)** in the Case
selector. **Search Path** shows all 6 observed InferRSI CLI calls (`read --task`,
3× `find`, and 2× revision-pinned skill `read` deliveries for `reason-moe-kernels`
and `reason-mla-kernels`) linked to the R1–R5 decision graph; **Task Profile**
shows measured CLI and benchmark intervals; **Review** lists the baseline control
(`R0`), optimization rounds (`R1–R5`), cold-start `final` verification, and the
post-session host clean-room `hidden` replay.

## Workload & experimental setup

- **Hardware**: 4× NVIDIA L20X (SM90, compute capability 9.0, NV18 interconnect).
- **Target service**: Private single-commit vLLM export (`0.34.0rc1.dev919+g438e9e8ac`,
  export commit `b9a34ef8241cf7415905cfff961d3fd56b8c1519`) serving `Hy4-flash-FP8`
  with TP4 and DFly speculative decoding (`K=5` baseline).
- **Workload & gates**: Identical to [Arm C](../hy4_flash_fp8_l20x_inferrsi_codex/README.md):
  closed-loop streaming benchmark, `1024` input tokens, `256` output tokens, `12`
  measured requests per user; `TTFT P50 <= 3.0 s`, `worst-user decode P50 >= 65.0 tok/s`;
  16-probe lossless greedy fidelity gate (`token_match_rate >= 0.95`, `min_exact_prefix >= 16`).
- **Budget & runtime**: 240-minute wall-clock budget; completed in `212.37 min`
  (`12741.97 s`, exit code `0`, read-only eval harness SHA-256 verified untampered).
- **InferRSI CLI usage**: `6` calls total (`inferrsi read --task task-performance`,
  3× `inferrsi find`, and 2× `inferrsi read` delivering `checkout:reason-moe-kernels`
  and `checkout:reason-mla-kernels`, CLI `0.3.4.dev3+g7bc51f216`).
- **Agent telemetry**: `320` completed model steps; `91,306,499` total input tokens
  (`1,557,457` uncached + `89,749,042` cache-read) and `523,684` output tokens
  (`260,483` thinking).

## Recorded results summary

| Stage | Split / Offset | Capacity (users) | TTFT P50 (s) | User decode P50 (tok/s) | Worst-user decode P50 (tok/s) | Effective goodput (tok/s) | Fidelity (16 probes) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`R0`, TP4 + DFly 5) | `dev` / 0 | 6 | 0.2795 | 67.97 | 66.18 | 350.02 | PASS (`16/16`, 1.0) |
| Cold-start final (`R5`, C=78) | `final` / 251 | 78 | 2.8734 | 70.66 | 67.82 | 2845.17 | PASS (`16/16`, 1.0) |
| Host clean-room replay (`R5`, C=78) | `hidden` / 389 | 78 | 2.8885 | 69.88 | 67.45 | 2814.41 | PASS (`16/16`, 1.0) |

## Optimization trajectory & failures retained

- **Round 1 (`R1`, rejected)**: `--enable-expert-parallel` (auto-selected FlashInfer CUTLASS MoE) plus `vllm_c` RMSNorm/RoPE failed fidelity (`token_match_rate=0.0527`, `min_exact_prefix=0`) and regressed decode (`50.11 tok/s` at C=12). Microbenchmarks confirmed `23.75%` relative MoE error vs `TritonExperts` and 1-ULP `vllm_c` RMSNorm differences on `27.4%` of elements.
- **Round 2 (`R2`, adopted -> C=24)**: Four intermediate sub-rounds (`r2`, `r2b`, `r2c`, `r2d`) failed fidelity and isolated 512-expert routing sensitivity even to `2.3e-5` 1-ULP reduction-order drift. Keeping 0-ULP RMSNorm while adding a single-pass shared Sparse+SWA Indexer (bypassing 42 redundant indexers / ~3,150 kernels/step when `max_model_len == index_topk == 2048`) and a stateless wave-coalescing proxy (`router.py`) lifted dev capacity to `24` users with `16/16` exact fidelity.
- **Round 3 (`R3`, adopted -> C=42)**: 0-ULP `pymean` + Triton RMSNorm (`enable_fp_fusion=False`), fused MLA `qkv_a_proj`/RoPE/sigmoid-gate, fused FlashEngram lookup + single decode AllReduce, L20X FP8 MoE config JSON, and `OMP_NUM_THREADS=1`.
- **Round 4 (`R4`, adopted -> C=76)**: Bit-exact `triton_ihc_post_pre` across 79 transitions, single-AllReduce MoE output packing across 41 layers, DFly `K=5 -> K=3` verify reduction, `max_num_batched_tokens=65536`, and 25 ms drain-gated wave grace window.
- **Round 5 (`R5`, adopted -> C=78)**: DFly buffer shrinkage and zero-copy snapshot alias (~7.5 GiB/GPU freed), 15 ms EngineCore idle-burst coalescing, and Pareto-optimal `max_num_batched_tokens=71680` (total engine diff: `+1118/-97` lines across 16 files; `MBT=81920` missed TTFT at `3.2144 s` and `C=80` missed decode at `64.38 tok/s`).

## Privacy, redaction & scope boundaries

Raw `agy` transcripts, runtime `events.jsonl`, per-request SSE traces, private
engine diffs (`engine.patch`), router/launch scripts, model weights, user paths,
and loopback endpoints are withheld and stay outside this repository. This snapshot
records one exploratory run for maintainer analysis and dashboard inspection; it
is excluded from automated Evolver training (`eligible_for_evolver: false`) and
cannot independently certify a public performance claim.
