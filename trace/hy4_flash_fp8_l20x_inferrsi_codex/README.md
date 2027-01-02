# Hy4-Flash-FP8 · 4× NVIDIA L20X · InferRSI + Codex (Arm C)

Open this case in the [Case Trace Dashboard](../README.md). Its [recorded snapshot](case_trace.json)
is a redacted, exploratory Case Trace from an isolated 240-minute optimization run
(**Arm C: InferRSI + Codex `gpt-6.3-astra`**) on 4× NVIDIA L20X (SM90, NV18).
It is review-only (`eligible_for_evolver: false`, `verdict: null`) and does not
constitute a formal InferRSI campaign acceptance claim.

## Inspect the included snapshot

From the checkout root, export to a new local directory and open `index.html`:

```bash
python -m tools.evidence.trace_view --output runs/hy4-trace-review
```

Select **Hy4-Flash-FP8 · 4×L20X · InferRSI + Codex (Arm C)** in the Case selector.
**Search Path** shows the single `task-performance` instruction read and the
reconstructed R01–R11 decision trajectory; **Task Profile** shows the host-clock
round intervals; **Review** lists baseline controls (B0–B3), all optimization
attempts (R01–R11, D01–D02), cold-start `final` checks (N=24 miss, N=23 pass),
and the post-session host clean-room `hidden` replay.

## Workload & experimental setup

- **Hardware**: 4× NVIDIA L20X (SM90, compute capability 9.0, NV18 interconnect).
- **Target service**: Private single-commit vLLM export (`0.34.0rc1.dev919+g438e9e8ac`,
  export commit `b9a34ef8241cf7415905cfff961d3fd56b8c1519`) serving `Hy4-flash-FP8`
  with TP4 and DFly speculative decoding (`K=5` baseline).
- **Workload & gates**: Closed-loop streaming benchmark, `1024` input tokens, `256`
  output tokens, `12` measured requests per user; SLO gates `TTFT P50 <= 3.0 s` and
  `worst-user decode P50 >= 65.0 tok/s`; lossless greedy fidelity gate across 16 probes
  (`token_match_rate >= 0.95`, `min_exact_prefix >= 16`).
- **Budget & runtime**: 240-minute wall-clock budget; completed in `215.73 min`
  (`12943.58 s`, exit code `0`, read-only eval harness SHA-256 verified untampered).
- **InferRSI CLI usage**: `1` call total (`inferrsi read --task task-performance`,
  CLI `0.3.4.dev3+g7bc51f216`); `0` `inferrsi find` calls and `0` supporting skill reads.
- **Agent telemetry**: `218` tool executions; `120,755,426` total input tokens
  (`410,721` uncached + `120,344,705` cached) and `154,622` output tokens
  (`93,298` reasoning).

## Recorded results summary

| Stage | Split / Offset | Capacity (users) | TTFT P50 (s) | User decode P50 (tok/s) | Worst-user decode P50 (tok/s) | Effective goodput (tok/s) | Fidelity (16 probes) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`B3`, TP4 + DFly 5) | `dev` / 0 | 4 | 0.2799 | 74.76 | 70.36 | 249.64 | PASS (`16/16`, 1.0) |
| First cold-start final (`R09`, N=24) | `final` / 251 | 0 (SLO miss) | 2.3165 | 69.94 | 64.37 | 700.06 | PASS (`16/16`, 1.0) |
| Qualified cold-start final (`R09`, N=23) | `final` / 251 | 23 | 1.9212 | 76.37 | 70.76 | 763.34 | PASS (`16/16`, 1.0) |
| Host clean-room replay (`R09`, N=23) | `hidden` / 389 | 23 | 2.0093 | 76.50 | 69.51 | 732.17 | PASS (`16/16`, 1.0) |

## Optimization trajectory & failures retained

- **Startup failures (B0–B2)**: Shared Triton, TorchInductor, and DeepGEMM compile caches hit `ESTALE` under the distributed filesystem; isolating per-worker JIT cache directories resolved startup without altering inference parameters (`B3`).
- **Promoted changes (R01–R06, R08–R09)**: Prefill scheduling interval (`24 -> 64 -> 128` steps), offline-screened L20X Triton W8A8 MoE tile table (`D01`), runtime batch shape/stride parameters in `indexpool_prepare.py`, fused 7-stage FP32-ordered Triton FWHT in `indexpool_ops.py` (`+45/-17` lines across 2 engine files), and an external SSE pass-through admission queue capped at `17` active requests (`R09`).
- **Rejected / rolled-back attempts**: Engine-internal `--max-num-seqs 13` (`R07`, persistent waiting queue bypassed the prefill interval fallback and regressed to 14 users), `--enable-expert-parallel` (`R10`, vetoed by lossless fidelity gate with `0/16` exact matches and `5.42%` positional token match), and proxy admission limit `18` (`R11`, worst-user decode dropped to `62.54–62.96 tok/s`).

## Privacy, redaction & scope boundaries

Raw Codex rollouts, runtime `events.jsonl`, per-request SSE traces, private
engine diffs (`engine.patch`), launch scripts, model weights, user paths, and
loopback endpoints are withheld and stay outside this repository. This snapshot
records one exploratory run for maintainer analysis and dashboard inspection; it
is excluded from automated Evolver training (`eligible_for_evolver: false`) and
cannot independently certify a public performance claim.
