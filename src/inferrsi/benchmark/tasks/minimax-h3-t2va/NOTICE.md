# Source attribution and task derivation

This task packages the MiniMax-H3 nightly optimization protocol merged in
InferRSI #1054 (`trace/minimax_h3_nightly`, originally `examples/minimax_h3_nightly`)
as an iterative benchmark task.

- Model: MiniMaxAI/MiniMax-H3, text-to-video-with-audio (T2VA) served by vLLM-Omni
  (`vllm_omni.entrypoints.cli.main serve --task-type fl2va`) over
  `POST /v1/videos/sync`.
- Workload and gate: two scenarios (`8step`, `50step`) from the merged protocol's
  `workload.json`; the per-scenario cap `gate_ratio = max_i(e2e_i / reference_i / cap_i)`
  with `cap_i = 1.0`, and the video quality tiers (`strict`, `parity`) from its
  `quality-policy.json`.
- Candidate form: cumulative Git patch relative to the pinned baseline revision,
  encoded as one Python string literal in `candidate.py`, following the
  `vllm-omni-qwen-image-npu` benchmark package.

Hardware is not fixed; the task runs on the vLLM-Omni environment supplied with
`--repo` and `--model`. Distributed under Apache-2.0 with the accompanying LICENSE.
Copyright contributors to the vLLM-Omni project for the attributed engine and
Copyright InferRSI contributors for the task, workload and evaluator.
