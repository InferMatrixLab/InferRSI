# Source attribution, licenses and task derivation

This task packages the MiniMax-H3 nightly optimization protocol merged in
InferRSI #1054 (`trace/minimax_h3_nightly`, originally `examples/minimax_h3_nightly`)
as an iterative benchmark task.

- Task package code: `task.json`, `TASK.md`, `baseline.py`, `benchmark.py`,
  `optimization.py`, `model-assets.json`, this NOTICE and the accompanying
  `LICENSE` are distributed under Apache-2.0. Copyright InferRSI contributors
  for the task, workload and evaluator.
- Engine: vLLM-Omni, pinned to upstream commit
  `06a28821a7f72bdb436c3df656b10f67fded0846`, is Apache-2.0 software; Copyright
  contributors to the vLLM-Omni project. The engine is not redistributed here;
  the evaluator clones the pinned commit from the supplied repository.
- Model weights: `MiniMaxAI/MiniMax-H3` at revision
  `12253298adb81e36757eabebb81d2ba1c0cc70cc` (the `FL2VA/` partition pinned by
  `task.json` and `model-assets.json`) are licensed under the MiniMax H3
  Community License Agreement, not Apache-2.0:
  <https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE>.
  The license identifier is `minimax-h3-community-license-agreement`; it
  includes territorial and use restrictions. The weights are not redistributed
  with this package; download and use them under that license. The license
  notes that the encoder uses Qwen3-VL-32B under Apache-2.0.
  "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement,
  Copyright © 2026 MiniMax. All Rights Reserved."
- Workload and gate: two scenarios (`8step`, `50step`) from the merged
  protocol's `workload.json`; the per-scenario cap
  `gate_ratio = max_i(e2e_i / reference_i / cap_i)` with `cap_i = 1.0`, and the
  video/audio quality tiers (`strict`, `parity`). Both scenarios must not
  regress against the fixed initial reference, quality must pass before
  scoring, and v2 ranks qualified patches by the geometric mean of the two
  speedups. The original nightly protocol is unchanged.
- Candidate form: a cumulative Git patch relative to the pinned baseline
  revision, encoded as one Python string literal in `candidate.py`, following
  the `vllm-omni-qwen-image-npu` benchmark package.
- Runtime images mentioned by the task are optional references from their
  registries; their own licenses and terms apply. The Ascend runner is
  `tools/experiments/minimax_h3_container.sh`; CUDA runs are native.
