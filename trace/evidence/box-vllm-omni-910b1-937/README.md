# box-vllm-omni-910b1-937

Device qualification evidence for InferRSI #937 (Box hot patching for the
vLLM-Omni diffusion pipeline on Ascend NPU).

- Acceptance issue and owner: https://github.com/InferMatrixLab/InferRSI/issues/937, @Dong1017
- Goal: single-stage single-card eager MiniMax-H3 Base T2VA through
  `/v1/videos/sync`, with a resident instance hot-patched, rolled back and
  compared against independent cold starts.
- Verdict: PASS on one exclusive Ascend 910B1 card; multi-card, multi-stage
  and ACLGraph paths are out of scope.
- Every attempted arm: [results/trials.jsonl](results/trials.jsonl)
- Archive authority: [results/artifacts.json](results/artifacts.json)
- Verification contract: [validator/](validator/)
