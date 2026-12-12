# R19: capture HunyuanImage AR decode as a FULL ACL graph

Incremental on the R15 stack (`ca6458cdc5b89e192c544b0e8088fea5c5e16b9d` → `4edda9e1c5192b386d467a21da2edd287880824b`). Capture the eager decode forward at sizes 1, 2, 4 and 8. npugraph_ex and norm/rope fusions stay off so captured kernels remain batch-invariant. Prefill above 8 stays eager.

On four Ascend 910B1 devices the same batch-eight HunyuanImage-3.0-Instruct offline text AR workload produced **45.15 → 92.60 generated tokens/s (+105.1%)**. All three paired deltas were positive. Token-exact: True. Each candidate engine captured FULL graphs 4/4. Candidate throughput spans 78.9–124.4 tokens/s.

| Pair | Order | R15 stack (tokens/s) | Decode ACL graph (tokens/s) | Change |
|---|---|---:|---:|---:|
| 1 | A/B | 45.15 | 78.91 | +74.8% |
| 2 | B/A | 38.51 | 124.40 | +223.1% |
| 3 | A/B | 46.09 | 92.60 | +100.9% |

Sequence hash of the 30 timed batches and 6 held-outs: `f900879825c55a64ddfa0f661476534c9eb4e252045b91c6368ad3caa3796e3f`. Token IDs are not stored here.

[Implementation](https://github.com/vllm-project/vllm-omni/pull/11390) · [Ledger](round.json) · [Pair receipts](receipts.json) · [Stock versus this stack](../stock-vs-r19/README.md)
