# Stock versus accepted R19 stack

Unmodified Omni `0b6b40d0f9b282a2007cf12eb88c62e09a9c68fa` versus `4edda9e1c5192b386d467a21da2edd287880824b` (R3 shared RoPE + R6 packed rotary + R14 FP32 MoE routing + R19 decode ACL graph) on the same revision.

Four Ascend 910B1, batch-eight HunyuanImage-3.0-Instruct offline text AR: **39.77 → 103.35 generated tokens/s (+159.86%)**. All three pairs positive. Token-exact: True. Do not add earlier round percentages to this figure.

| Pair | Order | Stock (tokens/s) | R19 stack (tokens/s) | Change |
|---|---|---:|---:|---:|
| 1 | A/B | 36.80 | 108.73 | +195.5% |
| 2 | B/A | 39.77 | 95.13 | +139.2% |
| 3 | A/B | 40.31 | 103.35 | +156.4% |

Sequence hash: `f900879825c55a64ddfa0f661476534c9eb4e252045b91c6368ad3caa3796e3f` (same as the R19 incremental run). Token IDs are not stored here.

A later local A2 gate of the four Omni PRs versus stock (2026-12-06) measured 38.15 → 122.60 (+221.4%), token-exact; that gate is not this frozen ledger.

Omni drafts: [#11295](https://github.com/vllm-project/vllm-omni/pull/11295) · [#11309](https://github.com/vllm-project/vllm-omni/pull/11309) · [#11328](https://github.com/vllm-project/vllm-omni/pull/11328) · [#11390](https://github.com/vllm-project/vllm-omni/pull/11390).

[Ledger](round.json) · [Pair receipts](receipts.json) · [Incremental R19](../decode-acl-graph/README.md)
