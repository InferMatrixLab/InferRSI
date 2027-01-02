# Implementation references

The [controller index](../results/trials.jsonl) records the full measured revision
for every arm. Use those revisions to identify the tested code. PR heads can move.

| Round | vLLM-Omni change |
|---|---|
| R1 | [Sampler mask](https://github.com/vllm-project/vllm-omni/pull/11283) |
| R3 | [Shared RoPE](https://github.com/vllm-project/vllm-omni/pull/11295) |
| R6 | [Packed rotary](https://github.com/vllm-project/vllm-omni/pull/11309) |
| R14 | [Direct FP32 MoE routing](https://github.com/vllm-project/vllm-omni/pull/11328) |
| R19 | [Decode ACL graph](https://github.com/vllm-project/vllm-omni/pull/11390) |

The archive retains the earlier candidate diffs under `history/`. The
[R19 pins](../plan/runs.json) distinguish stock from the R15 stack.
