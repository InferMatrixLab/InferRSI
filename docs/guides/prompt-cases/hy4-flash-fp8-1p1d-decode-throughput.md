# Hy4-Flash-FP8 1P1D Decode 吞吐优化

## Task and preconditions

准备可用的 `vllm-ascend` checkout、InferRSI CLI、8 张昇腾 A5 和 Hy4-Flash-FP8 权重。
准备 AISBench、GSM8K test split、Hy4 tokenizer 与 chat template，以及 AIME2026 全量题集。
确认可以通过 PD proxy 发流式请求，并记录 D 侧聚合有效输出吞吐。

下方根据私有 Codex 会话的首条任务消息整理。工作负载和验收条件记录的是首轮口径。
后续运行应使用该次任务冻结的验收条件。
按任务提出人的要求，已去掉对 InferRSI 服务复用模式的描述。案例保留原测量和验收步骤。

## Prompt

~~~~text
/goal # Hy4-Flash-FP8 1P1D Decode 吞吐优化任务书

- **入口与目标**　在 `vllm-ascend` 工作目录运行 `<INFERRSI_CLI> skills enter task-performance`，按返回流程执行。在 `<REMOTE_HOST>` 的 8 张 A5 上运行单机 **1P1D**，将 D 侧聚合 Decode 吞吐提升到 1P1D 基线的 **至少 10 倍**，同时保持 **TPOT P50 在 19–21.5 ms/token**。
- **基线与验收**　先核对 Ascend 环境、部署参数和测试口径，关键条件缺失时列清单。用起始版本扫 AISBench 并发，选择 TPOT 窗口内**吞吐最高且复测稳定**的档位，冻结并发、TPOT P50 和 D 侧聚合有效输出 tokens/s。性能主测使用 GSM8K test split、seed 42 和 Hy4 tokenizer/chat template 构造负载，重复同一完整 prompt，每条 **130,048 输入 token、1,024 输出 token**。先做 smoke 测试并预热 P，再通过 PD proxy 流式发压。各轮复用同一负载和 AISBench 稳态统计规则，记录逐请求 TPOT、P50 和稳态吞吐。精度跑 **AIME2026 全部 30 题，并发 16，至少答对 28 题**。禁止执行哈希或 SHA-256 校验。[负载构造与 AISBench 方法参考（固定版本）](https://github.com/jiaran-king/dsv4.1-optimize/blob/407d089c3a902eb0f96dfa83ed54200902141541/docs/benchmark.md)
- **流程**　记录瓶颈、候选改动和实测结果。每轮只启动一套 P/D/proxy，预热后先测性能。候选独立扫并发，在同一 TPOT 窗口内比当前入选版本的 Decode 吞吐至少高 **2%**，才在同一套服务上测 AIME2026。最终另起一套服务，按入选并发和同一负载独立复测，确认 **TPOT P50 在 19–21.5 ms/token、Decode 吞吐 ≥ 基线 10 倍、AIME2026 ≥ 28/30**。
- **范围与交付**　从 `origin/<TPOT_DELIVERY_BRANCH>` 拉出的独立分支 `<PD_DELIVERY_BRANCH>` 开始。可改代码、参数和部署命令，结合本地知识库、CANNBot Knowledge 和 MindIE Agent。禁止查找已有的 vLLM-Ascend Hy4-Flash 优化 PR。逐轮记录来源、结果和取舍。每个入选优化独立 `git commit -s`，合入并推送到 `<PD_DELIVERY_BRANCH>`，确认推送后清理对应临时分支。最终配置、复测证据和优化经验提交至 InferRSI。任务记录见 `<THROUGHPUT_ISSUE_URL>`。
- **环境**　镜像为 `quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler`，权重目录为 `<MODEL_PATH>`。P 用 4 张卡，**DP1/TP4/EP4**。D 用 4 张卡，**DP4/TP1/EP4**。优先验证 `MooncakeConnectorV2` 的 TP4→TP1 KV 交接，P 为 `kv_producer`，D 为 `kv_consumer`。[官方 Ascend PD 配置参考](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/pd_disaggregation_mooncake_multi_node.html) · [ModelScope 权重](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash-FP8)

**初始配置带上**

- **Prefill** 使用 `--max-num-batched-tokens 32768` 和 `--enable-prefix-caching`。
- **Decode** 从官方 Ascend PD 示例的 Decode 参数起步，按 Hy4、DP4/EP4 和指定镜像的兼容性调整。所有 D rank 固定使用 `--no-enable-prefix-caching`。
- 按历史记录核对 `enable_flashcomm1`、\`enable_shared_expert_dp\`、\`multistream_overlap_shared_expert\` 和 `ascend_compilation_config.enable_npugraph_ex` 在 P、D 两侧的适用性及实际生效值，同步核对 FP8 KV、异步调度和 DFly 5。历史配置见 `<TPOT_CONFIG_REFERENCE_URL>`。
~~~~

## Constraints to confirm

- 将 `<INFERRSI_CLI>`、`<REMOTE_HOST>` 和 `<MODEL_PATH>` 替换为实际值。指定起始分支 `<TPOT_DELIVERY_BRANCH>` 和交付分支 `<PD_DELIVERY_BRANCH>`，将 `<THROUGHPUT_ISSUE_URL>` 和 `<TPOT_CONFIG_REFERENCE_URL>` 分别替换为任务 Issue 和历史配置的 URL。
- 核对 P 侧 DP1/TP4/EP4、D 侧 DP4/TP1/EP4、TP4→TP1 KV 交接和 D 侧 prefix caching 配置。用 smoke 测试和 P 预热确认服务可测。
- 保持固定长度负载和 AISBench 稳态统计规则。按原 prompt 在同一 TPOT 窗口内比较吞吐，按并发 16 跑完 AIME2026 的 30 道题。

## Expected artifacts

- AISBench 并发扫描与基线复测记录，包括冻结的并发、TPOT P50 和 D 侧聚合吞吐。
- 逐轮候选记录、入选版本的签署提交、最终配置和独立复测证据，以及 InferRSI 优化总结。

## Claims not to make from the case

10 倍吞吐、19–21.5 ms/token TPOT P50 和 AIME2026 至少 28/30 是初始验收要求。达成情况以独立复测为准。

## Evidence link

本案例仅收录任务说明，实测证据以公开的固定版本记录为准。
