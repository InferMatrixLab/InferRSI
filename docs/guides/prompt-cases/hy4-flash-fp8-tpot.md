# Hy4-Flash-FP8 单请求 TPOT 优化

## Task and preconditions

准备可用的 `vllm-ascend` checkout、InferRSI CLI、8 张昇腾 A5 和 Hy4-Flash-FP8 权重。
准备 LongBench v2 的 20 条不同请求、AIME2026 全量题集，以及可用于核对部署条件和测试口径的基线记录。

下方根据私有 Codex 会话的首条任务消息整理。TPOT 目标和 AIME2026 验收条件记录的是首轮口径。
后续运行应使用该次任务冻结的验收条件。
按任务提出人的要求，已去掉对 InferRSI 服务复用模式的描述。案例保留原测量和验收步骤。
末尾的 `--additional-config` 在原消息中已经截断。部署前应从基线记录核对完整配置。

## Prompt

~~~~text
/goal # Hy4‑Flash‑FP8 TPOT 优化任务书

- **入口与目标**　在当前 `vllm-ascend` 工作目录运行 `<INFERRSI_CLI> skills enter task-performance`，阅读返回流程。在 `<REMOTE_HOST>` 的 8 张 A5 上将 **TPOT P50 降至 ≤ 5 ms/token**。
- **基线与验收**　沿用已有记录，核对 Ascend 环境、部署参数、TPOT 口径和精度门槛。关键条件缺失先列清单，口径不同时重测基线。固定 LongBench v2 中 **20 条不同请求**，输入不足 **127K（130,048 token）** 就补齐，超过就截断，每条固定输出 **1K（1,024 token）**。并发 1，记录逐条 TPOT 和 P50。AIME2026 全部 30 题，并发 1，正确题数不低于基线。刷新一下issue <TPOT_ISSUE_NUMBER>
- **流程**　记录瓶颈并比较候选。每轮只启动一次服务，预热后先测性能，达到收益门槛才在同一服务上测精度。最终版本用新服务独立复测，沿用同一组请求及补齐、截断规则。
- **范围与交付**　可改代码、参数和部署命令，结合本地知识库、CANNBot Knowledge 和 MindIE Agent。禁止查找已有的 vLLM‑Ascend Hy4‑Flash 优化 PR。建 issue 逐轮记录来源和结果。每个有效优化独立签署提交，合入并推送至 `<TPOT_DELIVERY_BRANCH>`，确认推送后删除对应临时分支。经验和优化总结提交至 **InferRSI**。
- **环境**　镜像 `quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler`，权重目录 `<MODEL_PATH>`。 [ModelScope 权重](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash-FP8)

**初始配置带上**
```swift
--max-num-batched-tokens 32768 \
--additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_
```
~~~~

## Constraints to confirm

- 将 `<INFERRSI_CLI>`、`<REMOTE_HOST>` 和 `<MODEL_PATH>` 替换为本地 CLI 入口、试验主机和权重目录。指定 `<TPOT_ISSUE_NUMBER>` 与 `<TPOT_DELIVERY_BRANCH>` 来记录和交付这一轮优化。
- 固定 20 条请求、输入补齐与截断规则、输出长度和并发 1。每条记录 TPOT，汇总 P50。AIME2026 按原 prompt 使用并发 1，以基线正确题数为质量门槛。
- 启动候选前核对基线口径和轮次收益门槛。最终独立复测使用同一套验收口径。

## Expected artifacts

- 基线记录与逐轮试验记录，包括逐请求 TPOT、P50、精度和候选取舍。
- 入选版本的独立复测、签署提交及 InferRSI 优化总结。

## Claims not to make from the case

5 ms/token 是初始验收目标。实际 TPOT、AIME2026 精度和验收结论以实测证据为准。

## Evidence link

本案例仅收录任务说明，实测证据以公开的固定版本记录为准。
