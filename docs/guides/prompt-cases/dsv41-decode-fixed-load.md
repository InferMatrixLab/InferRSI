# DeepSeek-V4.1 Flash 在固定高并发下的 Decode 吞吐

## Task and preconditions

这个案例取自历史编号 21 后期的 C1152 同负载对照。两台昇腾 A3 运行 1P1D，使用 DeepSeek-V4.1-Flash 1017 W4A8，P 和 D 各占 8 张物理卡。准备同一批 128K 请求，并能采集 D 侧运行请求数、等待队列与 KV 占用。下面的 prompt 根据逐阶段对照记录重新整理，首条用户消息未能核实。[逐请求统计脚本](https://github.com/jiaran-king/dsv4.1-optimize/blob/407d089c3a902eb0f96dfa83ed54200902141541/bench/audit_benchmark.py)

## Prompt

```text
请用 InferRSI 协助比较 <CASE_CHECKOUT> 中的 D 侧改动。
固定客户端并发上限 1,152，不限发压速率。
每轮发 4,608 条共享同一完整前缀的请求，每条输入 131,072、输出 1,024 token。
P 每个 rank 固定 4 个 renderer worker。
关闭 D 本地前缀缓存和 SWA bounded replay，以原始 D 建立同负载基线。

用 AISBench 按请求发起时间选稳态样本，将选中请求的输出 token 总数除以窗口秒数，再除以 D 的 8 张物理卡。
记录稳态平均 TPOT、TPOT P90 和 D 实际同时运行的请求数。
逐轮标明稳态平均 TPOT 是否严格低于 <MAX_MEAN_TPOT_MS>，保留超限轮次。

先对照实际运行数、等待队列和 KV 占用，判断请求受容量还是调度预算限制。
按证据选择 D 侧改动，在同一负载上和上一阶段比较。
遇到只能组合测量的改动，保留组合结果。
每次报告列出实际完成轮数。

对保留版本用 <QUALITY_PROTOCOL> 检查短题、长上下文数值答案、宽批次和输出格式。
交付各阶段的吞吐、延迟和质量差异，并注明最后一次性能复测对应哪个版本。
```

## Constraints to confirm

- 冻结 P 与 Proxy、D 的前缀缓存策略、请求集、并发和发压速率。记录 D 端缓存查询和命中增量，核对比较条件。
- 客户端 C1152 表示在途上限。D 引擎内的实际并发要从 D 侧服务指标读取，与每轮吞吐一起报告。
- 从本轮协议填写平均 TPOT 上限、质量题集和评分规则。保留逐轮值，尤其要区分改动前完成的多轮确认与改动后仅完成的一轮复测。

## Expected artifacts

- 从同一基线开始的逐阶段表，含变更、有效轮数、D 单卡稳态输出吞吐、平均及 P90 TPOT、实际 Decode 并发。
- 一份针对最终版本的质量对照，分别记录数值答案、格式一致性和宽批次表现。

## Claims not to make from the case

限速或启用 D 本地前缀复用的旧轮次采用了不同条件。对单项改动的服务收益归因，需要该改动自己的同负载对照。单轮复测只支持该轮的观察。

## Evidence link

本篇仅提供任务说明，未附性能验收记录。
