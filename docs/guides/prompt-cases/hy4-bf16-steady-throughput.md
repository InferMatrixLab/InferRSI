# Hy4-Flash BF16 在昇腾 A3 上的稳态输出吞吐

## Task and preconditions

这个案例适用于已经在 A3 单机跑通 Hy4-Flash BF16、需要优化长输入服务的开发者。准备好基线工程、同一份权重和 tokenizer，以及 vLLM timed trace、GSM8K 和 RULER 的冻结输入。下面的 prompt 根据历史压测与精度规程重新整理，首条用户消息未能核实。[部署与压测入口](https://github.com/jiaran-king/hy4-flash-a3-optimize/blob/571d7e85c5483eca2186e8ed9b664969fbedd08f/docs/benchmark.md) · [精度规程](https://github.com/jiaran-king/hy4-flash-a3-optimize/blob/571d7e85c5483eca2186e8ed9b664969fbedd08f/docs/accuracy.md)

## Prompt

```text
请用 InferRSI 协助优化 <CASE_CHECKOUT> 中的 Hy4-Flash BF16 服务。
先在单机 16 DIE 上复现基线，使用 TP16 和专家并行，从 <MODEL_PATH> 加载权重，保持前缀缓存关闭。

固定 9 条请求，每条输入 16,384、输出 1,024 token。
客户端一直保持 4 条在途，直到请求发完。
用满并发窗口内实际发出的 token 计算整机输出 tok/s。
报告稳态 TTFT 和 TPOT 分位数，以及最早发出的 4 条里最大的 TTFT。

先看基线的逐 token 时间线，判断耗时主要花在长输入 Prefill、小批 Decode，还是两者交错的时候。
选一个有数据支持的改动，和上一个版本跑同样的请求。
短输出可以用来筛候选，保留的版本再跑完整的 1,024 token。
记录每个版本计时前实际收到的请求和预热顺序。

用同一套 GSM8K 和 16K RULER 核对基线与保留版本。
交付逐轮性能表、质量差异和补丁顺序，说明每个改动为何保留或放弃。
```

## Constraints to confirm

- 固定分词后的输入、随机种子和生成设置。基线与最终候选在历史规程中使用了不同的预热序列，比较时应列出两侧的启动历史。
- 稳态从并发首次达到 4 开始，到最后一次处于满并发时结束。吞吐用窗口内实际发出的输出 token 计数。TTFT 和 TPOT 分位数取窗口内发起的请求。
- 历史质量集为 300 道 GSM8K 和三种各 32 道的 RULER 任务。复用时先确定相同的题目、评分器和本轮允许的质量变化。

## Expected artifacts

- 一张按版本排列的对照表，列出预热方式、完成数、整机稳态吞吐、首批最慢 TTFT 和稳态延迟分位数。
- 所选版本的补丁顺序与父版本、GSM8K 和各类 RULER 的得分，以及出现分歧的题目汇总。

## Claims not to make from the case

短输出和算子计时只支持筛选候选。端到端收益要看完整负载，逐 token 一致性需要单独核对生成结果。

## Evidence link

本篇仅提供任务说明，未附性能验收记录。
