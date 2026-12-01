# DeepSeek-V4.1 Flash 的 1P1D 端到端稳态吞吐

## Task and preconditions

这是历史编号 23 的任务。两台昇腾 A3 分别运行 Prefill（P）和 Decode（D），每侧 8 张物理卡、16 DIE，通过同一 PD Proxy 发压。准备 DeepSeek-V4.1-Flash 1017 W4A8、AISBench 和实验工程中的 InferRSI 配对脚本。下面的 prompt 根据压测方案和脚本重新整理，首条用户消息未能核实。[InferRSI 配对脚本](https://github.com/jiaran-king/dsv4.1-optimize/blob/407d089c3a902eb0f96dfa83ed54200902141541/bench/inferrsi_pair.py)

## Prompt

```text
请在 <CASE_CHECKOUT> 复现 1P1D 的 128K 长输入稳态负载。
用 AISBench 发 576 条请求，每条输入 131,072、输出 1,024 token，重复同一个完整输入，不限发压速率。
基线先复测并发 144，再扫描并发。

用 AISBench 按请求发起时间选稳态样本。
求稳态输出 tok/s，除以 D 的 8 张物理卡。
只在每轮稳态平均 TPOT 都严格低于 <MAX_MEAN_TPOT_MS> 的并发点中选吞吐最高的点，同时报告平均 TTFT 和 TPOT P90。

如果客户端 TTFT 偏长，比较客户端等待、P 引擎内 Prefill 耗时和输入分词速率。
若证据指向 P 供流，保持 D 的图档和 D、Proxy 进程不变，只改 P 的 renderer worker 数。
历史配对脚本 bench/inferrsi_pair.py 使用并发 216。
先核对请求集与脚本内置的延迟门槛，条件一致时用留存的 A 样本配对在线运行的 B。
条件不同时按本轮协议重新取 A、B。
调整 D 图档时另做对照。

给出同并发单项 A/B 和最终的并发扫描表。
分别注明 A、B 的来源、每轮完成数、纳入稳态的请求数和选择最终并发的依据。
```

## Constraints to confirm

- 从本轮协议填写平均 TPOT 上限，区分参考表的名义档位和实际选点门槛。固定 tokenizer、共同输入、P 端预热和 AISBench 版本。
- 历史配对脚本限定并发 216、对应的请求集及延迟检查。只有这些条件匹配，留存的 A 才能与在线 B 配对。换协议时要准备与新条件匹配的基线和适配器。
- 基线和最终并发点各用两轮确认，按轮次取中位数。准备质量结论时还需单独的长上下文正确性检查。

## Expected artifacts

- 基线和候选各自的并发扫描表，含平均 TPOT、TPOT P90、平均 TTFT、D 单卡吞吐和每个点的有效轮数。
- 一份 InferRSI 配对记录，注明 A 来自哪次测量、B 实际改了什么，以及两侧共享的 D 和 Proxy 配置。

## Claims not to make from the case

P 端单项 A/B 的结论只覆盖该并发和这一个变量。性能配对没有验证长上下文回答质量，也不足以单独给出 campaign `PASS`。

## Evidence link

本篇仅提供任务说明，未附性能验收记录。
