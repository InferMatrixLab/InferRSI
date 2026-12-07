# MiniMax-H3 Ref2VA 优化

## Task and preconditions

在一台已有 MiniMax-H3 Ref2VA 跑批环境的昇腾机器上，用 InferRSI 做无损性能优化。准备一份交接文档、一台可登录的试验机，以及服务端和本地各自的 InferRSI checkout，两边版本可以不一致。

原任务是在私有 Cursor 会话里分十几条消息边做边补充的。下方 prompt 把这些消息合成了一份可以直接发出的任务书：后面的消息修正了前面的说法（卡组、版本、环境）的，按最终说法写；私有路径和主机名换成了占位符。原任务里“预算不限”、占用哪几张卡这类授权只对那次有效，这里改成了占位符，由你自己填。

对已有产物执行质量验证时，使用 [MiniMax-H3 Ref2VA VBench 验证](minimax-h3-ref2va-vbench-validation.md)。

## Prompt

```text
/goal MiniMax-H3 Ref2VA 无损性能优化

- 入口：读交接文档 "<LOCAL_WORKSPACE>\WORK_HANDOFF_ref2va_optimization.md"，对 "ssh <REMOTE_HOST>" 做 preflight。读服务器上的 InferRSI（<BENCH_ROOT>/rsi-h3-1031/InferRSI），用它来优化 MiniMax-H3 Ref2VA 的性能；服务器和本地的 InferRSI 版本可能不一致。需要联网时用 `<BENCH_ROOT>/setproxy.sh`。
- 资源：使用 <CARD_GROUP>（cards 0-3 与 4-7 组内是 UB 互联，跨组走 PCIe，基线和候选必须在同一组卡上比）。环境用 <ENV_ISOLATION>。预算 <BUDGET>，到 <STOP_CONDITION> 就停下汇报。
- 版本：核对 vLLM-Omni 和 MindIE-SD 是否都是 0.32.0、是否跟踪上游 main，并把 goal 里的版本更新成实际版本。
- 范围：脚本和材料写到单独的工作目录。vLLM-Omni 和 MindIE-SD 的代码都可以改。先查这两边已有 PR 里的优化，复用现有材料；搜索空间从 inferrsi/docs/*searchspace*.md 取。
- 流程：准备好后修订 goal 再开工。遵守 RSI 持续目标，或者维护一份带端到端小结的 done/todo 清单。用 InferRSI workbench 跑和核对。在本地维护 goal checkpoint 文件记录进度，因为上下文可能被压缩多次。
- 目标与验收：保持无损，比基线至少快 50%（开工前在 goal 里写明对比哪条基线、用哪个指标）。先查机器上的最新状态，核对 5 秒 Ref2VA 报告的 2 倍提速；在 <CARD_GROUP> 上由 5 秒基线脚本改出 15 秒版本，测 15 秒基线，再证明 15 秒同样提速。
```

## Constraints to confirm

- 把 `<LOCAL_WORKSPACE>`、`<REMOTE_HOST>`、`<BENCH_ROOT>` 换成本地工作区、试验机 SSH 别名和服务器上的 bench 根目录；代理账号不写进 prompt。
- `<CARD_GROUP>`、`<ENV_ISOLATION>`、`<BUDGET>`、`<STOP_CONDITION>` 由你自己定。原任务用的是 cards 4–7（中途临时用过 0–3）、共享容器、不设预算上限，这些是当时的授权，复用前要先拿到你自己的许可。
- 时长、分辨率、步数、seed 和指标名都不在原消息里，在交接文档中，而那份文档后来被标为 superseded，开跑前要从当前有效的记录核对。
- “至少快 50%”原话没说相对哪条基线、用哪个指标，也没说能否放开无损档，开跑前在 goal 里定下来。

## Expected artifacts

- 单独目录里的启动脚本、bench 适配器和试验材料。
- 修订后的 goal，写明卡组、版本、基线运行、指标和 50% 对应的数值门槛，并在本地维护 checkpoint。
- InferRSI workbench 的运行与核对记录。
- 同一组卡上的 15 秒基线，以及同一口径下的 15 秒候选比较。

## Claims not to make from the case

“无损”、“至少快 50%”和 5 秒上报告的 2 倍都是任务口径，这份案例不证明已经达到，也不证明某一档稀疏或量化配置达到了它们。15 秒是否同样变快，以这次基线和候选的实测为准。

## Evidence link

本案例仅收录任务说明。这些消息里没有可引用的公开固定版本。
