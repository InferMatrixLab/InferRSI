# MiniMax-H3 Ref2VA 优化

## Task and preconditions

在一台已有 MiniMax-H3 Ref2VA 跑批环境的昇腾机器上，用 InferRSI 做无损性能优化。准备一份交接文档、一台可登录的试验机，以及服务端和本地各自的 InferRSI checkout，两边版本可以不一致。

下方 prompt 按时间拼接了私有 Cursor 会话里设定任务的几条消息，只做了拼写和语法整理，私有路径和主机名换成了占位符。任务是边做边补充的，后面的消息会修正前面的说法，例如卡组和版本。

这段 prompt 是那次任务的历史摘录，只供参考。里面的“budget is unlimited”、卡组占用和共享容器都是当时那位用户给的授权，不能直接沿用。复用前先按下面的约束，确认你自己的卡组、环境隔离方式、预算和停止条件，再改写成你的指令。

## Prompt

```text
read this file "<LOCAL_WORKSPACE>\WORK_HANDOFF_ref2va_optimization.md", preflight the "ssh <REMOTE_HOST>" machine, our task is to optimize Ref2VA MiniMax-H3 with lossless

please read <BENCH_ROOT>/rsi-h3-1031/InferRSI, we need to use this repo to optimize minimax-h3 ref2va performance. the repo in server and in local may differ, if you need to use the network, use `<BENCH_ROOT>/setproxy.sh`. we also may need separate folders for our workspace

we will occupy cards 4-7 on the <REMOTE_HOST>, cuz 4-7 and 0-3 both have UB connection, and the cross of 0-3 and 4-7 uses pcie communication

good. we need to write the scripts and materials to separate folders, both omni and mindie-sd codes can be revised. for inferrsi usage, you may need to detect the optimization in omni and mindie-sd prs first. use the current materials.

and our searchspace may come from inferrsi/docs/*searchspace*.md

we need to use cards 4-7 now, cards 1-3 for the previous task

when you are ready to start rsi task, please obey the rsi persist goal or enable a done and todo box (with e2e summary). use inferrsi workbench to help you run and verify

sorry for interrupting, vllm-omni uses 0.32.0 and traces upstream main? and mindie-sd also?

we may also need an isolated env for our experiments. when all ready, revise the goal and go ahead

but an isolated container may lose some files? an isolated conda or venv env? using the shared container is ok

mindie-sd may need 0.32.0 also

you can use cards 0-3 first

you can maintain a local goal ckpt file for chasing progress, since it may trigger compact several times

and your goal still writes v0.30.0? do you need to update?

keep going, the budget is unlimited, let's make an ultra optimization. (at least 50% better than the baseline)

can you find the latest status in the machine? 5s ref2va was reported a 2x speedup, I want to check if 15s generation task also works. in cards 4-7

so we need to measure a 15s baseline, revising from 5s baseline script, in cards 4-7, then prove the speedup in 15s
```

## Constraints to confirm

- 预算和停止条件由你自己定：原文的“budget is unlimited”只对那次任务有效，开跑前写明时长或轮次上限，以及什么情况下停。
- 把 `<LOCAL_WORKSPACE>`、`<REMOTE_HOST>`、`<BENCH_ROOT>` 换成本地工作区、试验机 SSH 别名和服务器上的 bench 根目录。联网走该根目录下的 `setproxy.sh`，代理账号不写进案例。
- 卡组要先拿到许可。原任务按 cards 4–7 来：4–7 和 0–3 组内是 UB，跨组走 PCIe。中途允许先用 0–3，但基线和候选要在同一组卡上比，15 秒的核对回到 4–7。
- vLLM-Omni 和 MindIE-SD 都核对是否为 0.32.0、是否跟踪上游 main，goal 里还写着 v0.30.0 就先改掉。原任务用的是共享容器，你用什么隔离方式要自己确认。
- 时长、分辨率、步数、seed 和指标名都不在这些消息里，它们在第一条消息点名的交接文档中，而那份文档后来被标为 superseded，开跑前要从当前有效的记录核对。
- “at least 50% better” 没说相对哪条基线、用哪个指标，也没说能否放开无损档。开跑前在 goal 里定下来。

## Expected artifacts

- 单独目录里的启动脚本、bench 适配器和试验材料。
- 修订后的 goal，写明卡组、版本、基线运行、指标和 50% 对应的数值门槛，并在本地维护 checkpoint。
- InferRSI workbench 的运行与核对记录。
- cards 4–7 上的 15 秒基线，以及同一口径下的 15 秒候选比较。

## Claims not to make from the case

“lossless”、“at least 50% better” 和 5 秒上报告的 2 倍都是任务口径，这份案例不证明已经达到，也不证明某一档稀疏或量化配置达到了它们。15 秒是否同样变快，以这次基线和候选的实测为准。

## Evidence link

本案例仅收录任务说明。这些消息里没有可引用的公开固定版本。
