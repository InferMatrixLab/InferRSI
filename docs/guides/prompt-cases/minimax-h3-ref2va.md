# MiniMax-H3 Ref2VA 优化

## Task and preconditions

在一台已有 MiniMax-H3 Ref2VA 跑批环境的昇腾机器上，用 InferRSI 做性能优化。开始前要有一份交接文档、一台可登录的试验机，以及服务端和本地各自的 InferRSI checkout；两边版本可以不一致。

下方 prompt 由同一次优化里设定任务的用户消息按时间拼成。私有路径和主机别名换成了占位符；文字只做了拼写、标点和语法整理，没有增删或调序指令，版本号、卡号、时长和百分比都保持原样。

来源是本地私有 Cursor 会话 `omni-h3-rsi-1102`，2026-11-02 09:55 到 2026-11-04 09:56 的任务设定消息。没有收录纯状态类、重复的「继续」和工具卡住类消息，也没有收录后来关于另一条低延迟 PR 的说法和后续 agent 的整理稿；唯一保留的「keep going」句是因为它给出了 50% 目标。该会话不在仓库里，评审无法从 PR 打开原始记录。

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

相对原始消息的改动都在下面，逐项可回查：

- 拼写：`optimiazation`→`optimization`、`sepearte`/`seperate`→`separate`、`accquire`→`acquire`、`interrpecting`→`interrupting`、`mantain`→`maintain`、`mindse`→`mindie-sd`、`tasker`→`task`、`sry`→`sorry`。
- 冠词与单复数：`a isolate`/`a isolated`（三处）→`an isolated`、`a ultra`→`an ultra`、`a seperate folders`→`separate folders`、`compact several time`→`several times`、`pr first`→`prs first`。
- 主谓一致：`vllm-omni use ... tracing`→`vllm-omni uses ... traces`、`also work`→`also works`、`still write`→`still writes`、`when you ready`→`when you are ready`、`we use the shared container is ok`→`using the shared container is ok`、`the cross ... use`→`uses`。
- 句式与搭配：`is to optimization ref2va`→`is to optimize Ref2VA`、`preflight for`→`preflight the`、`card 4-7 in`→`cards 4-7 on`、`4-7 has UB connection and 0-3 has`→`4-7 and 0-3 both have UB connection`、`may lost`→`may lose`、`as least`→`at least`、`may accquire from`→`may come from`。
- 排版：`card0-3`→`cards 0-3`；`cards4-7`→`cards 4-7`；`4-7 cards`→`cards 4-7`；`1-3 for previous tasker`→`cards 1-3 for the previous task`；中文逗号改成英文逗号；产品名统一为 `Ref2VA`、`MiniMax-H3`、`MindIE-SD`、`vllm-omni`。

## Constraints to confirm

- 把 `<LOCAL_WORKSPACE>`、`<REMOTE_HOST>`、`<BENCH_ROOT>` 换成本地工作区、试验机 SSH 别名和服务器上的 bench 根目录。联网走该根目录下的 `setproxy.sh`，不要把交接文档里的代理账号写进 guide。
- 先按 cards 4–7 占卡：4–7 和 0–3 各有 UB，跨组走 PCIe。消息后面又允许先用 cards 0–3；换卡组就是换验收口径，不能拿另一组的基线做判定。
- 15 秒核对写明回到 cards 4–7，5 秒脚本只作为改写来源。
- vLLM-Omni 与 MindIE-SD 都按原消息核对是否为 0.32.0、是否跟踪上游 main。环境用共享容器。goal 里如果仍写着 v0.30.0，先改掉再迭代。
- 脚本和材料写到单独目录。vLLM-Omni 和 MindIE-SD 都可以改。先查这两边已有 PR 里的优化，搜索空间从 `inferrsi/docs/*searchspace*.md` 取。用 InferRSI workbench 跑和核对，并在本地维护 goal checkpoint。
- 时长、分辨率、步数、seed 和指标名不在这些消息里。它们在第一条消息点名的交接文档中，而该文档后来被标为 superseded。开跑前从当前有效记录核对。
- “at least 50% better”没有写相对哪一条基线、用哪个指标，也没有说放开或收紧无损档。checkpoint 里后加的 “lossless tier only” 和具体秒数不是这句原话。
- “2x” 是要去核对的 5 秒报告。15 秒基线要在 cards 4–7 上重测。

## Expected artifacts

- 单独目录中的启动脚本、bench 适配器和试验材料。
- 一份修订后的 goal，写明卡组、版本、基线是哪一次运行、指标是什么、50% 对应的数值门槛。
- InferRSI workbench 的运行与核对记录。
- cards 4–7 上的 15 秒基线，以及同一口径下的 15 秒候选比较。

## Claims not to make from the case

“lossless”、“at least 50% better” 和 5 秒上被报告的 2 倍都是任务口径。这份案例不证明已经达到，也不证明某一档稀疏或量化配置达到了它们。15 秒是否还快，以这次基线和候选的测量为准。

## Evidence link

本案例仅收录任务说明。这些消息里没有可引用的公开固定版本。
