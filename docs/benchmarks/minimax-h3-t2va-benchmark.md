# MiniMax-H3 T2VA：测基线、优化与复测

`minimax-h3-t2va` 测量客户端发起 HTTP 请求到收完带音频 MP4 的耗时。
8 步（209 帧）和 50 步（124 帧）都不能慢于初始参考。音画合格后，按两个加速比的几何平均排名。
详见[评分与质量规则](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md)和[固定配置](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json)。

启动服务需要 Linux。评测进程须能读取 `/proc/net/tcp` 和本次服务进程组的套接字描述符。
当内核提供 `/proc/net/tcp6` 时，评测进程也需要读取它来排查冲突。
同一网络命名空间内并行评测时，请为每组分别留出 `--port` 和相邻的质量端口（端口号加 1）。
启动器直连回环地址，在健康检查前后核对监听套接字与进程组。无法确认归属时，该次启动失败，
不向该服务发送评测请求。离线评分无需启动服务。

| 你要做什么 | 从哪里开始 | 四卡如何分配 |
| --- | --- | --- |
| 先测基线，或手动改引擎 | [Ascend A2 容器](#快速开始) / [原生环境](#原生环境) | 每次评测由调度器申请 |
| 比较 Direct 与 InferRSI | [自动对照](#自动对照) | 自备连续四卡窗口，驱动只生成一次共享参考 |
| 已有补丁，想确认结果 | [独立复测](#独立复测) | 复用原宿主、运行环境和物理卡序 |

## 快速开始

在 InferRSI 仓库根目录用 Bash 运行。Ascend A2 宿主需要 ARM64 Linux、驱动、Docker、canhazgpu 及其 socket、Git、Python 3、`flock` 和 `sha256sum`。`H3_MODEL` 指向**包含 `FL2VA/` 的目录**。

```bash
export H3_MODEL=/path/to/MiniMax-H3
runner=tools/experiments/minimax_h3_container.sh
work=$(mktemp -d)
bash "$runner" "$work/base"
```

脚本获取固定引擎并构建镜像。可用 `H3_GPU_IDS` 指定物理卡序。只测基线时，查看 `$work/base/result/reference.json` 中的 `e2e` 即可。
要优化，运行 `bash "$runner" "$work/run" --session "$work/base/result"`，在容器内转到[诊断与提交](#诊断与提交)。这会初始化两轮会话，不自动提交候选。

<details>
<summary>下载权重、离线准备与自定义预算</summary>

- 阅读[模型许可](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/NOTICE.md)后，按需下载约 144 GB 权重：`hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --include 'FL2VA/**' --local-dir "$H3_MODEL"`。
- `bash "$runner" --prepare` 无需卡和权重。离线运行可指定固定提交的干净仓库 `H3_REPO` 和带摘要的 `H3_IMAGE`；用 `bash "$runner" --check-image "$H3_IMAGE"` 校验依赖。
- 需要自定义轮数或超时时，改用 `bash "$runner" "$work/run" --shell "$work/base/result"`。容器内设 `eval_prefix="$H3_EVAL_PREFIX"`，跳至[初始化会话](#初始化会话)。修改 `H3_WAIT`、`H3_TIMEOUT` 时同步调整总预算和终测预留。
- 默认非特权。遇到 ACL 错误先查驱动和设备映射；`H3_PRIVILEGED=1` 会授予广泛宿主权限，仅限管理员批准的可信代码，不能用于自动对照。

</details>

## 自动对照

设置模型 `STRONG_MODEL` 和已校准的 `TARGET_SPEEDUP`（有限且大于 1）。以下命令只打印计划和预算，不申请设备或调用模型。要比较两档模型，在数组里加 `--weak-model "$WEAK_MODEL"`。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
compare=(python3 -B tests/e2e/h3_matrix.py --strong-model "$STRONG_MODEL" --effort high --target-speedup "$TARGET_SPEEDUP" --rounds 2)
"${compare[@]}"
```

每档模型先跑 `direct` 再跑 `rsi`。两组都用原生会话、同一参考和相同格式的反馈；只有 `rsi` 可检索托管知识。结果描述这次固定顺序的对照，不证明完全盲测、实际模型路由或因果关系。

**执行前**，按 `max_execution_s` 预留连续窗口，另留准备和清理时间。需要已分配四卡的 Linux Ascend 环境、匹配 v0.34.0 的引擎依赖、Git、curl、FFmpeg、ffprobe、pytest、ruff、Codex 沙箱和支持 `--type=db` 的 `msprof`。
使用隔离账户，安全注入 `INFERRSI_CODEX_BASE_URL` 和 `INFERRSI_CODEX_API_KEY` 或 `YIBU_API_KEY`。在独立进程运行，需支持 Linux 子进程托管及读取 `/proc/thread-self/children`。

```bash
export H3_REPO=/path/to/clean-vllm-omni H3_MODEL=/path/to/MiniMax-H3
"${compare[@]}" --output "${OUT:?指定新目录}" --deadline "${CUTOFF:?扣除清理余量后的 Unix 截止秒数}" --run
```

先看 `$OUT/matrix.md`，逐轮证据见 `$OUT/matrix.json`。`python3 -B tests/e2e/h3_matrix.py --report-only "$OUT"` 只复核留存记录，不运行候选或重发请求。请保留私有工作区和原始媒体，不要公开整个运行目录。

## 原生环境

仅手动运行且不用容器时需要。确保能导入 InferRSI 和引擎依赖，并有 Git、curl、ffprobe 及支持 `psnr`、`ssim`、`pcm_f64le` 的 FFmpeg。下例使用 canhazgpu；CUDA 换用 `gpu` 和匹配的运行环境。

```bash
work=$(mktemp -d)
source="$work/source" model="${H3_MODEL:?请先设置模型根目录}" reference="$work/base" engine="$work/engine"
git clone https://github.com/vllm-project/vllm-omni.git "$source"
git -C "$source" switch --detach 06a28821a7f72bdb436c3df656b10f67fded0846
lease=(npu run --gpus 4 --gpu-ids "${H3_GPU_IDS:?填写四张获准申请的物理卡号，逗号分隔}" --timeout 90m --wait 60m --)
eval_prefix="${lease[*]}"
"${lease[@]}" python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$source" --model "$model" --output-dir "$reference"
```

### 初始化会话

仅用于原生环境或容器 `--shell`。每次评估留出排队、运行和清理时间。若有交付目标，在生成 `eval_args` 时追加 `--target-speedup "$TARGET_SPEEDUP"`，独立复测也使用同一目标。

```bash
session="$work/session"
eval_args=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
  --repo "$source" --model "$model" --reference "$reference")
python3 -B -m inferrsi session start benchmark minimax-h3-t2va \
  --session "$session" --rounds 2 --condition current-agent-with-rsi \
  --max-minutes 540 --evaluation-timeout-seconds 9300 --final-reserve-seconds 9300 \
  --evaluation-prefix "$eval_prefix" --evaluation-args "$eval_args"
git clone --quiet --no-local "$source" "$engine"
```

## 诊断与提交

用参考计时或本轮实测写出 `$work/diagnosis.txt`，设定 `bottleneck`。按[诊断流程](optimization-benchmarks.md#diagnose-the-bottleneck-and-propose-a-change)记录后，在 `$engine` 内修改代码，设定 `hypothesis` 和 `strategy`。每轮打包相对初始提交的**累计**改动；若使用了检索结果，提交时附上 `--knowledge-ref` 回执。

```bash
ir=(python3 -B -m inferrsi session)
"${ir[@]}" diagnose --session "$session" --bottleneck "$bottleneck" --evidence "$work/diagnosis.txt"
git -C "$engine" add -A -- vllm_omni
if [[ -e "$engine/.h3-serve.json" ]] || git -C "$engine" ls-files --error-unmatch -- .h3-serve.json &>/dev/null; then
  git -C "$engine" add -A -- .h3-serve.json
fi
git -C "$engine" diff --cached --no-renames HEAD -- vllm_omni .h3-serve.json > "$work/engine.patch"
python3 -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' < "$work/engine.patch" > "$session/work/candidate.py"
"${ir[@]}" round --session "$session" --candidate "$session/work/candidate.py" \
  --hypothesis "$hypothesis" --strategy "$strategy"
```

读完上轮结果再做下一轮。完成后运行 `"${ir[@]}" final --session "$session"`，查看 `$session/summary.json` 和 `final/`。容器内执行 `exit` 后，宿主结果在 `$work/run/result/session/`。

## 独立复测

`session final` 复测选中的版本。另测指定补丁时，把 `CANDIDATE` 设为该 `candidate.py` 的路径。
容器方式在宿主运行 `bash "$runner" "$work/retest" "$CANDIDATE" "$work/base/result"`。原生方式如下；只诊断时追加 `--diagnostic-only` 并换新目录，不计分。

```bash
"${lease[@]}" python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$source" --model "$model" --reference "$reference" --candidate "$CANDIDATE" --output-dir "$work/retest-native"
```

## 如何读结果

| 自动对照结果 | 含义与下一步 |
| --- | --- |
| `improved` / `target_not_reached` | 独立终测有提升，前者达标，后者未达标。搜索时未达标的有效提升仍可晋级。 |
| `no_improvement` | 搜索选中的候选在独立终测中与基线持平（1.0×）。保留成绩并继续下一组，不算组间收益。 |
| `baseline_retained` / `final_rejected` | 留用基线或终测明确拒绝；保留记录并继续下一组，不算组间收益。 |
| `INCONCLUSIVE` | 证据不足，该轮占一次尝试，自动对照停止。先核对调度器、进程和 `session status`，不要盲目重投。 |

- **诊断**：每轮单独采集当前保留版本，含启动和每场景一次请求。四卡数据不全时算子耗时未知，不影响已验证成绩；超时或清理不明则停止。
- **成本**：单组总耗时已含诊断和终测。`--rate-card` 按模型提供 `source`、`currency`、`input_per_million`、`cache_read_per_million`、`output_per_million`。只估算完整上报的 Codex 调用，缓存不重复计费；缺证或记录变化的部分记为未知，不等同账单。
- **升级**：v2 固定 vLLM-Omni v0.34.0，Ascend 与 CUDA 均需重建参考。v1 继续用原冻结题包回放。
- **排障**：容器失败先看 `exit-code` 和 `runner.log`；拷贝失败时保留容器。独立评测看 `result.json`，退出码 0 表示评测完成，不代表达到目标；2 表示候选被拒，1 表示运行或参考异常。
