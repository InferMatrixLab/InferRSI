# MiniMax-H3 T2VA 端到端优化（vLLM-Omni）

和 Qwen-Image HTTP 一样，先生成一次干净基线，再用累计补丁进行 `round`，最后独立复测。
[任务规则](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md)和
[请求配置](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json)随会话冻结。
v2 固定 vLLM-Omni v0.34.0，保留 `minimax-h3-t2va` 入口。8 步和 50 步的 HTTP 中位数都不得
超过各自的初始参考，`gate_ratio` 仅用于检查最差场景是否退化。音画校验通过后，非空补丁
得分为 `sqrt((ref8 / time8) * (ref50 / time50))`。空补丁最多计作基线，不利用测量波动晋级。
在候选评测参数中可另设 `--target-speedup`（有限且大于 1）。低于该目标的有效提升仍可晋级；
`target_met=false` 与候选无效不同。最终是否达标只看独立终测。未配置目标时不推断达标率。

**迁移：** 两种后端都需要按新引擎和配置重建参考。v1 仍使用原会话冻结的题包、原始参考和
最小加速比回放，不以 v2 给旧候选重新计分。

在 Ascend 上，题包在基线、候选计时、质量验证和独立复测的服务进程中
统一设置 `HCCL_DETERMINISTIC=true`，无需在宿主导出。即使种子相同，跨卡求和顺序也可能
改变音画输出。新参考将该设置写入 `serve_env` 并计入工作负载指纹；该设置不适用于 CUDA。

## 最短路径：Ascend A2 容器

需要 ARM64 Linux、四张同机可调度的 Ascend 卡、驱动、Docker、canhazgpu 及宿主 socket、
Bash、Git、Python 3、`flock` 和 `sha256sum`。从 InferRSI 仓库根目录运行，不需要在宿主安装
InferRSI、PyTorch、CANN 工具包或 FFmpeg。将模型路径替换为**包含 `FL2VA/` 的目录**。

```bash
export H3_MODEL=/path/to/MiniMax-H3
runner=tools/experiments/minimax_h3_container.sh
work=$(mktemp -d)
bash "$runner" "$work/base"                                 # 生成初始参考
bash "$runner" "$work/run" --session "$work/base/result"   # 进入已初始化的两轮会话
```

第一条 `bash` 命令自动获取固定引擎、构建本地镜像、检查依赖、申请四卡并运行两组基线。
已有模型且只需测量时，到这里即可。检查 `$work/base/exit-code`、`$work/base/runner.log` 和
`$work/base/result/reference.json`。第二条把参考只读挂载，克隆可编辑的引擎并启动标准会话，
**不自动执行候选**。进入容器后直接跳到[诊断与提交](#诊断与提交)。退出 shell 会导出结果并移除容器。

**权限：**默认非特权、使用宿主 UID。某些 A2 宿主在普通容器内会报 ACL 507899 或设备数不符。
请先检查驱动和设备映射。仅在管理员允许且镜像与代码均可信时，对获准的命令显式设置
`H3_PRIVILEGED=1`。它授予容器广泛宿主访问权限，不会自动开启。不要用它运行未经审查的补丁。

### 准备、缓存和离线复用

- 未准备模型时，请先阅读[许可](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/NOTICE.md)，
  在有网络的机器用 `hf` 下载约 144 GB 的 FL2VA 分区。权重不打进镜像；每次测量前按
  [清单](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/model-assets.json) 校验 81 个文件。

  ```bash
  hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
    --include 'FL2VA/**' --local-dir "$H3_MODEL"
  ```

- 可选 `bash "$runner" --prepare` 无需模型或卡，只准备并检查引擎和镜像。首次需访问 GitHub
  和 Quay，之后使用 `${XDG_CACHE_HOME:-$HOME/.cache}/inferrsi/minimax-h3/<revision>` 和
  Docker 构建缓存。[Dockerfile](../../tests/e2e/minimax_h3/Dockerfile) 固定官方 Ascend 镜像摘要，
  构建本地 `inferrsi-minimax-h3:local`，不向镜像仓库发布。运行阶段断网，使用实际镜像 ID。
- 离线宿主可设 `H3_REPO` 指向固定提交的独立干净 Git 仓库，`H3_IMAGE` 设为准备阶段输出的
  `sha256:…` 或带摘要的镜像名，跳过下载和构建。跨机转移时用 `docker save` / `docker load`
  和包含 `.git` 的完整引擎目录；不要复制凭据。用 `bash "$runner" --check-image "$H3_IMAGE"` 检查依赖。
- 保持同一宿主、镜像和物理卡序。默认宿主标识来自 Docker daemon；可用 `H3_HOST_ID` 覆盖为
  唯一非敏感代号。可选 `H3_GPU_IDS` 只供调度器申请物理卡，不要手改可见卡号。会话按参考卡序复测。

## 原生 Ascend 或 CUDA（可选）

环境需能导入 InferRSI 和引擎依赖，并有 Git、curl、ffprobe 及支持 `psnr`、`ssim`、`pcm_f64le` 的 FFmpeg。
以下是 canhazgpu 示例。CUDA 将 `npu` 换为 `gpu` 或等价调度器，并自行验证与 v0.34.0 匹配的环境。

```bash
work=$(mktemp -d)
export H3_MODEL=/path/to/MiniMax-H3 H3_REPO="$work/source"
git clone https://github.com/vllm-project/vllm-omni.git "$H3_REPO"
git -C "$H3_REPO" switch --detach 06a28821a7f72bdb436c3df656b10f67fded0846
source="$H3_REPO" model="$H3_MODEL" reference="$work/base-native" engine="$work/engine"
gpu_ids=0,1,2,3  # 替换为调度器允许申请的物理卡号
lease=(npu run --gpus 4 --gpu-ids "$gpu_ids" --timeout 90m --wait 60m --)
eval_prefix="${lease[*]}"
"${lease[@]}" python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$source" --model "$model" --output-dir "$reference"
```

## 手动初始化会话（原生或自定义预算）

用过 `--session` 时跳过。需要自定义轮数或超时时，在宿主改用
`bash "$runner" "$work/run" --shell "$work/base/result"`，进入容器后设 `eval_prefix="$H3_EVAL_PREFIX"`。

每次评估单独申请四卡。以下两轮加 final 的预算按每次 60 分钟等待、90 分钟运行、5 分钟回收计算。
修改 `H3_WAIT`、`H3_TIMEOUT` 或轮数时相应调整总预算，最多六轮。

```bash
ir=(python3 -B -m inferrsi)
session="$work/session"
eval_args=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' \
  --repo "$source" --model "$model" --reference "$reference")
"${ir[@]}" session start benchmark minimax-h3-t2va \
  --session "$session" --rounds 2 --condition current-agent-with-rsi \
  --max-minutes 540 --evaluation-timeout-seconds 9300 --final-reserve-seconds 9300 \
  --evaluation-prefix "$eval_prefix" --evaluation-args "$eval_args"
git clone --quiet --no-local "$source" "$engine"
git -C "$engine" switch --detach 06a28821a7f72bdb436c3df656b10f67fded0846
```

## 诊断与提交

`--session` 已设好 `$work`、`$engine`、`$reference`、`$session`；先在容器执行 `ir=(python3 -B -m inferrsi)`。
阅读 `$session/frozen/TASK.md` 和只读参考中的 `reference.json`、`raw/*_measure.json`、
`logs/measure_server.log`。按[诊断流程](optimization-benchmarks.md#diagnose-the-bottleneck-and-propose-a-change)
把实测摘要写到 `$work/diagnosis.txt`，设置 `bottleneck` 后记录一次诊断：

```bash
"${ir[@]}" session diagnose --session "$session" \
  --bottleneck "$bottleneck" --evidence "$work/diagnosis.txt"
```

在 `$engine` 中修改。每轮设置 `hypothesis` 和 `strategy`，重新打包相对初始提交的累计改动，
包括上一轮新增后本轮删除的配置文件。若用到检索结果，附上 `--knowledge-ref` 回执。

```bash
git -C "$engine" add -A -- vllm_omni
if [ -e "$engine/.h3-serve.json" ] || \
   git -C "$engine" ls-files --error-unmatch -- .h3-serve.json >/dev/null 2>&1; then
    git -C "$engine" add -A -- .h3-serve.json
fi
git -C "$engine" diff --cached --no-renames HEAD -- vllm_omni .h3-serve.json > "$work/engine.patch"
python3 -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' \
    < "$work/engine.patch" > "$session/work/candidate.py"
"${ir[@]}" session round --session "$session" --candidate "$session/work/candidate.py" \
  --hypothesis "$hypothesis" --strategy "$strategy"
```

读本轮结果后再改下一轮。最后执行 `"${ir[@]}" session final --session "$session"`，检查
`$session/summary.json`、`rounds/` 和 `final/`。容器内执行 `exit` 后，结果在宿主的
`$work/run/result/session/`；拷贝失败会保留容器和 ID 供恢复。

## 独立重测已有候选

容器在宿主执行 `bash "$runner" "$work/retest" "$work/run/result/session/work/candidate.py" "$work/base/result"`。
原生模式执行：

```bash
"${lease[@]}" "${ir[@]}" benchmarks run minimax-h3-t2va \
  --repo "$source" --model "$model" --reference "$reference" \
  --candidate "$session/work/candidate.py" --output-dir "$work/retest-native"
```

要冻结达标目标，将 `--target-speedup <倍数>` 加到会话的 `eval_args` 中；独立重测时使用同一目标。
只做分析时，在上述独立重测命令中加 `--diagnostic-only`，指定新的输出目录。每场景只发一次
请求，检查音频、布局和解码，并将候选与参考摘要写入 `diagnostic.json`。它不生成评测结果，
不能替代正式计时或质量复测。

正式评测查看输出的 `result.json` 和 `raw/`。只有进入质量阶段才会生成 `quality.json`。
完整候选需保留 `mp4/` 中两组预热、计时和质量复测共 12 份输出。离线评估也需要 FFmpeg 和
ffprobe：它校验每份摘要，重新解码音画并复算 PSNR、SSIM 和重复一致性。媒体缺失、指标不符，
或无明确失败响应且计时样本不全时，返回 `INCONCLUSIVE`，不给分，也不计为候选失败。
评测进程退出码：0 完成（含有效但未达目标的结果）、2 候选被拒、1 基础设施或参考失败。
