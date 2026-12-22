# MiniMax-H3 T2VA 端到端优化（vLLM-Omni）

和 Qwen-Image HTTP 一样，先生成一次干净基线，再用累计补丁进行 `round`，最后独立复测。
[任务规则](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md)和
[请求配置](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json)随会话冻结。
8 步和 50 步的 HTTP 耗时中位数都不得超过各自的初始参考；音画校验通过后，取两个加速比中较小的一个。

## 准备

从 InferRSI 仓库根目录执行。仅使用可信引擎、镜像和补丁。模型适用
[MiniMax H3 Community License](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/NOTICE.md)，不随题包分发。
已有权重时，把 `H3_MODEL` 设为包含 `FL2VA/` 的根目录并跳过下载。测量前会逐文件检查
[81 个 SHA-256](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/model-assets.json)。

```bash
work=$(mktemp -d)
export H3_HOST_ID=host-a2-01  # 每台宿主使用唯一、稳定、非敏感的小写代号
export H3_REPO="$work/source" H3_MODEL="$work/weights" H3_RUNTIME="$PWD/src"
git clone https://github.com/vllm-project/vllm-omni.git "$H3_REPO"
git -C "$H3_REPO" switch --detach ddb644a2d157af48fbddad33ca4e112cd8918763
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'FL2VA/**' --local-dir "$H3_MODEL"
```

选择下面一种方式。同一会话的宿主、运行环境和四张物理卡的顺序必须一致。由调度器分配设备，
不要手改可见卡号。Ascend 通过 ACL 解析物理卡，不能只比较容器内的逻辑编号。

## A. Ascend A2 容器

需要 ARM64 宿主、驱动、Docker、canhazgpu 及其宿主 socket。
[runner](../../tools/experiments/minimax_h3_container.sh) 离线运行，只读挂载引擎、权重、InferRSI 和已有参考。
使用官方镜像的固定摘要，不需要单独发布镜像。镜像摘要不代表已验证容器启动。

```bash
export H3_IMAGE=quay.io/ascend/vllm-omni:v0.35.0rc1@sha256:cb5812d9363863473c7a78c7a9036d53c1306c8fc7614981cbdc18f004a3419a
runner=tools/experiments/minimax_h3_container.sh
bash "$runner" --check-image "$H3_IMAGE"
bash "$runner" "$work/base"
bash "$runner" "$work/run" --shell "$work/base/result"
```

基线默认请求四卡，也可用 `H3_GPU_IDS` 指定顺序。重测从参考读取物理卡序，运行环境绑定实际镜像 ID。
仅在驱动确实要求且允许授予容器广泛宿主权限时才设置 `H3_PRIVILEGED=1`。交互 shell 本身不占卡。
在容器内执行以下设置后跳到「会话」：

```bash
source=/opt/source model=/weights reference=/input/baseline
work=/work/result engine=/work/engine eval_prefix="$H3_EVAL_PREFIX"
```

## B. 原生 Ascend 或 CUDA

环境需能导入 InferRSI 和引擎依赖，并有 Git、curl、ffprobe 及支持 `psnr`、`ssim`、`pcm_f64le` 的 FFmpeg。
以下是 canhazgpu 示例。CUDA 将 `npu` 换为 `gpu` 或等价调度器；官方参考镜像为
`vllm/vllm-omni:v0.35.0rc1@sha256:96edb2085619e274ea1453e9b6b20ddbb728cee306fe1a49e510e20ba2aa4caf`。

```bash
source="$H3_REPO" model="$H3_MODEL" reference="$work/base-native" engine="$work/engine"
gpu_ids=0,1,2,3  # 替换为调度器允许申请的物理卡号
lease=(npu run --gpus 4 --gpu-ids "$gpu_ids" --timeout 90m --wait 60m --)
eval_prefix="${lease[*]}"
"${lease[@]}" python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$source" --model "$model" --output-dir "$reference"
```

## 会话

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
git -C "$engine" switch --detach ddb644a2d157af48fbddad33ca4e112cd8918763
```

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

查看输出的 `result.json` 和 `raw/`。只有进入质量阶段才会生成 `quality.json`。
评测进程退出码：0 完成、2 候选被拒、1 基础设施或参考失败。
