# MiniMax-H3 T2VA 端到端优化任务（vLLM-Omni）

这道题在四张同机卡上优化 vLLM-Omni 的 MiniMax-H3 text-to-video-with-audio
（T2VA）服务。两个场景都不得慢于固定初始参考，音视频质量通过后才计分。本页给出
一条可执行、贯通的运行示例；规则以
[TASK.md](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md) 为准，字段以
[task.json](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json) 和评测代码
为准，来源与许可见
[NOTICE.md](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/NOTICE.md)。

## 固定输入与评测契约

| 项 | 固定值 |
| --- | --- |
| 引擎 | 上游 vLLM-Omni `ddb644a2d157af48fbddad33ca4e112cd8918763`；候选是相对该提交的累计 Git patch |
| 权重 | `MiniMaxAI/MiniMax-H3` revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`；`--model` 指向含 `FL2VA/` 的模型根；[model-assets.json](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/model-assets.json) 固定 81 个 `FL2VA/**` 文件，测量入口在起服务前逐文件校验 |
| 设备 | 同一宿主、同一顺序的四张卡：4×Ascend NPU（优先 910B1）或 4×CUDA GPU，不能混用；参考绑定 host、runtime、设备身份与顺序、workload 指纹、模型 revision 和基线 commit；换宿主、换卡或换顺序必须重新生成参考 |
| 推荐镜像（可选） | Ascend A2 见下方容器命令。CUDA 参考镜像为 `vllm/vllm-omni:v0.35.0rc1@sha256:96edb2085619e274ea1453e9b6b20ddbb728cee306fe1a49e510e20ba2aa4caf`。镜像摘要来自仓库，不代表已通过实机验证。 |
| 许可 | 题包代码 Apache-2.0；MiniMax-H3 权重按 [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) 授权，不是 Apache-2.0 |

两个场景都通过 `POST /v1/videos/sync` 计时，客户端从提交请求到 MP4 落盘，每个场景
1 次预热 + 3 次计时：

| 场景 | 请求 | 计时 |
| --- | --- | --- |
| `8step` | `steps=8`、`duration=8.7`、`num_frames=209`、`fps=24`、1344×768、16:9、seed 1101、`flow_shift=12`、`audio_flow_shift=3` | 1 次预热 + 3 次 |
| `50step` | `steps=50`、`duration=5.0`、`quality=lossless`、1344×768、同 prompt 和 seed；不传 `num_frames` 和 `fps`，由服务端按 `17n+5` 对齐帧数 | 1 次预热 + 3 次 |

计分与门限：

```
gate_ratio = max_i(e2e_i / reference_i / cap_i)   cap_i = 1.0
speedup = 1 / gate_ratio
```

- 两个场景各自相对固定初始参考不得退化；任一场景超 cap 即拒绝，无分。
- 质量通过才可评分；分数取两个场景中较小的加速比（最坏场景）。
- 仅当非空补丁得分超过当前最佳成绩时才晋级，初始分为 1.0。
- `strict` 是默认音视频校验档：视频 PSNR ≥ 40 dB、SSIM ≥ 0.99、两次质量输出确定性
  （PSNR = inf）、解码 PCM 与参考音频逐字节一致；`parity` 把 PSNR/SSIM 放宽到
  30 dB / 0.90，确定性和 PCM 一致仍要求。任一场景质量失败即拒绝。
- `benchmark.py` 退出码：0 完成，2 候选被拒（门、质量或 patch），1 基础设施/参考失败。

候选只能是相对固定基线提交的累计 Git patch，以单个 Python 字符串字面量写入
`candidate.py`；patch 只允许 `vllm_omni/` 和仓库根可选的 `.h3-serve.json`（新增、
修改或删除均可）。`.h3-serve.json` 只接受 `task.json` 中 `serve_overridable` 的键和
对应的布尔开关或 VAE 并行模式；不能覆盖卡数或并行度。禁止符号链接、子模块和编译产物。

## 外层准备与调度

只运行可信镜像和已审查的补丁。容器入口还需要 Docker、`canhazgpu` 及其宿主 socket。
`work` 保存引擎、模型、基线和产物，不写进仓库。

```bash
work=$(mktemp -d)
export H3_HOST_ID=host-a2-01
export H3_REPO="$work/source"
export H3_MODEL="$work/weights"
export H3_RUNTIME="$PWD/src"
git clone https://github.com/vllm-project/vllm-omni.git "$H3_REPO"
git -C "$H3_REPO" switch --detach ddb644a2d157af48fbddad33ca4e112cd8918763
# 已有本地权重时跳过；测量入口会按 model-assets.json 校验。
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'FL2VA/**' --local-dir "$H3_MODEL"
```

`H3_HOST_ID` 是稳定、非敏感的小写 DNS label，用作参考的宿主身份；容器 runner 还把它
作为 `--hostname`，不要在不同机器上复用同一个代号。模型根必须包含 `FL2VA/`；已有
本地权重时跳过 `hf download` 即可。工具需要 `git`、`curl`、`python3`、`ffprobe`，
以及带 `psnr`/`ssim` 滤镜和 `pcm_f64le` 输出编码器的 `ffmpeg`；能读文件的精简
ffmpeg 不代表能验质量。

### 路径 A：Ascend A2 容器 runner

runner 是 [`tools/experiments/minimax_h3_container.sh`](../../tools/experiments/minimax_h3_container.sh)，
只调度 Ascend A2（4 卡）。它创建离线容器，把引擎、模型和 InferRSI 源分别只读挂到
`/opt/source`、`/weights`、`/opt/runtime`，并把每次评估放进 `npu run --gpus 4`。
`H3_TIMEOUT` 默认 `90m`，`H3_WAIT` 默认 `60m`，按需与调度器上限一致；`H3_IMAGE` 必须
带 `@sha256:...` digest 或为 `sha256:...` 镜像 ID；不要默认使用 `H3_PRIVILEGED=1`，它会授予容器广泛的宿主访问权限。
runner 从 `reference.json` 读出四个有序 `npu:<id>` 并用 `--gpu-ids` 固定
卡序；也可用 `H3_GPU_IDS=0,1,2,3` 显式指定，必须与参考一致。`H3_RUNTIME_ID` 是实际
镜像 ID，runner 用 `docker inspect` 取得、写入 `OUTPUT/image-id` 并传给评估；外层若
提供必须一致。

```bash
export H3_IMAGE=quay.io/ascend/vllm-omni:v0.35.0rc1@sha256:cb5812d9363863473c7a78c7a9036d53c1306c8fc7614981cbdc18f004a3419a
bash tests/e2e/minimax_h3/check_image.sh "$H3_IMAGE"
runner=tools/experiments/minimax_h3_container.sh
bash "$runner" "$work/base"
bash "$runner" "$work/run" --shell "$work/base/result"
```

第一条 runner 命令在调度器分配的 4 张卡上测干净基线，写出
`$work/base/result/reference.json`、`$work/base/result/reference/8step_run1.mp4`、
`$work/base/result/reference/50step_run1.mp4`，以及 `raw/`、`mp4/`、`logs/`。第二条
打开 shell，把该基线只读挂到 `/input/baseline`；shell 本身不占卡，只有
`$H3_EVAL_PREFIX` 开头的评估命令才申请 4 卡。不要在 shell 里直接起 vLLM-Omni 服务或
手改可见设备变量。

### 路径 B：原生非 Docker

原生路径在已准备好的四卡环境运行，同样要求干净且含固定 commit 的引擎、固定模型根、
`inferrsi` 可导入和上述工具。Ascend 用 `npu run`，CUDA 用 `gpu run` 或等价调度器；
由调度器设置 `ASCEND_RT_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES`，不要手改。
`gpu_ids` 是调度器分配的物理卡号。Ascend 通过 ACL 把逻辑卡映射回物理卡，不能只看
容器内的 `0,1,2,3`。重测须保持同一宿主和物理卡序。

```bash
gpu_ids=0,1,2,3
npu run --gpus 4 --gpu-ids "$gpu_ids" --timeout 90m --wait 60m -- \
  python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$H3_REPO" --model "$H3_MODEL" --output-dir "$work/base-native"
```

CUDA 把调度器换成 `gpu run --gpus 4 --gpu-ids "$gpu_ids" ... --`（或等价命令），
输出目录改为 `$work/base-cuda`；CUDA 只走原生，不由 `minimax_h3_container.sh` 调度，
官方 CUDA 镜像只是可选参考。原生 `session start/round/final` 本身不套 `npu run`；
只有 `session start` 的 `--evaluation-prefix` 为每次评估申请四卡。不要在没有调度
分配时直接运行 `benchmark.py` 或起服务。

## 会话：从基线到 final

下面的共享步骤在容器 shell（路径 A）和原生 shell（路径 B）都能执行。路径 A 中：

```bash
source=/opt/source
model=/weights
reference=/input/baseline
engine=/work/engine
session=/work/result/session
work=/work/result
eval_prefix="$H3_EVAL_PREFIX"
```

路径 B 中把同样的变量设为：

```bash
source="$H3_REPO"
model="$H3_MODEL"
reference="$work/base-native"
engine="$work/engine"
session="$work/session"
eval_prefix="npu run --gpus 4 --gpu-ids $gpu_ids --timeout 90m --wait 60m --"
```

路径 B 的 CUDA 把 `eval_prefix` 换成对应的 `gpu run ... --`。然后启动会话。示例请求
2 轮加独立 final：每次评估最多 9300 秒（排队 60m + 运行 90m + 5m 回收），3 次分配共
465 分钟；`--max-minutes 540` 包含每轮排队与运行、独立 final 预留和分析余量。
`task.json` 的 `max_rounds` 是 6，增加轮数时要同时重算总预算。

```bash
ir=(python3 -B -m inferrsi)
eval_args=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' \
  --repo "$source" --model "$model" --reference "$reference")
"${ir[@]}" session start benchmark minimax-h3-t2va \
  --session "$session" --rounds 2 --condition current-agent-with-rsi \
  --max-minutes 540 --evaluation-timeout-seconds 9300 --final-reserve-seconds 9300 \
  --evaluation-prefix "$eval_prefix" \
  --evaluation-args "$eval_args"
cat "$session/frozen/TASK.md"
git clone --quiet --no-local "$source" "$engine"
git -C "$engine" switch --detach ddb644a2d157af48fbddad33ca4e112cd8918763
```

### 诊断

参考目录只读，不要写入。先读 `reference.json`、`raw/8step_measure.json`、
`raw/50step_measure.json` 和 `logs/measure_server.log`，把实测证据写入
`$work/diagnosis.txt`，再记录瓶颈：

```bash
{
  python3 - "$reference/reference.json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
print("serve_args:", json.dumps(doc.get("serve_args", {}), sort_keys=True))
for name, e2e in sorted(doc["e2e"].items()):
    print(f"{name}: reference median e2e {e2e:.3f} s")
PY
} > "$work/diagnosis.txt"
bottleneck='replace with the measured bottleneck from reference.json and the server log'
"${ir[@]}" session diagnose --session "$session" \
  --bottleneck "$bottleneck" --evidence "$work/diagnosis.txt"
```

需要知识检索时执行 `"${ir[@]}" find 'MiniMax H3 denoise' --session "$session"`，并在
round 用 `--knowledge-ref` 引用实际读取的回执。诊断测量与计分请求分开，使用独立输出
目录。

### 累计补丁与 round

在 `$engine` 中编辑。每轮把相对固定基线的累计改动打包成 `candidate.py`；下面的写法
覆盖 `.h3-serve.json` 的新增、修改，以及“上一轮已暂存、下一轮删除”的情况：

```bash
git -C "$engine" add -A -- vllm_omni
if [ -e "$engine/.h3-serve.json" ] || \
   git -C "$engine" ls-files --error-unmatch -- .h3-serve.json >/dev/null 2>&1; then
    git -C "$engine" add -A -- .h3-serve.json
fi
git -C "$engine" diff --cached --no-renames HEAD -- vllm_omni .h3-serve.json \
    > "$work/engine.patch"
python3 -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' \
    < "$work/engine.patch" > "$session/work/candidate.py"
hypothesis='describe the mechanism this round tests'
strategy='describe the change'
"${ir[@]}" session round --session "$session" \
  --candidate "$session/work/candidate.py" \
  --hypothesis "$hypothesis" --strategy "$strategy"
```

`git ls-files --error-unmatch` 在文件已跟踪时成功，因此即使文件已不存在，
`git add -A -- .h3-serve.json` 也会把删除暂存；`git diff --cached ... -- vllm_omni .h3-serve.json`
重新生成累计补丁。若初始版本没有这个文件，删除后它就不再出现在补丁中。读本轮结果和当前最佳候选，再决定下一轮。失败和退化的
候选保留为证据。

### final 与产物

```bash
"${ir[@]}" session final --session "$session"
```

`session final` 在全新进程和输出目录中独立重测选中的最佳候选；原始基线仍被选中时，
仍需检查 final 是否成功，不要把命令完成当作取得收益。

容器路径：在 shell 中执行 `exit`，runner 把 `/work/result` 拷到 `$work/run/result`；
检查 `$work/run/result/session/summary.json`、`rounds/` 和 `final/`。runner 还在
`$work/base` 和 `$work/run` 写出 `runner.log`、`image-id`、`exit-code` 等记录；拷贝失败
会保留容器和容器 ID。原生路径直接检查 `$session/summary.json`、`$session/rounds/`、
`$session/final/`。参考目录包含 `reference.json`（e2e、host、runtime_id、设备、
workload 指纹、模型 revision、基线 commit、音频摘要和视频路径）及
`reference/8step_run1.mp4`、`reference/50step_run1.mp4`。

### 独立候选重测

除了 `session final` 的独立复测，还可以用 runner 在全新容器里单独测一个已有 patch：

```bash
bash "$runner" "$work/retest" "$work/run/result/session/work/candidate.py" "$work/base/result"
```

输出在 `$work/retest/result/result.json`，同时保留 `snapshot/`、`identity.json`、
`engine.patch` 和 `raw/*.json`。只有进入质量阶段才会有 `quality.json`。原生等价命令：

```bash
npu run --gpus 4 --gpu-ids "$gpu_ids" --timeout 90m --wait 60m -- \
  python3 -B -m inferrsi benchmarks run minimax-h3-t2va \
  --repo "$H3_REPO" --model "$H3_MODEL" --reference "$work/base-native" \
  --candidate "$session/work/candidate.py" --output-dir "$work/retest-native"
```

两种入口的退出码都是 0 完成、2 候选被拒、1 基础设施/参考失败。换宿主、卡序、镜像
或模型 revision 时，旧参考会被拒绝，需要重新生成基线。
