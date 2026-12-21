# MiniMax-H3 T2VA 端到端优化任务（vLLM-Omni）

这道题把已合入的 nightly 协议（`trace/minimax_h3_nightly`，原 #1054）包装成和
Qwen-Image HTTP 题同一种 benchmark 题包。Agent 优化 **vLLM-Omni** 上
**MiniMax-H3** 的 text-to-video-with-audio（T2VA）服务，在保持输出视频质量的同时降低
端到端请求延迟。

硬件暂不固定：题包不写死 CUDA 或 Ascend NPU，按 `--repo` 提供的 vLLM-Omni 环境运行
（4 张卡，`task.json` 的 `serve_defaults`）。`task.json` 里两个场景沿用原协议：

- `8step`：`steps=8`，`duration=8.7`，`num_frames=209`，`fps=24`，1344×768，seed 1101。
- `50step`：`steps=50`，`duration=5.0`，`quality=lossless`，同 prompt 和 seed。

候选是一个相对固定基线版本的累计 Git patch，写成 `candidate.py` 里的单个 Python 字符串
字面量（`baseline.py` 是空 patch）；patch 只能改 `vllm_omni/`，外加仓库根可选的
`.h3-serve.json`（只允许 `serve_overridable` 里的启动参数）。评测把 patch 应用到干净
checkout，起 vLLM-Omni 服务，每个场景 1 次预热 + 3 次计时，走
`POST /v1/videos/sync`；门是

```
gate_ratio = max_i(e2e_i / reference_i / cap_i)      cap_i = 1.0
```

任何场景慢于参考即拒绝，分数是 `speedup = 1 / gate_ratio`。质量门每个场景跑两次，
对保留的参考视频算 PSNR/SSIM 并要求确定性；默认 `strict` 档（PSNR ≥ 40 dB，
SSIM ≥ 0.99），另有 `parity` 档。

## 题包文件

| 文件 | 作用 |
| --- | --- |
| `task.json` | 请求、场景、服务默认参数、cap、质量档、id 与硬件说明 |
| `TASK.md` | 交给执行 Agent 的题目说明 |
| `baseline.py` | 空 patch 初始候选 |
| `benchmark.py` | 测量入口：参考生成模式与候选测量模式，`--help` 不加载设备库 |
| `optimization.py` | 纯 CPU 协议：`validate_arguments` / `arguments` / `assess` |
| `NOTICE.md` | 来源与适配说明 |

## 生成参考目录

在目标机器上，用干净的 vLLM-Omni 基线 checkout 测一次，产物目录作为 `--reference`：

```bash
inferrsi benchmarks run minimax-h3-t2va \
  --repo <clean-vllm-omni-checkout> --model <MiniMax-H3-dir> \
  --output-dir <new-reference-dir>
```

目录里是 `reference.json`（各场景 e2e、host、设备身份、模型 revision、固定基线 commit
和保留视频路径）与 `reference/<scenario>_run1.mp4`。参考绑定到同一 host、设备租约、
workload 指纹和模型 revision；换机器或模型会被 `benchmark.py` 拒绝。

## 按轮次运行

```bash
inferrsi session start benchmark minimax-h3-t2va \
  --session <session-dir> \
  --rounds 6 --max-minutes 180 --evaluation-timeout-seconds 1200 \
  --condition current-agent-with-rsi \
  --evaluation-args '--repo <vllm-omni-checkout> --model <MiniMax-H3-dir> --reference <reference-dir>'
```

每轮把相对基线 commit 的累计改动打包成 `candidate.py` 提交；`benchmark.py` 退出码
0 为完成、2 为候选被拒（门没过或 patch 不合法）、1 为基础设施或参考失败。

完整规则见 [TASK.md](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md)。
