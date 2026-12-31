# Qwen4-35B-A3B 128K 冷 Prefill TTFT 优化任务（vLLM-Ascend）

这是一个面向真实大模型长上下文服务的优化题包，目标是在 Ascend NPU 上直接修改
**`vllm-ascend` 源码目录**，优化 **Qwen4-35B-A3B W4A8** 在单并发（C1）**128K 冷 Prefill**
场景下的首 Token 延迟（TTFT），同时保持确定性 Needle 召回完整、输出自然终止。
搜索和独立复测均要求 Decode 阶段的 TPOT 中位数相对基线的退化幅度不超过本次设定的上限。
MTP-3 下的 SSE chunk ITL 仅作参考。

题包位于 [`qwen4-35b-ttft-npu`](../../src/inferrsi/benchmark/tasks/qwen4-35b-ttft-npu/TASK.md)，
提供 `prepare / serve / collect / assess / verify-baseline / evaluate` CLI 以及原生多轮迭代协议
`optimization.py`（已注册在 `inferrsi benchmarks list --iterative`，可直接运行
`inferrsi session start benchmark qwen4-35b-ttft-npu`），发现与 `--help` 仅依赖标准库，
不导入 `torch`、`torch_npu`、`vllm` 或 `vllm_ascend`。

## Buildkite 双卡运行

在受信任的 Buildkite 夜间构建中设置以下变量。Qwen4 与 Qwen-Image 同属
`test-nightly.yml` 的 `RSI Test` 组。未启用 Qwen4 时，无需设置它的镜像和基线参数。

```dotenv
NIGHTLY=1
BENCHMARK_TASKS=qwen4-35b-ttft-npu
```

省略 `BENCHMARK_TASKS` 时同时启用两个任务。Qwen4 的 CPU 构建任务使用
`tests/e2e/qwen4_ttft/Dockerfile` 从参考镜像内的 vLLM-Ascend 安装信息解析源码提交，
无法唯一确认时停止构建。编译对应提交后推送到 SWR，缓存标签为
`build-cache-arm64-qwen4-ttft`。四个优化任务在 `910B4_2` 队列按推送摘要拉取，
无需手填 `QWEN4_TTFT_IMAGE`。镜像内 `/workspace/vllm-ascend` 是包含构建产物的干净 Git 工作树。
调度侧通过 `ASCEND_VISIBLE_DEVICES` 提供两张卡。模型须提前放在共享模型目录的
`Qwen4-35B-A3B-w4a8` 子目录，运行时完整校验题包资产清单。
可用 `QWEN4_TTFT_MODEL` 覆盖本地权重路径。CI 从
`tests/e2e/qwen4_ttft/acceptance.json` 读取验收要求，指标文件同时记录源码提交、镜像摘要和门槛。

本地单独测量基线使用 `inferrsi benchmarks run qwen4-35b-ttft-npu prepare-baseline`。
沿用下文 `prepare` 的参数，另传 `--repo` 指向干净的 vLLM-Ascend 源码目录，
`--model-path` 指向本地权重，`--output-dir` 指向尚未创建的目录。
题包检查基线提交，启动独立服务，完成采集并清理服务后校验结果。

输出目录中的 `prepared/`、`baseline/` 和 `baseline-identity.json` 分别供优化会话的
`--prepared`、`--reference-trial` 和 `--reference-identity` 使用。
`verified.json` 记录基线指标。仅完成基线校验时，性能提升结论仍为 `INCONCLUSIVE`。

## 题包文件与职责

| 文件 | 作用 |
| --- | --- |
| `benchmark.py` | 题包可执行入口：冻结策略、128K 提示词校准与 SSE 计时采集、离线验收、基线校验与单轮候选补丁评测（`evaluate`） |
| `optimization.py` | 无设备库迭代协议：冻结基线与策略哈希、校验补丁范围与签名、在 `session round` / `session final` 中离线复核与打分 |
| `baseline.py` | 校验模型资产与 NPU 分配、计算 `vllm-ascend` 源码树摘要、通过 `PYTHONPATH` 隔离并在独立 POSIX 进程组中启动与回收 `vllm serve` |
| `task.json` | 硬件基线配置（`hardware_profiles`：`a2` 默认，预留 `a3` / `a5`）、模型版本与测量口径 |
| `model-assets.json` | `Eco-Tech/Qwen4-35B-A3B-w4a8`（rev `2b3c6317`）全部 37 个文件的字节数与 SHA256 清单 |
| `workload.jsonl` | 6 条中英文 128K Needle-in-a-Haystack 用例规格（早/中/晚位置各 2 条，`temperature=0`） |
| `TASK.md`、`sources.json`、`LICENSE` | 任务边界、上游来源溯源与 Apache-2.0 许可 |

## 硬件 Profile 与扩展预留

`task.json` 通过 `hardware_profiles` 管理不同 Ascend 硬件基线，仓库内不写死私有主机名、
IP、个人路径或默认加速比门槛：

- **`a2`（默认，配置上限 `--max-model-len 524288`）**：Ascend A2 系列，TP2 × DP1 + Expert Parallel，权重
  `Eco-Tech/Qwen4-35B-A3B-w4a8`（基于 `Qwen/Qwen4-35B-A3B` 由 Ascend `msModelSlim 26.1.0`
  commit `7889bce0` 量化，权重许可为 Apache-2.0，与题包代码 `LICENSE` 独立），上游参考镜像标签
  `quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0`（及教程标签
  `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`），默认 `--max-model-len 524288`（适配 2× 32 GiB
  `Ascend 910B4` 显存预算；`524288` 为服务上下文上限，评测请求仍为 C1 128K Prefill）。
  64 GiB A2 原生 `1048576` 保留为未验证显式选项：对最终解析后的 `serve_args`（含
  `--extra-serve-arg`），超过 `524288` 默认 **fail-closed**，仅在显式 `--allow-unverified-profile`
  下放行实验性联调，且 `assess` 对任何未验证 opt-in 均返回 `INCONCLUSIVE`。
- **`a3`（预留，未验证，默认 fail-closed）**：Ascend A3 系列，TP2 × PP1 × DP1 + EP，
  `VLLM_USE_V2_MODEL_RUNNER=1`，`--block-size 1024`。`prepare` 与 `serve` 默认拒绝选择
  `reserved_unverified` 配置，仅在显式传入 `--allow-unverified-profile` 时放行实验性联调，
  且 `assess` 返回 `INCONCLUSIVE`。
- **`a5`（预留，未验证，默认 fail-closed）**：Ascend 950DT / A5 系列，TP1 × DP1，权重
  `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`，`--tokenizer-mode qwen4`，`--mamba-ssm-cache-dtype bfloat16`，
  默认同样 fail-closed，且 `assess` 返回 `INCONCLUSIVE`。

题包不全局钉死某一个 `vllm-ascend` 版本；每次正式 A/B 必须在 `prepare` 中显式固定不可变镜像
`--image-digest`（`sha256:<64-hex>`）与干净的 40 位 `--baseline-vllm-ascend-commit`，并在每轮
`serve` / `collect` / `assess` 中强制留痕与核对。

## 防作弊与评测口径

- **主指标**：客户端流式 SSE `time.perf_counter_ns()` 测得的 C1 128K 冷 Prefill 中位数 TTFT
  （HTTP 发出到首个非空 token delta），严格区分 warmup 与 measured 请求；同卡独立进程顺序
  执行，并支持传入多组配对目录完成 AB/BA 汇总。
- **关闭前缀缓存**。所有 TTFT profile 都用 `--no-enable-prefix-caching` 启动基线和候选服务，
  禁止通过 `--extra-serve-arg` 重新开启。保留 `--enable-prompt-tokens-details`，采集和离线验收
  均要求每条预热和计时请求的 `usage.prompt_tokens_details.cached_tokens` 为非负整数，默认上限为 0。
  每条请求仍带唯一的 `PREFIX_NONCE`，并校验 `prompt_head_sha256` 唯一性。
  使用新配置时须重新冻结题包并采集基线。
- **真实 128K 长度校准**：默认使用本地 `Qwen4Tokenizer`（`--tokenizer-mode hf`）校准每条提示词
  至 `131072 ± 512` token，并与服务端返回的 `usage.prompt_tokens` 双向交叉校验。
- **正确性与 Decode TPOT 守卫**：在 128K 上下文前（~12%）、中（~50%）、后（~88%）嵌入高熵确定性
  Needle 确认码（`temperature=0`，关闭冗余 thinking），要求 `finish_reason == "stop"` 且召回达标；
  `assess` 强卡控 Decode **TPOT（`tpot_median_ms`，`--max-tpot-regression-pct`）**退化上限，
  并保留 MTP-3 下每 chunk 间隔 `chunk_itl_median_ms` 作为信息性次级指标。

## 冻结、启动、采集与离线验收

```bash
# 1. 冻结题包、不可变镜像 digest、基线 vllm-ascend commit 与本次实验显式门槛
inferrsi benchmarks run qwen4-35b-ttft-npu prepare \
  --output-dir <new-prepared-dir> \
  --profile a2 \
  --image-digest sha256:<64-hex-image-digest> \
  --baseline-vllm-ascend-commit <40-hex-baseline-commit> \
  --concurrency 1 --warmups 1 \
  --target-prompt-tokens 131072 --prompt-token-tolerance 512 \
  --max-cached-prefix-tokens 0 \
  --min-improvement-pct <gain-gate> \
  --max-tpot-regression-pct <decode-tpot-gate> \
  --min-needle-recall 1.0

# 2. 在调用方分配的 2 张空闲 Ascend NPU 上以全新进程启动基线或候选 vllm-ascend
ASCEND_RT_VISIBLE_DEVICES=0,1 \
inferrsi benchmarks run qwen4-35b-ttft-npu serve \
  --prepared <prepared-dir> \
  --model-path <local-qwen4-w4a8-dir> \
  --vllm-ascend-dir <baseline-or-candidate-vllm-ascend-dir> \
  --port <port> \
  --identity-output <new-identity.json>

# 3. 采集 C1 128K 冷 Prefill SSE 计时与 Needle 召回（强制绑定本轮 launch identity）
inferrsi benchmarks run qwen4-35b-ttft-npu collect \
  --prepared <prepared-dir> \
  --service-identity <new-identity.json> \
  --endpoint http://127.0.0.1:<port>/v1/chat/completions \
  --model qwen4-35B \
  --tokenizer-path <local-qwen4-w4a8-dir> \
  --timeout-seconds 600 \
  --output-dir <new-trial-dir>

# 4. 离线复核（每轮 trial 需提供对应的一份 identity 文件，支持 AB/BA 多组配对）
inferrsi benchmarks run qwen4-35b-ttft-npu assess \
  --prepared <prepared-dir> \
  --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
  --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
  --baseline-identity <baseline-identity-1.json> [<baseline-identity-2.json> ...] \
  --candidate-identity <candidate-identity-1.json> [<candidate-identity-2.json> ...]
```

`assess` 强制要求每一轮 baseline 与 candidate trial 均提供对应的 `--baseline-identity` /
`--candidate-identity`（逐轮核对 `result.json` 中的 `service_identity_sha256`、`model_source == "local_directory"`、
全量字节 SHA-256 模型校验 `model_assets.mode == "full"` 且双臂一致、`image_digest`、
干净的 `baseline_vllm_ascend_commit`、臂内一致的 `source_tree_sha256`、`serve_args`、
`devices`、`launcher_sha256` 以及不含 `PYTHONPATH` / `ASCEND_RT_VISIBLE_DEVICES` 后的
`env_overrides`），并依据纳秒时间戳与 `completion_tokens` 独立重算 TTFT 与 Decode TPOT。
`serve` 默认执行 `--verify-assets full` 对 `model-assets.json` 全部 37 个文件（含 14 个 `.safetensors`
分片，约 48.9 GB，NVMe 实测约 1–2 分钟）逐字节比对 SHA-256；真实启动会在子进程 `/v1/models`
就绪后启动绑定该子进程存活状态的本地会话证明端点，再原子写出带 `launch_mode="live"`、
唯一 `launch_session_id`、`session_attestation_url`、`launch_pid` 与 `readiness` 的正式
identity（启动失败则不写正式 receipt，子进程退出或重启时证明端点立即关闭），而 `--dry-run`
仅写出 `launch_mode="dry_run"` 预演计划，无法进入 `collect` 或通过 `assess`。`collect` 会校验
`--endpoint` 的 host/port 与 live identity 一致、实时探测 `/v1/models` 写入 `endpoint_readiness`，
并在采集前后向该次启动的会话证明端点发起挑战应答（写入 `session_continuity`），拒绝沿用
重启前旧 receipt；`assess` 亦要求各轮 trial 拥有互异的 `launch_session_id`。本地调试虽可通过 `--verify-assets metadata|none` 跳过分片哈希，
但 `assess` 会将其一律判为 `INCONCLUSIVE`。缺失/篡改证据、提交 `dry-run` 计划、缺失就绪证明或端口错配、
模型未全量 SHA-256 校验或双臂模型来源不一致、轮次与 launch identity 不匹配、时间戳与 TTFT/TPOT 不一致、
缺失整型 `cached_tokens`、基线 Needle 召回不达标、触发前缀缓存假命中或使用 `--allow-unverified-profile`
opt-in 时一律返回 `INCONCLUSIVE`（退出码 `2`）；候选未满足 TTFT 加速、Needle 召回或 Decode TPOT 退化门槛时返回
`FAIL`（退出码 `1`）；全部通过后输出可用 `speedup` 并返回 `PASS`（退出码 `0`）。

## Ascend A2 显存适配说明与作者历史单臂观测（未独立复核，非 Qualification）

本任务文档仅说明题包设计、离线 CPU 校验与硬件配置边界，**不**主张 Ascend A2 实机基线 qualification 或任何优化 `PASS` / 加速结论。以下为作者早期在 2× 32 GiB `Ascend 910B4` 环境联调阶段的**历史单臂观测记录**（运行于旧启动路径，早于 `--verify-assets full` 默认值、`launch_mode="live"` 就绪拆分、`session_continuity` 证明及异常退出回收逻辑；该旧路径的原始 SSE 流与逐请求 receipt 未附带在公开仓库中，未经独立复核，不计入本 PR 的 qualification 证据）：

- **32 GiB vs 64 GiB A2 显存 sizing 参考**：作者联调观测到 TP2 下 W4A8 权重单卡占用约 `13.45 GiB`（PLE n-gram 嵌入表 offload 到主机锁页内存，每 rank 约 `9.54 GiB`），32 GiB 卡 `gpu_memory_utilization=0.90` 后可用 KV Cache 约 `10.36 GiB`（估算最大上下文约 `889,344` token），不足以直接启用 64 GiB A2 的 `1048576`（需 `12.16 GiB` KV Cache）。因此默认 `a2` 使用 `--max-model-len 524288`（作为服务上下文上限，单条评测请求仍为 C1 128K Prefill），并在 `baseline.py` 与 `assess` 中对超过 `524288` 的解析结果默认 fail-closed。
- **作者报告的历史旧启动路径单臂观测（未独立复核，不计入 qualification）**：
  - 早期使用 `--verify-assets metadata` 与旧启动路径运行 `a2`（`--max-model-len 524288`、`--enable-prompt-tokens-details`）时，作者报告首次 kernel 编译 warmup TTFT 约 `83.75 s`，编译缓存热态下的独立新进程 warmup TTFT 约 `17.40 s`，6 条 128K 中英文请求中位数 TTFT 约 `17.07 s`、MTP-3 下 Decode TPOT 中位数约 `10.74 ms/token`，Needle 召回 6/6；另对本地 37 个权重文件（48.92 GB）单独执行 `baseline.verify_assets(..., mode="full")` 耗时约 `98.5 s`。
  - 正式 A2 基线 qualification 与任意 A/B 对比须在当前已合入的启动与会话证明合同下重新实机采集，并将脱敏后的原始逐请求证据留存至对应 campaign 的 `trace/evidence/<campaign-id>/`。
- **未验证边界**：`a3` 与 `a5`（950DT / `w4a8-mxfp`）profile 以及 64 GiB A2 原生 `1048576` 上下文尚未在对应硬件上实机运行，均默认 fail-closed 且在 `assess` 中返回 `INCONCLUSIVE`。

## 原生多轮迭代优化（`session start benchmark`）

本题包已内置 `optimization.py`（`has_iterative_protocol == true`），可通过
`inferrsi benchmarks list --iterative` 发现，并直接使用 Harness 管理多轮优化、知识检索、
淘汰留痕与独立 `session final` 复测。先运行一次 `prepare` 与干净基线 `serve` + `collect`
得到 `<prepared-dir>`、`<baseline-dir>` 与 `<baseline-identity.json>`，然后启动迭代会话：

```bash
inferrsi session start benchmark qwen4-35b-ttft-npu \
  --session <session-dir> \
  --condition current-agent-with-rsi \
  --rounds <N> --max-minutes <M> --evaluation-timeout-seconds <T> \
  --evaluation-args '--prepared <prepared-dir> --repo <vllm-ascend-repo> --model-path <local-qwen4-w4a8-dir> --reference-trial <baseline-dir> --reference-identity <baseline-identity.json>'
```

每轮候选以相对钉死基线提交的累积 Git 补丁提交至 `work/candidate.py`（编码为单个 Python 字符串字面量
`repr(patch_text)`，评测器仅以 `ast.literal_eval` 按数据解析，永不执行其中代码），且补丁严格限定于
`vllm_ascend/` 目录内（禁止符号链接、子模块及编译产物）。每轮 `session round` 与 `session final`
会在隔离临时克隆（`git clone --shared`）中打补丁、将 `vllm_ascend/` 下被 gitignore 的预编译产物以普通文件
方式暂存并把其摘要 `staged_artifacts_sha256` 写入 `checkout-receipt.json`（拒绝越界或悬空符号链接）、
启动全新进程、采集 128K 指标并确认 launcher 以退出码 `0` 有序退出且 launcher 与服务进程组均已清空，再由
`optimization.py:assess` 离线复核冻结哈希、预编译产物摘要、树摘要与 `benchmark.py assess` 全量门禁。
若有序回收无法确认（如退出码 `86`、采集后 launcher 被异常杀死如 `-9`，或任意服务进程组残留），
`evaluate` 返回退出码 `86` 且不产出可晋级结果，`assess` 将其（或缺失 `cleanup_confirmed=true` 与
`launcher_exit_code=0` 的回执）拒收为不可晋级 `INCONCLUSIVE`（`launcher_cleanup_failed`）。

若使用自定义外部协议，仍可通过 `inferrsi session start project --repo <vllm-ascend-checkout> --include vllm_ascend --comparison abba` 直接调用 `prepare / serve / collect / assess`。
