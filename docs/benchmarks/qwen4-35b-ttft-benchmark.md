# Qwen4-35B-A3B 128K 冷 Prefill TTFT 优化任务（vLLM-Ascend）

这是一个面向真实大模型长上下文服务的优化题包，目标是在 Ascend NPU 上直接修改
**`vllm-ascend` 源码目录**，优化 **Qwen4-35B-A3B W4A8** 在单并发（C1）**128K 冷 Prefill**
场景下的首 Token 延迟（TTFT），同时保持确定性 Needle 召回完整、输出自然终止，且不劣化
Decode 阶段 TPOT（同时记录 MTP-3 下的 SSE chunk ITL 作为参考指标）。

题包位于 [`qwen4-35b-ttft-npu`](../../src/inferrsi/benchmark/tasks/qwen4-35b-ttft-npu/TASK.md)，
采用与 `qwen3-tts-npu` 一致的 `prepare / serve / collect / assess` 四阶段 CLI，发现与
`--help` 不导入 `torch`、`torch_npu`、`vllm` 或 `vllm_ascend`。

## 题包文件与职责

| 文件 | 作用 |
| --- | --- |
| `benchmark.py` | 题包可执行入口：冻结策略、128K 提示词校准与 SSE 计时采集、离线验收判定 |
| `baseline.py` | 校验模型资产与 NPU 分配、计算 `vllm-ascend` 源码树摘要、通过 `PYTHONPATH` 隔离启动 `vllm serve` |
| `task.json` | 硬件基线配置（`hardware_profiles`：`a2` 默认，预留 `a3` / `a5`）、模型版本与测量口径 |
| `model-assets.json` | `Eco-Tech/Qwen4-35B-A3B-w4a8`（rev `2b3c6317`）全部 37 个文件的字节数与 SHA256 清单 |
| `workload.jsonl` | 6 条中英文 128K Needle-in-a-Haystack 用例规格（早/中/晚位置各 2 条，`temperature=0`） |
| `TASK.md`、`sources.json`、`LICENSE` | 任务边界、上游来源溯源与 Apache-2.0 许可 |

## 硬件 Profile 与扩展预留

`task.json` 通过 `hardware_profiles` 管理不同 Ascend 硬件基线，仓库内不写死私有主机名、
IP、个人路径或默认加速比门槛：

- **`a2`（默认）**：Ascend A2 系列，TP2 × DP1 + Expert Parallel，权重
  `Eco-Tech/Qwen4-35B-A3B-w4a8`（基于 `Qwen/Qwen4-35B-A3B` 由 Ascend `msModelSlim 26.1.0`
  commit `7889bce0` 量化，权重许可为 Apache-2.0，与题包代码 `LICENSE` 独立），上游参考镜像标签
  `quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0`（及教程标签
  `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`；正式验收实验应在 acceptance issue 中固定不可变
  镜像 digest 与基线 `vllm-ascend` commit SHA），沿用上游 `Qwen4-35B-A3B.md` A2 系列环境变量
  与 `vllm serve` 启动参数（32 GiB 卡显存适配见下方说明）。
- **`a3`（预留，未验证，默认 fail-closed）**：Ascend A3 系列，TP2 × PP1 × DP1 + EP，
  `VLLM_USE_V2_MODEL_RUNNER=1`，`--block-size 1024`。`prepare` 与 `serve` 默认拒绝选择
  `reserved_unverified` 配置，仅在显式传入 `--allow-unverified-profile` 时放行实验性联调。
- **`a5`（预留，未验证，默认 fail-closed）**：Ascend 950DT / A5 系列，TP1 × DP1，权重
  `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`，`--tokenizer-mode qwen4`，`--mamba-ssm-cache-dtype bfloat16`，
  默认同样 fail-closed。

## 防作弊与评测口径

- **主指标**：客户端流式 SSE `time.perf_counter_ns()` 测得的 C1 128K 冷 Prefill 中位数 TTFT
  （HTTP 发出到首个非空 token delta），严格区分 warmup 与 measured 请求；同卡独立进程顺序
  执行，并支持传入多组配对目录完成 AB/BA 汇总。
- **防 Prefix Cache 假命中**：每条 warmup 与 measured 请求在用户输入最前端注入唯一高熵
  `PREFIX_NONCE`，所有 profile 启动参数默认包含 `--enable-prompt-tokens-details`，并在采集
  与离线验收中**强制要求**服务端返回非负整数 `usage.prompt_tokens_details.cached_tokens <= max_cached_prefix_tokens`
  （默认 64；缺失或为 `null` 一律失败 / `INCONCLUSIVE`），同时校验 `prompt_head_sha256` 唯一性。
- **真实 128K 长度校准**：默认使用本地 `Qwen4Tokenizer`（`--tokenizer-mode hf`）校准每条提示词
  至 `131072 ± 512` token，并与服务端返回的 `usage.prompt_tokens` 双向交叉校验。
- **正确性与 Decode TPOT 守卫**：在 128K 上下文前（~12%）、中（~50%）、后（~88%）嵌入高熵确定性
  Needle 确认码（`temperature=0`，关闭冗余 thinking），要求 `finish_reason == "stop"` 且召回达标；
  `assess` 强卡控 Decode **TPOT（`tpot_median_ms`，`--max-tpot-regression-pct`）**退化上限，
  并保留 MTP-3 下每 chunk 间隔 `chunk_itl_median_ms` 作为信息性次级指标。

## 冻结、启动、采集与离线验收

```bash
# 1. 冻结题包与本次实验显式门槛
inferrsi benchmarks run qwen4-35b-ttft-npu prepare \
  --output-dir <new-prepared-dir> \
  --profile a2 --concurrency 1 --warmups 1 \
  --target-prompt-tokens 131072 --prompt-token-tolerance 512 \
  --max-cached-prefix-tokens 64 \
  --min-improvement-pct <gain-gate> \
  --max-tpot-regression-pct <decode-tpot-gate> \
  --min-needle-recall 1.0

# 2. 在调用方分配的 2 张空闲 Ascend NPU 上以全新进程启动基线或候选 vllm-ascend
#    （32 GiB 910B4 卡请双侧一致追加 --max-model-len 524288）
ASCEND_RT_VISIBLE_DEVICES=0,1 \
inferrsi benchmarks run qwen4-35b-ttft-npu serve \
  --prepared <prepared-dir> \
  --model-path <local-qwen4-w4a8-dir> \
  --vllm-ascend-dir <baseline-or-candidate-vllm-ascend-dir> \
  --port <port> \
  --identity-output <new-identity.json>

# 3. 采集 C1 128K 冷 Prefill SSE 计时与 Needle 召回
inferrsi benchmarks run qwen4-35b-ttft-npu collect \
  --prepared <prepared-dir> \
  --endpoint http://127.0.0.1:<port>/v1/chat/completions \
  --model qwen4-35B \
  --tokenizer-path <local-qwen4-w4a8-dir> \
  --timeout-seconds 600 \
  --output-dir <new-trial-dir>

# 4. 离线复核（支持单组或 AB/BA 多组配对目录）
inferrsi benchmarks run qwen4-35b-ttft-npu assess \
  --prepared <prepared-dir> \
  --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
  --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
  --baseline-identity <baseline-identity.json> \
  --candidate-identity <candidate-identity.json>
```

`assess` 强制要求同时传入 `--baseline-identity` 与 `--candidate-identity`（校验 `serve_args`、
`devices`、`launcher_sha256`、`allow_unverified_profile` 以及不含 `PYTHONPATH` /
`ASCEND_RT_VISIBLE_DEVICES` 后的 `env_overrides` 一致性），在缺失/篡改证据、缺失身份文件、
基线与候选启动参数或环境变量不一致、缺失 `cached_tokens` 字段、基线 Needle 召回不达标或触发
前缀缓存假命中时返回 `INCONCLUSIVE`（退出码 `2`）；
候选未满足 TTFT 加速、Needle 召回或 Decode TPOT 退化门槛时返回 `FAIL`（退出码 `1`）；
全部通过后输出可用 `speedup` 并返回 `PASS`（退出码 `0`）。

## Ascend A2 实机基线环境适配说明（非优化 Campaign 验收）

在 2× Ascend 910B4（单卡 32 GiB HBM，aarch64；CANN 9.3.0，PyTorch 2.13 / `torch_npu` 2.13，`vllm` 0.35.0，`vllm-ascend` `e1ee54b6c`）上完成了题包全链路基线联调（仅证明基线可运行与口径闭环，不构成任何优化 `PASS` 或加速主张）：

- **32 GiB vs 64 GiB A2 显存适配**：TP2 下 W4A8 权重单卡占用约 `13.45 GiB`（PLE n-gram 嵌入表 offload 到主机锁页内存，每 rank 约 `9.54 GiB`），32 GiB 卡 `gpu_memory_utilization=0.90` 后可用 KV Cache 约 `10.36 GiB`（估算最大上下文约 `889,344` token），不足以直接启用官方 64 GiB A2 默认的 `--max-model-len 1048576`（需 `12.16 GiB` KV Cache）。在 32 GiB A2 卡上通过 `serve --max-model-len 524288`（基线与候选双侧一致，`assess` 会校验 `serve_args` 一致性）即可稳定覆盖 128K 请求；额外启动参数可使用 `--extra-serve-arg=<flag>` 透传。
- **实测基线观测（`--max-model-len 524288`，1 warmup + 6 measured 128K 用例）**：
  - Warmup 首请求含 128K 首次 kernel 编译（TTFT 约 `83.75 s`），验证了显式分离 warmup 与 measured 的必要性；
  - 6 条实测请求（中英文 × 前/中/后深度）`usage.prompt_tokens` 为 `131,058–131,096`（与本地 `Qwen4Tokenizer` 校准值 0 误差），Needle 召回 `6/6`（100%），`finish_reason == "stop"`，服务端 Prefix Cache 命中率持续为 `0.0%`；
  - C1 冷 Prefill 128K TTFT 中位数 `17,073.15 ms`（区间 `17,035.23–17,090.76 ms`，均值 `17,070.59 ms`，P95 `17,087.98 ms`），MTP-3 下 Decode TPOT 中位数 `10.31 ms/token`（chunk ITL 中位数 `30.36 ms`）。注：上述 6 条实机采集发生在向 `serve_args` 默认追加 `--enable-prompt-tokens-details` 之前，当时由 vLLM Engine 日志确认 Prefix Cache 命中率为 `0.0%`；随后已核验 vLLM `cli_args.py` / `chat_completion/serving.py` 与 `output_processor.py` 并在全部 profile 中默认启用 `--enable-prompt-tokens-details` 以强制返回整型 `cached_tokens`。
- **未验证边界**：`a3` 与 `a5`（950DT / `w4a8-mxfp`）profile 以及 64 GiB A2 原生 `1048576` 上下文尚未在对应硬件上实机验证，当前标记为 `reserved_unverified`。

## 对接多轮 RSI 优化（`session start project`）

由于优化对象是 `vllm-ascend` 目录（`candidate_kind: "directory"`），可直接通过
`inferrsi session start project --repo <vllm-ascend-checkout> --include vllm_ascend --comparison abba`
驱动多轮搜索：协议脚本在每轮分别使用基线与候选目录调用 `serve --vllm-ascend-dir`、等待
`/v1/models` 就绪、运行 `collect` 并输出 `assess` 判定与中位数 TTFT。
