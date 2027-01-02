# Qwen4-35B-A3B 1P1D Decode 吞吐优化任务（vLLM-Ascend）

这是一个面向真实大模型 **1P1D（Prefill/Decode 分离）**架构的服务级优化题包，目标是在 Ascend NPU 上直接修改
**`vllm-ascend` 源码目录**，优化 **Qwen4-35B-A3B W4A8** 在高并发场景下的 **Decode 输出吞吐（`tokens/s`）**，
同时严守 Decode TPOT 延迟、TTFT P95（含 Mooncake KV 传输）、100% 请求成功率、P→D 混合 GDN+QSA 状态无损传输
（Needle 召回）与非退化输出多样性（n-gram 重复率上限）。

题包位于 [`qwen4-35b-pd-decode-npu`](../../src/inferrsi/benchmark/tasks/qwen4-35b-pd-decode-npu/TASK.md)，
提供 `prepare / serve / collect / assess / verify-baseline / evaluate` CLI 以及原生多轮迭代协议
`optimization.py`（已注册在 `inferrsi benchmarks list --iterative`，可直接运行
`inferrsi session start benchmark qwen4-35b-pd-decode-npu`），发现与 `--help` 仅依赖标准库，
不导入 `torch`、`torch_npu`、`vllm` 或 `vllm_ascend`。

## 题包文件与职责

| 文件 | 作用 |
| --- | --- |
| `benchmark.py` | 题包可执行入口：冻结策略、1P1D 并发吞吐与质量探针 SSE 采集、双端 `/metrics` 防绕过、离线验收、基线校验与单轮候选补丁评测（`evaluate`） |
| `optimization.py` | 无设备库迭代协议：冻结基线与策略哈希、限定 `vllm_ascend/`、`csrc/`、`CMakeLists.txt`、`cmake/` 补丁范围（保护 PD Proxy 与 `setup.py`）、离线复核原生重编译/编译失败、可归因候选运行时崩溃（`candidate_code_error`）与 Decode 诊断回执 |
| `baseline.py` | 统一托管 Prefill + Decode + Proxy 三进程、全量模型校验、三进程存活会话证明与 POSIX 进程组全回收 |
| `task.json` | 硬件基线配置（`hardware_profiles`：`a2` 默认 4 卡，预留 `a3` / `a5`）、模型版本与 1P1D 评测口径 |
| `model-assets.json` | `Eco-Tech/Qwen4-35B-A3B-w4a8`（rev `2b3c6317`）全部 37 个文件的字节数与 SHA256 清单 |
| `workload.jsonl` | 6 条中英文 4K 用例规格（早/中/晚 Needle 质量探针 + 非重复长文生成指令，`temperature=0`） |
| `TASK.md`、`sources.json`、`LICENSE` | 任务边界、上游来源溯源与 Apache-2.0 许可 |

## 硬件 Profile 与扩展预留

`task.json` 通过 `hardware_profiles` 对齐上游 `vllm-ascend` 官方 `Qwen4-35B-A3B.md` §5.2 的 1P1D 配置，仓库内不写死私有主机名、IP、网卡名、个人路径或默认加速比门槛：

- **`a2`（默认，4 卡，配置上限 `--max-model-len 524288`）**：Ascend A2 系列 1P1D ——
  Prefill（2 卡，TP2×PP1×DP1 + EP，`kv_producer`，`--enforce-eager`，`--enable-chunked-prefill`，`--enable-prefix-caching`）+
  Decode（2 卡，TP2×PP1×DP1 + EP，`kv_consumer`，`FULL_DECODE_ONLY`，MTP-3，预置空闲时零采集的 `--profiler-config`）+
  PD Proxy（`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`），通过
  `MooncakeConnectorV2` 与 `VLLM_USE_V2_MODEL_RUNNER=1`、`--block-size 1024`、`--enable-prompt-tokens-details` 协同运行。
  对 Prefill 或 Decode 任一侧解析后的 `--max-model-len > 524288` 默认 **fail-closed**，仅在显式
  `--allow-unverified-profile` 下放行实验性联调，且 `assess` 一律返回 `INCONCLUSIVE`。
  `tests/e2e/qwen4_pd_decode/acceptance.json` 记录端到端默认验收门槛（主指标 Decode 吞吐提升 `min_improvement_pct: 50`，即 `+50%`），
  `prepare` 仍要求显式传入 `--min-improvement-pct` 等全部门槛参数。
- **`a2-box`（Box 热更新与 `async_overlap` 专用 4 卡 1P1D profile）**：与 `a2` 同拓扑，固定
  `VLLM_WORKER_MULTIPROC_METHOD=spawn`、`enable_npugraph_ex: false`、`kv_lease_duration: 60`、
  `pull_transfer_mode: "request"`、`kv_load_failure_policy: "fail"`，Decode 侧显式固定
  `mode: 0`、`cudagraph_mode: "FULL_DECODE_ONLY"`、`cudagraph_mm_encoder: false` 与
  `--no-enable-prefix-caching`。配套 `round_execution: {"adapter": "ascend_pd_decode", "box": "auto", "async_overlap": true}`：
  纯 `vllm_ascend/` Python/Triton 补丁（`vllm_ascend/distributed/kv_transfer/` 除外）在常驻 1P1D Box 上原地热更新并重录 Decode target+MTP ACLGraph，通过只读侧观测端点提供 `/v1/models` 与 `/metrics` 并复用 UDS Decode 窗口 profiling，测完回滚基线；触及 `csrc/`、`CMakeLists.txt`、`cmake/` 或其他不可热更模块时自动安全退出常驻 Box 并回退到 4 卡 `DeviceLease` 保护下的隔离重编译/冷启三进程评测；`session final` 始终先确认常驻 Box 退出再执行独立冷态复测。由于 Box 经进程内 `PDProxy`（`proxy_mode="box_pd_proxy"`，`proxy_workers=null`，显式记录实现、哈希与并发模型）而非冷启外部脚本（`proxy_mode="external_script"`）转发请求，离线 `assess` 严禁跨代理比对（直接返回 `INCONCLUSIVE`）；开启 Box 评测时须同时冻结冷启基线（`--reference-*`，供冷启回退与独立 `session final`）与同代理 Box 基线（`--box-reference-*`，由 `python -m inferrsi.harness.executor.serving.packaged_ascend measure-pd-box-baseline` 采集），缺失同代理基线时 `box: auto` 自动退回冷启同代理评测。
- **`a3`（预留，未验证，默认 fail-closed）**：Ascend A3 系列 4 die（Prefill TP1×PP2×DP1 + Decode TP1×PP1×DP2 + Proxy）。
- **`a5`（预留，未验证，默认 fail-closed）**：Ascend 950DT / A5 系列 2 卡（Prefill TP1 + Decode TP1 + Proxy，`Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`）。

每次正式 A/B 必须在 `prepare` 中显式固定不可变镜像 `--image-digest`（`sha256:<64-hex>`）与干净的 40 位
`--baseline-vllm-ascend-commit`。

## 评测口径与防作弊门禁

- **主指标与边界定义**：
  - **`decode_span_seconds` 与 `decode_output_tok_per_s`（主指标）**：基于客户端单调时钟 SSE 时间戳，`decode_span_seconds = (max(last_token_ns) - min(first_token_ns)) / 1e9`（起于并发队列最早一条请求收到首个非空 token delta，不含初始 Prefill 与 P→D KV 传输等待；止于最后一条请求收到末个非空 token delta），主指标为 `sum(completion_tokens) / decode_span_seconds`；同时报告单 Decode 卡吞吐 `tok/s/NPU`。
  - **`wall_output_tok_per_s` 与延迟指标**：`wall_seconds` 覆盖从并发派发前至全部请求收到 `[DONE]`（含 Prefill、Mooncake KV 传输与排队），`wall_output_tok_per_s = sum(completion_tokens) / wall_seconds`；单请求 `ttft_ms = (first_token_ns - dispatch_ns) / 1e6`，`tpot_ms = (last_token_ns - first_token_ns) / 1e6 / (completion_tokens - 1)`。
  - **并发档位与汇总规则**：`--concurrency` 为 `prepare` 必填参数（推荐示例 `16, 32`），`--min-improvement-pct` 逐档位独立校验（每档均须满足 `gain_pct > 0` 且 `>= min_improvement_pct`），全部门禁通过后以各档 `candidate / baseline` 吞吐比的几何平均作为总 `speedup`。
- **工作负载与 `finish_reason` 区分**：
  - **并发吞吐队列**：输入校准至 `4096 ± 256` token，输出固定 `1024 ± 16` token（`ignore_eos=true`，严格要求 `finish_reason == "length"`），每条请求注入唯一 `PREFIX_NONCE` 并要求整数 `usage.prompt_tokens_details.cached_tokens <= max_cached_prefix_tokens`（工作负载卫生常量，默认 `64` 并冻结在 `prepare`）。
  - **确定性质量探针**：全部 6 条中英文 4K 用例以 `temperature=0, ignore_eos=false` 经由 Proxy 执行，严格要求 `finish_reason == "stop"`、早/中/晚 Needle 精确召回（验证 P→D 混合 GDN+QSA 状态传输无损），并对质量探针与吞吐输出统一重算 5-gram 重复率（`max_repetition_ratio`）。
- **真 1P1D 防绕过校验与指标语义**：`collect` 在质量探针与每个并发档位前后抓取 Prefill 与 Decode 各自的 `/metrics`；在 vLLM V1/V2 + `MooncakeConnectorV2` 下，Decode 通过外部 KV connector 加载**同一请求**自 Prefill 传来的 KV 块，即使每条请求均有唯一 `PREFIX_NONCE` 且本地 `cached_tokens == 0`，Decode 侧 `vllm:external_prefix_cache_hits_total` 仍按 `prompt_tokens - 1` 递增。`--min-external-kv-hit-ratio` 为 `prepare` 必填参数（仓库内无默认门槛），若必需指标缺失或改名则直接 fail-closed 返回 `INCONCLUSIVE`。同时 `assess` 要求基线与候选的 `proxy_script_sha256` 一致（冻结 PD Proxy 脚本），以及 P-to-P / D-to-D 参数与环境变量严格一致。
- **三进程实时会话证明与进程组回收**：`serve` 先检全部 5 个 API/KV 端口空闲，再依次启动 Prefill/Decode 与 Proxy（POSIX 下 `start_new_session=True`），确认三角色 `/v1/models` 与 Proxy `/healthcheck`（`status=="ok"` 且 Prefill/Decode 实例均 `>=1`）均就绪后，启动绑定**三进程共同存活状态**的本地会话证明端点并原子落盘 `launch_mode="live"` identity；任意角色退出/重启或启动后抛异常均按进程组 `_terminate_and_reap` 回收全部三进程及其 `vllm` worker 子孙进程。

## 冻结、启动、采集与离线验收

```bash
# 1. 冻结题包、不可变镜像 digest、基线 vllm-ascend commit 与本次实验显式门槛
inferrsi benchmarks run qwen4-35b-pd-decode-npu prepare \
  --output-dir <new-prepared-dir> \
  --profile a2 \
  --image-digest sha256:<64-hex-image-digest> \
  --baseline-vllm-ascend-commit <40-hex-baseline-commit> \
  --concurrency 16 --concurrency 32 \
  --warmup-requests 4 --warmup-output-tokens 128 \
  --target-prompt-tokens 4096 --prompt-token-tolerance 256 \
  --target-output-tokens 1024 --output-token-tolerance 16 \
  --max-cached-prefix-tokens 64 --min-external-kv-hit-ratio 0.90 \
  --min-improvement-pct <throughput-gain-gate> \
  --max-tpot-regression-pct <decode-tpot-gate> \
  --max-ttft-regression-pct <ttft-p95-gate> \
  --min-needle-recall 1.0 \
  --max-repetition-ratio 0.35

# 2. 在 4 张空闲 Ascend NPU 上以全新三进程启动 1P1D（Prefill + Decode + Proxy）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
inferrsi benchmarks run qwen4-35b-pd-decode-npu serve \
  --prepared <prepared-dir> \
  --model-path <local-qwen4-w4a8-dir> \
  --vllm-ascend-dir <baseline-or-candidate-vllm-ascend-dir> \
  --local-ip <host-service-ip> \
  --nic-name <service-network-interface> \
  --proxy-port 18510 --prefill-port 18511 --decode-port 18513 \
  --prefill-kv-port 33610 --decode-kv-port 33630 \
  --identity-output <new-identity.json>

# 3. 采集 1P1D 并发 Decode 吞吐、质量探针与 P/D 双端 /metrics
inferrsi benchmarks run qwen4-35b-pd-decode-npu collect \
  --prepared <prepared-dir> \
  --service-identity <new-identity.json> \
  --endpoint http://127.0.0.1:18510/v1/chat/completions \
  --model Qwen4-35B-A3B \
  --tokenizer-path <local-qwen4-w4a8-dir> \
  --timeout-seconds 600 \
  --output-dir <new-trial-dir>

# 4. 离线复核（每轮 trial 需提供对应的一份 live identity 文件，支持 AB/BA 多组配对）
inferrsi benchmarks run qwen4-35b-pd-decode-npu assess \
  --prepared <prepared-dir> \
  --baseline <baseline-dir-1> [<baseline-dir-2> ...] \
  --candidate <candidate-dir-1> [<candidate-dir-2> ...] \
  --baseline-identity <baseline-identity-1.json> [<baseline-identity-2.json> ...] \
  --candidate-identity <candidate-identity-1.json> [<candidate-identity-2.json> ...]
```

## 验证状态与实机 Qualification 边界

本任务文档仅说明题包设计、离线 CPU 校验与硬件配置边界，**不**主张 Ascend A2 实机基线 qualification 或任何优化 `PASS` / 加速结论：

- **离线 CPU 已验证范围**：CLI 发现与无设备库顶层导入、冻结策略、3 进程 1P1D 启动器就绪/端口冲突/进程组回收、SSE 时延与 `decode_span` 吞吐重算、P/D `/metrics` 防绕过与缺失指标 fail-closed、以及离线 `assess` 判定逻辑均由离线 CPU 单元测试覆盖。
- **实机 Qualification 单独推进**：正式 Ascend A2 4 卡 1P1D 基线 qualification 与任意配对 AB/BA 优化结论须在目标硬件上基于本合同全新运行，并将脱敏后的逐请求原始证据与 `/metrics` 快照留存至对应 campaign 的 `trace/evidence/<campaign-id>/`。
- **未验证边界**：`a2` 4 卡实机组合目前尚无正式 qualification 证据；`a3`、`a5`（950DT / `w4a8-mxfp`）以及 `a2` 上超出 `524288` 的上下文配置默认 fail-closed 且在 `assess` 中返回 `INCONCLUSIVE`。

## 原生多轮迭代优化（`session start benchmark`）

本题包已内置 `optimization.py`（`has_iterative_protocol == true`），可通过
`inferrsi benchmarks list --iterative` 发现，并直接使用 Harness 管理多轮优化、知识检索、
淘汰留痕与独立 `session final` 复测。先运行一次 `prepare` 与干净 1P1D 基线 `serve` + `collect`
得到 `<prepared-dir>`、`<baseline-dir>` 与 `<baseline-identity.json>`，然后启动迭代会话：

```bash
inferrsi session start benchmark qwen4-35b-pd-decode-npu \
  --session <session-dir> \
  --condition current-agent-with-rsi \
  --rounds <N> --max-minutes <M> --evaluation-timeout-seconds <T> \
  --evaluation-args '--prepared <prepared-dir> --repo <vllm-ascend-repo> --model-path <local-qwen4-w4a8-dir> --reference-trial <baseline-dir> --reference-identity <baseline-identity.json> --local-ip <host-service-ip> --nic-name <service-network-interface>'
```

每轮候选以相对钉死基线提交的累积 Git 补丁提交至 `work/candidate.py`（编码为单个 Python 字符串字面量
`repr(patch_text)`，评测器加载时仅以 `ast.literal_eval` 按数据解析 `candidate.py`，不将其作为 Python 执行；
补丁应用到隔离临时克隆后，Python/Triton 代码在隔离的 vLLM 服务进程内运行，触及原生 C++/CMake 的补丁则在
临时克隆内执行隔离构建）。补丁显式白名单覆盖 `vllm_ascend/`、`csrc/`、`CMakeLists.txt` 与 `cmake/`（允许
修改并重编译底层 AscendC C++ 算子与自定义 ACLNN；`examples/` 下的 PD Proxy 脚本与 `setup.py` 不可修改，
同时禁止构建输出目录、符号链接、子模块及预编译二进制产物）。
每轮 `session round` 与 `session final` 会在隔离临时克隆（`git clone --shared`）中打补丁、暂存 `vllm_ascend/`
下被 gitignore 的预编译产物并记录 `staged_artifacts_sha256`；纯 Python/Triton 改动零重编译直通，
触及 `csrc/`、`CMakeLists.txt` 或 `cmake/` 的改动则在不含旧 `.so` 的干净临时克隆内校验并暂存已冻结的
`csrc/third_party/` 清单（含缺失态，绑定 `third_party_sha256` 至成功与退出码 `3` 证据），以 `GIT_CONFIG_GLOBAL=/dev/null` 与
`COMPILE_CUSTOM_KERNELS=1` 执行 `python setup.py build_ext --inplace` 重编译（正常与超时路径均采用
256 KiB 流式头尾限量留存并带截断标记写入脱敏 `build.log`，清理临时构建目录并核验本轮实际产出原生扩展、
在回执中留存逐文件 `built_artifacts` 清单与可离线重算的 `built_artifacts_sha256` 且 Git 树不变；`evaluate` 退出码约定为
`0` 正常、`1` 基础设施或工具链缺失/未归因故障、`2` 静态补丁违规、`3`（`NATIVE_BUILD_FAILED_EXIT_CODE`，仅限明确指向
候选原生源码/CMake/链接的编译错误，由离线 `optimization.py:assess` 依据冻结限量 `build.log`/`build_returncode`/`build_log_sha256`
与补丁重放核验为不中断会话的 `candidate_failure`/`native_build_failed`）与 `86`（`CLEANUP_FAILURE_EXIT_CODE`））。
随后启动全新三进程 1P1D 栈（清除环境中的 `VLLM_TORCH_PROFILER_DIR` 并禁止 Prefill/Decode 额外参数覆盖
`--profiler-config`）、确认正式计分期间空闲 profiler 目录无输出、采集质量探针/吞吐队列/双端
`/metrics` 并确认 launcher 以退出码 `0` 有序退出且 launcher 与三组服务进程组均已清空，再由 `optimization.py:assess`
离线复核冻结哈希、预编译/重编译产物摘要、树摘要与 `benchmark.py assess` 全量门禁（含 P/D 计数器连续性；
正式计分模式见到 `diagnostic=true` 回执或 `candidate/profile.json` 一律拒收）。
E2E 任务的 +50% 吞吐门槛（须逐并发档位各自满足）维护在 `tests/e2e/qwen4_pd_decode/acceptance.json`，
`prepare --min-improvement-pct` 保持显式必填、不在仓库 CI 中写死默认门槛。
在 `benchmarks compare --focus inferrsi` 或独立 `--profiling auto|each|first` 会话中，Harness 通过
`evaluate --diagnostic-profile` 在 Decode 端以 `/start_profile` / `/stop_profile` 包裹单次短并发 Decode 诊断队列，
通过队列前后成对采样的 `time.time_ns()` / `time.perf_counter_ns()` 区间把单调 SSE 时间戳对齐到 epoch 纳秒时钟
（拒绝 `> 10 ms` 墙钟跳变或 `offset_range_ns > 20 ms`），离线导出每张 Decode 卡的 CANN 算子与逻辑通信统计并裁剪到
`[decode_start_ns, decode_end_ns)`（`torch-npu-decode-op-summary-v1`，明细留存于 `decode-operators.json`，
不产出正式评分 `result.json`）。
若有序回收无法确认（如退出码 `86`、采集后 launcher 被异常杀死如 `-9`，或任意服务进程组残留），
`evaluate` 返回退出码 `86` 且不产出可晋级结果，`assess` 将其（或缺失 `cleanup_confirmed=true` 与
`launcher_exit_code=0` 的回执）拒收为不可晋级 `INCONCLUSIVE`（`launcher_cleanup_failed`）。

若使用自定义外部协议，仍可通过 `inferrsi session start project --repo <vllm-ascend-checkout> --include vllm_ascend --comparison abba` 直接调用 `prepare / serve / collect / assess`。
