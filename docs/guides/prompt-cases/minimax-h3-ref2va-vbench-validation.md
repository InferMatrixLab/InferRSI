# MiniMax-H3 Ref2VA VBench 验证

## Task and preconditions

对已经生成的 5 秒和 15 秒 Ref2VA 视频做 VBench 打分。本案例是 [MiniMax-H3 Ref2VA 优化](minimax-h3-ref2va.md)的后续质量验证指南：保存分数、按冻结规则分别判定两个时长的产物，并选取需要人工复核的视频取回本地检查。它不重新定义优化任务或性能目标。

准备已有的 5 秒产物、已有的 15 秒产物，以及一套可以在新窗口按同一流程重跑的评分入口。先阅读 [Fixed-target video quality for lossy optimizations](../video-quality.md)；本案例负责组织 Ref2VA 产物验证，不重复定义 VBench 适配器或冻结协议。

## Prompt

```text
/goal MiniMax-H3 Ref2VA 已有产物的 VBench 验证

- 协议：按照 `docs/guides/video-quality.md` 或本次接受的等价协议，冻结 <VBENCH_REVISION>、<DIMENSIONS>、<AGGREGATION>、<QUALITY_GATE> 和 <MISSING_RESULT_POLICY>。
- 输入：建立 <REFERENCE_SET> 与 <CANDIDATE_SET> 的配对清单。每对样本固定 prompt、seed、时长、分辨率、帧率和生成配置，并记录输入身份。
- 分组：5 秒和 15 秒是两个独立 cohort，分别评分、分别判定。任何一路都不能作为另一路的替代验收。
- 流程：把评分入口、输入清单、分数保存位置和判定规则写成新窗口可以重跑的流程。保存原始分数和聚合结果，不补造、不补零、不静默忽略缺失维度。
- 并行：仅当卡组、缓存、临时目录和输出目录彼此隔离时并行；否则串行执行。5 秒使用 <CARD_GROUP_5S>，15 秒使用 <CARD_GROUP_15S>。
- 判定：仅依据开工前冻结的规则，为两个 cohort 分别给出 PASS、FAIL 或 INCONCLUSIVE。
- 人工检查：完成评分与判定后，按冻结规则选取需要人工复核的视频，检查媒体可解码性、音频存在性、音画同步、截断、静音和重复。人工检查是 VBench 之外的补充，不替代评分判定。
- 预算与停止：预算 <BUDGET>，到 <STOP_CONDITION> 停下汇报。
```

### 可复制的完整示例

以下 prompt 根据真实任务意图编辑整理，不是私有会话的逐字转录。路径、资源、版本和质量门仍需执行者确认后替换。

```text
请对已有的 MiniMax-H3 Ref2VA 5 秒和 15 秒候选视频执行质量验证。

开始前：
1. 确认并记录 VBench 的固定 revision、评分维度和聚合方法。
2. 分别建立 5 秒和 15 秒的参考/候选配对清单；每对样本保持 prompt、seed、
   分辨率、帧率、时长和生成配置一致。
3. 与任务负责人确认质量门、缺失结果处理方式、可用卡组、预算和停止条件。

执行时：
- 5 秒和 15 秒作为两个独立 cohort，分别评分、分别判定。
- 仅在卡组、缓存、临时目录和输出目录相互隔离时并行，否则串行。
- 保存逐样本、逐维度原始结果以及聚合结果。
- 不得将失败或缺失的维度补零，也不得静默忽略。
- 若必需维度缺失、版本不一致或样本无法正确配对，将对应 cohort 标记为
  INCONCLUSIVE。

完成后：
- 分别报告 5 秒和 15 秒的 PASS、FAIL 或 INCONCLUSIVE，并说明依据。
- 按冻结规则选取需要人工复核的视频，检查可解码性、音频存在性、音画同步、
  截断、静音和异常重复。
- 人工检查单独记录，不得代替 VBench 评分结论。
- 输出 protocol.md、input-manifest.json、scores-5s.json、scores-15s.json、
  summary.json 和 manual-av-review.md。
```

### 占位符与输入清单示例

下面只演示怎样把占位符落成一次可执行任务，不代表推荐阈值、实际卡组或实测结果：

```text
- <VBENCH_REVISION>：固定为本次执行者确认的 commit SHA，例如 <PINNED_VBENCH_SHA>。
- <DIMENSIONS>：使用本次评审批准的维度列表 <APPROVED_DIMENSIONS>。
- <AGGREGATION>：先逐样本保存各维度结果，再按 <APPROVED_AGGREGATION> 汇总。
- <QUALITY_GATE>：使用评审前书面确认的 <APPROVED_GATE>，不要从历史案例猜一个门槛。
- <MISSING_RESULT_POLICY>：任一必需维度缺失时，该时长 cohort 标为 INCONCLUSIVE，不补零。
- <REFERENCE_SET>：manifests/ref2va-reference.json
- <CANDIDATE_SET>：manifests/ref2va-candidate.json
- <CARD_GROUP_5S>：<AVAILABLE_CARDS_FOR_5S>
- <CARD_GROUP_15S>：<AVAILABLE_CARDS_FOR_15S>
- <BUDGET>：<MAX_SCORING_RUNS_OR_TIME>
- <STOP_CONDITION>：两个 cohort 都得到完整结果，或者触发预算、缺失结果或环境错误。
```

例如，输入清单可以把两个时长明确分开，并用 `pair_id` 对齐参考与候选：

```json
{
  "cohorts": {
    "5s": [
      {"pair_id": "5s-001", "reference": "<REF_5S_001>", "candidate": "<CANDIDATE_5S_001>"}
    ],
    "15s": [
      {"pair_id": "15s-001", "reference": "<REF_15S_001>", "candidate": "<CANDIDATE_15S_001>"}
    ]
  }
}
```

如果 5 秒组结果完整而 15 秒组缺少一个必需维度，最终应分别报告“5 秒组按冻结门槛判定”和“15 秒组 INCONCLUSIVE”，而不是用 5 秒结论代替 15 秒结论。示例中的路径和标识符仍需替换，且不应把私有主机名、凭据或原始会话写入仓库。

## Constraints to confirm

- 当时的卡组安排是 5 秒用 cards 0–3、15 秒用 cards 4–7。这只作为历史说明。复用时填写 `<CARD_GROUP_5S>` 和 `<CARD_GROUP_15S>`，不继承那次占卡。
- 历史任务曾举例使用相对 BF16 约 1% 的差异，但该数值不是本案例的默认门槛。复用前重新确认参考集、候选集、指标、聚合方式、样本、阈值、评分器版本和资源身份。
- 输入缺失、评分失败、维度不足、版本不一致或配对关系不完整时，对应 cohort 保持 INCONCLUSIVE。
- 人工音画检查不属于 VBench 分数，不得用人工观感替代缺失的评分维度或冻结门槛。
- `<BUDGET>` 和 `<STOP_CONDITION>` 由你自己定。本收尾任务没有给出可复用的预算或停止条件。

## Expected artifacts

- `protocol.md`：评分器版本、维度、聚合、门槛、缺失策略和执行入口。
- `input-manifest.json`：参考与候选的配对关系、生成条件和输入身份。
- `scores-5s.json` 与 `scores-15s.json`：两个 cohort 各自的原始分数和聚合结果。
- `summary.json`：按冻结规则分别给出两个 cohort 的 PASS、FAIL 或 INCONCLUSIVE。
- `manual-av-review.md`：选定视频的媒体可解码性和音画一致性检查，作为 VBench 之外的补充。

## Claims not to make from the case

本案例不证明任何一次打分已经通过，也不把历史示例阈值写成当前质量门。历史卡组不是当前授权。人工音画检查不能替代 VBench 判定，案例本身也不包含可引用的实测分数。

## Evidence link

本案例仅收录任务说明。这些消息里没有可引用的公开固定版本。
