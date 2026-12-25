# InferRSI SearchSpace Matrix

The [original matrix](https://github.com/InferMatrixLab/InferRSI/blob/e0458654da9baef57cefc990ab75146b24d73234/docs/searchspace-matrix.md)
records `opus/meta-skill-bootstrap` and `d96ff8d3` for the 2026-10-16 integration.
Later entries carry their own source revisions.

## EPD cold-serving configuration precedent

| Resource layer | Lifecycle use | Owner | Qualification |
| --- | --- | --- | --- |
| Accelerator / Host | Diagnose / Configure / Verify stage instance counts using independent capacity estimates and matched serving windows | [EPD cold-provisioning case](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/epd-cold-provisioning.md) | External author-reported four-H800 cold MMMU observation. Formal acceptance INCONCLUSIVE. Transfer and queue behavior remain deployment-specific. |

Current skill links resolve to the complete categorized
[skill library](../src/inferrsi/knowledge/data/skill_library/README.md). Hardware-specific
procedures live under their hardware owner; this relocation does not change
the source-inspection or maturity claims below.

Top-level rows are hardware resource layers.  
Second-level optimization targets (Kernel, Operator, KV Cache, Attention, Runtime, Distributed, Serving, VAE/Codec) live **inside** the row that owns their bottleneck.

**Maturity key:** 🟢 covered (candidate skill + source evidence — candidate intelligence with source support, **not proven gains**) · 🟡 partial (source read, no dedicated skill) · 🔴 gap (no source, no skill)

Per decision D05 (2026-10-15): approval, extraction, coverage, and empirical
validation are distinct. Green here means extracted candidate intelligence
with source support; no cell claims a measured improvement. Provenance and
inspected scope belong in the [Reference Matrix](reference-matrix.md), covering
repositories, papers, official documentation, PRs and expert material.

---

## 1 · Graphics Card / Accelerator

The primary compute and HBM resource. Most current work lives here.

| Lifecycle step | What it covers | Candidate Skills | Cases / Experience | Evidence | Maturity |
|---|---|---|---|---|---|
| **Diagnose / Configure / Verify** | CUDA eager dense-FFN Attention/FFN rank namespaces and per-stage/per-peer hidden-state ownership | [audit-afd-p2p-exchanges](../src/inferrsi/knowledge/data/skill_library/systems/engines/afd-plugin/audit-afd-p2p-exchanges/SKILL.md) | A=3,F=2 control sender differs from data peer; matching total tokens does not preserve peer rows | afd-plugin @ df8d6a0c403c3ca1b4ed9cf1687e7204908bebec; [source ledger](../src/inferrsi/knowledge/data/skill_library/systems/engines/afd-plugin/audit-afd-p2p-exchanges/references/source-notes.md), [proposed cases](reviews/issue91-afd-p2p.md) | 🟢 (source-derived candidate; native/model/efficacy not_run; no Network qualification) |
| **Diagnose / Configure / Optimize / Verify** | Chip-qualified task fusion, normalized-versus-fused controls, ICB hazards/scratch and GPU-resident accepted-prefix state | [lithos-metal](../src/inferrsi/knowledge/data/skill_library/systems/engines/lithos-metal/SKILL.md), [compile-fusion](../src/inferrsi/knowledge/data/skill_library/systems/engines/lithos-metal/sub-skills/compile-fusion/SKILL.md), [generation-state](../src/inferrsi/knowledge/data/skill_library/systems/engines/lithos-metal/sub-skills/generation-state/SKILL.md) | Layer mixer and MLP regions differ; CPU/synthetic ICB checks cannot establish full-model/DSpark numerics or E2E rates | Lithos Metal @ `6653b7df5f2c4392ec7b038960f2796b1499923f`; bounded source readset | Source-derived candidate; efficacy not_run |
| **Observe / Diagnose / Verify** | MiniMax-H3 joint audio/video AdaLN schedule/row-map validity, Metal BF16 rounding and actual int8 dispatch versus approximate controls | [audit-h3-runtime-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/SKILL.md) | Fifty layers/reuse 1 does not disable M5 int8 or BF16 head; test-source parity is not full media quality | h3.c @ 8974cc055ea9c02fcd14cc27dfda3e1027c05153; [precision contracts](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/references/precision-and-streaming.md) | 🟢 (source-derived candidate; native/quality/performance not_run) |
| **Observe / Diagnose / Verify** | FastH3 effective parameters/ambient override, semantic checkpoint transformations, partial/prefix VSA membership and sparse eligibility/fallback | [audit-h3-metal-fasth3-semantics](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-metal/audit-h3-metal-fasth3-semantics/SKILL.md) | Shape agreement is not conversion; sparse-disabled remains dense fine+coarse; parameter normalization does not erase ambient token enable | h3-metal @ 4ba47a3eabdbebf801ac6664b31f8ec168bc57a8; [semantic counterchecks](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-metal/audit-h3-metal-fasth3-semantics/references/semantic-contracts.md) | 🟢 (source-derived candidate; native/sparse/schedule/media/performance not_run) |
| **Diagnose / Configure / Verify** | Workflow model-weight residency, partial unload versus wrapper removal, patch identity and static/dynamic backend dispatch | [comfy-ui](../src/inferrsi/knowledge/data/skill_library/systems/engines/comfy-ui/SKILL.md) | CPU dynamic construction reroutes to the static patcher; wrapper/free-byte bookkeeping is not physical allocator release | ComfyUI @ b1a247c9cf9dbfda4b2c0a0c1d50950667eeaa0c; [model ownership](../src/inferrsi/knowledge/data/skill_library/systems/engines/comfy-ui/references/model-residency.md) | 🟢 (source-derived audit; device/native allocator unverified) |
| **Observe / Diagnose / Verify** | Native diffusion managed budget versus device headroom, graph-segment weight protection and optional prefetch completion | [audit-sd-cpp-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/SKILL.md) | CPU bypasses accelerator capacity and segmentation gates; pin release is not physical free; backend capability does not prove overlap | stable-diffusion.cpp @ b13a48219d5cdf408edcb93da6cd69b612ed03d3; [phase residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/references/phase-residency.md) | 🟢 (source-derived audit; native/device/model unverified) |
| **Observe / Profile** | System-level GPU/NPU timeline, per-kernel stats, SOL%, AI Core utilization ratios, step-trace four-tuple | `ascend-performance-analysis`, `dense-performance-evidence` (L2) | CANN CSV pipeline, MindIE-SD profiling-analyze lessons | MindIE-SD @ 8481d39b; TRT-LLM nsys/ncu @ f33e0e5f | 🟢 |
| **Observe / Profile** | Trace-to-source attribution: representative-step selection, kernel→source-module ownership via code_ref, compact vs full detail views | `cann-attribution-overlap` | Selection reason + shapes + streams + code_ref retained per kernel owner | cann/oam-tools @ 8440935f (pack-mediated, wave 6) | 🟢 |
| **Diagnose / Verify** | Attribute an exposed host-preparation or accelerator wait to a target event and verify the prediction | `diagnose-inference-bottleneck` | Replay a scoped interval query and check a one-factor control | Trace-quality checks, event dependencies and non-overlapping elapsed time | Source-derived candidate, engine efficacy unmeasured |
| **Diagnose** | Bottleneck classification: compute-bound vs memory-bound vs AI-CPU fallback vs comm-exposed | `ascend-performance-analysis` (5-layer pipeline), `performance-ceiling-analysis` (L1–L3), `cann-attribution-overlap` (attribution-aware) | SOL% / mte2-ratio / mac-ratio heuristic | MindIE-SD; TRT-LLM roofline @ f33e0e5f; LLM-Viewer @ 1893e4b5 | 🟢 |
| **Diagnose** | Roofline model, arithmetic intensity, hardware table entry for new accelerator | `performance-ceiling-analysis` (L1) | FLOPs formulas per layer type | LLM-Viewer `roofline_model.py`, `hardware_params.py` | 🟢 |
| **Diagnose / Configure / Verify** | TorchAir configuration-to-capture path: backend selection, graph keys/recapture, persistent eager fallback, input staging and output lifetime | [ascend-graph-mode](../src/inferrsi/knowledge/data/skill_library/systems/platforms/ascend/ascend-graph-mode/SKILL.md) | Separate registered-backend documentation from `CompilerConfig`; same shape is not address stability, output retention or replay coverage; [source map](../src/inferrsi/knowledge/data/skill_library/systems/platforms/ascend/ascend-graph-mode/references/torchair-graph-path.md) | Official TorchAir @ e1118e8b0fc1b95190ab53b732c0872989550e20; historical awesome-ascend-skills import retained separately | Candidate source procedure; TorchNPU/CANN native graph, model and service validation not_run |
| **Configure** | Parallelism strategy (USP/CP/TP/PP), topology-aware card-group selection | `ascend-distributed-parallel` | USP activation requirement, masking upper-bound formula, AlltoAllV workaround | MindIE-SD dit-parallel-opt @ 8481d39b (9 reference files) | 🟢 |
| **Configure** | Model adapter: FP8 dequantization, KV-head replication, multimodal feature validation order | `ascend-model-adaptation` | vllm-ascend FP8/multimodal lessons; [separate runtime-wrapper route](../src/inferrsi/knowledge/data/skill_library/README.md#vllm-ascend-version-and-responsibility-routing) | vllm-ascend @ bc8115ed | 🟢 |
| **Optimize** | Kernel-level: Triton/CuTe/TileIR writing, kernel tuning, fusion scope analysis | `kernel-writing-guide` | Framework routing (Triton vs CuTe vs AscendC), 6 universal correctness rules, verify-before-benchmark workflow | TRT-LLM kernel-triton-writing + kernel-cute-writing @ f33e0e5f | 🟢 |
| **Diagnose / Configure / Verify** | Existing causal depthwise convolution: API/state ownership, dtype/layout/packed boundaries, gathered rows, circular cursor and build/binding evidence | [kernel-writing-guide](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/SKILL.md) | [Five forward/update decision cases](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/cases/causal-conv1d-dispatch-state.md); invalid layout/state and unproved dispatch stop qualification | Dao-AILab/causal-conv1d @ cd81f0413cad2fc1e6f17e785ac39f59aae690cd; [contract/readset](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/references/causal-conv1d-contract.md); source and test intent only | Candidate; native/build/binary compatibility, downstream readiness, numerics, performance and efficacy not evaluated; no new measured coverage |
| **Diagnose / Configure / Verify** | HF Qwen3.5 conv/GDN binding lifetime, independent fallback, dense history/recurrent state and cache-free classification-prefill limits | [kernel-writing-guide](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/SKILL.md) | [Two-release contract](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/references/hf-qwen35-gdn-binding.md) and [five source cases](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/cases/hf-qwen35-gdn-binding.md); resolve actual method/callable and prior state before reuse | Transformers v5.10.2 @ 0dad7b822255a0ae261ec45ae937371e859ffd1a and v5.17.0 @ 856157a2f3e9594954310df18fdccc31ffddebe9; selected HF source only | Candidate; native/model/numerical/device/performance not_run, efficacy not_evaluated; no new measured coverage |
| **Diagnose / Configure / Verify** | AKG static CUDA Affine loop tails: effective target/option gates, full point-loop bounds and protected input/output accesses | [kernel-writing-guide](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/SKILL.md) | [Tail-guard reference](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/references/akg-affine-tail-guards.md): separation precedence, non-divisible fixture and diagnostic boundary | AKG @ 5aa15f3fe4d856eb60cd3b27447e04f5f1fb4dff; source + FileCheck expectations only | Candidate; compiler/IR command, CUDA runtime and agent efficacy not run; no new measured coverage |
| **Optimize** | Operator-level: staged accuracy-gated tuning campaign (code-level → scheduling → instruction-level), metric→action routing; AscendC tiling design per operator class (reduction/broadcast/elewise/matmul/conversion) | `ascend-operator-tuning`, `ascendc-tiling-design` | PyPTO frontend/swimlane/incore playbooks; fullload-vs-split, four-element tiling template, chip-generation (DAV_2201/3510) routing | awesome-ascend-skills pypto-op-perf-tune + ascendc-tiling-design @ 75ec89c | 🟢 |
| **Optimize** | Casebook of past NPU optimization decisions: AI-CPU fallback, memory-bound, comm-exposed, graph-compilation, scheduling idle gaps | `ascend-optimization-casebook`, `inference-optimization-casebook` | Five bottleneck classes with symptom→diagnosis→action→evidence schema | MindIE-SD profiling-analyze + dit-perf-opt + perf-gate + dit-parallel-opt @ 8481d39b | 🟢 |
| **Optimize** | Bounded experiment selection, distinct mechanism hypotheses, incumbent preservation and final-artifact integrity | `optimization-search-policy` | [Sarathi chunk-budget case](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/optimization-search-policy/cases/sarathi-chunk-budget.md): decode-first accounting, prefill overhead and TTFT/TBT tradeoffs; no universal budget. [Infera provenance](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/calibrate-serving-simulation/references/infera-serving-search/README.md) adds a seed-only comparator and evaluated-trial ledger example; its trace-ranking check is proposed. Methodology provenance stays in Reference Matrix §2; no hardware coverage from agent-paper scores | vllm-evolve @ 43cc82c; scoped A/F paper amendments; separate Sarathi case and bounded Infera Git readset in Reference Matrix | 🟢 (source-derived candidate procedure; empirical not_run) |
| **Optimize** | Bounded multistream overlap: dependency-DAG constrained (data/state/event/collective_order edges; shared input ≠ dependency), minimal-first, execution-mode sync contract (eager streams vs TorchAir) | `cann-attribution-overlap` | Metric separation (wall / union-of-busy / summed durations / summed duration+wait; repeated-instance product = estimate); device-memory domain qualification; formula conflicts carried unresolved | cann/oam-tools @ 8440935f (pack-mediated, wave 6) | 🟢 |
| **Verify** | Evidence taxonomy (L0 correctness → L5 production), claim-evidence matching | `dense-performance-evidence`, `rsi-evidence`, `claim-contract` | InferRSI PASS/FAIL/INCONCLUSIVE protocol | InferRSI @ 4c8e1285 | 🟢 |
| **Verify** | Same-window A/B protocol, noise floor, acceptance-state discipline; correctness-first overlap acceptance (fallback works, no KV/state reorder, actual overlap, no outside-module regression) | `ascend-optimization-casebook` (evidence-required section per case), `dense-performance-evidence`, `rsi-evidence`, `cann-attribution-overlap` | MindIE-SD perf-gate protocol: exploration vs acceptance state, three-proof requirement | MindIE-SD perf-gate @ 8481d39b; cann/oam-tools @ 8440935f | 🟢 |
| **Observe / Configure / Optimize** | DALI CPU/GPU queue overlap and operator buffer sizing under explicit executor-mode gates | `training-input-pipeline` | Separated queues require async+pipelined and non-dynamic mode; output synchronization retained | Reference B1, DALI @ 6fe47c48d3b0 | 🟢 (Python API evidence, not C++/device validation) |
| **Diagnose / Configure / Optimize** | Training capacity versus throughput, parameter/optimizer tier budgets, recomputation/offload choices; DCP exposed staging pause | `training-resource-budget`, `dcp-async-save-performance` | DeepSpeed stage gates; expert MFU/HFU denominator discipline; historical MindSpeed selection/allocator/rescue source boundaries | Reference CR1, CR6, CR5, C1 async-only | 🟢 (MindSpeed historical source candidate; current support unqualified) |
| **Observe / Diagnose / Configure / Optimize / Verify** | vLLM V1 token/input/active-request budgets, allocation/preemption gates and async-KV admission; cap changes are conditional hypotheses | `diagnose-vllm-admission-pressure` | Queue length and KV usage do not establish allocation pressure; stats are gated and incomplete; verification proposed only | vLLM @ 7f730b4cea9a, Dot bundle; pinned scheduler/connector source ledger | 🟢 (candidate diagnosis; no runtime or gain validation) |
| **Diagnose / Verify** | Context partial-ubatch progress, topology/input graph reuse and backend copy/event readiness | [audit-llama-runtime-state](../src/inferrsi/knowledge/data/skill_library/systems/engines/llama-cpp/audit-llama-runtime-state/SKILL.md); [owner map](../src/inferrsi/knowledge/data/skill_library/systems/engines/llama-cpp/audit-llama-runtime-state/SKILL.md#choose-the-scope) | Retained completed ubatches differ from whole-batch rollback; frontend reuse differs from backend captured graphs | llama.cpp @ `707616feb5f379e99ff7442680a55b4a1704c7c9`; runtime/source notes and native test assertions; static inspection 2026-10-21 carried | 🟢 (source-derived candidate; native/backend execution not run) |
| **Observe / Diagnose / Verify** | KV receive/save completion, delayed-free ownership, in-flight-write fences and failure reporting | `audit-vllm-kv-lifetimes` | Event ledger is proposed, not a telemetry exporter; abstract obligations require concrete connector/caller evidence | vLLM @ 7f730b4cea9a, Dot bundle | 🟢 (contract intelligence; concrete backend unverified) |
| **Diagnose / Configure / Optimize / Verify** | Runtime ACLGraph dispatch, stable input addresses, capture-resource limits and branch-specific replay/update ordering | `ascend-aclgraph-capture-replay` | Caller owns persistent buffers; DEBUG checks positional tensors only; reduced capture sets trade coverage for resources; [version/responsibility routing](../src/inferrsi/knowledge/data/skill_library/README.md#vllm-ascend-version-and-responsibility-routing) | vllm-ascend @ 8a8e1e05ecb6, Dot bundle; wrapper/guide/tests inspected by supplier | 🟢 (conditional proposals; tests not run) |
| **Diagnose / Configure / Optimize / Verify** | Device-HBM stream-use lifetime, fragmentation/counter interpretation and gated allocator controls | `torchnpu-device-memory-lifecycle` | Lifetime recording does not insert data dependencies; expandable segments change counters/control legality; GC synchronization/comment conflict retained | TorchNPU @ 67511c53cd4c, Dot bundle; device allocator ledger | 🟢 (source-supported procedure; NPU execution not run) |
| **Diagnose / Verify** | Serving model: operator/context dependencies, calibration/load domain, fidelity provenance and joint-SLO prediction uncertainty | [calibrate-serving-simulation](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/calibrate-serving-simulation/SKILL.md), `performance-ceiling-analysis` | Vidur near-capacity CPU-overhead counterexample; simulator output is not a bound. [Infera source reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/calibrate-serving-simulation/references/infera-serving-search/README.md) separates scalar tuner scoring from DES percentiles and retains missing-SLO/stale-document limits; no service guarantee | Vidur v2 and bounded Infera Git readset; Reference Matrix systems sources | 🟢 (prediction guidance; calibration not run) |
| **Diagnose / Verify** | Reusable-prefix compute work versus host/network KV loading cost | [performance-ceiling-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/SKILL.md), [Mooncake condition](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/mooncake-prefix-reuse-feasibility.md) | Check bytes, FLOPs and effective rate at one GPU-group scope; favorable Equation 2 still requires exposed-cost/SLO measurements | Mooncake FAST '25 §2.2, Table 1, Eqs. 1-2; separate public-paper source, not recovered foundation archive | 🟢 (analytical source condition; current feasibility and E2E benefit unverified; no SSD credit) |
| **Diagnose / Verify** | Model-level prefill/decode speed-of-light under a declared layout: anchored counts, fused-graph pricing, per-rank geometry, KV growth laws, resource-total bound versus serial per-op estimate | [model-sol-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/model-sol-analysis/SKILL.md), `performance-ceiling-analysis` | Serial per-op sum assumes no kernel overlap, so it may only flag a faster result; unfused graphs overstate launches and activation round-trips; default MoE skew is optimistic. [Helper contract](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/model-sol-analysis/references/model-sol-contract.md) | HuggingArch @ `e69d20a028e5b17524aa48b53bddf8b9aad5d15b`; [source reading](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/model-sol-analysis/references/huggingarch-model-sol.md) | 🟢 (source-derived candidate; synthetic helper tests only; no model, device or measured comparison) |
| **Diagnose / Verify** | Offline offload feasibility across GPU, CPU RAM and disk | [performance-ceiling-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/SKILL.md), [FlexGen condition](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/flexgen-offload-feasibility.md) | Joint weights/KV/activation placement; RAM resident plus staging/working peaks, SSD state capacity and disk↔CPU cost, effective batch versus GPU batch, exposed CPU/transfer cost and block-latency objective | FlexGen official ICML 2023, §§3–4.3 and selected A.3; separate public source, foundation archive still unavailable | Source-only candidate; empirical not_run, fitted/perfect-overlap model and relaxed OOM limits; no blanket RAM/SSD, Network/OS or current-engine qualification |
| **Diagnose / Verify** | L1 weight-demand anchoring: bidirectional per-tensor checkpoint join (no layout) before weight-derived figures; per-rank weight ledger with declared placement before per-rank/per-degree figures | [performance-ceiling-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/SKILL.md), [checkpoint anchoring](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/huggingarch-checkpoint-anchor.md) | Equal byte totals do not pass a join with a residual; Gate 1 certifies nothing per rank; declared layout is not run-time placement; stored weights only — windowed and global attention with equal head dims have byte-identical weights | shenh10/HuggingArch @ `facbbbc96856e558b9084a94a5070b2e2c86cf0b` (MIT); [source identity](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/huggingarch-source-identity.json) | Candidate / not_run (HuggingArch not run, no checkpoint joined; no KV-size/growth, collective or achieved-performance credit) |
| **Diagnose / Configure / Optimize / Verify** | Serving service order versus HBM admission and suspended-KV recovery; replica migration versus elastic sequence groups | [assess-serving-preemption](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/assess-serving-preemption/SKILL.md), [evaluate-elastic-serving-placement](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/evaluate-elastic-serving-placement/SKILL.md) | [Hypothetical pressure/migration cases](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm/diagnose-vllm-admission-pressure/references/papers-20261015/knowledge/scheduling-state-boundaries.md); cohort/fairness and destination-reservation costs | Orca proceedings, FastServe v3, Llumnix v1, LoongServe v2; implementation pins remain separate | 🟢 (conditional paper-derived plans) |
| **Diagnose / Configure / Optimize / Verify** | Training stage/mesh/sharding feasibility and cross-mesh resharding under conditional plan, topology and planning-cost limits | [choose-parallel-training-plan](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/choose-parallel-training-plan/SKILL.md) | Alpa conditional plans; no split F/B/W or optimizer-rollback coverage | Alpa v3 | 🟢 (author evidence, no current stack validation) |
| **Diagnose / Optimize / Verify** | Attention IO, operation-class ceilings, output ownership, work supply, async dependencies and FP8 layout/accuracy | [diagnose-attention-bottlenecks](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/diagnose-attention-bottlenecks/SKILL.md), `kernel-writing-guide` | [Author-reported attention cases](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/diagnose-attention-bottlenecks/references/papers-20261015/cases/overlap-and-fp8-counter-signals.md); compiler/register and precision counter-signals | FlashAttention v2 / FA2 v1 / FA3 v2 | 🟢 (Accelerator only; no Ascend implementation claim) |
| **Diagnose / Verify** | Diffusion stage/component-use readiness, retention and mutable request-scheduler aliases; client timeout/deletion versus worker/device completion | [audit-sglang-diffusion-lifetimes](../src/inferrsi/knowledge/data/skill_library/systems/engines/sglang/audit-sglang-diffusion-lifetimes/SKILL.md) | Default ParallelExecutor and concrete rank/strategy must be traced; closing a use does not imply eviction or device cancellation | SGLang @ df13d5dce31a; bounded multimodal_gen source readset, separate from LLM/HiCache | 🟢 (candidate diagnosis; native/quality/performance not run) |
| **Diagnose / Verify** | Synchronous Ouro recurrent KV finalization: copying skipped deeper planes versus marking validity, complete-prefix attention reads, request-event ordering and retirement before page reuse | [audit-recurrent-kv-finalization](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-rlt/audit-recurrent-kv-finalization/SKILL.md) | Copy invocation and written-position bookkeeping are distinct; consumers and reclaimers follow the recorded-event wait contract | vLLM-RLT @ `4a350344027960a48384626aa646f1765fda6d4f`; [caller/consumer and retirement ledger](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-rlt/audit-recurrent-kv-finalization/references/source-notes.md) | Source-derived candidate; CPU/CUDA/model/quality/performance/efficacy not_run; no host-capacity, Storage, Network or OS qualification |
| **Diagnose / Configure / Optimize / Verify** | PyTorch CUDACachingAllocator PrivatePool sharing/reclamation, vLLM CUDAGraphWrapper dispatch, sleep-offload pools and stream/pointer lifecycle | [cuda-cudagraph-pool-lifecycle](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-cudagraph-pool-lifecycle/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PrivatePool, CUDAGraphWrapper, CuMemAllocator sleep-offload and auxiliary-stream invariants | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Configure** | Scoped GPU kernel and serving profiler configuration and instrumentation (Nsight Systems, Kineto, Proton, NVTX) | [cuda-kernel-system-profiling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-kernel-system-profiling/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: scoped GPU profiler configuration and instrumentation for vLLM and TensorRT-LLM | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | CUDA Virtual Memory Management pluggable allocators, PyTorch MemPool lifecycle, PYTORCH_ALLOC_CONF and vLLM sleep/wake offload | [cuda-vmm-pluggable-allocator](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-vmm-pluggable-allocator/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: cuMem* pluggable allocators, MemPool lifetime and sleep/wake VRAM offload | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | CUDA Green Context SM partitioning/workqueue isolation and node-level MIG/MPS/time-slicing GPU sharing boundaries | [cuda-green-contexts-mps-mig](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-green-contexts-mps-mig/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PyTorch SMPartition/GreenContext and Kubernetes GPU sharing boundaries | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | NVIDIA UVM/HMM kernel module parameters and Linux CXL.mem HDM decoder topology for unified-memory thrashing control | [cuda-uvm-hmm-cxl-memory](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-uvm-hmm-cxl-memory/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: UVM/HMM thrashing tunables and CXL.mem decoder topology | 🟢 (source-derived candidate; empirical_validation not_run) |

**Second-level targets in this row:** Kernel, Operator, KV Cache, Attention, Diffusion denoising steps, VAE/Codec, Graph compilation, Serving/Runtime admission, device-HBM allocator lifecycle, Training activation residency and pipeline scheduling

---

### vLLM version and responsibility routing

For the vLLM admission/KV rows above, the
[existing responsibility map](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm/SKILL.md#choose-the-source-and-responsibility)
separates broad engine/configuration/extension guidance at
`2521446ac8c92937b5a32b7dc2a84ef7fa8e99c5` from focused scheduler branches
and connector obligations at `7f730b4cea9a66520a9200265928ebe016b48a39`.
Original inspection dates and candidate/unverified limits remain unchanged.
Concrete caller/backend conformance needs its own evidence; this navigation
adds no RAM/Host, SSD, Network, OS or runtime/performance qualification.

## 2 · RAM / Host Memory

Host-side memory: CPU DRAM, pinned memory, page tables, PyTorch tensor lifecycle.

| Lifecycle step | What it covers | Candidate Skills | Cases / Experience | Evidence | Maturity |
|---|---|---|---|---|---|
| **Diagnose / Configure / Verify** | Program/pipeline cache, GPU allocation adoption, exact host-prefix snapshots and pending-request idle release | [lithos-metal serving-cache](../src/inferrsi/knowledge/data/skill_library/systems/engines/lithos-metal/sub-skills/serving-cache/SKILL.md) | Allocation reuse is separate from sequence validity; host snapshots and OS file cache have distinct owners | Lithos Metal pinned serving/Session/PrefixCache/lifecycle paths | Source-derived candidate; full-model residency and continuation unverified |
| **Observe / Diagnose / Verify** | MiniMax-H3 TE/vision/input-output VAE phase lifetime, prepared DiT/decoder retention, shared/mapped weight and host media/output residency | [audit-h3-runtime-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/SKILL.md) | Preview/cache changes overlap; output tiling retains full RGB; checkpoint bytes and tracked tensors do not establish total RAM fit | h3.c @ 8974cc055ea9c02fcd14cc27dfda3e1027c05153; [phase ledger](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/references/phase-residency.md) | 🟢 (source-derived candidate; physical/compressed/swap peaks unmeasured) |
| **Diagnose / Configure / Verify** | Workflow-output signatures and object identity, ancestor/fingerprint validity versus retention, lazy consumer references and host/pinned state | [comfy-ui](../src/inferrsi/knowledge/data/skill_library/systems/engines/comfy-ui/SKILL.md) | A fixed JSON filename is not an external-state fingerprint; NOT_IDEMPOTENT node identity does not force every-run invalidation | ComfyUI @ b1a247c9cf9dbfda4b2c0a0c1d50950667eeaa0c; [cache ledger](../src/inferrsi/knowledge/data/skill_library/systems/engines/comfy-ui/references/graph-cache-invalidation.md) | 🟢 (source-derived procedure; executor cache suite not run) |
| **Observe / Diagnose / Verify** | Native diffusion parameter storage, compute staging and retained runtime buffers across conditioning/denoise/VAE phases; loader read/conversion buffers and shared mapping owners | [audit-sd-cpp-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/SKILL.md) | Device fit does not establish sufficient host RAM; initial host preparation may precede async transfer; releasing one owner is not final unmap; track host/device peaks separately | stable-diffusion.cpp @ b13a48219d5cdf408edcb93da6cd69b612ed03d3; [validation](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/references/validation-boundaries.md), [loader/storage](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/references/loader-storage-boundaries.md) | 🟢 (source-derived ownership audit; host peaks unmeasured) |
| **Observe / Profile** | Host overhead in nsys: GPU idle ratio (>0.30 aggregate/>0.15 generation), host-prep exposed ratio (M3b>0.05), NVTX breakdown, inter-kernel gaps; cgroup memory pressure (PSI) and event counters | `host-overhead-profiling`, `cgroup-resource-controls` (pressure/events observation) | GPU idle + host-prep verdict metrics; NVTX root-cause breakdown; regression comparison across two traces | TRT-LLM perf-host-analysis @ f33e0e5f; kernel cgroup-v2 docs (pack-mediated) | 🟢 |
| **Diagnose** | YES/NO bottleneck verdict; multi-rank straggler detection; NVTX-to-source function mapping | `host-overhead-profiling` | M3b>0.05 AND M3c>0.50 together confirm host-prep bottleneck | TRT-LLM perf-host-analysis @ f33e0e5f | 🟢 |
| **Configure / Verify** | Copy-stream ordering, pinned CPU mutation/completion and host/device allocation lifetimes; version-aware GIL detection; conditional NUMA preflight; versioned Ascend native descriptor-pool ownership | `host-memory-management` | Separate producer/consumer ordering, application reuse and allocator cache reuse; no universal tensor-size or pinned-memory performance threshold. Ascend normal head-event query gates descriptor reuse; waiting alone does not recycle | PyTorch v2.8.0 @ ba56102387ef21a3b04b357e5b183d48f0afefc7 ([readset](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/host-memory-management/references/pytorch-host-copy-readset.json)); CPython v3.13.0 documentation; legacy NUMA guidance; vllm-ascend @ 8a8e1e05ecb64a30804c99c8f362909f9a0cb5bf | Candidate source procedure; CUDA/NPU performance, NUMA and free-threaded stack compatibility not_run |
| **Configure** | KV host-tier sizing and multi-L1 composition; cgroup memory protection and limits (`memory.high/low/max`) | `kv-tier-management`, `cgroup-resource-controls` | Retain the respective tier-capacity and OS memory-control contracts; these settings do not establish transfer completion | LMCache @ c3b875a; kernel cgroup-v2 docs (pack-mediated) | Existing candidate guidance; no new source read or validation |
| **Optimize** | line_profiler loop targeting `_prepare_tp_inputs`; NVTX regression triage to alternative targets (`_fetch_new_requests` +643%, `broadcast_requests`, `_update_requests` +75%); runtime KV tier management (store/retain/prefetch/evict policies, concurrency-vs-RAM admission dial) | `host-overhead-optimization`, `kv-tier-management` | Iterative profile→identify→optimize→verify loop; RAM-release lever ranking | TRT-LLM perf-host-optimization @ f33e0e5f; LMCache MP mode @ c3b875a | 🟢 |
| **Verify** | Memory-event verification: matched baseline/outcome windows, PSI + event deltas, configuration provenance, rollback contract | `dense-performance-evidence` (evidence levels apply), `cgroup-resource-controls` (verification contract) | Application outcomes + sibling pressure tracked together; raw counter deltas retained | kernel cgroup-v2 docs (pack-mediated, wave 6) | 🟢 (proposed procedure, unvalidated) |
| **Observe / Profile** | Per-host checkpoint snapshot/pinned-memory residency, copy and staging-worker pressure | `dcp-async-save-performance` | Sum local-rank state plus cache and input/offload overhead; no global-rank-to-single-host RAM assumption | PyTorch DCP @ 7d239835e773 | 🟢 (source-supported estimate/measurement plan) |
| **Configure / Optimize / Verify** | CPU snapshot lifetime: source mutation after staging, cached storage reuse after upload, caller-owned cleanup | `dcp-async-save-performance` | D2H and same-host IPC remain host resources, not network cells | DCP `DefaultStager`, `StateDictStager` @ 7d239835e773 | 🟢 (unvalidated candidate procedure) |
| **Observe / Diagnose / Configure / Optimize** | Input queue/cached-shard working-set budgets; offload CPU/pinned-memory costs and locality | `training-input-pipeline`, `training-resource-budget` | Per-worker samples differ from bytes; host budget includes input/checkpoint/offload together | Reference B1/B2/B3, CR1/CR6/CR5 | 🟢 (candidate decisions, no measurements) |
| **Configure / Verify** | Shared-memory snapshot readiness, positive-step agreement, replica/staging lifetime | `checkpoint-recovery-consistency` | Worker survival differs from host survival; state completeness remains separate | Reference C3/C4 | 🟢 (source contracts; recovery untested) |
| **Diagnose / Configure / Optimize / Verify** | TorchNPU pinned-host ownership, pending-copy reuse, host-specific byte accounting and default/expandable cache controls | `torchnpu-pinned-host-memory-lifecycle` | External registration ownership and ATen internals unresolved; per-block threshold is not a total-cache cap; version-warning conflict retained | TorchNPU @ 67511c53cd4c, Dot bundle; host allocator/copy/config ledger | 🟢 (conditional procedure; no runtime validation) |
| **Diagnose / Configure / Optimize / Verify** | Suspended KV host residency, predicted recovery and migration staging under actual host capacity/bandwidth | [assess-serving-preemption](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/assess-serving-preemption/SKILL.md), [evaluate-elastic-serving-placement](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/evaluate-elastic-serving-placement/SKILL.md) | Running-batch bytes exclude other unfinished state; device space is also required for restoration | FastServe v3, Llumnix v1; hypothetical cases, not observed failures | 🟢 (conditional host mechanism) |
| **Diagnose / Optimize / Verify** | CPU optimizer state/compute ownership and tiled update/return cost | [training-resource-budget](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/training-resource-budget/SKILL.md) | [ZeRO-Offload delta](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/training-resource-budget/references/papers-20261015/knowledge/offload-delta.md); staleness requires a separate semantic decision | ZeRO-Offload v1, distinct from the existing DeepSpeed config pin | 🟢 (author evidence, unmeasured locally) |
| **Diagnose / Optimize / Verify** | Host feature materialization, invariant reuse and assembly lifetime | [host-overhead-optimization](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/host-overhead-optimization/SKILL.md) | [Cross-layer procedure](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/papers-20261015/redirect-cross-layer-optimization/procedure.md); local gain requires full-stack SLO verification | FlashVector v1, same source identity as Reference Matrix §2 | 🟢 (scoped host mechanism, not service gain) |
| **Diagnose / Verify** | Host-side request/job records, scheduler-object sharing and output-finalizer task lifetime | [audit-sglang-diffusion-lifetimes](../src/inferrsi/knowledge/data/skill_library/systems/engines/sglang/audit-sglang-diffusion-lifetimes/SKILL.md) | Req field is not proof of object isolation; socket close and store deletion do not establish worker termination; device HBM excluded | SGLang @ df13d5dce31a; same bounded source identity | 🟢 (source-derived candidate, no measured memory saving) |
| **Diagnose / Verify** | Host-owned reader/task/result and slot prompt-token lifecycle under cancellation | `audit-llama-runtime-state` | Waiter removal, queued-work cleanup and slot release are distinct; stateful prompts may remain; no host byte-saving claim | llama.cpp @ 707616feb5f3; server queue/context source and cancellation test assertion | 🟢 (candidate lifecycle diagnosis; native server case not run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Prefill-Decode KV-cache transport registration, NIC-GPU NUMA affinity and local MR reuse over RDMA/NVLink/IPC/TCP/GDS | [pd-disaggregated-kv-transfer](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/pd-disaggregated-kv-transfer/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PD disaggregated transport over RDMA, NVLink/IPC, TCP and GPUDirect Storage | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Multi-tier KV-cache offload sizing, eviction, prefetch/store admission and read-vs-recompute gating across HBM, host DRAM and NVMe/SSD | [kv-offload-storage-tiers](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kv-offload-storage-tiers/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: multi-tier KV-cache offload across HBM, host DRAM and NVMe/SSD tiers | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Linux host allocator (jemalloc) and virtual memory (THP, khugepaged, vm.* sysctls, RLIMIT_MEMLOCK, NUMA balancing) tuning | [linux-memory-allocator-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-memory-allocator-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux host allocator and virtual memory tuning for inference servers | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Verify** | Linux PCIe link/switch/P2PDMA/ACS/IOMMU topology inspection and configuration for GPU, NIC and NVMe co-location | [pcie-iommu-hardware-topology](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/pcie-iommu-hardware-topology/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PCIe link, switch, P2PDMA, ACS and IOMMU topology | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Verify** | Linux host CPU, scheduler, syscall, lock and cacheline-contention profiling with perf and bpftrace | [linux-host-system-profiling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-host-system-profiling/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux host CPU, scheduler, syscall, lock and cacheline-contention profiling | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | NVIDIA UVM/HMM unified-memory thrashing controls and Linux CXL.mem memory-expander topology | [cuda-uvm-hmm-cxl-memory](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-uvm-hmm-cxl-memory/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: UVM/HMM kernel driver parameters and Linux CXL.mem decoder topology | 🟢 (source-derived candidate; empirical_validation not_run) |

**Second-level targets:** PyTorch tensor lifecycle, request scheduling, KV cache CPU offload, TorchNPU pinned-host allocator lifecycle, CPU optimizer ownership and host feature assembly

---

## 3 · SSD / Storage

Storage I/O: model weight loading, checkpoint save/restore, profiling artifact I/O, dataset prefetch.

| Lifecycle step | What it covers | Candidate Skills | Cases / Experience | Evidence | Maturity |
|---|---|---|---|---|---|
| **Diagnose / Verify** | Native diffusion catalog/source identity → non-ZIP safetensors byte reads → host staging or retained mapping → immediate ModelManager completion/cleanup | [audit-sd-cpp-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/SKILL.md) | Stamps/internal revisions are not content hashes; valid metadata or a destination callback is not read completion; failure cleanup covers this load's newly created blocks | stable-diffusion.cpp @ b13a48219d5cdf408edcb93da6cd69b612ed03d3; [loader/storage boundaries](../src/inferrsi/knowledge/data/skill_library/systems/engines/stable-diffusion-cpp/audit-sd-cpp-residency/references/loader-storage-boundaries.md) | 🟢 (bounded source-derived candidate; other formats, native I/O and performance unqualified) |
| **Diagnose / Configure / Verify** | Prepared-pack structural identity and exact-prefix disk blobs, hashes, quota and bounded flush | [lithos-metal serving-cache](../src/inferrsi/knowledge/data/skill_library/systems/engines/lithos-metal/sub-skills/serving-cache/SKILL.md) | Weight payload size/mtime is not byte authentication; queued writes are not persistence; corrupt/stale entries prefill | Lithos Metal pinned pack/PrefixStore paths | Source-derived candidate; durability/performance unverified |
| **Diagnose / Configure / Verify** | Raw tensor-schema compatibility, file-backed DiT versus two-slot BF16 SSD streaming, Qwen read-worker/ring-depth distinction and submit/join completion | [audit-h3-runtime-residency](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/SKILL.md) | SSD mode disables runtime int8; compare matching BF16 paths. F_NOCACHE request and zero join wait do not prove bypass or free I/O | h3.c @ 8974cc055ea9c02fcd14cc27dfda3e1027c05153; [I/O tradeoffs](../src/inferrsi/knowledge/data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/references/precision-and-streaming.md#three-different-ioresidency-paths) | 🟢 (source-derived candidate; native I/O/overlap/performance not_run) |
| **Observe / Profile** | Workload-matched block-device measurement (fio methodology: signature recording, requested-vs-achieved depth, cache-state ledger, run-shape classification), per-device attribution (iostat), per-process attribution (pidstat) | `storage-io-measurement`, `weight-loading-optimization` (§7 phase timers) | Bounded observation templates; unit/latency-provenance schema; logical-vs-physical I/O distinction | fio @ acb7a302 + sysstat @ efd0c445 (pack-mediated, wave 6); fastsafetensors perf.py @ 219e256; mindie-agent docs @ 6a81b41 | 🟢 (methodology only — running benchmarks or manipulating caches requires separate authorization) |
| **Diagnose** | Slow startup attribution: distinguish graph compilation/capture from weight I/O using phase traces | `ascend-graph-mode`, `ascend-model-adaptation` (dummy-to-real sequence) | Graph source identifies capture/compile work but does not rule out concurrent or preceding storage bottlenecks | TorchAir @ e1118e8b0fc1b95190ab53b732c0872989550e20; historical MindIE-SD/vllm-ascend guidance | Incidental diagnosis only; no added storage implementation or measured startup benefit |
| **Diagnose** | Device saturation and attribution: workload matching, achieved-depth validation, %util/%iowait saturation guards, per-process I/O vs CPU-scheduling-pressure separation | `storage-io-measurement` | No universal percent threshold; corroboration required before naming a storage bottleneck | fio/sysstat pack (wave 6) | 🟢 |
| **Diagnose** | Load-path judgment (source/format/placement/duplication) and startup fixed-overhead accounting (bytes+counts lines, hit-criteria warmup validation) | `weight-loading-optimization` | Four-dimension load-path judgment; fixed-vs-per-request split; 7 accounting errors | MindIE-SD host-opt + host-overhead-account @ 8481d39b | 🟢 |
| **Configure** | Checkpoint format for fast loading (FP8 paired tensors, shard loading order) | `ascend-model-adaptation` | FP8 paired-tensor loading pattern | vllm-ascend @ bc8115ed | 🟡 |
| **Optimize** | Serving-level load path: device-side weight prefetch (switch-gated, 50%-of-theoretical start), CPU-tier offload ordering by change surface, duplication removal | `weight-loading-optimization` | `npu_prefetch` decision rules; OOM fallback tiers; construction vs inference OOM | cannbot model-infer-prefetch + diffusers memory-optimization @ 75ec89c; MindIE-SD resource-fallback-tiers @ 8481d39b | 🟢 (serving level) |
| **Optimize** | Disk-level loading mechanics: mmap/mlock/dio/lazy loading modes, pinned bounce-buffer parallel reads, GDS direct-to-device, byte-range/shard-parallel loading, incremental mlock growth | [weight-loading-optimization](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/SKILL.md) (§6-7); [llama.cpp owner map](../src/inferrsi/knowledge/data/skill_library/systems/engines/llama-cpp/audit-llama-runtime-state/SKILL.md#choose-the-scope) | Mode trade-off table; NUMA-disables-prefetch coupling; block-size formula; readiness overlap; static fit planner | ggml-org/llama.cpp @ `3e390af18de1131dda27913c00511725b4274c8a` (MIT; static inspection 2026-10-22 carried); foundation-model-stack/fastsafetensors @ 219e256 (Apache-2.0) | 🟢 (wave 5; CUDA/ROCm/POSIX-bound — no Ascend path in these sources) |
| **Optimize** | Runtime KV-to-disk tier: L2 local adapters (fs/nixl/raw_block/dax), persist/recover, per-adapter serde capacity lever | `kv-tier-management` | Adapter selection table; persist/recover semantics | LMCache MP mode @ c3b875a (Apache-2.0) | 🟢 |
| **Optimize** | Checkpoint save/restore: synchronous sharded writes, per-file atomic publish, opt-in fsync, reload via existing loader; whole-set atomicity / async / distributed / crash durability explicitly unsupported | `weight-loading-optimization` (§8) | Supported-vs-unknown table; mixed-set rename-failure risk as caller obligation | fastsafetensors saver.py @ 219e256 | 🟡 (fastsafetensors-specific semantics extracted; its save-performance optimization remains unsourced — no perf harness or documented tuning levers) |
| **Verify** | Load-path measurement protocol (phase timers, fadvise cold-cache, baseline comparison); storage-side verification: unit/latency-provenance-aware schema, two-layer evidence gate (device metric + application outcome) | `weight-loading-optimization` (§7), `storage-io-measurement` (prime rule, §5) | Author-reported numbers labeled as such; device metrics never merged with application outcomes | fastsafetensors perf.py @ 219e256; fio/sysstat pack (wave 6) | 🟢 (methodology; no empirical validation) |
| **Observe / Profile** | Checkpoint caller pause, staging elapsed, upload elapsed and exposed training waits; first-use versus cached-buffer steady state | `dcp-async-save-performance` | Distinct timing boundaries; asynchronous return is not write completion | DCP async recipe + PyTorch @ 7d239835e773 (wave 7) | 🟢 (proposed measurement, not executed) |
| **Configure** | Async save mode, one outstanding save policy, staging cache/writer ownership and completion gates | `dcp-async-save-performance` | Tutorial/API reconciliation; explicit caller-owned cleanup | PyTorch DCP @ 7d239835e773 | 🟢 (DCP-only; backend qualification outstanding) |
| **Optimize** | Training-visible pause reduction via asynchronous staging and cached pinned buffers; CPU/RAM/I/O contention limits | `dcp-async-save-performance` | Wait for staging before source mutation; wait for upload before cached snapshot reuse | PyTorch DCP @ 7d239835e773; live recipe inspected 2026-10-15 | 🟢 (source-supported intelligence, no gains measured) |
| **Verify** | Observe final upload errors and step-time impact separately from backend durability and distributed recovery validity | `dcp-async-save-performance` | Async completion is not crash-durability evidence | PyTorch DCP save/stager/thread-writer paths @ 7d239835e773 | 🟢 (verification procedure only) |
| **Diagnose / Configure / Optimize** | Dataset shard residency, compressed/raw admission, cache churn, FFCV mmap/process cache and traversal order | `training-input-pipeline` | Mosaic minimum-cache implementation gate; distributed QUASI_RANDOM excluded | Reference B2/B3 | 🟢 (sample correctness and throughput untested) |
| **Configure / Optimize** | DeepSpeed NVMe parameter/optimizer buffer pools and tile read/compute/write overlap intent | `training-resource-budget` | Parameter and optimizer budgets distinct; buffer_size unit/dispatch not verified | Reference CR1 | 🟢 (configuration evidence only) |
| **Configure / Verify** | Complete-generation selection; NVIDIA dirty-to-final publication; DLRover queued/shard/done/tracker boundaries | `checkpoint-recovery-consistency` | DLRover common commit counts done files; payload serialization and POSIX synchronization require separate durability evidence. Rank coverage does not prove state completeness | Reference C3/C4; [DLRover persistence](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/checkpoint-recovery-consistency/references/dlrover-persistence-replicas.md) | 🟢 (source-derived recovery procedure; recovery/durability untested) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | PD KV-cache transport over GPUDirect Storage plus local registration and terminal drain visibility | [pd-disaggregated-kv-transfer](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/pd-disaggregated-kv-transfer/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PD disaggregated KV transport over GPUDirect Storage | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Linux NVMe blk-mq and io_uring kernel path tuning for model-weight loading and KV-offload SSD spills | [nvme-filesystem-io-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/nvme-filesystem-io-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux NVMe blk-mq and io_uring kernel path tuning | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Multi-tier KV-cache offload across HBM, host DRAM and NVMe/SSD with eviction, prefetch and read-vs-recompute contracts | [kv-offload-storage-tiers](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kv-offload-storage-tiers/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: multi-tier KV-cache offload across HBM, host DRAM and NVMe/SSD tiers | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Diagnose / Configure / Optimize / Verify** | GPUDirect Storage/cuFile/KvikIO/nvidia-fs direct NVMe/RDMA storage-to-GPU I/O verification and tuning | [gpudirect-storage-cufile](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/gpudirect-storage-cufile/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: GDS/cuFile/KvikIO/nvidia-fs host-to-GPU direct I/O | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Configure / Verify** | DeepSeek 3FS FUSE and USRBIO ring I/O client configuration, memory/iovec lifecycle and deployment prerequisites | [distributed-fs-3fs](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/distributed-fs-3fs/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: 3FS FUSE and USRBIO client configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | SPDK user-space NVMe and NVMe-oF storage paths, IOMMU/VFIO setup and lockless queue-pair scaling | [nvme-of-spdk-storage-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/nvme-of-spdk-storage-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: SPDK NVMe and NVMe-oF target/host configuration | 🟢 (source-derived candidate; empirical_validation not_run) |

**Second-level targets:** Model weight sharding, checkpoint I/O, profiling output archival

---

## 4 · Communication Card / Network

Inter-device and inter-node communication: HCCL (Ascend), NCCL (CUDA), InfiniBand, RoCE.

| Lifecycle step | What it covers | Candidate Skills | Cases / Experience | Evidence | Maturity |
|---|---|---|---|---|---|
| **Observe / Profile** | Communication time in step-trace four-tuple, HCCL per-collective timing, `communication.json` | `ascend-performance-analysis` (Layer 4) | HCCL single-collective latency varies ~2× across devices | MindIE-SD profiling-analyze @ 8481d39b | 🟢 |
| **Diagnose** | Exposed communication: `effective_comm = Communication - Overlapped`; communication-bottleneck class; wait-aware diagnosis (wait pollution, transport/rank metrics, device imbalance) | `ascend-performance-analysis` (L1 step-trace derivation), `cann-attribution-overlap` (wait-aware) | Overlapping vs exposed comm in step_trace_time.csv; zero/missing bandwidth = unavailable evidence, single-rank data cannot establish cross-rank balance | MindIE-SD; cann/oam-tools @ 8440935f (pack-mediated) | 🟢 |
| **Diagnose** | Topology-aware card group validation: intra-domain (UB/HCCS) vs inter-domain (PCIe/SYS) | `ascend-distributed-parallel`, `ascend-device-health` | npu-smi topo output; legal card-group rules; Health=OK not sufficient | MindIE-SD dit-parallel-opt @ 8481d39b | 🟢 |
| **Diagnose / Verify** | Analytical collective terms in a model-level floor: collectives at sharding-state changes, ring-factor bytes per rank, log-depth hops, intra- versus inter-node links and hierarchical all-reduce | [model-sol-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/model-sol-analysis/SKILL.md) | Unmeasured link latency enters the serial estimate only, never the bound; one latency for every fabric is a source simplification | HuggingArch @ `e69d20a028e5b17524aa48b53bddf8b9aad5d15b`; [source reading](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/model-sol-analysis/references/huggingarch-model-sol.md#5-communication) | 🟢 (analytical source method; collectives not measured; no Network qualification) |
| **Configure** | Collective-in-graph capture (HCCL graph mode), comm-stream masking; masking formula `1-1/n` when F≥C | `ascend-distributed-parallel` | Masking upper bound derivation; AlltoAllV defect workaround | MindIE-SD @ 8481d39b | 🟢 |
| **Optimize** | USP activation requirement (ParallelConfig wrapping), strategy selection, AlltoAllV workaround; evidence-gated compute/communication overlap of independently-ready work | `ascend-distributed-parallel`, `cann-attribution-overlap` | USP must set ParallelConfig; verify allToAll appears not just allGather; overlap preserves ordering and joins, no comm recommendation without comm evidence | MindIE-SD dit-parallel-opt @ 8481d39b (9 ref files); cann/oam-tools @ 8440935f | 🟢 |
| **Verify** | Masking ratio measurement, before/after comm-fraction comparison; strategy activation attribution | `ascend-distributed-parallel` (attribution method), `ascend-performance-analysis`, `dense-performance-evidence`, `cann-attribution-overlap` (overlap acceptance) | Step-trace four-tuple as ground truth; scope-effectiveness-check.md | MindIE-SD perf-gate + dit-parallel-opt; cann/oam-tools @ 8440935f | 🟢 |
| **Diagnose / Configure / Verify** | One native multi-rank OPBASE AICPU mesh AllReduce path: actual algorithm/engine, rank-scaled scratch chunks, peer writes, joins and local reduction | [ascend-distributed-parallel](../src/inferrsi/knowledge/data/skill_library/systems/platforms/ascend/ascend-distributed-parallel/SKILL.md) | [Native source map](../src/inferrsi/knowledge/data/skill_library/systems/platforms/ascend/ascend-distributed-parallel/references/hccl-allreduce.md): cost-selector versus size-heuristic routes; final selection after fallback; simulator semantics versus completed native numerical checks | Official cann/hccl @ 96fab0a2acb761e7f8ab0f94aeb5138f200a345b, selected implementation/test definitions | Candidate source procedure only; HCOMM/ACL transport, other devices/engines/collectives, native numerical and performance validation not_run |
| **Configure / Optimize** | Remote dataset shard download look-ahead versus cache churn | `training-input-pipeline` | Network bytes/readiness are distinct from local-cache footprint | Reference B2 | 🟢 (candidate mechanism; no network measurements) |
| **Configure / Optimize / Verify** | File-owner whole-tensor broadcast versus TP scatter; adjacent whole-tensor broadcast coalescing | `weight-loading-optimization` (§9) | Group-rank order, coalescing eligibility, source readiness, run-storage retention and early close; local clones/H2D excluded | fastsafetensors @ 219e256, [full-pin delivery readset](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/references/fastsafetensors-transfer-readset.md) | 🟢 (source-derived candidate procedure; no runtime, transport, NPU or gain qualification) |
| **Diagnose / Configure / Verify** | Saver/loader agreement, complete-iteration coverage and DLRover full/sharded Gloo byte/metadata transport | `checkpoint-recovery-consistency` | Same-host shared memory is excluded; replica group/placement and restore consumer need payload checks. CPU/Gloo source is not HCCL/NPU qualification | Reference C3/C4; [DLRover replica boundaries](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/checkpoint-recovery-consistency/references/dlrover-persistence-replicas.md#replica-transport-and-its-consumer) | 🟢 (source-derived transport procedure; distributed restore untested) |
| **Observe / Diagnose / Verify** | Collective kind/payload/ranks, algbw versus busbw, rank-side GC stalls versus fabric stalls | `training-resource-budget` (attributed expert note) | No network-script execution or universal bandwidth/gain claim | Reference CR6 | 🟢 (expert methodology) |
| **Diagnose / Configure / Optimize / Verify** | Cross-node request-state pre-copy/catch-up, migration versus ongoing sequence-attention traffic | [evaluate-elastic-serving-placement](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/evaluate-elastic-serving-placement/SKILL.md) | Total bytes, duration and final downtime differ; charge congestion and protected-class regressions | Llumnix v1, LoongServe v2; actual inter-node placement required | 🟢 (paper decision contract; transport unvalidated) |
| **Diagnose / Configure / Optimize / Verify** | Cross-mesh shard intersections, required slow-link sends and local allgather replacement cost | [choose-parallel-training-plan](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/choose-parallel-training-plan/SKILL.md) | Separate inter-node traffic from local accelerator collectives; include staging and per-rank memory | Alpa v3 AL2; no current compiler or transport qualification | 🟢 (conditional communication mechanism) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | MoE Expert Parallelism All-to-All dispatch/combine transport over NVLink and RDMA fabrics via DeepEP V2.6 and NCCL Gin | [ep-alltoall-dispatch-combine](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/ep-alltoall-dispatch-combine/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: EP All-to-All communication transport; grouped-GEMM reasoning excluded | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Prefill-Decode KV-cache transport over RDMA, NVLink/IPC, TCP and GPUDirect Storage with routing and fallback detection | [pd-disaggregated-kv-transfer](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/pd-disaggregated-kv-transfer/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PD disaggregated KV transport over RDMA/NVLink/IPC/TCP | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | CUDA NCCL collective transport selection, topology diagnosis, GDR/PXN/NVLS/IB/RoCE tuning and nccl-tests busbw verification | [nccl-collective-transport](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/nccl-collective-transport/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: CUDA multi-GPU and multi-node collective transport on Network and OS/System layers | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Verify** | Linux PCIe/IOMMU topology inspection and configuration for GPU, NIC and NVMe co-location | [pcie-iommu-hardware-topology](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/pcie-iommu-hardware-topology/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: PCIe link, switch, P2PDMA, ACS and IOMMU topology | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Diagnose / Configure / Optimize / Verify** | Linux RDMA/RoCEv2/InfiniBand fabric observation, GPUDirect RDMA registration triage, perftest and mlx5 congestion diagnosis | [rdma-roce-ib-fabric-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/rdma-roce-ib-fabric-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux RDMA/RoCEv2/InfiniBand fabric paths | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Diagnose / Configure / Verify** | UCX transport selection, multi-rail rendezvous, RoCE/IB QoS, GPU memory/dmabuf zero-copy and container deployment | [ucx-transport-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/ucx-transport-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: UCX transport selection and multi-rail/RoCE/IB configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Configure / Verify** | DeepSeek 3FS client RDMA/io_uring deployment prerequisites and USRBIO ring I/O configuration | [distributed-fs-3fs](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/distributed-fs-3fs/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: 3FS RDMA and io_uring deployment prerequisites | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | NVMe-oF target/host configuration over RDMA and Linux nvme-rdma/nvme-tcp connections | [nvme-of-spdk-storage-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/nvme-of-spdk-storage-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: NVMe-oF target/host configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | Linux TCP/IP sysctl tuning (socket buffers, backlog, congestion control, TIME-WAIT reuse, TFO) and NIC RSS for serving and container networking | [linux-tcp-container-network-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-tcp-container-network-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux TCP/IP sysctl tuning and NIC RSS | 🟢 (source-derived candidate; empirical_validation not_run) |

Host/device transfers and same-host IPC are excluded from this row. Network
coverage above comes only from remote downloads, distributed agreement/replicas
and collective-specific evidence.

**Second-level targets:** AllReduce, AllGather, AllToAll, P2P ring; TP/SP/PP/EP collective patterns

---

## 5 · OS / System

System-level: scheduler, DVFS, process isolation, environment variables, driver state.

| Lifecycle step | What it covers | Candidate Skills | Cases / Experience | Evidence | Maturity |
|---|---|---|---|---|---|
| **Observe / Profile** | DVFS effect on first-run timing, process-level NPU ownership (proc-mem via npu-smi); cgroup CPU bandwidth counters (cpu.stat vs cpu.stat.local for ancestor throttling), hierarchy state | `ascend-device-health` (proc-mem check), `cgroup-resource-controls` | DVFS: always warm up before measuring; proc-mem occupancy check | MindIE-SD dit-parallel-opt @ 8481d39b; kernel cgroup-v2 docs (pack-mediated) | 🟢 |
| **Diagnose** | Shared-machine contamination: neighbor load, inter-window drift, temperature variation | `ascend-performance-analysis` (measurement discipline section) | Same-window A/B required; cross-window delta ≈ real gain magnitude | MindIE-SD perf-gate @ 8481d39b | 🟢 |
| **Diagnose** | Quota versus contention: cpu.stat vs cpu.stat.local (ancestor-caused throttling), memory PSI + event deltas, requested-versus-effective cpuset | `cgroup-resource-controls` | Allocation-is-not-efficiency prime rule; pressure alone is not causal proof | kernel cgroup-v2 docs (live 2026-10-15 + v6.12, pack-mediated, wave 6) | 🟢 (proposed procedure, unvalidated) |
| **Diagnose** | SIGKILL residual state: per-step time uniformly elevated by ~1 order of magnitude | `ascend-device-health` | npu-smi Health=OK does not prove card is clean; 4-step smoke required | MindIE-SD dit-parallel-opt @ 8481d39b | 🟢 |
| **Configure** | Card-group selection, env variables (`HCCL_OP_EXPANSION_MODE=AIV`), proc-mem occupancy check; cgroup quota/weight/cpuset configuration with hierarchy/delegation/permission preflight | `ascend-device-health`, `cgroup-resource-controls` | Card-group change = contract change; all baselines must be re-measured on new group; identify the authorized owner before proposing changes | MindIE-SD dit-parallel-opt + perf-gate @ 8481d39b; kernel cgroup-v2 docs (pack-mediated) | 🟢 |
| **Configure** | Env-preflight: verify device availability, driver health, Python env before measurement | `performance-ceiling-analysis` (env-preflight references TRT-LLM exec-env-check) | TRT-LLM exec-env-check pattern | TRT-LLM @ f33e0e5f | 🟡 |
| **Optimize** | CPU affinity check-then-pin (accelerator-local NUMA node, cross-round consistency), NUMA placement mode semantics (distribute/isolate/numactl) with page-cache-drop and numa_balancing rules, generation-vs-batch thread/affinity splits, thread-count env discipline, device-busy preflight with graceful-to-force PID escalation, structured ERROR/WARNING env checks, container flags and ulimits; cgroup resource reallocation as capacity spend (quota/weight/headroom reviews gated on observed stalls) | [os-process-placement](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/os-process-placement/SKILL.md), `cgroup-resource-controls`; [llama.cpp owner map](../src/inferrsi/knowledge/data/skill_library/systems/engines/llama-cpp/audit-llama-runtime-state/SKILL.md#choose-the-scope) | OMP_NUM_THREADS/PROC_BIND per scenario; `CPU_AFFINITY_CONF`; npu-smi usages preflight; `ASCEND_HOME_PATH` named-var correctness; rollback manifest before any change | TRT-LLM perf-host-optimization @ f33e0e5f; awesome-ascend-skills @ 75ec89c; ggml-org/llama.cpp @ `3e390af18de1131dda27913c00511725b4274c8a` (MIT; static inspection 2026-10-22 carried); kernel cgroup-v2 docs (pack-mediated); historical vllm-ascend Dockerfile/thread-env shipping defaults @ bc8115ed (Reference Matrix); ACLGraph @ 8a8e1e05ecb6 adds no OS-control evidence | 🟢 (scheduler RT/IO priority, IRQ isolation and DVFS source coverage is now in `linux-scheduler-irq-dvfs-tuning`; CPU `nice` remains unsourced; candidates remain unvalidated) |
| **Verify** | Card health check sequence: npu-smi Health, 4-step smoke verify, proc-mem occupancy; cgroup change verification (matched windows, application metrics, counter deltas, provenance, rollback) | `ascend-device-health`, `cgroup-resource-controls` | Health=OK ≠ card usable; SIGKILL residual state only detectable via smoke run | MindIE-SD @ 8481d39b; kernel cgroup-v2 docs (pack-mediated) | 🟢 |
| **Diagnose / Configure** | CPU optimizer share, NUMA locality and per-rank garbage-collection stalls; training/helper lifetime in recovery | `training-resource-budget`, `checkpoint-recovery-consistency` | Gate CPUAdam cores to stage-3 super_offload; fallback saver lifetime matters; historical MindSpeed 910A/910B binding requires actual device/NUMA/CPU mapping beyond tool presence | Reference CR1/CR6, C3; CR5 pinned affinity source | 🟢 (source guidance; no scheduling or privileged changes) |
| **Configure / Optimize** | FFCV OS-managed versus process-managed dataset caching | `training-input-pipeline` | Cache ownership is independent of nice/ionice/realtime scheduling | Reference B3 | 🟢 (configuration decision, not runtime result) |
| **Diagnose / Configure / Verify** | Scoped RTK learning transition: manager discovery versus consumer PATH resolution; unknown-path and binary-identity limits; platform-specific repair, diagnostic effects and process-restart boundary | [repository-evolution-analysis](../src/inferrsi/knowledge/data/skill_library/workflows/research/repository-evolution-analysis/SKILL.md) | Manager discovery is distinct from consumer command resolution; repair and process-environment refresh have separate boundaries | Magpie @ `9848a9062a65c49e074c09770dc7de73dd012bea`, parent `4b5d6d725fae3d8a263f6e43c707400e3765b84f`; [RTK transition](../src/inferrsi/knowledge/data/skill_library/workflows/research/repository-evolution-analysis/references/rtk-consumer-path-transition.md) | Source-derived conditional lesson only; upstream tests, consumer execution and platform repair not_run. No scheduler/cgroup/performance or skill-efficacy coverage |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Linux NVMe blk-mq and io_uring kernel path controls and queue/memlock prerequisites | [nvme-filesystem-io-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/nvme-filesystem-io-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux NVMe blk-mq and io_uring kernel path tuning | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Linux host/OS controls for CUDA NCCL collective transport, topology and GDR/PXN/NVLS/IB/RoCE tuning | [nccl-collective-transport](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/nccl-collective-transport/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Network and OS/System layers | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Optimize / Verify** | Linux jemalloc, THP, khugepaged, vm.* sysctls, RLIMIT_MEMLOCK and NUMA balancing tuning | [linux-memory-allocator-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-memory-allocator-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux host allocator and virtual memory tuning | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Configure / Verify** | Linux PCIe/IOMMU boot-time and topology controls (ACS, IOMMU modes, MPS/MRRS) | [pcie-iommu-hardware-topology](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/pcie-iommu-hardware-topology/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux PCIe/IOMMU topology inspection and configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Diagnose / Verify** | Linux host profiling permissions, scheduler/syscall/lock/cacheline diagnosis with perf and bpftrace | [linux-host-system-profiling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-host-system-profiling/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux host profiling with perf and bpftrace | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Configure / Optimize / Verify** | Linux CPU/IRQ isolation, RT/IO scheduling priority, IRQ affinity and DVFS/C-state wake-latency tuning | [linux-scheduler-irq-dvfs-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-scheduler-irq-dvfs-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: CPU/IRQ isolation, scheduling priority and DVFS/C-state controls | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Profile / Configure** | Scoped GPU/serving profiler instrumentation on Linux hosts (Nsight Systems, Kineto, Proton, NVTX) | [cuda-kernel-system-profiling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-kernel-system-profiling/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: scoped GPU profiler configuration and instrumentation | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Diagnose / Configure / Optimize / Verify** | nvidia-fs/cuFile/KvikIO host-side storage path, BAR1/PCIe telemetry and durability controls | [gpudirect-storage-cufile](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/gpudirect-storage-cufile/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: GDS/cuFile/KvikIO/nvidia-fs host-to-GPU direct I/O | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Observe / Configure / Verify** | DeepSeek 3FS FUSE/USRBIO client deployment prerequisites and io_uring/container setup | [distributed-fs-3fs](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/distributed-fs-3fs/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: 3FS FUSE and USRBIO client configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | Node-level NVIDIA GPU sharing boundaries across MIG, CUDA MPS and time-slicing in Kubernetes | [cuda-green-contexts-mps-mig](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-green-contexts-mps-mig/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: CUDA Green Contexts plus node-level GPU sharing boundaries | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | SPDK IOMMU/VFIO, hugepage/memlock and non-root host prerequisites for NVMe-oF | [nvme-of-spdk-storage-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/nvme-of-spdk-storage-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: SPDK NVMe and NVMe-oF target/host configuration | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | Linux UVM/HMM kernel module parameters and CXL.mem HDM decoder topology | [cuda-uvm-hmm-cxl-memory](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/cuda-uvm-hmm-cxl-memory/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: UVM/HMM kernel driver parameters and CXL.mem decoder topology | 🟢 (source-derived candidate; empirical_validation not_run) |
| **Diagnose / Configure / Verify** | Linux TCP/IP sysctl and NIC RSS host controls for serving gateways and container networking | [linux-tcp-container-network-tuning](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/linux-tcp-container-network-tuning/SKILL.md) | Source-derived candidate; no local efficacy | SKILL.md scope: Linux TCP/IP sysctl tuning and NIC RSS | 🟢 (source-derived candidate; empirical_validation not_run) |

**Second-level targets:** NPU driver, CANN runtime, container/process isolation

---

## Gap Summary

| Gap | Row | Priority | Next action |
|-----|-----|----------|-------------|
| Further native hardware-source coverage | Accelerator / Communication | Later source expansion | The equalization backfill now maps source-level candidates for NCCL (`nccl-collective-transport`), UCX (`ucx-transport-tuning`), RDMA/RoCE/IB (`rdma-roce-ib-fabric-tuning`), EP All-to-All (`ep-alltoall-dispatch-combine`), NVMe-oF (`nvme-of-spdk-storage-tuning`) and related transport paths, without native runtime or efficacy qualification. Existing CUTLASS/DeepGEMM/FlashInfer slices do not cover broad dispatch. ROCm remains unmined until an AMD target exists. |
| Earlier six-paper foundation archive unavailable | Uncredited original-archive mechanisms; original synthesis and standalone paper candidates | Input blocked for original-archive import | Supply the approved archive/readsets before importing its ZeRO-Infinity, FlexGen, Sarathi-Serve, DistServe, PagedAttention or Mooncake candidates; do not substitute config/discovery evidence. Separately, the fresh official-edition [DistServe phase-placement reference](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/optimization-search-policy/references/distserve-phase-placement/README.md) is retained under the existing search-policy owner as candidate / not_run source knowledge; it does not recover that archive or qualify runtime, device or service behavior. The separately sourced Mooncake analytical condition above does not recover the archive; novelty against the missing synthesis remains UNKNOWN. |
| Reviewed A–F qualification | Scoped Accelerator / Host / Network rows above | Separate future task | Candidates and author evidence do not establish runtime compatibility, measured gains or NPU support; no reproduction authorized |
| Save-path performance qualification (checkpoint) | SSD / Optimize + Verify | Low | DCP asynchronous staging, pinned-buffer reuse and completion gates are now sourced in `dcp-async-save-performance`; no local gains, NPU compatibility or backend durability verified. fastsafetensors-specific performance remains unsourced; no repeat mining authorized |
| Wave-7 input pipeline qualification | Accelerator / RAM / SSD / Network | Low | Mode-specific DALI behavior, FFCV current toolchain/distributed limits, Mosaic cache-churn and sample correctness remain unmeasured; no hardware run approved |
| Distributed recovery qualification | RAM / SSD / Network / Verify | Low | C3/C4 contracts extracted; replica transport, whole-state completeness, world-size changes and actual failure recovery remain unvalidated |
| Cross-resource applicability and historical evidence | Accelerator / RAM / OS | Low | DeepSpeed buffer_size units/dispatch outside inspected config; MindSpeed historical pin/default license and selected allocator/wrapper/affinity paths resolved, while full search/cache behavior, current compatibility and measured benefit remain open; CR6 is expert methodology, not measured gains |
| OS/System CPU `nice` priorities | OS / Optimize | Low | `linux-scheduler-irq-dvfs-tuning` covers RT/IO priorities, and `os-process-placement` explicitly leaves CPU `nice` uncovered; keep open until a source-backed candidate covers it |
| vLLM-RLT recurrent-depth KV finalization | Accelerator / KV correctness / Verify | Source-guidance candidate; native/efficacy not_run | [One operating candidate](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-rlt/audit-recurrent-kv-finalization/SKILL.md) traces synchronous host-KVMetadata exit/copy/validity → later depth-specific attention → normal release/wait/free. LAST_EXITED planes, SHARED single plane, bookkeeping and CUDA completion remain distinct; DeviceKVMetadata/async/speculation/capacity/transport excluded. [Intake](reviews/issue91-vllm-rlt-intake.md) retained |
| AFD P2pNccl completion, graph and transport qualification | Accelerator / Communication / Verify | Candidate audit delivered; native qualification gap remains | [audit-afd-p2p-exchanges](../src/inferrsi/knowledge/data/skill_library/systems/engines/afd-plugin/audit-afd-p2p-exchanges/SKILL.md) covers rank and peer/stage ownership at its pin. The `afd_plugin` runtime descriptor remains unverified; underlying completion, DBO/graph and physical/multi-host transport are unqualified. Historical [intake](reviews/issue91-afd-plugin-intake.md) retained; no new Network coverage |

**Resolved gaps since initial matrix (all high/medium priority cleared):**
- ~~Host overhead profiling + optimization skills~~ → `host-overhead-profiling`, `host-overhead-optimization` ✅
- ~~Parallelism strategy skill~~ → `ascend-distributed-parallel` ✅
- ~~NPU optimization casebook~~ → `ascend-optimization-casebook` ✅
- ~~SIGKILL / card-health recovery~~ → `ascend-device-health` ✅
- ~~Same-window A/B acceptance skill~~ → covered in `ascend-optimization-casebook` (per-case evidence schema) ✅
- ~~Kernel writing skill (Triton-Ascend / AscendC TileIR / CuTe)~~ → `kernel-writing-guide` ✅
- ~~Host memory lifecycle (pinned memory / GIL / H2D async)~~ → `host-memory-management` ✅
- ~~Operator-level tuning (pypto-op-perf-tune, AscendC tiling)~~ → `ascend-operator-tuning`, `ascendc-tiling-design` ✅
- ~~Serving-level weight loading / startup overhead~~ → `weight-loading-optimization` ✅
- ~~OS/System Optimize (CPU affinity, NUMA process placement, env discipline)~~ → `os-process-placement`, `cgroup-resource-controls`, `linux-scheduler-irq-dvfs-tuning` ✅ (equalization backfill adds scheduler/IRQ/DVFS source coverage; no measured efficacy)
- ~~OS/System isolcpus, IRQ affinity and RT/IO scheduler priorities (ionice / SCHED_FIFO / SCHED_RR), DVFS/C-state tuning~~ → `linux-scheduler-irq-dvfs-tuning`, `os-process-placement` ✅ (source-derived candidates; CPU `nice` remains open in the gap table; no measured efficacy)
- ~~Disk-level loading mechanics (mmap/mlock/dio/lazy, pinned staging, parallel reads)~~ → `weight-loading-optimization` §6-7 ✅ (wave 5: llama.cpp, fastsafetensors)
- ~~Runtime KV-to-disk tiering~~ → `kv-tier-management` ✅ (wave 5: LMCache)
- ~~Load-path measurement protocol (SSD Verify)~~ → `weight-loading-optimization` §7 ✅ (wave 5: fastsafetensors)
- ~~Checkpoint save/restore semantics~~ → `weight-loading-optimization` §8 ✅ (wave 6: fastsafetensors saver, pack-approved scope)
- ~~Standalone block-device measurement methodology (fio-class)~~ → `storage-io-measurement` ✅ (wave 6: fio + sysstat pack)
- ~~DCP save-path performance mechanisms~~ → `dcp-async-save-performance` ✅ (wave 7; staging/pause/reuse/CPU-RAM-I/O trade-offs sourced, no measured gains)
- ~~cgroup v2 resource controls~~ → `cgroup-resource-controls` ✅ (wave 6: kernel docs pack)

---

## PR coverage table

Use this table in the PR description for `opus/meta-skill-bootstrap`.

| Search Space | Observe / Profile | Diagnose | Configure | Optimize | Verify |
|---|---|---|---|---|---|
| **Accelerator** | 🟢 `ascend-performance-analysis`, `dense-performance-evidence`, `cann-attribution-overlap` (code_ref attribution), `diagnose-vllm-admission-pressure`, `audit-vllm-kv-lifetimes` (event-ledger requirement) | 🟢 `ascend-performance-analysis`, `performance-ceiling-analysis`, `cann-attribution-overlap`, `diagnose-vllm-admission-pressure`, `audit-vllm-kv-lifetimes`, `ascend-aclgraph-capture-replay`, `torchnpu-device-memory-lifecycle`, `audit-llama-runtime-state` (source candidate; native not run), `audit-sglang-diffusion-lifetimes` (source candidate; native not run) | 🟢 `ascend-graph-mode`, `ascend-model-adaptation`, `ascend-distributed-parallel`, `diagnose-vllm-admission-pressure`, `ascend-aclgraph-capture-replay`, `torchnpu-device-memory-lifecycle` (conditional proposals) | 🟢 `ascend-optimization-casebook`, `optimization-search-policy`, `kernel-writing-guide`, `ascend-operator-tuning`, `ascendc-tiling-design`, `cann-attribution-overlap` (bounded overlap), `diagnose-vllm-admission-pressure`, `ascend-aclgraph-capture-replay`, `torchnpu-device-memory-lifecycle` (unmeasured proposals) | 🟢 `dense-performance-evidence`, `rsi-evidence`, `claim-contract`, `cann-attribution-overlap` (overlap acceptance), `diagnose-vllm-admission-pressure`, `audit-vllm-kv-lifetimes`, `ascend-aclgraph-capture-replay`, `torchnpu-device-memory-lifecycle` (proposed checks), `audit-llama-runtime-state` (source candidate; native not run), `audit-sglang-diffusion-lifetimes` (source candidate; native not run) |
| **RAM / Host** | 🟢 `host-overhead-profiling`, `cgroup-resource-controls` (PSI/events) | 🟢 `host-overhead-profiling`, `torchnpu-pinned-host-memory-lifecycle`, `audit-llama-runtime-state` (source candidate; native not run), `audit-sglang-diffusion-lifetimes` (source candidate; native not run) | 🟢 `host-memory-management`, `kv-tier-management`, `cgroup-resource-controls` (memory limits), `torchnpu-pinned-host-memory-lifecycle` (version/path-gated) | 🟢 `host-overhead-optimization`, `kv-tier-management`, `torchnpu-pinned-host-memory-lifecycle` (unmeasured proposals) | 🟢 `cgroup-resource-controls` (verification contract), `dense-performance-evidence`, `torchnpu-pinned-host-memory-lifecycle` (proposed checks), `audit-llama-runtime-state` (source candidate; native not run), `audit-sglang-diffusion-lifetimes` (source candidate; native not run) |
| **SSD / Storage** | 🟢 `storage-io-measurement`, `dcp-async-save-performance` (phase boundaries) | 🟢 `weight-loading-optimization`, `storage-io-measurement`, `training-input-pipeline`; 🟡 startup incidental | 🟢 `training-input-pipeline`, `training-resource-budget`, `dcp-async-save-performance`, `checkpoint-recovery-consistency`; 🟡 FP8 loading | 🟢 `weight-loading-optimization`, `kv-tier-management`, `training-input-pipeline`, `training-resource-budget`, `dcp-async-save-performance` (gains unmeasured) | 🟢 `weight-loading-optimization`, `storage-io-measurement`, `dcp-async-save-performance`, `checkpoint-recovery-consistency` (procedures only) |
| **Communication** | 🟢 `ascend-performance-analysis` | 🟢 `ascend-performance-analysis`, `ascend-distributed-parallel`, `cann-attribution-overlap` (wait-aware) | 🟢 `ascend-distributed-parallel` | 🟢 `ascend-distributed-parallel`, `cann-attribution-overlap` (evidence-gated overlap) | 🟢 `ascend-distributed-parallel`, `ascend-performance-analysis`, `cann-attribution-overlap` |
| **OS / System** | 🟢 `ascend-device-health` (proc-mem), `cgroup-resource-controls` (cpu.stat/local) | 🟢 `ascend-device-health`, `ascend-performance-analysis`, `cgroup-resource-controls` (quota-vs-contention) | 🟢 `ascend-device-health`, `cgroup-resource-controls` (quota/weight/cpuset) | 🟢 `os-process-placement` (affinity/NUMA/threads/env), `cgroup-resource-controls` (capacity-spend reallocation) | 🟢 `ascend-device-health`, `cgroup-resource-controls` (verification contract) |

**Wave-7 additions to the coverage summary above:**

| Search Space | Observe / Profile | Diagnose | Configure | Optimize | Verify |
|---|---|---|---|---|---|
| Accelerator | `training-input-pipeline` | `training-resource-budget`, `dcp-async-save-performance` | `training-input-pipeline`, `training-resource-budget` | `training-input-pipeline`, `training-resource-budget` | No new device validation |
| RAM / Host | `training-input-pipeline`, `dcp-async-save-performance` | `training-input-pipeline`, `training-resource-budget` | All four wave-7 skills | Input/budget/DCP candidates | DCP lifetime + recovery contracts only |
| Communication / Network | `training-resource-budget` expert note | Expert collective diagnosis + recovery agreement | Remote input downloads + recovery replicas | Remote input predownload only | Expert measurement + recovery agreement procedures |
| OS / System | No new observation tool | `training-resource-budget`, `checkpoint-recovery-consistency` | Budget/locality/lifetime + FFCV cache ownership | FFCV cache ownership only | No new OS runtime validation |

**Reviewed-paper additions:** the individual rows in §§1, 2 and 4 bind each
mechanism to its named target and stage. A–F add no SSD or OS mechanism here.
E/F are methodology references only, and Magpie coordination remains pending;
none fills a Network cell. The summary tables immediately above retain the earlier
coverage as a baseline; the detailed rows in §§1, 2 and 4 include the paper additions.

**Skill-consumption integration:** Reference A1 → existing CLI metadata catalog,
explicit named instructions and on-demand resource-path resolution. This is a
cross-cutting consumption connection, not a new hardware performance cell or a
third authoritative matrix. Narrow offline checks do not promote skills.

**Optimization targets added in this branch:**
- Kernel profiling (CANN CSV pipeline, 5-layer analysis, operator-level msprof loop)
- Graph compilation (npugraph_ex capture-replay, FX passes, memory reuse)
- Model adapter (FP8, KV replication, multimodal)
- Distributed parallelism (USP/CP strategy, topology rules, masking formula, attribution)
- Host overhead (GPU idle / host-prep verdict, NVTX root-cause, line_profiler loop)
- Host memory (pinned memory, async H2D, GIL avoidance, NUMA allocation)
- Device health (topology validation, SIGKILL detection, 4-step smoke)
- NPU optimization casebook (5 bottleneck classes: AI-CPU fallback, memory-bound, comm-exposed, graph-compile, scheduling)
- Kernel writing (Triton/CuTe/AscendC routing, 6 correctness rules, verify-before-benchmark workflow)
- Search policy (phase-locked round, RRSI constraints, CRISP critical-step)
- Skill evolution (Trace2Skill pool consolidation, SkillOpt bounded edit)
- Benchmark design (goodput, three-regime, InferRSI evidence trail)
- Repository intelligence (LTC temporal split, Magpie patterns, Change2Task, Chronos)
- Operator tuning campaign (accuracy gate, staged escalation, metric contract, routing tables)
- AscendC tiling design (four-element template, fullload-vs-split, per-class routing, chip-generation tables)
- Weight load path and startup overhead (fixed-overhead accounting, sharded verification, prefetch rules, offload tiers)
- OS-level process placement (affinity pinning, NUMA mode semantics, thread env discipline, device-busy preflight, env checks)
- Loading modes and high-throughput loading (mmap/mlock/dio/lazy, bounce-buffer readers, GDS direct reads, readiness overlap, static fit planner, phase-timer measurement)
- KV cache tiering (L1/L2 hierarchy, store/retain/prefetch/evict policies, concurrency-vs-RAM admission, local adapters, serde)
- Checkpoint save/restore semantics (sync sharded writes, per-file atomic publish, opt-in fsync, explicit unsupported list)
- Storage I/O measurement (workload matching, requested-vs-achieved depth, cache-state ledger, device/process attribution, saturation guards, two-layer evidence gate)
- Cgroup v2 resource controls (quota-vs-contention, requested/effective cpuset, memory pressure+events, io caps, delegation preflight, rollback contract)
- CANN attribution and overlap (code_ref ownership, dependency DAG, bounded multistream, metric separation, lineage discipline)

- Training input pipelines (executor-gated queue/buffer sizing, bounded sample look-ahead, shard cache churn, OS/process cache ownership)
- Checkpoint recovery consistency (readiness/step gates, complete iteration selection, helper/replica failure domains)
- Cross-resource training budgets (ZeRO offload constraints, attributed compute/collective/NUMA/GC diagnosis, historical NPU adaptive-memory case)
- DCP asynchronous save performance (caller pause, staging/upload distinction, cache reuse, bounded in-flight saves and contention)

- vLLM admission and KV lifetime diagnosis (independent budgets, async readiness, completion/retention/failure ownership; concrete backend unverified)
- vLLM-Ascend ACLGraph runtime (effective dispatch, caller-owned replay buffers, branch-specific ordering and capture-resource proposals)
- TorchNPU device/host allocator lifecycles (separate memory domains/counters, stream-use versus ordering, feature gates and unresolved conflicts)

**Skill count (historical `opus/meta-skill-bootstrap` snapshot):** 36 branch-added candidate skills + 5 inherited skills = 41 skill directories. All branch-added skills remain `status: candidate`; inherited skills retain their original metadata. None promoted. The current reviewed registry has 98 entries (`skill-index.json`, see #1890/#1910); this section preserves the original branch list.

The five wave-8 additions are Dot bundle-mediated code/docs intelligence, not
paper extraction or measured gains. Their source pins are independent; no
combined stack compatibility is established. No new SSD, Network or OS-priority
coverage is claimed; device HBM remains separate from host RAM.


## RFC 17: existing main knowledge mapped to resources

These are locally inspected **existing imported records**, not new skills or
new measured effectiveness. The [Reference Matrix reconciliation](reference-matrix.md#rfc-17-reconciliation-inspected-main-corpus)
links their exact IDs/pins/readsets and the [ownership contract](knowledge-base.md).
The five resource rows above remain authoritative; no new coverage is credited
for translation, filename, package installation or an unexamined trace.

| Resource | Stage / named subtargets | Existing canonical support | Boundary |
|---|---|---|---|
| Accelerator | Diagnose/Configure/Verify: attention-generation dispatch, paged-decode planning, compiler guards, KV strategies, fusion resource limits | [Dependency records](../src/inferrsi/knowledge/data/skill_library/records/README.md); FlashAttention, FlashInfer, PyTorch, Transformers, Triton | Source guidance only; selected backend, pointer lifetime, precision and resource envelope require target validation |
| Accelerator | Configure/Optimize/Verify: residual reuse, KV compression, sequence partition and pipeline freshness | [Peer records](../src/inferrsi/knowledge/data/skill_library/records/README.md); Cache-DiT, LMDeploy, xDiT | Approximation/capacity gains do not establish latency or quality gains; preserved LMDeploy regression |
| RAM / Host | Diagnose/Configure: group offload staging, CPU expert work, host prefix residency | Diffusers dependency card; [Strata tuning](../src/inferrsi/knowledge/data/skill_library/records/strata.common.llm.controlled_execution_tuning.json); SGLang HiCache peer card | Host budget and transfer/recompute cost remain distinct from device HBM |
| SSD / Storage | Configure/Verify: prefix L3 sharing, prefetch/layout/eviction and hit-state comparisons | [SGLang HiCache](../src/inferrsi/knowledge/data/skill_library/records/sglang.cuda.llm.hierarchical_prefix_cache.json) | Storage backend qualification pending; larger private host cache is not cross-instance sharing |
| Communication / Network | Diagnose/Configure/Verify: disaggregated KV transfer, topology-dependent sequence parallelism | [TRT-LLM disaggregation](../src/inferrsi/knowledge/data/skill_library/records/tensorrt_llm.cuda.llm.prefill_decode_disaggregation.json); [xDiT](../src/inferrsi/knowledge/data/skill_library/records/xdit.cuda.diffusion.parallelism_freshness_and_topology.json) | Interconnect/layout/queue cost, backpressure and recovery; H2D/IPC are not counted here |
| OS / System | No new OS-control mechanism credited | Existing OS-specific rows retained | Process/stage ownership and installed access are not scheduler-priority or cgroup evidence |
| Accelerator / Host | Observe/Verify: actual active batch, admission/drain scope and state lifetime | [Shared internal case](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/admission-drain-occupancy.md); [Drama3 rejected directions](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/drama3-rejected-directions.md); [streaming serving measurement](../src/inferrsi/knowledge/data/skill_library/records/vllm_omni.common.audio.streaming_serving_measurement.json) | Recorded observation versus interpretation; frozen evidence preserved (`evidence/drama3-b300-scale150/results/diagnostic-lessons.md`), no new service gain |

The existing casebook/search-policy path now also exposes rejected directions
for [Qwen B300](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/qwen-b300-rejected-directions.md),
[Qwen Ascend](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/qwen-ascend-rejected-directions.md)
and [Drama3](../src/inferrsi/knowledge/data/skill_library/casebooks/inference/inference-optimization-casebook/cases/drama3-rejected-directions.md).
They inform Observe/Diagnose/Verify under their recorded Accelerator/Host scope;
no new green coverage, Network/OS capability or measured gain is credited.
Current applicability and a changed condition must be established before retry.

The 15 contribution abstracts for Strata, vLLM, SGLang, SGLang-Omni and vLLM-Omni
supply scoped architecture, tuning and validation navigation, including their
English procedures. They do not qualify every backend listed by their upstream
projects. Main-only contribution, dependency and peer material remains at its
original owners rather than duplicated under local skills.

## PyTorch compiler and checkpoint scope selection

Use the [existing-owner scope map](../src/inferrsi/knowledge/data/skill_library/README.md#pytorch-compiler-and-checkpoint-scope-routing)
to distinguish CUDA compiler guards/capture/output lifetime from the DCP
Accelerator staging-pause, RAM/Host snapshot and SSD/Storage save entries.
The shared diagnostic questions are actual mutation/liveness and named timing
boundaries; graph replay is not staging/upload completion, and DCP completion
does not establish replay eligibility. Existing source-derived maturity and
resource coverage remain unchanged; no combined protocol is introduced.

## TensorRT-LLM shared assumptions

Use the [methodology and disaggregation map](../src/inferrsi/knowledge/data/skill_library/README.md#tensorrt-llm-source-and-responsibility-routing)
for the TensorRT-LLM Accelerator, RAM/Host, SSD/Storage, Communication/Network
and OS/System entries. Its evidence row fixes the comparison contract; the five
resource rows assess host exposure, startup/request units, transport/layout and
queue costs, kernel correctness and placement controls against the existing
peer card. The retained methodology and PD pins are separate source scopes;
this adds no measured/green cell, new runtime mechanism or compatible-stack claim.

## Issue #27: Drama3 NPU readiness (guidance only, no new coverage)

The [Drama3 NPU readiness supplement](field-notes/drama3-npu-readiness.md) is a scoped task
artifact: a stage/state execution map, a state-correctness contract (with a
CPU-only reference fixture) and a measurement/quality contract reusing the pinned
GPU `benchmark.py` and only the `load_runtime` record/summary checks of the frozen
`evidence/drama3-b300-scale150` validator; a target plan/verdict remains a gap. It
adds **no 🟢 cell and no measured NPU coverage**; every Drama3 NPU status is
`unverified`, and target qualification is pending the owner-resolved
hardware/software/model/service/evaluation/authority tuple. The five resource
rows above remain authoritative; the two-matrix contract is unchanged.

## MLX framework guidance (source-derived)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
|---|---|---|---|
| Accelerator | Observe / Diagnose / Verify: submission versus completion, fence/event dependency ordering and selected backend dispatch | [lazy-evaluation-stream-lifetimes](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/mlx/lazy-evaluation-stream-lifetimes/SKILL.md) | Pinned CPU/Metal/CUDA source paths; no native device execution or measured gain |
| RAM / Host | Observe / Diagnose / Verify: graph-reference detachment versus in-flight Data retention and result availability | [execution/lifetime contract](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/mlx/lazy-evaluation-stream-lifetimes/references/execution-lifetime.md) | Backend-specific retention mechanisms; allocator eviction and physical-memory release remain outside the readset |

No new measured or green coverage is credited. Stream dependency guidance does
not add a Communication/Network capability; no SSD or OS control is introduced.
`common` indexing categorizes framework guidance and certifies no backend.

## vLLM-Omni incremental abort guidance

Route general stage/model/output decisions through the
[engine source and responsibility map](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-omni/SKILL.md#source-and-responsibility-map).
For receipt, wait-only timeout or retained transfer resources, follow
[abort validation](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-omni/sub-skills/omni-validation/SKILL.md)
and its [three completion boundaries](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-omni/sub-skills/omni-validation/references/abort-acknowledgment.md#keep-three-completion-boundaries-separate).
The map keeps the engine and incremental abort source snapshots separate.

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
|---|---|---|---|
| Accelerator / RAM / Host | Diagnose / Verify: abort submission, logical acknowledgment, partial AR output and separately queued transfer reclamation | [Abort acknowledgment reference](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-omni/sub-skills/omni-validation/references/abort-acknowledgment.md) under the existing validation skill | Source control-flow and queue ownership, not native device synchronization or measured release completion |
| RAM / Host | Observe / Diagnose / Verify: correlated waiter lifetime, blocking submission, wait-only timeout and late result routing | Same canonical reference, source `18c3bd5d2d4323bc7adca1ac3c465c4a53bbfb6e` | Queue timeout does not certify engine cancellation; actual API/backend/next-request validation not_run |

These extend source-derived guidance without a new measured/green cell. No new
SSD, Network or OS-control coverage is credited by local RPC or release-task code.

## MLX-LM application guidance (source-derived)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
|---|---|---|---|
| RAM / Host | Observe / Diagnose / Configure / Verify: request UID/stage/cache-row alignment, prefix identity/copy/trim/eviction and cooperative stop | [generation-cache-lifecycle](../src/inferrsi/knowledge/data/skill_library/systems/engines/mlx-lm/generation-cache-lifecycle/SKILL.md) | Logical cache state and allocated storage differ; native model/row/stop behavior unrun |
| Accelerator | Observe / Diagnose / Verify: prefill cache evaluation and asynchronous decode submission/read boundary | [generation/batch contract](../src/inferrsi/knowledge/data/skill_library/systems/engines/mlx-lm/generation-cache-lifecycle/references/generation-batch.md) | Application calls MLX primitives; CPU checks cannot certify Metal/CUDA dispatch, quality or serving performance |

No measured or green coverage is credited. Application batching is not a new
Network/OS capability; no SSD mechanism is added. `common` indexes guidance and
does not certify backend compatibility.

## Diffusers invocation guidance (source-derived)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
|---|---|---|---|
| RAM / Host | Observe / Diagnose / Configure / Verify: wrapper versus reused component identity, per-invocation scheduler schedule/index ownership | [diffusers-invocation-state](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/diffusers/diffusers-invocation-state/SKILL.md) | Configuration means selecting the existing invocation/scheduler owner; no new manager. Real caller admission and runtime overlap are unverified. |
| Accelerator | Observe / Diagnose / Verify: post-step callback, next-iteration interrupt observation and normal output/cleanup tail | [invocation ownership path](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/diffusers/diffusers-invocation-state/references/ownership.md) | Cooperative loop skipping does not revoke submitted kernels; model/device/quality, exception cleanup and performance remain unrun. |

For group/leaf offload staging and host/device transfer tradeoffs, select the
separate CUDA dependency [offload record](../src/inferrsi/knowledge/data/skill_library/records/diffusers.cuda.diffusion.group_offload_transfer_overlap.json).
The [two-pin invocation/offload boundary](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/diffusers/diffusers-invocation-state/SKILL.md#offload-or-invocation-state)
adds routing only: the common invocation candidate does not qualify that CUDA
recipe, an NPU path or a combined stack. Existing coverage/maturity stays unchanged.

No measured or green coverage is credited. This adds no SSD, Network or OS
capability and does not retest the existing offload mechanism. `common` indexes
framework guidance without certifying backend compatibility.

## DeepInfer bounded source guidance

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
|---|---|---|---|
| Accelerator | Diagnose / Configure / Verify: configured-width DFlash drafts versus budgeted verification rows; lagged CPU totals and GPU ZOS per-request metadata correction | [budget-speculative-verification](../src/inferrsi/knowledge/data/skill_library/systems/engines/deepinfer/budget-speculative-verification/SKILL.md) | Source constraints and cost objective, not sampling-distribution proof, dispatch qualification or measured gain |
| Accelerator / RAM / Host | Diagnose / Configure / Verify: retained query dependency closure, separately preserved full-layout KV, SWA valid-state bounds and nested ring-sizing gates | [bound-windowed-attention-replay](../src/inferrsi/knowledge/data/skill_library/systems/engines/deepinfer/bound-windowed-attention-replay/SKILL.md) | Model-specific boundary/rollback/cache contract; native equivalence and resource measurements unrun |
| RAM / Host | Observe / Diagnose / Verify: host work overlap, one-step retained state, repair and drain obligations | [Existing host-overhead owner case](../src/inferrsi/knowledge/data/skill_library/systems/platforms/host/host-overhead-optimization/references/deepinfer-zero-overhead-scheduling.md) | Source-level schedule, no reproduced host-gap reduction or complete-service latency result |

These rows add source-derived procedure guidance; native execution and measured
gains remain unverified. They do not add measured resource coverage:
local host scheduling and source references to collectives do not establish new
SSD, Network or OS-control coverage. Backend and production-service scope remain
separate from the public release's inspected code paths.

## Task-specific evaluation coverage (issue #60)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator / Host / service boundary | Observe / Verify: select task quality and reference parity; freeze workload, timing, SLOs, units and failure accounting; distinguish agent replay from live task success | [inference-benchmark-design task reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/task-benchmark-selection.md) and [commands](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/benchmark-commands.md) | Cross-task measurement guidance, not new measured hardware coverage. A text HTTP smoke cannot validate TTS, duplex, image/video quality, repeated A/B or production capacity. No runtime adapter or automatic evaluator is added. |
| Accelerator / Host / decoded-audio boundary | Observe / Verify: derive cache-aware ASR startup/steady mel geometry and decoded frontier; distinguish slot reset/reuse, EOU, EOF and full stream reset; retain optional-model test coverage | [inference-benchmark-design ASR reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/cache-aware-asr-stream-boundaries.md) | NeMo-Speech.cpp `20999cc921d2b14aa58708f61756a8b2e787ba20`; selected source and test definitions, author ASR benchmark only. Candidate / empirical not_run; no executed model, device, long-stream/load, ASR quality or service gain and no new runtime adapter. |

## SGLang scope selection

Use the [versioned entry comparison](../src/inferrsi/knowledge/data/skill_library/systems/engines/sglang/SKILL.md#choose-among-source-pins)
to distinguish LLM engine/Radix ownership, the separate CUDA HiCache peer's
prefix-KV host/storage policy, and multimodal_gen diffusion stage/instance,
component-use and timeout/job-finalizer lifetimes. This adds routing only.
Common indexing is not CUDA/NPU qualification; process transport/IPC is not new
Network coverage. Existing resource cells and maturity boundaries remain unchanged.

## Hopper kernel reasoning (source-derived)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator | Observe / Diagnose / Configure / Verify: TMA full/empty stage ownership and parity, WGMMA group completion and SS/RS layouts, register/SMEM/epilogue budgets, software persistent scheduling and FP8 scale/promotion contracts | [reason-hopper-kernels](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-hopper-kernels/SKILL.md), with [systematic source selection](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-hopper-kernels/references/sources.md) | Candidate mechanisms qualified by selected pinned code and versioned documentation; remaining source bodies unmined, Blackwell-only recipes excluded. No GPU compilation, accuracy, profiling or performance run. |

This adds conditional Hopper guidance without new measured or green coverage.
Registers, SMEM and HBM remain device resources; local CTA/cluster coordination
and tile scheduling add no RAM/Host, SSD, Network or OS-control coverage.

## Blackwell kernel reasoning (candidate)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator | Observe / Diagnose / Configure / Verify: `tcgen05.mma` (UMMA) single-thread async issue, TMEM allocation and epilogue budgets, 1-CTA vs 2-CTA cluster MMA, CLC dynamic scheduling and native block-scaled FP8/NVFP4/MXFP4 contracts | [reason-blackwell-kernels](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-blackwell-kernels/SKILL.md), with [tcgen05/TMEM](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-blackwell-kernels/references/tcgen05-and-tmem.md), [CLC/scheduling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-blackwell-kernels/references/clc-and-scheduling.md) and [block-scaled FP4/FP8](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-blackwell-kernels/references/block-scaled-fp4-fp8.md) | Candidate SM100/SM100a guidance (`empirical_validation=not_run`); Hopper-only WGMMA register schedules excluded. No GPU compilation, numerical parity, ncu profiling or performance run. |

This adds conditional Blackwell guidance without new measured or green coverage.
TMEM, SMEM, registers and HBM3e remain device resources; cluster scheduling and
block-scaled MMA add no RAM/Host, SSD, Network or OS-control coverage.

## Fused MoE and grouped GEMM kernel reasoning (candidate)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator | Observe / Diagnose / Configure / Verify: MoE grouped GEMM layout variants (`MGroupedContiguous`, PSUM + `swap_ab`, zero-host-sync `MGroupedMasked`, `KGroupedContiguous`), Blackwell MoE decode mixed TMA+CPASYNC loading, MoE-grouped scaling-factor layouts (`stride(-3)`, PSUM gap-skipping, K-grouped cumsum, SM100 Mega-MoE ring-buffer SFs), modular `prepare/experts/finalize` padding and EP `-1` masking, and DeepEP V2.6 SM-budget contention / EPLB hot-expert skew | [reason-moe-kernels](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-moe-kernels/SKILL.md), with [grouped layouts and scaling](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-moe-kernels/references/grouped-gemm-layouts-and-scaling.md), [MoE dispatch and EP overlap](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-moe-kernels/references/moe-dispatch-and-ep-overlap.md) and [sources](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-moe-kernels/references/sources.md) | Source-derived CUDA SM90/SM100 candidate guidance (`empirical_validation=not_run`); MoE-specific delta only (dense Hopper grouped scheduling and dense Blackwell block scaling remain with their existing owners). No GPU compilation, numerical parity, ncu/nsys profiling, or multi-node EP run. |

This adds conditional MoE kernel reasoning guidance without new measured or
green coverage. Dense Hopper grouped scheduling stays with
`reason-hopper-kernels` and dense Blackwell block scaling stays with
`reason-blackwell-kernels`. Device grouped-GEMM layout, MoE block-scaling,
alignment padding, and DeepEP V2.6 SM-budget / EPLB hot-expert skew guidance
remain Accelerator / MoE-pipeline guidance only; zero RAM/Host, SSD, Network or
OS-control coverage credit is claimed.

## MLA, FlashMLA, and sparse-MLA (DSA) kernel reasoning (candidate)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator | Observe / Diagnose / Configure / Verify: absorbed-KV FP8/FP4 format generations (legacy Hopper V3.2 `656 B/token` vs DeepSeek-V4.1 SM100 `528 B`/`288 B`), token-level top-k DeepSeek Sparse Attention (DSA) prefill/decode API guards and transposed LSE, split-KV gating/metadata planning and partial-LSE reduction, FlashInfer Batch-MLA 9-backend auto policy and declarative `MLAPlanCapabilities` rejection guards (`skip_softmax` + `lse`, packed vs split views), SM90 all-FP8 decode, and `mla_kv_pack` FP8 packing | [reason-mla-kernels](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-mla-kernels/SKILL.md), with [KV formats and DSA contracts](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-mla-kernels/references/mla-kv-formats-and-dsa-contracts.md), [split-KV scheduling and dispatch](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-mla-kernels/references/split-kv-scheduling-and-dispatch.md) and [sources](../src/inferrsi/knowledge/data/skill_library/systems/platforms/cuda/reason-mla-kernels/references/sources.md) | Source-derived CUDA SM90/SM100/SM103 candidate guidance (`empirical_validation=not_run`); MLA / FlashMLA / token-level top-k DSA delta only. `FlashMLA/csrc/ascend_kernels/` exists upstream at `98cea922` and is excluded as a readset boundary; 3-branch NSA training kernels and multi-kernel PDL/GDC overlap internals are excluded. No GPU compilation, numerical parity, profiling, or benchmark run. |

This adds conditional CUDA MLA / FlashMLA / DeepSeek Sparse Attention (token-level
top-k) reasoning guidance without new measured or green coverage. Foundational
dense FlashAttention 1/2/3 paper principles stay with
`diagnose-attention-bottlenecks`, dense Hopper SM90 mechanics stay with
`reason-hopper-kernels`, dense Blackwell SM100 mechanics stay with
`reason-blackwell-kernels`, and Fused MoE / grouped GEMM contracts stay with
`reason-moe-kernels`. Historical dependency cards remain untouched. Device KV
formats, tile scheduling, and backend dispatch remain Accelerator guidance only;
zero Ascend/NPU, RAM/Host, SSD, Network, or OS-control coverage credit is claimed.

## DwarfStar source-derived execution/state graph

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
## Splash source-derived planning and state

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
## Lily exact-model source contracts

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
## Husky research questions, not measured coverage

| Resource | Stage | Owner | Evidence boundary |
| --- | --- | --- | --- |

## LoopX Goal governance (cross-cutting workflow)

| Scope / stage | Named decision mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Cross-cutting Observe / Diagnose / Verify | Current Todo authority versus Markdown/index/audit projections; missing active Goal state, complete terminal evidence and ordered capability/workspace/inbox/repair decisions | [rsi-evidence Goal governance](../src/inferrsi/knowledge/data/skill_library/workflows/governance/rsi-evidence/references/loopx-goal-governance/README.md) | Pinned LoopX source/doc/test assertions, `f094b2cfb2acde7a4a0d4d875bba52f64ac31ba9`; source-derived candidate, runtime and agent evaluation `not_run` |
| Cross-cutting Diagnose / Verify, consumed by experiment selection | Local accounting effect/request identity, index CAS, commit repair versus replay lookup, exact Goal instance and external-effect crash-window limits | Same owner; [optimization-search-policy](../src/inferrsi/knowledge/data/skill_library/playbooks/planning/optimization-search-policy/SKILL.md#goal-admission-and-accounting-source-knowledge) links it | Local receipt idempotency does not prove external exactly-once or a supplier-side hard cost cap; a decision/receipt is not a campaign verdict |

This adds workflow knowledge, with no new green or measured resource cell.
Agent coordination/accounting is not Accelerator, Communication/Network or
OS-control qualification; local journal files do not establish SSD performance.
The existing five resource rows and all prior source/evidence boundaries remain
unchanged.

## Project Maya model-specific source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

## vLLM Metal selected source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

## mistral.rs Metal paged-attention source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

## MLX Swift LM ownership and recurrent Metal source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

## MLC LLM artifact, target and runtime source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

## Flare preparation and complete-session source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator | Diagnose / Verify: complete KV page chain plus continuation row; publish/use/retire fences, shared inbound ticket and five admission outcomes | [audit-flare-session-lifecycle](../src/inferrsi/knowledge/data/skill_library/systems/engines/flare-local-inference/audit-flare-session-lifecycle/SKILL.md) | Fixed `bce032c014bae34502ba22d3304fa084d5b40afe` CODE/DOC/TEST-SOURCE; NVIDIA SM120/SM121 research prototype; no kernel/model/device/performance qualification |
| RAM / Host | Diagnose / Verify: registered/staging storage lifetime through accounted transfer completion/drain; waiter cancellation does not free ticket destinations | [audit-flare-session-lifecycle](../src/inferrsi/knowledge/data/skill_library/systems/engines/flare-local-inference/audit-flare-session-lifecycle/SKILL.md), [lifetime detail](../src/inferrsi/knowledge/data/skill_library/systems/engines/flare-local-inference/audit-flare-session-lifecycle/references/lifecycle.md) | Source lifetime contract; no physical-RAM peak, bandwidth or pressure result |
| SSD | Diagnose / Verify: record namespace/layout/row/chain completeness, restart/corruption versus unreadable-file handling; conditional transfer-versus-additional-prefill cost | [audit-flare-session-lifecycle](../src/inferrsi/knowledge/data/skill_library/systems/engines/flare-local-inference/audit-flare-session-lifecycle/SKILL.md), [diagnostic detail](../src/inferrsi/knowledge/data/skill_library/systems/engines/flare-local-inference/audit-flare-session-lifecycle/references/diagnostics.md) | No GDS implementation or measured storage gain; actual device/server tests not_run |
| SSD / RAM / Accelerator | Startup Diagnose / Verify: Python preparation/native export ownership, nonportable live handles, execution ABI 4 versus prepared contract 2, separate phase accounting | Existing [weight-loading owner](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/SKILL.md), [preparation detail](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/references/flare-preparation-boundary.md) | Source-derived candidate; no preparation/runtime execution or Python-to-Rust performance-causation claim |

There is no new measured/green resource cell, Network or OS coverage. Multi-rank
source branches and tests do not qualify multi-host transport or multi-GPU
behavior. The source-derived candidates remain empirical **not_run**; the
[bounded evaluation plan](reviews/issue148-flare-source-distillation.md) is
**not evaluated**.

## vLLM GDN operator qualification

| Resource | Stages and mechanism | Owner and evidence | Qualification boundary |
|---|---|---|---|
| Accelerator | Diagnose / Configure / Verify: concrete Qwen3-Next GDN caller, requested/effective prefill recurrence, separate in-tree conv fwd/update, mixed/speculative metadata, state-row and progress contract | [kernel-writing-guide reference](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/references/vllm-gdn-causal-conv-contract.md), [four source cases](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/cases/vllm-gdn-source-contract.md); vLLM @ `537a79f0fc5ba564d2bef43d54915b2f80f9f77d` | Source-derived candidate; native not_run, agent efficacy not_evaluated. HF caller binding, external implementation equivalence, physical allocation/recycling, target hardware and performance remain unqualified. |

## SGLang GDN operator qualification

| Resource | Scoped stages and question | Canonical owner / fixed source | Evidence boundary |
|---|---|---|---|
| Accelerator | Diagnose / Configure / Verify: Qwen3.5/Qwen3-Next linear-layer caller, per-runner GDN prefill/decode and architecture predicates, separate conv stride/alias selection, packed metadata, state rows/write-back and conditional classification-prefill transfer | [kernel-writing-guide reference](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/references/sglang-gdn-causal-conv-contract.md), [four source cases](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/kernel-writing-guide/cases/sglang-gdn-source-contract.md); SGLang @ `16176278d0180f1a1a578e53e6eef432577876c2` | Source-derived candidate/not_run; agent efficacy not_evaluated. No HF binding, installed/native backend, sm89 compatibility, numerical/model-quality or performance claim. No new RAM, Storage, Network or OS coverage. |

## Local Dream Android diffusion source contracts

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |

This source-derived candidate adds no measured/green resource coverage. Matching
configuration/ABI/SDK declarations are not native execution; qualification remains
INCONCLUSIVE. Upstream CC BY-NC 4.0 rights are retained separately from API
NOASSERTION and InferRSI's repository license.

## Video diffusion campaign guidance (unvalidated)

| Resource | Stage / named mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator (guidance only) | Observe / Profile / Diagnose / Optimize / Verify: Ascend specialization of the shared workflow: contiguous packed-layout conversion, TransData attribution and CANN stream/lifetime checks | [ascend-video-diffusion-optimization](../src/inferrsi/knowledge/data/skill_library/systems/platforms/ascend/ascend-video-diffusion-optimization/SKILL.md) | First-hand candidate guidance; field notes are untraceable/non-reproducible. No native, numerical or measured-gain qualification. |
| Accelerator (workflow guidance only) | Observe / Profile / Diagnose / Configure / Optimize / Verify: Video-stage planning and acceptance: residency/quantization trade-offs, dependency-and-lifetime gated overlap, attention eligibility and memory/quality-gated VAE chunking | [video-diffusion-optimization](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/video-diffusion-optimization/SKILL.md) | First-hand candidate workflow, not independently validated; no model/backend/numerical/performance qualification or additional Host/Storage/Network/OS mechanism. |

## JustGoal controlled-evaluation guidance (source-derived)

| Resource context | Stage / scoped question | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator (methodology only) | Verify: same-model/budget/scope controls, independent complete-output correctness, released versus repaired counts and workspace/stream/cache timing contracts | [inference-benchmark-design reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/justgoal-evaluation-contracts.md) and [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/justgoal-source.json); JustGoal repo + paired paper | Source-derived candidate support for benchmark verification only. Author-reported results; native/device/performance not_run, efficacy not_evaluated. No new hardware implementation, measured resource coverage, backend compatibility or RAM/Storage/Network/OS coverage; no full campaign runner. |

## AutoTuneBench trial-validity guidance (source-derived)

| Resource context | Stage / scoped question | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator (methodology only) | Verify: trace treatment to the eligible consumer, apply frozen arm validity before interpreting a null, and separate declared protocol, reached checks and persisted gate evidence | [inference-benchmark-design reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/autotunebench-trial-validity.md) and [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/autotunebench-source.json); AutoTuneBench repo + paired paper | Source-derived candidate / empirical not_run; paper measurements remain author-reported, efficacy not_evaluated. Contextual source bars are not InferRSI defaults. No new implementation, measured hardware/resource coverage, backend compatibility, or RAM/Storage/Network/OS coverage. |

## Xe-Forge trial-evidence guidance (source-derived)

| Resource | Stage and mechanism | Source and owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator (methodology only) | Verify: bind saved candidate and comparator identities, distinguish tool origin from resolved performance, inspect host gate/ratio persistence, and follow manual versus measured-only delivery and baseline-oracle boundaries | [inference-benchmark-design reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/xeforge-trial-evidence.md) and [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/xeforge-source.json); Xe-Forge repo + paired paper | Source-derived candidate / empirical not_run; paper/README results remain author-reported, efficacy not_evaluated. No new implementation, measured hardware/resource coverage, backend compatibility, whole-model/service promotion or RAM/Storage/Network/OS coverage; draft extensions remain proposals. |

## NInfer state and completion validation (source-derived)

| Resource context | Stage / scoped question | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator / Host / service boundary (methodology only) | Observe / Verify: freeze coupled checkpoint and same-block state oracle; distinguish zero accepted drafts from zero adopted inputs, logical commit from device retirement, and selected steady intervals from complete-cohort/termination accounting | [inference-benchmark-design reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/ninfer-state-and-completion-contracts.md) and [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/ninfer-source.json); NInfer `1882c6adbc98043fcf89f3589aa5addb3742777a` | Source-derived candidate / empirical not_run; unexecuted test definitions and historical author results with a separate execution revision. No new implementation, measured hardware/resource coverage, backend compatibility, native state/model/quality/performance result or service acceptance; efficacy not_evaluated. |

## TorchNPU framework source procedures

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator / RAM / Host | Diagnose / configure / verify: PrivateUse1 registration versus native readiness, operator schema/fallback/Meta boundaries, stream ordering versus allocation lifetime, pinned copies, graph storage and AMP state | [torch-npu operating graph](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/torch-npu/torch-npu/SKILL.md), [memory route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/torch-npu/torch-npu/sub-skills/memory-streams-and-events/SKILL.md), [graph route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/torch-npu/torch-npu/sub-skills/graph-and-compile/SKILL.md) | Selected source spans and test definitions, not actual allocations, dispatch, numerical parity, compiler conformance, physical fit or measured resource benefit. Earlier allocator skill pins remain independent. |
| Communication / Network / Accelerator | Diagnose / verify: rank/device mapping, matching collective sequence, HCCL work handles, communication-stream ownership and host versus consumer completion | `torch-npu`: [HCCL route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/torch-npu/torch-npu/sub-skills/distributed-and-hccl/SKILL.md), [source and dependency boundaries](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/torch-npu/torch-npu/references/repo-provenance.md) | HCCL process-group source and test assertions do not qualify transport, multi-rank correctness, overlap or throughput. Required Linux/Ascend/CANN/HCCL execution remains `BLOCKED_REQUIRED_BACKEND / not_run`; no new measured/green resource cell or OS control. |

## PyTorch framework source procedures

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator / RAM / Host | Diagnose / configure / verify: tensor/alias/gradient state, training and data ownership, compiler guards and export contracts, allocator accounting, stream dependencies and graph input/output lifetimes | [pytorch operating graph](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/SKILL.md), [memory/graph route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/sub-skills/memory-streams-and-graphs/SKILL.md), [compiler/export route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/sub-skills/compiler-and-export/SKILL.md) | Source version `2.16.0a0` and observed CPU wheel `2.15.0+cpu` are distinct. CPU observations do not qualify pinned-source execution, CUDA/ROCm/MPS/XPU, native custom operators, memory fit or model quality. |
| SSD / Storage / RAM | Diagnose / verify: serialization trust and state identity, checkpoint ownership, distributed restore and capture/staging/upload completion boundaries | `pytorch`: [distributed/checkpoint route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/sub-skills/distributed-and-checkpoint/SKILL.md); existing [DCP async-save owner](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/dcp-async-save-performance/SKILL.md) retains its separate source pin | No source-build checkpoint run, backend durability, distributed recovery or measured storage benefit is established. A state-dict round trip in a separate installed wheel does not qualify those properties. |
| Communication / Network / Accelerator | Diagnose / verify: process/rank/device mapping, backend and collective schedule, DDP/FSDP2/DTensor state and completion | `pytorch`: [distributed/checkpoint route](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/sub-skills/distributed-and-checkpoint/SKILL.md), [source and runtime boundary](../src/inferrsi/knowledge/data/skill_library/systems/frameworks/pytorch/pytorch/references/repo-provenance.md) | Selected source and CPU controls do not establish NCCL or other accelerator transport, multi-device/multi-node correctness, overlap or throughput. Required backend checks remain `BLOCKED_REQUIRED_BACKEND`; no new measured/green resource cell, OS control or compatible latest PyTorch/TorchNPU stack is asserted. |

## vLLM Ascend v0.27.1rc1 serving diagnosis

| Resource | Stage / mechanism | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| Accelerator / Host | Diagnose engine-process plugin discovery and MiniMax-M3 mixed KV storage from hardware capability through per-layer resolution | [vllm-ascend](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/SKILL.md), [cache path](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/references/minimax-cache.md) | Entry-point metadata and cache specs can be inspected separately from device dispatch and numerics. |
| Communication / Accelerator | Verify DSpark draft budget, effective P/D ranks and target capture tiers | [vllm-ascend](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/SKILL.md), [DSpark PD](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/references/dspark-pd.md) | TP4 acceptance-length fixture and two-node 950DT deployment have separate evidence requirements. |
| Accelerator / RAM / Host | Diagnose fused preprocessing, grouped GEMM/activation/quant, residual specialization, KV index reuse and reverted optimizations | [vllm-ascend](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/SKILL.md), [fusion](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/references/fused-operators.md), [model performance](../src/inferrsi/knowledge/data/skill_library/systems/engines/vllm-ascend/references/model-performance.md) | Whole-history discovery and selected semantic review remain separate from native performance validation. |

## DeepSeek streamed expert-cache verification

| Resource | Stage / scoped question | Canonical owner | Evidence boundary |
| --- | --- | --- | --- |
| SSD / Storage + RAM / Host | Diagnose / Verify: independent tensor-byte identity after aligned/coalesced reads, resident versus pending slot lifetime, ordered consumer accumulation and actual oracle callback coverage | [weight-loading-optimization](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/SKILL.md) ([expert-cache oracle reference](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/references/deepseek-expert-cache-oracles.md)) and [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/optimization/weight-loading-optimization/references/deepseek-expert-cache-source.json); DeepSeek source at `d0402056d0da4bf7edfd2d4977de479a0db9d201` | Source-derived candidate / empirical not_run; byte oracle shares tensor metadata, resident snapshot covers w1, and tiny PyTorch/batched checks are source definitions. No measured resource gain, full-model quality, native/device execution or agent efficacy is established. |

## Faster CosyVoice evaluation source context

The existing [inference-benchmark-design](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/SKILL.md)
uses [dependency-aware TTS playout](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/dependency-aware-tts-playout.md)
and its [source record](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/faster-cosyvoice-source.json)
as methodology/source context for server PCM credit, client playback
observations, chunk dependencies and partial cost denominators. This adds no
numbered resource-layer mapping, lifecycle-stage mapping, supplementary
hardware coverage or hardware prerequisite. The owner's existing N/A reason
remains unchanged; source use of GPU, TensorRT, Flow or HiFT does not alter
that boundary. Source-derived candidate / empirical not_run / efficacy
not_evaluated; author reports are not local quality or service results.

## GPU measurement validity and profiler attribution

[GPU measurement validity and profiler attribution](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/gpu-measurement-validity.md)
extends `inference-benchmark-design` with clock/cache controls, conditional
within-run attribution, work-count signatures and timing-trap checks. This is
evaluation guidance, not a hardware-resource optimization mechanism or added
numbered-layer coverage; the owner's N/A declaration remains applicable.
Candidate / empirical not_run / efficacy not_evaluated; task-supplied numerical
observations are unverified and establish no device or service gain.

## Embodied.cpp benchmark methodology

The [inference-benchmark-design](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/SKILL.md)
method uses [Embodied.cpp at 156bed15](https://github.com/SEU-PAISys/Embodied.cpp/tree/156bed151826780e2ce0132f8d0e3540889ae8cd)
and [arXiv:2607.02501v3](https://arxiv.org/abs/2607.02501v3) as source context
for observation-to-action timing, generated versus replayed actions, precision
identity and per-task closed-loop quality. Its [operating reference](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/embodied-cpp-boundary-and-quality.md)
and [readset](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/references/embodied-cpp-source.json)
retain the later author's measurement and source-version limits.

These are comparison methods. Experiment hardware is source context rather
than a device prerequisite or a resource mechanism for this method.
