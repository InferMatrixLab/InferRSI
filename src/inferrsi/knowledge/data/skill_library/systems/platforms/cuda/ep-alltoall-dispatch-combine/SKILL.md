---
name: ep-alltoall-dispatch-combine
description: "Diagnose, configure, optimize, and verify MoE Expert Parallelism (EP) All-to-All dispatch and combine transport on CUDA NVLink and RDMA fabrics using DeepEP V2.6 (NCCL Gin device API): physical/logical scale-out and scale-up domains, direct vs hybrid NVLink/RDMA forwarding kernels, split strict-ordering signal and data NCCL windows, QP-to-warp allocation, RDMA SL traffic isolation, and EventOverlap/PDL compute overlap. Source-derived candidate guidance with empirical_validation not_run."
metadata:
  inferrsi: |
    {
      "profile": "local-skill-v1",
      "schema_version": 1,
      "kind": "skill",
      "origin": [
        "external"
      ],
      "status": "candidate",
      "empirical_validation": "not_run",
      "tags": [
        "cuda",
        "network",
        "rdma",
        "nvlink",
        "nccl-gin",
        "moe",
        "expert-parallelism",
        "all-to-all",
        "DeepEP",
        "dispatch-combine",
        "hybrid-forwarding",
        "qp-allocation"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/deepseek-ai/DeepEP",
          "commit": "009ee50ae7f076c2e73a15318a4429a442971c5f",
          "paths": [
            "LICENSE",
            "README.md",
            "deep_ep/__init__.py",
            "deep_ep/buffers/ep.py",
            "deep_ep/comm/handle.py",
            "deep_ep/utils/envs.py",
            "deep_ep/utils/event.py",
            "csrc/buffers/ep.hpp",
            "csrc/buffers/base.hpp",
            "csrc/kernels/comm/context.cpp",
            "csrc/kernels/ep/dispatch.hpp",
            "csrc/kernels/ep/combine.hpp",
            "csrc/python_api.cpp",
            "deep_ep/include/deep_ep/common/compiled.cuh",
            "deep_ep/include/deep_ep/comm/handle.cuh",
            "deep_ep/include/deep_ep/comm/barrier.cuh",
            "deep_ep/include/deep_ep/impls/ep/dispatch.cuh",
            "deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh",
            "deep_ep/include/deep_ep/impls/ep/combine.cuh",
            "deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh",
            "deep_ep/include/deep_ep/layout/ep/workspace.cuh",
            "deep_ep/include/deep_ep/layout/ep/token.cuh",
            "tests/ep/test_ep.py"
          ],
          "readset": "references/sources.md",
          "license": "MIT",
          "scope": "DeepEP V2.6.0 (commit 009ee50ae7f076c2e73a15318a4429a442971c5f) unified EPBuffer API, NCCL Gin device transport, direct vs hybrid NVLink/RDMA forwarding kernels, split signal/data NCCL windows, QP/SL/SM allocation rules, assertions, and tests/ep/test_ep.py directly inspected; no GPU or multi-node run executed."
        }
      ],
      "applicability": {
        "scope": "CUDA MoE Expert Parallelism All-to-All dispatch and combine communication transport over NVLink (LSA) and RDMA (Rail/World) via DeepEP V2.6 and NCCL Gin: domain topology, direct vs hybrid forwarding selection, QP/SL/buffer sizing, stream/EventOverlap/PDL overlap, and hard transport assertions. Accelerator-only grouped-GEMM layout, scaling-factor, and SM-budget contention reasoning stays with reason-moe-kernels.",
        "architectures": [
          "sm90",
          "sm90a",
          "sm100",
          "sm100a"
        ],
        "excluded_mechanisms": [
          "DeepEP V1 legacy NVSHMEM / IBGDA APIs (removed in V2.5+)",
          "Zero-SM RDMA EP (explicitly unsupported upstream)",
          "Ascend DeepEP-Ascend / HCCL EP transport",
          "Accelerator-only MoE grouped GEMM and scaling-factor kernels owned by reason-moe-kernels",
          "Experimental Bucket/Engram/PP buffers and unmerged PR branches"
        ],
        "prerequisites": "Confirm Linux host, Hopper (SM90) or newer GPUs, CUDA Toolkit >= 13.1 (DeepJIT), PyTorch >= 2.10, NCCL >= 2.32.3 with Gin support, intranode NVLink connectivity, RDMA fabric for internode EP, and exact DeepEP package version (V2.6 unified EPBuffer vs legacy V1).",
        "input_contract": "EP rank topology (world size, physical num_nvlink_ranks and num_rdma_ranks, rail/multi-plane network layout), MoE dimensions (num_max_tokens_per_rank, hidden, num_topk, num_experts, dtype BF16 vs FP8), allow_hybrid_mode and allow_multiple_reduction settings, num_allocated_qps / num_qps / num_sms, RDMA SL/VL isolation settings, and execution mode (prefill vs decode do_cpu_sync/do_expand/defer_epilogue).",
        "produced_artifact": "A source-qualified Network transport diagnosis and bounded configuration or overlap proposal (hybrid vs direct mode, QP/SL/buffer alignment, EventOverlap/PDL stream sequencing) with explicit counter-signals, hard assertion boundaries, and correctness-first verification steps.",
        "failure_modes": [
          "Applying legacy DeepEP V1 NVSHMEM/IBGDA knobs (low_latency_mode, num_nvl_bytes, num_rdma_bytes, num_qps_per_rank, NVSHMEM_IB_ENABLE_IBGDA, return_recv_hook) to DeepEP V2.6 where V1 and NVSHMEM were fully removed in favor of unified EPBuffer and NCCL Gin",
          "Disabling allow_hybrid_mode on a multi-plane network where NCCL_GIN_CONNECTION_FULL is unavailable or forcing direct RDMA without checking physical rail/LSA topology",
          "Passing an explicit num_qps > num_allocated_qps (hard error), leaving hybrid num_allocated_qps below the num_sms*16+1 demand estimate (causing automatic QP capping and sharing), or mixing EP RDMA traffic on the same InfiniBand SL/VL as congested collective traffic",
          "Relying on get_theoretical_num_sms under skewed or group-limited MoE gates, where the balanced-gate combinatorial formula under-provisions communication SMs and hides forwarding stalls",
          "Violating hard transport invariants (2 MB buffer alignment, 32-byte TMA / 16-byte int4 hidden alignment, num_experts % num_ranks == 0, topk <= 32, scaleout <= 32, scaleup <= 64, cached-handle CPU sync, or mutating topk_idx while EPHandle is live)"
        ],
        "refusal_point": "Declines to recommend EP transport changes until DeepEP version (V2.6 NCCL Gin vs legacy V1), physical NVLink/RDMA domain sizes, multi-plane vs single-plane rail topology, and actual dispatch/combine shapes are verified; refuses to claim measured NVLink/RDMA bandwidth or latency speedups from source formulas alone."
      },
      "recommendations": [
        "Verify physical vs logical domain mapping (get_physical_domain_size vs get_logical_domain_size) and keep allow_hybrid_mode=True on multi-node rail-aligned fabrics so scale-out RDMA warps and NVLink TMA forward warps decouple asymmetric domain bandwidths via signaled tails.",
        "Size EPBuffer with get_buffer_size_hint (2 MB aligned), budget num_allocated_qps against hybrid (65/129 default; num_sms*16+1) vs direct (17 default; min(num_sms, 9)) QP-to-warp rules, and isolate EP RDMA traffic with sl_idx / EP_DEFAULT_RDMA_SL / EP_OVERRIDE_RDMA_SL.",
        "Overlap communication with independent compute via async_with_compute_stream=True, defer_epilogue=True, previous_event + allocate_on_comm_stream=True, and EventOverlap.current_stream_wait() rather than legacy V1 return_recv_hook, and validate with tests/ep/test_ep.py before measuring end-to-end serving latency."
      ],
      "validation_plan": [
        "Run tests/ep/test_ep.py across the target single-node or multi-node topology with matched --num-tokens, --hidden, --num-topk, --num-experts, --allow-hybrid-mode, --allow-multiple-reduction, --do-cpu-sync, and --defer-epilogue flags to confirm numerical parity and barrier completion without GPU/CPU timeouts.",
        "Record EP_BUFFER_DEBUG topology/SM/QP diagnostics, ibstat/nvidia-smi nvlink link rates, NCCL Gin connection type (RAIL vs FULL), and end-to-end MoE layer step time (dispatch + grouped GEMM + combine) with matched SM split before claiming any throughput or latency improvement."
      ],
      "limitations": [
        "Source-derived candidate with empirical_validation=not_run; no GPU compilation, multi-node InfiniBand/RoCE run, NCCL Gin profiling, or serving benchmark was executed.",
        "Applies specifically to DeepEP V2.6.0 (commit 009ee50ae7f076c2e73a15318a4429a442971c5f) using NCCL Gin; DeepEP V1 (NVSHMEM/IBGDA), Ascend DeepEP-Ascend, and unmerged experimental branches are excluded.",
        "Accelerator-only MoE grouped GEMM layout, scaling-factor, and SM-contention reasoning remains owned by reason-moe-kernels; this skill owns the Communication/Network transport contract."
      ],
      "provenance_readsets": [
        "references/transport-and-hybrid-forwarding.md",
        "references/sources.md"
      ],
      "references": [
        "../reason-moe-kernels/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged"
    }
---

# MoE Expert Parallelism All-to-All dispatch and combine transport (DeepEP V2.6)

Use this procedure to observe, profile, diagnose, configure, optimize, and verify
CUDA MoE Expert Parallelism (EP) All-to-All communication over NVLink and RDMA
fabrics using DeepEP V2.6 (`deepseek-ai/DeepEP` @ `009ee50ae7f076c2e73a15318a4429a442971c5f`,
`__version__ == '2.6.0'`). All operational guidance is **source-derived**;
`empirical_validation` is **not_run**.

Scope boundary:

- This skill owns the **Communication / Network** transport contract for EP
  dispatch and combine (NCCL Gin domains, direct vs hybrid NVLink/RDMA
  forwarding, split signal/data windows, QP/SL allocation, stream overlap, and
  transport assertions).
- Accelerator-only MoE grouped-GEMM layouts, scaling-factor formats, padding,
  and SM-budget/EPLB compute interaction remain owned by
  [reason-moe-kernels](../reason-moe-kernels/SKILL.md).
- Do **not** apply DeepEP V1 NVSHMEM/IBGDA parameters (`low_latency_mode`,
  `num_nvl_bytes`, `num_rdma_bytes`, `num_qps_per_rank`, `NVSHMEM_IB_ENABLE_IBGDA`,
  `return_recv_hook`): V1 and NVSHMEM were fully removed in V2.5+ (`README.md`).

See [transport mechanics and hybrid forwarding](references/transport-and-hybrid-forwarding.md)
and [source qualification and readset boundaries](references/sources.md) for
verified file locations, constants, formulas, and assertion details.

## 1. Observe: establish topology, version, and transport prerequisites

Before tuning EP communication, record:

1. **Stack and version:** confirm Linux, Hopper (SM90) or newer GPUs, CUDA
   Toolkit >= 13.1 (DeepJIT), PyTorch >= 2.10, NCCL >= 2.32.3, and
   `deep_ep.__version__` (`2.6.0` unified `EPBuffer`, not V1 `Buffer`).
2. **Physical vs logical domains:** inspect `get_physical_domain_size()` ->
   `(num_rdma_ranks, num_nvlink_ranks)` from NCCL `ncclTeamWorld` / `ncclTeamLsa`,
   and `get_logical_domain_size(nccl_comm, allow_hybrid_mode)`:
   - `allow_hybrid_mode=True`: `(scaleout = num_rdma_ranks, scaleup = num_nvlink_ranks)`
     using `NCCL_GIN_CONNECTION_RAIL`.
   - `allow_hybrid_mode=False`: `(scaleout = 1, scaleup = world_size)` using
     `NCCL_GIN_CONNECTION_FULL`.
   - Verify rank ordering satisfies `rank_idx == rdma_rank_idx * num_nvl_ranks + nvl_rank_idx`.
3. **Link health and effective ceilings:** run with `EP_BUFFER_DEBUG=1` to log
   init topology and SM/QP estimates; record `nvidia-smi nvlink -s` (DeepEP uses
   `sum * 0.9`) and `ibstat` port rates (`rate / 8` GB/s). Confirm PCIe-only
   GPUs do not exceed EP=2 pairwise NVLink limits.
4. **Decode vs prefill synchronization contract:** DeepEP V2.6 has no separate
   low-latency kernel; decode avoids host sync by setting `do_cpu_sync=False`,
   `do_expand=True`, and consuming GPU-side `psum_num_recv_tokens_per_scaleup_rank`.

## 2. Profile and diagnose transport bottlenecks

Separate fabric bottlenecks from kernel/compute stalls:

1. **Direct vs hybrid forwarding mismatch:** on multi-node clusters where NVLink
   bandwidth exceeds RDMA rail bandwidth, `allow_hybrid_mode=True` decouples
   inter-node `gin.put_data<ncclTeamTagRail>` send warps from intra-node NVLink
   TMA fan-out (`gin.get_data_ptr<ncclTeamTagLsa>`) via signaled tails updated
   every `kScaleoutUpdateInterval=6` slots. Disabling hybrid mode on multi-plane
   networks fails NCCL Gin initialization (`NCCL_GIN_CONNECTION_FULL` unavailable)
   or forces unforwarded remote traffic.
2. **QP contention and allocation failures:** `get_theoretical_num_qps(num_sms)`
   computes a demand estimate and caps the returned count with
   `min(demand, num_allocated_qps)`:
   - Direct-mode demand estimate is `min(num_sms, 9)` (fewer QPs reduce doorbell overhead).
   - Hybrid-mode demand estimate is `num_sms * 16 + 1` (per-channel + notify QP; QP 0 is
     reserved for notify warps when `kWithNotifyWarps` is active).
   - Auto-defaults for `num_allocated_qps` are `65` (fast RDMA atomics) or `129`
     in hybrid mode and `17` in direct mode, plus `+1` context QP in C++ when
     `num_rdma_ranks > 1` (max `1024`). When `num_allocated_qps` is below the
     demand estimate, automatic mode truncates and shares QPs rather than failing
     startup; hard configuration errors occur only when an explicit
     `num_qps > num_allocated_qps` is requested.
3. **SM-count under-provisioning under skewed gates:** `get_theoretical_num_sms`
   assumes a balanced combinatorial gate (`C(E - E/G, k) / C(E, k)`) and asserts
   `num_scaleout_topk == 0`. Under group-limited or skewed routing, measured
   RDMA/NVLink traffic deviates from the balanced model; check actual per-rank
   received token histograms rather than trusting the default SM estimate.
4. **SL/VL interference and RDMA atomics:** verify `EP_OVERRIDE_RDMA_SL` >
   `sl_idx` > `EP_DEFAULT_RDMA_SL` precedence so EP traffic does not collide
   with bulk collectives on the same Virtual Lane; check `PCI_ATOMIC_MODE=4` on
   Mellanox/NVIDIA HCAs when RDMA atomic latency dominates.
5. **Timeout and ordering signatures:** inspect GPU trap diagnostics
   (`DeepEP Gin signal timeout`, `DeepEP notify timeout`,
   `DeepEP hybrid dispatch (forwarding) timeout`) vs CPU busy-wait timeout
   (`num_cpu_timeout_secs`, default 300 s; `num_gpu_timeout_secs`, default 100 s).
   Note commit `#863` splits the signal workspace (`NCCL_WIN_STRICT_ORDERING`)
   from the data buffer (`NCCL_WIN_DEFAULT`) so data transfers do not pay
   strict-ordering overhead while signals remain ordered.

## 3. Configure and optimize

Apply one bounded change at a time:

1. **Buffer sizing and alignment:** compute `num_bytes` via
   `EPBuffer.get_buffer_size_hint(...)` (2 MB aligned). Ensure hidden bytes are
   16-byte (`int4`) and 32-byte (TMA) aligned; keep `num_experts % num_ranks == 0`,
   `topk <= 32`, `num_scaleout_ranks <= 32`, `num_scaleup_ranks <= 64`,
   `num_ranks <= 1024`, `num_experts <= 2048`, and experts per rank `<= 512`.
2. **Overlap with compute via `EventOverlap` and PDL:**
   - Capture producer readiness on the compute stream with `EPBuffer.capture()`
     and pass it as `previous_event` with `allocate_on_comm_stream=True`.
   - Run `dispatch` / `combine` with `async_with_compute_stream=True` and
     `defer_epilogue=True` so communication executes on `comm::get_comm_stream()`
     while independent compute proceeds.
   - Call `event_overlap.current_stream_wait()` (or `.wait()`) to execute the
     PDL-enabled copy/reduce epilogue on the current stream and materialize
     outputs.
   - Keep `prefer_overlap_with_compute=True` when overlapping (otherwise
     `num_channels_per_sm` caps at 4 and `get_theoretical_num_sms` floors at 64).
3. **Cached replay and tensor lifetime hygiene:** when reusing `EPHandle`, pass
   `topk_idx=None`, keep `do_cpu_sync=False`, match `(num_experts,
   expert_alignment, num_max_tokens_per_rank)`, never set `do_handle_copy=True`,
   and never mutate `topk_idx` until all handle operations complete. Use
   `EP_AVOID_RECORD_STREAM=1` only if you rely on completion-event tensor
   retention instead of `record_stream`. Note `resize()` does not support RDMA
   storage or shared symmetric memory.

## 4. Verify (correctness before performance)

1. **Functional parity and barrier health:** run `python tests/ep/test_ep.py`
   (single-node or multi-node with `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`,
   `RANK`) with matched shape and mode flags (`--num-tokens`, `--hidden`,
   `--num-topk`, `--num-experts`, `--allow-hybrid-mode`,
   `--allow-multiple-reduction`, `--do-cpu-sync`, `--defer-epilogue`,
   `--prefer-overlap-with-compute`).
2. **Buffer and LB auxiliary checks:** run `tests/buffer/test_allocation.py`,
   `tests/buffer/test_resize.py`, and (if using redundant experts)
   `tests/ep/test_lb_get_redundancy_mapping.py` and `test_prefetch_weights.py`.
3. **Measured attribution:** report hardware model, GPU count, node count,
   NVLink/RDMA fabric type (IB vs RoCE), DeepEP/NCCL/CUDA revisions, exact SM
   and QP counts, and end-to-end MoE step latency (dispatch + GEMM + combine)
   before claiming a speedup.

## Refusal points

- Refuse to prescribe DeepEP V1 NVSHMEM/IBGDA knobs on a DeepEP V2.6 checkout.
- Refuse to claim zero-SM RDMA EP support (explicitly unsupported in `README.md`).
- Refuse to treat source-level `get_theoretical_num_sms` bandwidth formulas or
  test CLI defaults as measured multi-node throughput or latency results.
