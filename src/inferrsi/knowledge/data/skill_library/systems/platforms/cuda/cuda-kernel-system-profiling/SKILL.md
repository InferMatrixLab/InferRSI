---
name: cuda-kernel-system-profiling
description: "Configure and run scoped GPU kernel and serving profiler collection across Nsight Systems (nsys), PyTorch Kineto (torch.profiler), Triton Proton, and NVTX / cudaProfilerApi hooks in vLLM and TensorRT-LLM: ProfilerConfig (torch/cuda/proton) wait/warmup/active schedules and delay/max iteration windows, ignore_frontend overhead guard, Proton CUPTI shadow/python context and node attribution (Triton >= 3.7), TLLM_PROFILE_START_STOP / TLLM_TORCH_PROFILE_TRACE / TLLM_PROFILE_CUSTOM_REGIONS, and NVTX start/end handle contracts. Source-derived candidate guidance with empirical_validation not_run."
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
      "license": "Apache-2.0; BSD-3-Clause",
      "tags": [
        "profiling",
        "nsys",
        "cupti",
        "kineto",
        "nvtx",
        "proton",
        "torch-profiler",
        "vllm",
        "tensorrt-llm"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/vllm-project/vllm",
          "commit": "e96f2ae050dd4411eab193f44fc6db4610b0ed89",
          "paths": [
            "LICENSE",
            "vllm/config/profiler.py",
            "vllm/profiler/wrapper.py",
            "vllm/profiler/layerwise_profile.py",
            "tools/profiler/nsys_profile_tools/README.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "vLLM ProfilerConfig validation rules (torch/cuda/proton backends, delay/max/wait/warmup/active schedules, ignore_frontend, Proton Triton >= 3.7 version and format constraints), WorkerProfiler/TorchProfilerWrapper/ProtonProfilerWrapper/CudaProfilerWrapper lifecycle, layerwise Kineto tree model, and nsys gputrc2graph non-profiled baseline workflow directly inspected; no profiling run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/TensorRT-LLM",
          "commit": "04c94629a0a24609134b4bd4fc0e170d92de3a1b",
          "paths": [
            "LICENSE",
            "docs/source/developer-guide/perf-analysis.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "TensorRT-LLM perf-analysis guide covering nsys -c cudaProfilerApi and --cuda-graph-trace node coordination, TLLM_PROFILE_START_STOP multi-window iteration ranges, TLLM_TORCH_PROFILE_TRACE per-rank naming, TLLM_NVTX_DEBUG, TLLM_PROFILE_RECORD_GC, TLLM_PROFILE_CUSTOM_REGIONS, VisualGen phase ranges, and ENABLE_PERFECT_ROUTER MoE load-imbalance isolation directly inspected; no TRT-LLM profiling run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/pytorch/pytorch",
          "commit": "5cde184dc71754c83786a9c0461889e58991a85e",
          "paths": [
            "LICENSE",
            "torch/cuda/profiler.py",
            "torch/cuda/nvtx.py"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "PyTorch torch.cuda.profiler (cudaProfilerStart/cudaProfilerStop wrapper) and torch.cuda.nvtx (nested range_push/range_pop, cross-thread range_start/range_end, stream-ordered _device_range_start/_device_range_end, mark, range) contracts directly inspected; no profiler run executed."
        }
      ],
      "applicability": {
        "scope": "Scoped GPU profiler configuration and instrumentation (Nsight Systems cudaProfilerApi, PyTorch Kineto schedules, Triton Proton CUPTI sessions, and NVTX scopes) for vLLM and TensorRT-LLM serving workloads.",
        "hardware": "NVIDIA GPUs running PyTorch, vLLM, or TensorRT-LLM",
        "workload": "Steady-state inference serving and microbenchmarks requiring bounded trace windows with controlled profiler overhead",
        "prerequisites": [
          "Collect an unprofiled wall-clock baseline before interpreting profiled runs or computing non-GPU time",
          "Choose bounded iteration or time windows (delay_iterations/max_iterations, wait/warmup/active, or TLLM_PROFILE_START_STOP) so startup/warmup does not dominate traces",
          "Verify Triton >= 3.7 before enabling Proton node attribution, hatchet_msgpack output, or periodic_flushing"
        ],
        "refusal_point": "Refuse to interpret elapsed time from an nsys-rep trace as unprofiled wall-clock runtime, enable ENABLE_PERFECT_ROUTER in production or quality-evaluated runs (it discards learned router outputs), or combine incompatible Proton options (proton_graph_attribution with proton_data='trace' or periodic_flushing).",
        "excluded_mechanisms": [
          "Post-collection CPU/host-prep overhead attribution from nsys traces (covered by host-overhead-profiling)",
          "Linux host perf/bpftrace/ftrace kernel profiling (covered by linux-host-system-profiling)",
          "Hardware microarchitecture kernel analysis for Hopper/Blackwell/MLA/MoE (covered by reason-hopper-kernels, reason-blackwell-kernels, reason-mla-kernels, reason-moe-kernels)",
          "Offline Nsight Compute (ncu) hardware replay metric catalog and kernel roofline CLI flags (external to pinned vLLM/TensorRT-LLM/PyTorch files)"
        ]
      },
      "recommendations": [
        "Always pair profiled runs with a matched unprofiled wall-clock timing baseline; for Nsight Systems on multi-process servers, pass -c cudaProfilerApi (or --delay/--duration), --trace-fork-before-exec=true, and --cuda-graph-trace=node so replayed kernels appear per node instead of opaque launches, and pass the unprofiled elapsed seconds to gputrc2graph.py rather than relying on nsys-rep duration.",
        "In vLLM ProfilerConfig, select the smallest backend that answers the question: 'cuda' (CudaProfilerWrapper: cudaProfilerStart/Stop + torch.cuda.nvtx.range) for low-overhead nsys gating, 'torch' (TorchProfilerWrapper: Kineto CPU/CUDA traces with wait/warmup/active schedule and ignore_frontend=True when using delay_iterations/max_iterations to prevent unbounded AsyncLLM frontend overhead), or 'proton' (ProtonProfilerWrapper: Triton CUPTI tree/trace with context='shadow' for low overhead, keeping Triton >= 3.7 and proton_data='tree' without periodic_flushing for proton_graph_attribution).",
        "In TensorRT-LLM, bound both Nsight Systems and PyTorch traces with TLLM_PROFILE_START_STOP=A-B (or comma-separated windows such as 1-100,400-500, which append iteration suffixes so later windows do not overwrite earlier rank traces), enable TLLM_PROFILE_RECORD_GC=1 / TLLM_NVTX_DEBUG=1 and '-t cuda,nvtx,python-gil' when hunting host pauses, and configure TLLM_PROFILE_CUSTOM_REGIONS before startup (default workflow,mpi,nccl,nanobind; kv and moe are opt-in).",
        "Use torch.cuda.nvtx.range_push/range_pop (or nvtx.range) strictly for single-thread nested scopes, pair range_start(msg) (which returns the uint64_t handle) with range_end(handle) (which consumes it and returns None) for cross-thread async spans, and isolate MoE routing imbalance from kernel efficiency using ENABLE_PERFECT_ROUTER=1 (or expert_ids where routed IDs are computed outside the MoE kernel) strictly as a non-production upper-bound diagnostic."
      ],
      "validation_plan": [
        "Confirm the chosen ProfilerConfig or TLLM_PROFILE_* settings pass config validation without raising ValueError/RuntimeError and produce non-empty per-rank trace files covering only the intended active iteration window.",
        "Verify --cuda-graph-trace=node (nsys) or proton_graph_attribution (Triton >= 3.7) resolves individual kernel nodes inside replayed sequences rather than collapsing them.",
        "Compare throughput and step latency against the matched unprofiled baseline to quantify profiler perturbation before attributing bottlenecks."
      ],
      "provenance_readsets": [
        "references/cuda-profiling-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../host-overhead-profiling/SKILL.md",
        "../../host/linux-host-system-profiling/SKILL.md",
        "../../../../playbooks/measurement/diagnose-inference-bottleneck/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no GPU profiling run (nsys, Kineto, or Proton) was executed.",
        "Nsight Compute (ncu) CLI flags, section files, and per-SM hardware counter formulas are outside the pinned vLLM, TensorRT-LLM, and PyTorch source files.",
        "TensorRT-LLM ENABLE_PERFECT_ROUTER produces incorrect model outputs and requires model-specific integration (documented for GPT-OSS and DeepSeek-V3/R1)."
      ]
    }
---

# CUDA Kernel and System Profiling Instrumentation

Use this candidate skill to configure, scope, and verify NVIDIA CUDA profiling
collection (`nsys`, PyTorch Kineto `torch.profiler`, Triton Proton CUPTI, and
NVTX / `cudaProfilerApi` hooks) on vLLM and TensorRT-LLM serving workloads.
Contracts are **source-derived** from `vllm-project/vllm`
(`e96f2ae050dd4411eab193f44fc6db4610b0ed89`, Apache-2.0),
`NVIDIA/TensorRT-LLM` (`04c94629a0a24609134b4bd4fc0e170d92de3a1b`, Apache-2.0),
and `pytorch/pytorch` (`5cde184dc71754c83786a9c0461889e58991a85e`,
BSD-3-Clause); `empirical_validation` is **not_run**.

See [CUDA profiling contracts](references/cuda-profiling-contracts.md) and
[source qualification and readset boundaries](references/sources.md) for exact
config validators, schedule counters, environment variables, and caveats.

## 1. Choose the right profiler backend (`vllm/config/profiler.py`, `wrapper.py`)

Match the profiling layer to the question before adding instrumentation
overhead:

1. **`profiler="cuda"` (`CudaProfilerWrapper`, `wrapper.py:682-701`):** calls
   `torch.cuda.profiler.start()` / `stop()` (`cudaProfilerStart` /
   `cudaProfilerStop` in `torch/cuda/profiler.py:21-35`) and emits
   `torch.cuda.nvtx.range(name)` annotations. Pair with external
   `nsys profile -c cudaProfilerApi` for low-overhead system-wide GPU+CPU
   timelines.
2. **`profiler="torch"` (`TorchProfilerWrapper`, `config/profiler.py:76-193`,
   `wrapper.py:228-466`):** collects PyTorch Kineto traces (`CPU`, `CUDA`,
   `PrivateUse1`, `XPU`; default on CUDA is `("CPU", "CUDA")`).
   - Requires `torch_profiler_dir` (local path converted to `abspath`, or URI
     scheme such as `gs://` / `s3://`).
   - **Frontend overhead trap (`config/profiler.py:147-173, 218-222`):** when
     using `delay_iterations` or `max_iterations`, set `ignore_frontend=True`
     (otherwise `AsyncLLM` frontend CPU profiling does not track worker steps
     and profiles the entire window).
   - **Schedule step math (`wrapper.py:279-323, 405-455`):** configuring
     `wait_iterations > 0` or `warmup_iterations > 0` builds a one-shot
     `torch.profiler.schedule(skip_first=0, wait=..., warmup=..., active=..., repeat=1)`.
     Because `profiler.start()` already consumes step 0, only
     `max(wait + warmup - 1, 0)` non-active steps remain before active counting
     begins, and Kineto version metadata (`add_metadata_json`) can only be
     stamped once `WAIT` finishes and Kineto initializes.
   - Note: `capture_torch_profiler` is **deprecated and has no effect**
     (`config/profiler.py:137-139, 296-300`).
3. **`profiler="proton"` (`ProtonProfilerWrapper`, `config/profiler.py:87-115, 239-290`,
   `wrapper.py:468-657`):** collects Triton Proton CUPTI profiles into local
   `proton_profiler_dir` (URIs are rejected).
   - `proton_context="shadow"` records explicit scopes with lower overhead than
     `"python"` call stacks.
   - **Strict compatibility rules:** `proton_graph_attribution=True`,
     `proton_output_format="hatchet_msgpack"`, and
     `proton_mode="periodic_flushing..."` all require **Triton >= 3.7**.
     `proton_graph_attribution` requires `proton_data="tree"` and is
     **incompatible with `periodic_flushing`** (both manage Proton phases).
     `chrome_trace` requires `proton_data="trace"`; `hatchet` /
     `hatchet_msgpack` require `proton_data="tree"`.

## 2. Coordinate Nsight Systems (`nsys`) on multi-process servers

1. **Multi-process and node-level trace visibility (`vllm/.../nsys_profile_tools/README.md:50-80`,
   `TRT-LLM perf-analysis.md:181-199`):**
   - Pass `--trace-fork-before-exec=true` when launching serving frameworks that
     spawn worker subprocesses.
   - Pass `--cuda-graph-trace=node` so kernels launched via replayed sequences
     are recorded per node instead of collapsed into single opaque launches.
   - Bound collection either via `-c cudaProfilerApi` (paired with
     `profiler="cuda"` in vLLM or `TLLM_PROFILE_START_STOP=A-B` in TRT-LLM) or
     via `--delay <sec> --duration <sec>`.
2. **Matched unprofiled baseline (`nsys_profile_tools/README.md:17-24, 65-80`):**
   always run a matched unprofiled run to obtain true wall-clock runtime
   (`elapsed_nonprofiled_sec`). Passing `0` to `gputrc2graph.py` falls back to
   the `.nsys-rep` elapsed time and can inflate apparent non-GPU/CPU overhead
   due to profiler perturbation.

## 3. TensorRT-LLM scoped profiling and MoE upper-bound diagnostics

Verified against `NVIDIA/TensorRT-LLM@04c94629` `docs/source/developer-guide/perf-analysis.md`:

1. **Iteration and multi-window collection (`perf-analysis.md:75-152`):**
   - `TLLM_PROFILE_START_STOP=A-B` gates both CUDA Profiler API (`nsys -c cudaProfilerApi`)
     and PyTorch profiler traces (`TLLM_TORCH_PROFILE_TRACE=<path>`).
   - Single range writes `<base>-rank-<rank><ext>`; multiple comma-separated
     ranges (e.g., `1-100,400-500`) append `-iterations-<start>-<stop>` so
     later windows do not overwrite earlier rank files.
   - For VisualGen pipelines, use `TLLM_PROFILE_VISUAL_GEN_START_STOP`
     (`predenoise`, `postdenoise`, `all`, or numeric denoise step ranges);
     multi-loop pipelines apply numeric ranges per loop and arm `postdenoise`
     after the first loop, while executor-side request prep falls outside these
     windows.
2. **Host-stall and custom scopes (`perf-analysis.md:80-103`):**
   - Enable `TLLM_NVTX_DEBUG=1`, `TLLM_PROFILE_RECORD_GC=1`, and `nsys -t 'cuda,nvtx,python-gil'`
     when diagnosing Python GC or GIL stalls.
   - Set `TLLM_PROFILE_CUSTOM_REGIONS` **before process startup** (cached for
     process lifetime; defaults to `workflow,mpi,nccl,nanobind`; `kv` and `moe`
     are opt-in; `none` disables all custom scopes).
3. **Isolate MoE routing imbalance (`perf-analysis.md:201-312`):**
   - `ENABLE_PERFECT_ROUTER=1` computes the learned gate for timing fidelity
     then discards its output and substitutes balanced cached logits;
     `ENABLE_PERFECT_ROUTER=expert_ids` replaces routed expert IDs directly
     for backends that route outside the MoE kernel (`MEGAMOE_CUTEDSL`,
     `CUTLASS`, `DEEPGEMM`, `CUTEDSL`, or DP/DeepSeek-V4 routing; no-op with
     warning on kernel-internal `TRTLLM` routing without attention DP).
   - **Diagnostic-only warning:** produces **incorrect model outputs**; never
     enable in production or accuracy validation.

## 4. NVTX scope rules (`torch/cuda/nvtx.py`)

- Use `torch.cuda.nvtx.range_push` / `range_pop` (or context manager
  `torch.cuda.nvtx.range`) for nested spans starting and ending on the **same
  host thread**.
- For cross-thread async spans (`torch/cuda/nvtx.py:42-68`), call
  `range_start(msg) -> int` (which returns a `uint64_t` range handle) on the
  starting thread and pass that handle to `range_end(range_id) -> None` (which
  consumes the handle and returns `None`) on the ending thread.
- For stream-ordered spans (`torch/cuda/nvtx.py:71-103`), call
  `_device_range_start(msg, stream) -> object` (which defers start marking
  until prior tasks on `stream` finish and returns an opaque heap-allocated
  handle) and pair it with `_device_range_end(range_handle, stream) -> None`
  (which consumes that handle and returns `None`, deferring end marking to
  stream order).

## 5. Refusal points

- Refuse to treat elapsed time inside an `.nsys-rep` or Kineto trace as
  unprofiled serving latency or compute non-GPU time without a matched
  unprofiled run.
- Refuse to enable `ENABLE_PERFECT_ROUTER` in production or claim end-to-end
  quality/correctness from a perfect-router benchmark.
- Refuse to leave `ignore_frontend=False` with vLLM `profiler="torch"` +
  `delay_iterations`/`max_iterations` without warning about unbounded frontend
  CPU profiling overhead.
- Refuse to combine vLLM `proton_graph_attribution=True` with
  `proton_data="trace"`, `periodic_flushing`, or Triton < 3.7.
