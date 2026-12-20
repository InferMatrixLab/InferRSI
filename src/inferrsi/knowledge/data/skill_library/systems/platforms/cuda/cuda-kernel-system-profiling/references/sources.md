# Source Qualification and Readset Boundaries (`cuda-kernel-system-profiling`)

All technical claims in `cuda-kernel-system-profiling` were verified directly
via GitHub API against the three pinned upstream commits below on 2026-12-18.
No GPU profiling run (`nsys`, PyTorch Kineto, or Triton Proton) was executed
(`empirical_validation: not_run`).

## Pinned repositories

1. **`vllm-project/vllm`** (`https://github.com/vllm-project/vllm`)
   - **Commit:** `e96f2ae050dd4411eab193f44fc6db4610b0ed89` (2026-12-18)
   - **License:** Apache-2.0 (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `vllm/config/profiler.py`,
     `vllm/profiler/wrapper.py`, `vllm/profiler/layerwise_profile.py`,
     `tools/profiler/nsys_profile_tools/README.md`.
2. **`NVIDIA/TensorRT-LLM`** (`https://github.com/NVIDIA/TensorRT-LLM`)
   - **Commit:** `04c94629a0a24609134b4bd4fc0e170d92de3a1b` (2026-12-18)
   - **License:** Apache-2.0 (`LICENSE`, covering `docs/source/developer-guide/perf-analysis.md`)
   - **Inspected paths:** `LICENSE`,
     `docs/source/developer-guide/perf-analysis.md`.
3. **`pytorch/pytorch`** (`https://github.com/pytorch/pytorch`)
   - **Commit:** `5cde184dc71754c83786a9c0461889e58991a85e` (2026-12-18)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `torch/cuda/profiler.py`,
     `torch/cuda/nvtx.py`.

## Overlap and external boundaries

1. **Overlap boundaries:** `host-overhead-profiling` owns post-collection
   CPU/host-prep bottleneck analysis from `nsys` traces (GPU idle ratio,
   inter-kernel gaps, multi-rank stragglers); `linux-host-system-profiling`
   owns Linux `perf`/`bpftrace`/`ftrace` host kernel profiling;
   `reason-hopper-kernels`, `reason-blackwell-kernels`, `reason-mla-kernels`,
   and `reason-moe-kernels` own kernel microarchitecture reasoning. This skill
   owns CUDA profiler instrumentation, backend/schedule configuration,
   `cudaProfilerApi`/`nsys`/Kineto/Proton scoping, and NVTX contracts in vLLM,
   TensorRT-LLM, and PyTorch.
2. **External boundaries:** Nsight Compute (`ncu`) CLI flags, hardware replay
   section files, and per-SM microarchitecture counter formulas are outside
   these pinned repositories.
