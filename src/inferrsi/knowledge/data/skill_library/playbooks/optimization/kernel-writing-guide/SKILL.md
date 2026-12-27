---
name: kernel-writing-guide
description: 'Decision guide for writing custom inference kernels: when to write one, which framework to choose (Triton, CuTe DSL, CUDA C++, AscendC/TileIR), universal correctness rules that apply regardless of framework, and the verify-before-benchmark workflow. Use before starting any kernel implementation to avoid common correctness and performance pitfalls.

  '
metadata:
  inferrsi: |
    {
      "tags": [
        "kernel",
        "triton",
        "cute",
        "cuda",
        "ascendc",
        "performance",
        "accelerator",
        "akg",
        "affine",
        "tail-guards",
        "causal-conv1d",
        "state-update",
        "vllm",
        "gdn",
        "causal-convolution",
        "transformers",
        "qwen3.5",
        "binding",
        "classification-prefill",
        "sglang",
        "prefill",
        "state-ownership"
      ],
      "status": "candidate",
      "profile": "local-skill-v1",
      "schema_version": 1,
      "kind": "skill",
      "origin": [
        "external"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/Dao-AILab/causal-conv1d",
          "commit": "cd81f0413cad2fc1e6f17e785ac39f59aae690cd",
          "paths": [
            "LICENSE",
            "README.md",
            "causal_conv1d/__init__.py",
            "causal_conv1d/causal_conv1d_interface.py",
            "causal_conv1d/cpp_functions.py",
            "csrc/causal_conv1d.cpp",
            "csrc/causal_conv1d_fwd.cu",
            "csrc/causal_conv1d_update.cu",
            "setup.py",
            "tests/test_causal_conv1d.py"
          ],
          "readset": "references/causal-conv1d-contract.md",
          "license": "BSD-3-Clause",
          "scope": "Forward/update caller contracts, selected packed/state kernel branches and build/binding evidence; no native execution."
        },
        {
          "type": "git",
          "url": "https://github.com/vllm-project/vllm",
          "commit": "537a79f0fc5ba564d2bef43d54915b2f80f9f77d",
          "paths": [
            "LICENSE",
            "vllm/model_executor/models/qwen3_next.py",
            "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
            "vllm/model_executor/layers/mamba/gdn/base.py",
            "vllm/model_executor/layers/mamba/mamba_utils.py",
            "vllm/model_executor/layers/mamba/ops/causal_conv1d.py",
            "vllm/v1/attention/backends/gdn_attn.py",
            "vllm/v1/attention/backends/utils.py",
            "vllm/envs.py",
            "vllm/third_party/flash_linear_attention/LICENSE",
            "tests/v1/attention/test_gdn_metadata_builder.py",
            "tests/kernels/mamba/test_causal_conv1d.py"
          ],
          "readset": "references/vllm-gdn-causal-conv-contract.md"
        },
        {
          "type": "git",
          "url": "https://github.com/huggingface/transformers",
          "commit": "0dad7b822255a0ae261ec45ae937371e859ffd1a",
          "paths": [
            "LICENSE",
            "src/transformers/models/qwen3_5/modeling_qwen3_5.py",
            "src/transformers/models/qwen3_5/configuration_qwen3_5.py",
            "src/transformers/cache_utils.py",
            "src/transformers/utils/import_utils.py"
          ],
          "readset": "references/hf-qwen35-gdn-source.json",
          "license": "Apache-2.0",
          "scope": "v5.10.2 Qwen3.5 conv/GDN binding, cache and local numerical contract; candidate, source-only"
        },
        {
          "type": "git",
          "url": "https://github.com/huggingface/transformers",
          "commit": "856157a2f3e9594954310df18fdccc31ffddebe9",
          "paths": [
            "LICENSE",
            "src/transformers/models/qwen3_5/modeling_qwen3_5.py",
            "src/transformers/models/qwen3_5/configuration_qwen3_5.py",
            "src/transformers/cache_utils.py",
            "src/transformers/utils/import_utils.py",
            "src/transformers/integrations/hub_kernels.py",
            "src/transformers/integrations/__init__.py",
            "src/transformers/masking_utils.py"
          ],
          "readset": "references/hf-qwen35-gdn-source.json",
          "license": "Apache-2.0",
          "scope": "v5.17.0 Qwen3.5 conv/GDN binding, cache and local numerical contract; candidate, source-only"
        },
        {
          "type": "git",
          "url": "https://github.com/sgl-project/sglang",
          "commit": "16176278d0180f1a1a578e53e6eef432577876c2",
          "paths": [
            "LICENSE",
            "python/sglang/kernels/ops/mamba/causal_conv1d.py",
            "python/sglang/kernels/ops/mamba/causal_conv1d_triton.py",
            "python/sglang/srt/arg_groups/fields/exec_.py",
            "python/sglang/srt/configs/hybrid_arch.py",
            "python/sglang/srt/configs/linear_attn_model_registry.py",
            "python/sglang/srt/configs/mamba_utils.py",
            "python/sglang/srt/configs/qwen3_5.py",
            "python/sglang/srt/configs/qwen3_next.py",
            "python/sglang/srt/layers/attention/attention_registry.py",
            "python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py",
            "python/sglang/srt/layers/attention/linear/gdn_backend.py",
            "python/sglang/srt/layers/attention/linear/kernels/gdn_cutedsl.py",
            "python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py",
            "python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py",
            "python/sglang/srt/layers/attention/linear/utils.py",
            "python/sglang/srt/layers/attention/mamba/causal_conv1d.py",
            "python/sglang/srt/layers/radix_linear_attention.py",
            "python/sglang/srt/mem_cache/memory_pool.py",
            "python/sglang/srt/models/qwen3_5.py",
            "python/sglang/srt/models/qwen3_5_text.py",
            "python/sglang/srt/models/qwen3_next.py",
            "test/registered/layers/mamba/test_causal_conv1d.py",
            "test/registered/unit/configs/test_linear_attn_model_registry.py",
            "test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py",
            "test/registered/unit/layers/attention/test_linear_attn_config.py",
            "test/registered/unit/layers/test_gdn_mis_metadata.py"
          ],
          "readset": "references/sglang-gdn-causal-conv-contract.md",
          "license": "Apache-2.0",
          "scope": "Bounded Qwen3.5/Qwen3-Next caller, GDN phase/architecture policy, separate conv wrappers and state metadata; no native execution or external kernel equivalence."
        },
        {
          "type": "git",
          "url": "https://github.com/InferMatrixLab/system1-omni",
          "commit": "509bdd2161ca5bef8f5e158d466514862fac7c9e",
          "paths": [
            "src/models/pplx_decider/conv.py",
            "src/models/pplx_decider/engine.py",
            "src/models/pplx_decider/gdn.py"
          ],
          "readset": "references/pplx-gdn-caller-context.json",
          "license": "UNKNOWN",
          "scope": "Bounded secondary PPLX caller context for the HF/vLLM/SGLang cross-map: source-level default/override, conv and FI adapter/state guards only; no implementation vendored or execution qualification."
        }
      ],
      "empirical_validation": "not_run",
      "applicability": {
        "scope": "Deciding whether to write a custom inference kernel, routing a kernel pattern to Triton, CuTe DSL, CUDA C++, AscendC or TileIR, applying framework-independent correctness rules, and verifying the executing kernel against a reference before benchmarking; covers fused elementwise chains, reductions, tiled GEMM, attention variants, custom collectives, causal convolution and stateful serving-operator qualification",
        "prerequisites": "The applicable operator, caller/state and layout contracts are read before substitution, including the causal-conv1d contract and HF Qwen3.5 GDN binding; the CuTe DSL environment uses Linux x86_64, Python 3.10–3.13 and Ampere+ (SM80+) with nvidia-cutlass-dsl installed and no NPU target; the CANN programming guide for the specific SoC is consulted for AscendC",
        "input_contract": "The operation, shapes, dtypes, quantization, layout, execution phase, accelerator and framework. For serving operators, resolve the caller, phase, backend, state rows, buffer lifetime and in-place writes. Supply a compatible reference, a callable wrapper and verification inputs. Performance changes use evidence for the target metric. Explicitly requested native operators also need the target revision, toolchain and authorized scope.",
        "produced_artifact": "A framework selection, correctness checklist, tile or block starting point where applicable, and a reference-parity result across verification shapes and dtypes. Record the bottleneck and post-verification profiler result for performance changes. For explicitly requested native operators, record target build, numerical parity and actual registered caller dispatch. For an existing causal-convolution or stateful serving operator, qualify the caller, phase, backend, state rows and in-place writes, with source selection kept apart from executed dispatch. The guide supplies a routing and verification procedure.",
        "failure_modes": [
          "A kernel is written for a standalone elementwise op, a standalone matmul or standard attention where the vendor library already wins",
          "Host-side scheduling cost is treated as a kernel problem instead of being routed to host-overhead-profiling",
          "Fusion is justified by removed Python call overhead rather than by the DRAM traffic the shared data no longer makes",
          "A transcendental runs on fp16/bf16 inputs without the fp32 cast round-trip, so the error stays silent through benchmarking",
          "tl.dot accumulates in the input dtype because Triton is assumed to promote fp16/bf16 to fp32 automatically",
          "Negative offsets are computed assuming Python floor division while Triton or AscendC rounds toward zero",
          "An unmasked load or store is accepted because the benchmark shapes happen to divide the block size",
          "A kernel is benchmarked before it matches its reference, or a shape-boundary, accumulator-dtype or precision failure is read as a tuning problem",
          "A verification pass is reported as a win although the profiler metric did not move, so the kernel was never on the critical path",
          "Autotune compile cost is measured as steady-state serving latency instead of being pre-warmed or cached",
          "A CuTe DSL pattern is routed to an NPU target, or a CUDA tail-guard, attention primitive or SM-matched example is assumed to carry to Ascend",
          "A causal-conv1d or GDN operator is substituted on build success, import success or matching names without resolving dtype, strides, packed boundaries, state rows and cursors",
          "An in-tree vLLM wrapper, a GDN prefill flag or a cache-free classification adapter is read as establishing the executed convolution path or generation-state support"
        ],
        "refusal_point": "For performance changes, require a profiled device bottleneck, concrete fusable pair or a required variant unsupported by the standard implementation. Send host-bound cases to host diagnosis. For explicitly requested native operators, require a frozen caller contract and authorized scope. Verify numerical parity before benchmarking and capture real dispatch before claiming device qualification. AscendC and TileIR guidance remains source-derived until checked on the target CANN and SoC. AKG Affine FileCheck covers IR structure. Author-reported overlap and FP8 cases bound the tuning rules. NVIDIA primitives only apply to their supported targets.",
        "hardware": "CUDA Ampere+ and Ascend NPU have separate framework routes for each kernel pattern; CuTe DSL requires Linux x86_64, Python 3.10-3.13 and SM80+ with nvidia-cutlass-dsl and is unavailable on NPU; profiling uses ncu on CUDA and msprof on Ascend; the AscendC and TileIR guidance is source-inferred with no local NPU verification and requires validation against the specific CANN version and SoC"
      },
      "recommendations": [
        "For a performance change, confirm the critical path with nsys/ncu or msprof, name the adjacent operations that can share intermediate data, or identify the required variant unsupported by the standard implementation.",
        "Verify reference parity across the supported shapes and dtypes. For a new native operator, replay its registered caller. For a performance change, profile after correctness verification to check the target metric.",
        "Cast fp16/bf16 to fp32 and back for any math beyond +, -, * and /, declare tl.dot accumulators as tl.float32, and mask every load and store whose shape does not divide the block size.",
        "Start Triton at BLOCK_SIZE 1024 on Hopper and 512 on Ampere using powers of two, take GEMM tiles from the source skeleton configs (128/256/64 for Hopper, 64/128/32 for smaller cards) and autotune from there.",
        "On Ascend, reach for TileIR before raw AscendC, size tiles to fit the AI Core Unified Buffer and check cube-unit alignment against the CANN guide for the specific SoC.",
        "Match a CuTe DSL example to the GPU architecture (SM80 Ampere, SM90 Hopper, SM100 Blackwell) and study its structure instead of copying it, and pre-warm or cache autotuned kernels at startup so first-run compile cost stays out of serving latency."
      ],
      "limitations": [
        "Source-derived candidate; no local efficacy validation.",
        "Original typed source inventory is not normalized; retain source identities and limits in the procedure/readsets.",
        "The typed vLLM entry covers only the new GDN reference; older source inventories remain incomplete.",
        "The vLLM and HF references identify separate source call contracts; no binary equivalence, executed backend, hardware qualification, numerical/model parity, performance or agent-efficacy evaluation.",
        "SGLang source contract only; native/backend/sm89 qualification, HF classification binding, numerical/model quality, performance and agent efficacy are not evaluated.",
        "The secondary PPLX caller readset has UNKNOWN repository licensing and source-only default/adapter evidence; no worker/kernel execution, model/quality/performance or stateful reuse is qualified."
      ],
      "provenance_readsets": [
        "references/akg-affine-tail-guards.md",
        "references/causal-conv1d-contract.md",
        "references/vllm-gdn-causal-conv-contract.md",
        "references/hf-qwen35-gdn-binding.md",
        "references/hf-qwen35-gdn-source.json",
        "references/sglang-gdn-causal-conv-contract.md",
        "references/pplx-gdn-caller-context.json"
      ],
      "consumption_mode": "packaged"
    }
---

# Kernel Writing Guide

Status: candidate. The general guidance draws on TensorRT-LLM's
`kernel-triton-writing` and `kernel-cute-writing` skills @ f33e0e5f
(NVIDIA/Apache-2.0). The Ascend integration guides cite fixed upstream sources.

## SearchSpace mapping

Accelerator row → Optimize cell

Second-level targets: Kernel fusion, custom GEMM, attention variants, elementwise
chains, reduction kernels.

## Choose the next action from the caller

Replay a representative request. Trace the call site through dispatch,
registration and any graph capture to the device event. Record the selected
implementation and why alternatives fell back. For a new operator, start
with the intended caller and reference. For a performance change, require a
measured critical-path contribution and permission to edit that layer.
Stay with host diagnosis for queueing, scheduling or a host bottleneck.

| Evidence from the target | Next action |
| --- | --- |
| Ascend C kernel dominates on the NPU | Invoke the installed [CANNBot](https://gitcode.com/cann/cannbot) `ops-perf-optimize` skill for the existing kernel. For new integration, match direct launch (`ops-direct-invoke`) or registry/ACLNN (`ops-registry-invoke`) to the caller and use the [package guide](#use-the-targets-ascend-integration-guide). |
| `torch_npu` or vLLM-Ascend selects a fallback, inserts casts or copies, or breaks graph capture | Ask [MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent) to diagnose the binding, versions, layout and eager vs graph path. Use the first divergent dispatch or device event to choose a binding fix or kernel work. |
| Triton is selected | Check the active compiler target and launch trace. For Triton-Ascend use the installed CANNBot `triton-op-generator` for a new implementation when supported. For Triton-CUDA use the CUDA row. |
| CUDA C++ or Triton-CUDA runs on the GPU | Use the [CUDA architecture and operator guides](#starting-from-examples) matching the GPU and workload. Keep this work on the CUDA path. |

Use a host skill only if the host advertises that capability and the task
allows its use and data scope. Give it one bounded question or edit, the
caller and target versions, device, failing shape/dtype/layout, reference,
allowed files and remaining budget. Request a diagnosis or patch plus a
replay command and expected trace change. Keep code, builds, remote access
and profiling within separate permissions. If unavailable, record the gap
and continue the authorized local checks. Do not install or enable tools.

**For a knowledge gap only**, use an approved read-only channel through
the current launcher. Retrieval grants confer no execution permission.

- Managed task with a frozen external grant: `find "<operator, versions, symptom>" --session <dir> --backend ascend`.
  Stay with the selected source. Never switch to standalone to bypass it.
- Standalone with approved grants: `find "<operator, versions, symptom>" --backend ascend --platform <platform> --json`
  can query CANNBot and default-enabled MindIE. For explicit MindIE navigation
  use `find "<question>" --backend ascend --external-source mindie-agent --json`.

Send only approved context. Keep local-only queries local with
`--no-external`. Skip retrieval entirely when disabled. Follow the hit's
returned read instructions, verify against the target checkout and retain
the delivered reference. A timeout leaves the question open.

**Check the actual caller before timing.** Replay the original entry point
with the candidate enabled and disabled. Retain the registration or launch
trace for each run, including graph replay where applicable. If the old
kernel still runs for an eligible input, stop at dispatch even if the new
kernel passes in isolation. Check an unsupported input still falls back
correctly. Compare end-to-end under the original workload and quality gate.

## When to write a custom kernel

For a performance change, verify the bottleneck before starting. For an
explicitly requested new native operator, confirm the caller's contract and
functional acceptance first.

**For a performance change, write a custom kernel when any of these applies.**
- A profiler (nsys/ncu or CANN msprof) confirms a specific kernel is on the
  critical path and near its hardware ceiling.
- Two or more adjacent operations can fuse: they share data that would otherwise
  go to/from DRAM between calls. The gain is the reduction in memory traffic,
  not the removal of Python overhead.
- A standard implementation exists but the specific dtype, shape, or quantization
  variant you need is not covered.

**Keep the existing implementation for these performance cases.**
- A single elementwise operation (relu, sigmoid on its own): the vendor library
  is already optimal.
- A standalone matmul: cuBLAS/CANN is better than a handwritten GEMM in almost
  all cases.
- Standard attention: use FlashAttention or the vendor's equivalent.
- The bottleneck is host-side scheduling: that is a Python/GIL problem, not a
  kernel problem. See `host-overhead-profiling`.

## Qualify an existing causal convolution operator

Before replacing or binding causal depthwise convolution, use the
[causal-conv1d contract](references/causal-conv1d-contract.md) to choose a
full-sequence forward call or an in-place state update. Check dtype, strides,
packed boundaries, state rows and circular-buffer cursors before substitution.
The [five decision cases](cases/causal-conv1d-dispatch-state.md) cover invalid
layouts, continuation state and unproved dispatch. Build targets and import
success do not establish the executing operator, numerical parity or a gain.

For a concrete Transformers Qwen3.5 caller, first use the
[two-version HF binding contract](references/hf-qwen35-gdn-binding.md) and
[source cases](cases/hf-qwen35-gdn-binding.md). Resolve module versus instance
binding, active forward overrides and cache state before substituting conv or
GDN. A cache-free classification adapter does not establish generation-state
support; package presence and matching names do not prove executed dispatch.

## Framework routing

| Pattern | CUDA / Ampere+ | Ascend NPU |
|---------|---------------|------------|
| Fused elementwise chain (2+ ops sharing data) | Triton (`@triton.jit`) | TileIR / AscendC |
| Reduction (softmax, LayerNorm, RMSNorm) | Triton | TileIR / AscendC |
| Tiled GEMM with autotune | Triton | AscendC |
| GEMM with explicit shared memory / tensor core MMA | CuTe DSL (CUTLASS 4.x) | AscendC cube unit |
| Flash Attention variant | CuTe DSL or Triton | AscendC (custom) |
| Custom collective (AllReduce variant) | NCCL/custom CUDA | HCCL plugin |

CuTe DSL requires Linux x86_64, Python 3.10–3.13, Ampere+ (SM80+), and
`pip install nvidia-cutlass-dsl`. It is not available on NPU.

Source: TRT-LLM kernel-triton-writing + kernel-cute-writing @ f33e0e5f.

## Use the target's Ascend integration guide

Choose by the caller and package that must ship the implementation. Use the
[CANN custom operator guide](references/cann-custom-operator-development.md)
for an Ascend C operator exposed through CANN/ACLNN. Use the
[vLLM-Ascend custom operator guide](references/vllm-ascend-custom-operator-development.md)
when vLLM-Ascend must build, register and call the operator. Use both if the
deliverable adds a CANN operator and its vLLM-Ascend integration.

From the installed launcher, first use local Find for the applicable guide.
Add the actual operation, target version or SoC when it helps choose a hit.

```text
find "cann-custom-operator-development AscendC ACLNN op_host op_kernel" --backend ascend --no-external --json
find "vllm-ascend-custom-operator-development csrc torch_binding ACLGraph" --backend ascend --no-external --json
```

Choose the hit for the target and run its `read_args` exactly as returned. When
the result supplies section routes, open the implementation and verification
section at the same revision. Follow any returned `next_read_args` to finish a
partial read. When the linked resources are available with this skill, use
`skills resource kernel-writing-guide references/<filename>.md` to resolve one.
If the installation has no matching guide or resource, record the catalog gap
and use the authorized target checkout and its versioned upstream docs for
implementation evidence. Record the pinned sources and compare the paths and
ABI with the target checkout before editing.

## Universal correctness rules (apply to all frameworks)

These rules cause silent wrong results if violated. Check them before
benchmarking.

### 1. Transcendental functions require FP32 inputs

`exp`, `log`, `erf`, `tanh`, and similar transcendentals cause errors or
undefined behavior with FP16/BF16 inputs in Triton. Pattern:

```python
# Wrong — silent error or wrong result with fp16/bf16:
result = tl.exp(x)

# Correct — cast to fp32, compute, cast back:
x_fp32 = x.to(tl.float32)
result = tl.exp(x_fp32).to(x.dtype)
```

Rule: any math function beyond `+`, `-`, `*`, `/` needs an fp32 cast round-trip.

Source: TRT-LLM kernel-triton-writing @ f33e0e5f, §FP16/BF16 Precision Rules.

### 2. Never call `.item()` inside a kernel wrapper

`.item()` forces a CPU-GPU synchronization (~50–100 µs per call). This turns
into a pipeline stall if called inside the hot path.

```python
# Wrong — forces sync:
seed = some_tensor.item()

# Correct — use data pointer arithmetic, no sync:
seed = (some_tensor.data_ptr() % (2**31)) ^ n_elements
```

Source: TRT-LLM kernel-triton-writing @ f33e0e5f, §CPU-GPU Sync Avoidance.

### 3. C integer division semantics (Triton / AscendC)

Triton and most NPU DSLs use C semantics for `//` and `%`: they round toward
zero, not toward negative infinity like Python. This only matters when operands
can be negative (which they can in offset calculations).

```
Python:  -7 // 2  = -4,   -7 % 2  = 1
C/Triton: -7 // 2  = -3,   -7 % 2  = -1
```

Safe pattern: ensure all index and offset values are non-negative. If negative
values are possible: `(idx % BLOCK + BLOCK) % BLOCK`.

Source: TRT-LLM kernel-triton-writing @ f33e0e5f, §C Integer Division Semantics.

### 4. Pre-allocate output tensors

Allocating output inside the kernel wrapper on every call adds Python object
creation cost on the hot path. Accept a pre-allocated output buffer as a
parameter, or cache allocation outside the benchmark loop.

### 5. Use FP32 accumulators for matmul (Triton)

Triton does NOT auto-promote fp16/bf16 inputs to fp32 for accumulation in
`tl.dot`. Always declare the accumulator as `tl.float32`:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
```

### 6. Always mask loads and stores for non-divisible shapes

If `n_elements % BLOCK_SIZE != 0`, an unmasked load reads past the tensor
boundary. Always include a mask:

```python
mask = offsets < n_elements
x = tl.load(x_ptr + offsets, mask=mask)
tl.store(out_ptr + offsets, result, mask=mask)
```

### AKG Affine loop tails (source-derived)

For AKG-MLIR static CUDA elementwise loops, use the
[Affine tail-guard reference](references/akg-affine-tail-guards.md) to trace the
effective target, option precedence and loop bounds before interpreting a
non-divisible tile. The compiler can expand point-loop bounds and move the body
under an `affine.if`; both input reads and output writes need the valid-index
contract. The pinned fixture's FileCheck expectations describe IR structure,
not executed CUDA correctness or a tuning gain. This addition preserves the
handwritten load/store mask rule above and requires separate validation of
later lowering, synchronization and numerics. CPU/NPU tail strategies are not
qualified by the CUDA fixture.

## Workflow: verify before benchmark

### Qualify a stateful serving operator

For vLLM Qwen3-Next GDN convolution/recurrence reuse, read the
[pinned phase/state contract](references/vllm-gdn-causal-conv-contract.md) and
[representative source cases](cases/vllm-gdn-source-contract.md). Trace the
concrete caller, effective phase/backend, state-row mapping and in-place writes
before choosing an operator. The in-tree vLLM wrappers do not establish a
standalone-package or HF-worker binding. Source selection remains separate
from executed correctness, hardware qualification and performance.

For SGLang Qwen3.5 or Qwen3-Next, use the separate
[caller/backend contract](references/sglang-gdn-causal-conv-contract.md) and
[four source cases](cases/sglang-gdn-source-contract.md). Resolve the model's
linear layers, per-runner prefill/decode choices, architecture predicates,
conv aliases and state-row metadata before proposing reuse. A GDN prefill flag
does not select the convolution implementation. Keep one-shot classification
prefill distinct from decode, cached continuation and delimiter-based scoring;
source-derived transfer conditions are not an HF binding or execution result.
The [worker/engine cross-map](references/sglang-gdn-causal-conv-contract.md#map-the-inspected-hf-workers-to-vllm-and-sglang)
connects the inspected Clef/PPLX bindings to both engine operator contracts;
its PPLX context follows the default GVA forward and the state-free adapter.

**Phase 1: Write the kernel with a reference function**

The companion verification and benchmark scripts use three exports.

```python
kernel_fn = my_kernel_wrapper       # the implementation
reference_fn(*args) -> Tensor       # PyTorch reference with identical signature
get_inputs() -> list                # returns fresh CUDA/NPU tensors for testing
```

For a CANN or vLLM-Ascend native integration, use the corresponding guide's
target build and caller replay with the same reference contract.

**Phase 2: Verify against reference**

Run `scripts/verify_kernel.py` (or equivalent) to check that the kernel output
matches the reference across a range of shapes and dtypes before any performance
measurement. Do not benchmark an unverified kernel.

Use the project's equivalent test when available. For a local L0 check,
`skills resource kernel-writing-guide scripts/verify_kernel.py` returns the
installed script path in an unsealed library. Review the script and case
before running them. The case is trusted Python code defining the three
functions above. Use the approved tolerances and device, for example:

```sh
python verify_kernel.py my_case.py --device npu --atol 1e-3 --rtol 1e-3
```

One case covers a nonempty list of independent finite tensor inputs and one
finite tensor output. The checker clones inputs independently for each function
and rejects copies that change strides, storage offset, `is_conj` or `is_neg`.
It synchronizes the requested device and checks mutation, shape, dtype, layout
and device. Compare integer and boolean values with `torch.equal`: even zero
tolerance can round distinct integers in `isclose` on some devices. Only
floating-point and complex outputs use the supplied tolerances.
Use a dedicated replay for state, aliasing, multi-output or non-finite
semantics. A CPU run checks only CPU behavior. Exit 0 means parity (`PASS`),
1 means `FAIL`, 2 means `UNAVAILABLE` for missing device or dependencies.

On CUDA with Triton, resolve `scripts/triton_tail.py` the same way and run
it beside the checker. It covers 255, 256 and 257 elements. Expect exit 0
normally, 1 with `--break-tail` and 1 with `--bypass` (correct direct result,
no candidate call). The example observes only its own wrapper. Production
dispatch, quality and performance still require the original caller and
the approved evaluation.

Common verification failures:
- Shape boundary errors (off-by-one in mask)
- Accumulator dtype (fp16 accumulation in matmul)
- Transcendental precision (forgot fp32 cast)

**Phase 3: Profile an approved performance change**

After verification, profile with ncu (CUDA) or msprof (Ascend) to confirm the
kernel has improved the target metric. An optimization that passes verification
but does not change the profiler output was not on the critical path.

## Block size selection

For Triton on CUDA:
- Start with `BLOCK_SIZE = 1024` for H100/Hopper, `512` for A100/Ampere.
- Block sizes must be powers of 2.
- For GEMM tiles (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`): start from the tiled matmul
  skeleton configs in the source (128/256/64 for Hopper, 64/128/32 for smaller
  cards) and autotune from there.

For AscendC on Ascend NPU:
- The AI Core's local buffer (Unified Buffer / UB) is the equivalent of shared
  memory. Tile sizes must fit in UB.
- Cube unit (matrix unit) alignment requirements differ by SoC; check the CANN
  AscendC programming guide for the specific SoC target.
- TileIR (the higher-level DSL above raw AscendC) auto-tiles for standard
  patterns; use it before dropping to raw AscendC.

## Starting from examples

For CuTe DSL on CUDA: find the closest example in the CUTLASS repo at
`https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL`.
Match the GPU architecture first (SM80 for Ampere, SM90 for Hopper, SM100 for
Blackwell). For architecture-specific reasoning on Hopper SM90/SM90a (WGMMA,
TMA, warpgroup register budgets), consult
[reason-hopper-kernels](../../../systems/platforms/cuda/reason-hopper-kernels/SKILL.md);
for Blackwell SM100/SM100a (`tcgen05.mma`, TMEM, 2-CTA MMA, CLC, native
block-scaled FP8/NVFP4/MXFP4), consult
[reason-blackwell-kernels](../../../systems/platforms/cuda/reason-blackwell-kernels/SKILL.md);
for CUDA Fused MoE grouped GEMM layouts, MoE-grouped scaling factors, modular
prepare/experts/finalize padding, and DeepEP SM-budget/skew boundaries, consult
[reason-moe-kernels](../../../systems/platforms/cuda/reason-moe-kernels/SKILL.md);
for CUDA MLA, FlashMLA, token-level top-k DeepSeek Sparse Attention (DSA), and
FlashInfer planned Batch-MLA contracts, consult
[reason-mla-kernels](../../../systems/platforms/cuda/reason-mla-kernels/SKILL.md).
Study the example's structure; do not copy it verbatim since shapes, dtypes,
and problem dimensions differ.

For AscendC: consult the CANN AscendC operator development guide for your
specific SoC (Ascend 910B, 910C, etc.). Templates and intrinsics differ between
generations.

## Attention mechanisms and scoped acceptance

Use [attention diagnosis](../../../systems/platforms/cuda/diagnose-attention-bottlenecks/SKILL.md) when IO
reduction exposes scalar work, insufficient independent tiles, reduction costs,
compiler ordering or precision/layout overhead. Its
[mechanism notes](../../../systems/platforms/cuda/diagnose-attention-bottlenecks/references/mechanisms.md)
retain FlashAttention 1/2/3 assumptions, operation-class costs and counter-signals.
Tiling, recomputation, ownership and overlap change the resource balance; no
single utilization threshold or paper tile size selects a winner.

Preserve dense/sparse/quantized semantics, masks, dropout, output/gradient
accuracy and real buffer lifetimes. Verify the executing instruction schedule
before claiming overlap. Include conversion/preprocessing and exactness costs
in the measured boundary. NVIDIA primitives establish no Ascend support.
[Author-reported cases](../../../systems/platforms/cuda/diagnose-attention-bottlenecks/references/papers-20261015/cases/overlap-and-fp8-counter-signals.md)
are counterexamples to unconditional tuning rules, not local successes.

## Limitations

- This skill is a routing and correctness guide, not a complete implementation
  reference. The source TRT-LLM skills contain full implementations for common
  patterns (fused GELU+dropout, softmax, LayerNorm, tiled GEMM, Flash Attention).
- CuTe DSL patterns are NVIDIA CUDA-only (Linux x86_64, SM80+).
- Verify Ascend C and TileIR patterns against the installed CANN version and
  target SoC. The integration guides have source evidence and still need
  target-device replay.
- Autotune (Triton `@triton.autotune`) adds substantial first-run compile cost.
  For serving, pre-warm the kernel at startup or cache the compiled binary.
