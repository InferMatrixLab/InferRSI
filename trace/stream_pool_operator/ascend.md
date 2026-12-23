# Compare a profiled Ascend kernel with its original implementation

Freeze the unoptimized source and its ordered buffer layout before candidate
search. Each attempt builds and executes the original kernel first. The
candidate runs with fresh copies of exactly the same inputs. The Harness
compares every writable buffer and checks all read-only bytes and guards.
It checks equivalence for these inputs only. A defect common to both
implementations can pass this screen. Keep independent downstream checks.

## Reproduce the offline controls

Run these tests in a Linux checkout installed with `python -m pip install -e '.[dev]'`.
They require Git and loopback access. They start a managed campaign with a
synthetic compiler and runtime, including independent precheck and service
processes. They never open an NPU. No hardware acceptance is claimed.

```sh
python -m pytest tests/harness/test_ascend_operator_precheck.py
```

## Prepare an authorized run

Name the host, device authorizer and independent release verifier before
using hardware. Obtain a trace for the actual model, workload, SoC and
software stack. Supply a trusted JSON summary with these fields.

| Field | Meaning |
| --- | --- |
| `model`, `workload`, `trace` | Model revision, workload and retained profiler run identifiers |
| `soc`, `cann`, `driver` | Exact SoC name and recorded software versions |
| `lease` | Decimal physical NPU ID as a string, also used as the shared host lease key |
| `visible_device` | Scheduler visibility, defaults to `lease`. Set to `"0"` for a single device remapped to logical zero. |
| `probe_seconds` | Positive local probe budget within the Harness stage deadline |
| `hotspots` | List of measured operator configurations with aggregate `duration_us` per configuration |

The largest measured `duration_us` determines one task. Its row supplies
an `operator` label, `precision` (`fp16`, `bf16`, `fp32`), calibrated `atol`
and `rtol`, and an ordered `arguments` array. The label identifies the
scenario and has no effect on the comparison algorithm. Prepare a separate
task with its own source and profile for each shape or configuration.

For example, a new two-pointer kernel that updates a tensor in place and
reads two indices can use this layout.

```json
[
  {"name": "x", "mode": "inout", "shape": [2, 8], "dtype": "fp16"},
  {"name": "positions", "mode": "input", "shape": [2], "dtype": "int64", "values": [0, 1]}
]
```

Each contiguous tensor has a unique name, positive dimensions, a dtype
and a mode (`input`, `output`, `inout`). Integer inputs require explicit
data. Supply either flat `values` for all probes or three flat arrays in
`samples` for the two precheck probes and the quality probe, respectively.
Use only inputs approved for retention in the task and its receipts.
Floating inputs default to deterministic values in [-1, 1]. Pure outputs
start as NaN or the minimum signed integer, which is reserved for detecting
unwritten elements. Use an `inout` buffer to express a destructive update.
Shared storage across pointer arguments, strides and scalar arguments are
outside this ABI. Constants such as epsilon belong to the original source.

```sh
python trace/stream_pool_operator/prepare_ascend.py OUT PROFILE.json BASELINE.cpp BUILD.py
```

Use a new directory. Commit `OUT/project/hotspot.cpp` in a dedicated Git
repository. Follow the [campaign guide](../../docs/guides/service-reuse-campaigns.md)
with only `hotspot.cpp` included, `OUT/protocol` retained and
`OUT/evaluation.json` reviewed. The existing service precheck operates
independently of the optional candidate scanner. Both Box reuse modes stay off.

The task owner supplies a baseline and a trusted, self-contained Python
compiler driver. The driver receives the source, output and effective config
paths in that order under Python isolated mode. It must compile the source
once to a fresh device image, restrict includes to the authorized toolchain,
verify the kernel signature and avoid running candidate host code. Native
code requires an isolated host. The adapter provides no native sandbox.

Use a single block and entry point `hotspot` with one packed 64-bit device
pointer per argument. Both kernels must implement the declared layout.
Preparation copies the same original bytes into `protocol/reference.cpp`
and `project/hotspot.cpp`. Keep the protocol outside the candidate project.
The reference and the candidate use separate build slots and device
contexts. Only the candidate image is reused for the cold service. The
measured interval covers its launch and synchronization.

## Verify the evidence

Use the host's shared `INFERRSI_BOX_LEASE_DIR`. Preserve the scheduler's
`ASCEND_RT_VISIBLE_DEVICES` and obtain the physical ID from the reservation.
Both processes check the
allocation, physical mapping of logical device zero, SoC and AscendCL API
version. The recorded CANN package and driver versions need independent
host verification. The [binary address API](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/runtimeapi/aclcppdevg_03_2049.html)
exposes an address and length. This alone cannot establish stable, complete
readback. The service compares the entire build to the retained precheck
build. Each process reads the device image twice. The two copies must agree
with each other and cover the entire binary or its sole executable payload.
The latter is admissible only for an Ascend ELF64 relocatable object with a
single allocated section, read-only executable data and no relocations.
The service must observe the same payload as the precheck.
Each private operator record retains the second readback in hexadecimal.
Offline verification compares both reads to one another, reconstructs the
expected payload from the retained build and checks the attempt binding
and process IDs. A missing or inconsistent record invalidates the evidence
for a successful load and for a rejected stale load.
The adapter checks [argument layouts](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_2213.html)
and [launches](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_2211.html)
the function from that same handle. Unsupported, partial or unstable images
stop sampling with `INCONCLUSIVE`. A verified cold service loading different
code after a matching precheck fails before warmup.

The [comparator](../../src/inferrsi/harness/evaluator/_operator_diff.py)
checks finite floating outputs against `atol + rtol * abs(reference)`.
Preparation, execution and offline replay validate the same buffer layout
and require a finite positive probe budget and finite, nonnegative
tolerance coefficients. Invalid requests stop before device access
and leave the result `INCONCLUSIVE`.
Before the candidate is built, each reference tensor must have a finite
effective tolerance at its largest absolute value. Nonnegative coefficients
make this the largest tolerance in the tensor. Overflow leaves the attempt
`INCONCLUSIVE` and stops dispatch. Offline replay applies the same rule.
It also checks the recorded order of warmups, measurements, quality and
shutdown against the sampling plan. A failed probe needs a complete prefix
ending at that failure, its retained readback and no later quality result.
It compares `int32` and `int64` outputs exactly. Any candidate change to a
read-only input or either 64-byte guard fails. The checks cover only changes
visible in those allocations at readback. A broken reference, incomplete
readback or unverified cleanup stops sampling with `INCONCLUSIVE`.
Warmup and measurement reuse the first input. A missing measurement
receipt stops later repetitions and still requires service cleanup.
Quality uses the third input.
An observed mismatch at any stage is a candidate failure. Settlement
rechecks the original source, build, device payload and captured buffers,
including for candidates rejected before service startup. For every service
launch, the retained stop receipt must match the attempt and confirm cleanup.
Replay checks the frozen configuration, the service process domain and each
client's original exit and cleanup records against its retained step and result.
The campaign manager supplies the offline verifier only when the frozen
policy requires it. Generic service execution has no dependency on the
operator implementation. A missing verifier leaves cold evidence unverified.
A soft deadline can request one continuation only after a complete guarded
probe and cleanup.
Harnesses without coverage dispatch stop on that request. Inspect the
private `precheck-operator.json` verdict and dispatch separately from the
service load record, both loaded images and the final assessment. Keep
the raw artifacts out of reports. Before accepting a hardware result,
repeat the legal implementation, numerical fault, guard fault and stale
image controls on the authorized host and verify device release.

## Reproduce the 910B2 controls

The [compiler driver](controls/build.py) and [example layouts](controls/cases.json)
target CANN 9.1.0 on 910B2. Use the driver only with the reviewed sources on
an isolated host. Copy the array keyed by the source basename into the
profile row's `arguments` field. The kernels have no runtime shape argument.
The FP32 examples use `atol=1e-5` and `rtol=2e-5`.

| Source | Rows × width | Calls per token | ELF bytes | Loaded bytes |
| --- | --- | ---: | ---: | ---: |
| [RMSNorm](controls/rmsnorm.cpp), epsilon 1e-6 | 1 × 2048 | 2 | 3008 | 204 |
| [SwiGLU](controls/swiglu.cpp) | 1 × 768 | 8 | 3072 | 276 |
| [RoPE](controls/rope.cpp) | 32 × 128 | 1 | 3024 | 228 |

The run used the first Thinker layer of Qwen3-Omni-30B-A3B-Instruct for
one token (ID 9707, position zero). The host expanded BF16 weights to FP32,
computed projections and routed eight experts. The NPU ran input and
post-attention RMSNorm, query RoPE and the selected expert activations.
After one warmup, rank shapes by the median of five per-token sums of
launch and synchronization time. These observations apply to this layer
replay and these implementations. They cannot establish model throughput.

Additional fixed-shape controls exercise the same interface independently
of the three measured hotspots.

| Source | Differential coverage |
| --- | --- |
| [AddRMSNorm](controls/add_rmsnorm.cpp) | Two in-place writes, residual and normalized state |
| [SiLUAndMul](controls/silu_and_mul.cpp) | Packed gate and value, half-width output |
| [Indexed RoPE](controls/indexed_rope.cpp) | Int64 indices including both cache endpoints and a repeated position |
| [Attention](controls/attention.cpp) | Masked reads of K and V with two sequence lengths. The exponential approximation assumes inputs in [-1, 1]. |
| [MatMul](controls/matmul.cpp), [GEMM](controls/gemm.cpp) | Rectangular product and a second shape with bias accumulation |
| [MoE](controls/moe.cpp) | Top-two routes, offsets, token IDs and reordered activations |

For each source run a legal copy, then prepend one of
`#define INFERRSI_VALUE_FAULT` and `#define INFERRSI_GUARD_FAULT` to
separate copies. The latter writes the first float of the allocated trailing
guard. Use only the padded probe buffers. Expect both faults to stop before
service startup. A legal kernel should complete cold measurement and quality
checks in separate processes.

For the stale-load control, keep the verified RMSNorm build and pass the
earlier numerical fault binary only to the cold loader. The two 204-byte
device copies differ. The service rejected that load before warmup.
With `probe_seconds=1e-12`, the first complete RMSNorm probe instead
returned `INCONCLUSIVE` and requested continuation. The service completed
one independent measurement. The hardware controls exercised the protocol
directly. The [managed controls](../../tests/harness/test_ascend_operator_precheck.py)
verify Harness accounting, cleanup and historical evidence separately.
