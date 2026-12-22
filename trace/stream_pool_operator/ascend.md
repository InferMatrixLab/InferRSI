# Check a profiled Ascend kernel before cold service sampling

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

The longest supported row determines one task. Each eligible row supplies
`operator` (`rmsnorm`, `swiglu`, `rope`), positive `rows` and `width`,
`precision` (`fp16`, `bf16`, `fp32`) and calibrated `atol` and `rtol` for
that operator and precision. RMSNorm also needs positive `epsilon`.
Keep separate runs for the other operators. The [test fixture](../../tests/harness/test_ascend_operator_precheck.py)
shows the input structure and uses synthetic thresholds.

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

Use a single block and entry point `hotspot` with three packed 64-bit device
pointers for input, auxiliary input and output. All tensors are contiguous
in the selected precision. Input and output have shape `[rows, width]`.
RMSNorm takes one weight per column. SwiGLU computes `SiLU(x) * aux`.
RoPE uses an even width, pairing the two halves of each row, with all
cosines followed by all sines in two `[rows, width / 2]` arrays.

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

The reference uses the quantized inputs and checks finite output against
`atol + rtol * abs(reference)`. Any observed change to inputs or 64-byte
guards fails. The checks cover only changes visible in those allocations
at readback. Missing observations stop sampling. A soft deadline can
request one continuation only after a complete guarded probe and cleanup.
Harnesses without coverage dispatch stop on that request. Inspect the
private `precheck-operator.json` verdict and dispatch separately from the
service load record, both loaded images and the final assessment. Keep
the raw artifacts out of reports. Before accepting a hardware result,
repeat the legal implementation, numerical fault, guard fault and stale
image controls on the authorized host and verify device release.

## Reproduce the 910B2 controls

The [compiler driver](controls/build.py) and three fixed-shape FP32 examples
target CANN 9.1.0 on 910B2. Use the driver only with the reviewed sources on
an isolated host. Supply the correct shape to each example. The kernels have
no runtime shape argument. The numerical checks use `atol=1e-5` and
`rtol=2e-5` for these examples.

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

For each source run an unchanged copy, then prepend one of
`#define INFERRSI_VALUE_FAULT` and `#define INFERRSI_GUARD_FAULT` to
separate copies. The latter writes the first float of the allocated trailing
guard. Use only the padded probe buffers. Both faults stopped before service
startup on all three kernels. The unchanged kernels completed cold
measurement and quality checks in separate processes.

For the stale-load control, keep the verified RMSNorm build and pass the
earlier numerical fault binary only to the cold loader. The two 204-byte
device copies differ. The service rejected that load before warmup.
With `probe_seconds=1e-12`, the first complete RMSNorm probe instead
returned `INCONCLUSIVE` and requested continuation. The service completed
one independent measurement. The hardware controls exercised the protocol
directly. The [managed controls](../../tests/harness/test_ascend_operator_precheck.py)
verify Harness accounting, cleanup and historical evidence separately.
