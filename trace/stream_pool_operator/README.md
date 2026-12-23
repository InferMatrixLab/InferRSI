# Precheck a compiled ReLU before a cold service start

This opt-in task runs a single FP32 OpenCL kernel. The default device is a
PoCL CPU. The example verifies functional behavior and process ownership.
Its single repetition and synthetic inputs do not establish a speedup.
The [Ascend task](ascend.md) reuses this cold service to compare a profiled
kernel against its frozen original implementation on identical inputs.

## Run the controls

Use Linux with Git, a working loopback interface and an isolated environment
containing the checkout. The test dependencies are optional.

```sh
python -m pip install -e '.[dev]' numpy pyopencl pocl-binary-distribution
POCL_MAX_PTHREAD_COUNT=3 python -m pytest tests/harness/test_cold_operator_precheck.py
```

The integration tests use temporary leases and a real CPU OpenCL compiler.
Each attempt starts a new precheck process. Only successful probes reach the
foreground service. The controls exercise several independent implementations,
incorrect arithmetic, a write into the guard, a substituted executable with
unchanged source, a replaced workspace and incompatible arguments. Driver evidence and
cleanup failures also have tests independent of an installed OpenCL driver.

## Prepare a frozen protocol

```sh
python trace/stream_pool_operator/prepare.py /tmp/new-relu-task
```

Use a new directory. Commit `project/relu.cl` in a dedicated Git repository.
Follow the [service campaign guide](../../docs/guides/service-reuse-campaigns.md)
with `project` as the repository, `relu.cl` as the complete include list,
`protocol` as the retained protocol and `evaluation.json` as the evaluation
configuration. Use a target review for those inputs. The initial source is a
starting point. Candidates can rewrite the computation, introduce helper
functions or macros and rename arguments without registering source hashes.
Keep the file self-contained. External includes, additional project files and
candidate-supplied build or launch scripts are outside the task.

The adapter requests OpenCL kernel argument metadata at build time. The program
must expose exactly one kernel named `relu` with a global pointer to constant
FP32 input, a global pointer to writable FP32 output and a private `int` offset,
in that order. Missing metadata or an incompatible interface stops the attempt
before invocation. Use a host suitable for running candidate code. Interface
and result checks do not sandbox native kernels.

Set `INFERRSI_BOX_LEASE_DIR` to the host's existing shared absolute lease
directory. Harness acquires the configured identity before the probe and
holds it through service shutdown. Unverified cleanup quarantines that
identity. Both Zygote and resident reuse must be explicitly disabled.
Managed Box startup is excluded. The attempt deadline covers the precheck
and restart. Stop retains its own cleanup window.

The default `pocl-cpu` selects exactly one PoCL CPU. For an authorized host
whose OpenCL GPU exposes `cl_nv_device_attribute_query`, the optional
`--lease pci-DDDD-BB-SS` uses the driver's domain, bus and slot fields in
lowercase hexadecimal. Use it only when this is the shared lease identity
for that physical device. There is no fallback to another device. The CPU
controls do not verify a GPU driver.

## Evidence and limits

The trusted adapter compares the complete workspace to the retained candidate.
It builds from source once and saves the executable inside that attempt. Each
process loads a binary, creates the kernel and queries the program attached to
that kernel. Both returned binaries must match the build byte for byte. A
driver that cannot expose stable binaries cannot pass this check. The service
uses the verified kernel instance for all samples.

The probe checks 257 values, the original input and two 32-float guard regions.
Quality uses 513 values. This detects changes visible in the allocated buffers
at readback. It cannot establish the absence of transient writes or changes
outside those allocations. Incomplete observations, build errors, ambiguous
device selection and missing or inconsistent load evidence stop sampling with
`INCONCLUSIVE`. A measured numerical or guard violation fails the probe.

Only `status` and `passed` cross the completed precheck boundary. Consult the
attempt's `precheck-operator.json` and `service-operator.json` for load identities
and reasons, and the Harness execution record for deadlines and process exits.
Keep these raw records and the binary outside public reports and projections.
