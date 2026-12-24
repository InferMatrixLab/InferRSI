# Develop and verify a native vLLM-Ascend operator

Use this guide when vLLM-Ascend must build, expose and dispatch the operator.
Pin vLLM-Ascend and vLLM revisions, PyTorch and torch-npu versions, CANN and the
target SoC. Locate the real Python caller and an existing `csrc` operator for
that SoC. Confirm the requested eager or ACLGraph modes and which shapes,
dtypes and layouts the caller supports.

## Implement and wire the operator

1. For a custom ACLNN operator built with vLLM-Ascend, add or update its
   `op_host` and `op_kernel` under `csrc`. Follow the matching CANN integration
   guide for the host and device contract. Include the operator in the target
   SoC's `csrc/build_aclnn.sh` path and the build definitions used by the pinned
   revision. Verify the compiled operator is present in the target installation.
2. In the pinned revision's binding files, such as `csrc/torch_binding.cpp`,
   connect the real ACLNN wrapper and register the schema and device dispatch
   for `torch.ops._C_ascend.<op>`. Align mutability, aliasing, shapes, dtypes,
   layout and required argument order with the Python caller. Where the caller
   depends on Meta/FakeTensor, implement or update `csrc/torch_binding_meta.cpp`
   and check that its output metadata matches the actual operator. Verify ACLGraph
   capture and replay separately when the caller supports that mode.
3. Wire the actual engine path to select the operator only for supported target,
   shape, dtype, layout and execution mode. Preserve the caller's existing
   fallback or rejection for unsupported cases. Inspect the closest production
   caller and test that the selected module actually invokes the new binding.

## Verify parity and execution

- Test the installed Torch binding on the target device against a reference.
  Cover representative and small shapes, supported dtype/layout, a
  non-divisible tail where supported, and an unsupported case.
- Replay the Python engine caller with evidence that it uses this binding and
  exercises the intended fallback. Check eager and any supported graph mode
  separately, including graph replay and output metadata used by the caller.
- Keep the build command, install identity, SoC, versions, expected and actual
  output, tolerance, replay and dispatch evidence. If timing is authorized,
  capture a bounded device microbenchmark with warmup and synchronized repeats.
  Measure the original engine workload under the approved brief to claim an
  inference improvement.

The pinned design document is an integration example. Use the target revision's
source and build definitions to confirm each path. Record which device checks
still need a target replay.

[vLLM-Ascend custom ACLNN integration at `3b31886`](https://github.com/vllm-project/vllm-ascend/blob/3b31886237ed65c435e0965b10e8002ff5769766/docs/source/developer_guide/Design_Documents/add_custom_aclnn_op.md)
