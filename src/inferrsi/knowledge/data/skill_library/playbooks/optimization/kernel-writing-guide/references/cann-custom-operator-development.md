# Develop and verify a CANN custom operator

Use this guide when the target ships a CANN/Ascend C operator with an ACLNN
caller. Pin the operator repository, CANN toolkit and compiler, driver, and
target Ascend SoC. Start with a neighboring custom operator built for the same
toolchain and SoC. Its schema, build files and caller are the first check for
what the pinned version supports. The linked upstream example targets Ascend
910B. Check the target product and installed version before reusing its steps.

## Implement the host and device contract

1. Find the target operator package and its CANN build configuration. Use
   `msOpGen` only where the pinned toolkit and repository use its generated
   layout. In `op_host` define the schema and supported dtype, format and shape
   combinations. Add output shape and dtype inference where the framework needs
   it and keep rejection behavior consistent with neighboring operators.
2. Define the tiling payload, buffer requirements, block count and workspace
   in the host tiling path. Derive them from the actual input dimensions and
   target SoC. Check zero-size behavior if supported, alignment, UB capacity,
   and the last tile on non-divisible shapes. Keep the host tiling payload and
   the device decoder in agreement.
3. In `op_kernel`, implement the math and data moves for that payload. Keep
   padded lanes out of reads, writes and reductions where they can change
   results. Follow the operator's aliasing, workspace and dtype-accumulation
   contract. Use the target build to generate the headers and package the
   operator for the selected SoC. Record the package build and which isolated
   operator installation the caller will load.
4. Connect a minimal real ACLNN caller. With the generated header, create the
   expected tensor descriptors and use `aclnn<Op>GetWorkspaceSize` to obtain the
   workspace size and executor for the invocation. Allocate workspace as
   required, call `aclnn<Op>` on the expected stream, check return codes, and
   synchronize before comparing outputs or freeing in-use buffers. Keep CANN
   resource ownership and cleanup consistent with the target example.

## Verify the installed operator

- Compare device output to the agreed reference for small and representative
  shapes, each supported dtype and layout, and a tail case. Check rejection or
  existing fallback for unsupported inputs and report tolerance and errors.
- Test with the exact built operator package and target ACLNN caller. Retain
  the build, installation and replay commands, operator and source identity,
  versions and SoC, and observed dispatch evidence.
- For an authorized device timing run, retain warmup, synchronization,
  repetition, timing boundary and summary statistics. A standalone caller
  establishes its own result. Any end-to-end gain needs the actual inference
  workload and its approved quality and performance gates.

The source check is independent of device replay. Record blocked device checks
with the target environment and replay recipe.

[Ascend msot operator tool quick start at `40b9e56`](https://github.com/Ascend/msot/blob/40b9e56aa2bf1516f247422e9f89a44e9bbeb93c/docs/en/quick_start/op_tool_quick_start.md#L100-L208)
