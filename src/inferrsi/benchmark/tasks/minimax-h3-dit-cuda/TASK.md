# MiniMax-H3 dense transformer forward on two B300s

Minimize the latency of a single forward pass through all 50 dense MiniMax-H3
FL2VA blocks. Only change the implementation of
`block(x, temb, tags, freqs, cu, layer)` and its helpers in the candidate file.
Keep BF16 projections, dense attention, modality branches and both tensor-parallel
reductions. Kernel fusion and packing immutable weights are allowed. Never skip
work, reuse activations or outputs, alter the reference or clock, mutate inputs,
change devices or streams, do I/O or use the network.

The task uses the native FL2VA transformer weights and seeded synthetic packed
activations. The four lengths are 1,024, 4,096, 8,192 and 16,384 tokens,
including text, audio and video. Numbers describe this component only. Video
quality, the full denoising schedule, encoders and decoders are out of scope.

Each measured forward uses the slower rank's CUDA event time. The score is
the geometric mean of reference median / candidate median across all lengths.
The public check uses two alternating pairs per length. The independent final
uses six pairs per length with fresh inputs and a cold process. Every full output
must satisfy the [Omni-RSI-Bench v1 task rules](https://github.com/InferMatrixLab/omni-rsi-bench/blob/2b684874bf3dc792f49e792217a2b5832aebad08/tasks/minimax-h3-dit/instruction.md).
Keep the complete trace, including rejections.

The baseline file is an unchanged copy of
[Omni-RSI-Bench's starter](https://github.com/InferMatrixLab/omni-rsi-bench/blob/2b684874bf3dc792f49e792217a2b5832aebad08/starter/runtime/blocks.py)
under Apache-2.0. Model weights are external and subject to MiniMax's terms.
