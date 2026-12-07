# SM100 native block-scaled FP8 and FP4 (NVFP4 / MXFP4 / MXFP8) contracts

Read this reference when proposing or debugging native hardware block-scaled
`tcgen05.mma` kernels on Blackwell SM100/SM100a. This is source/architecture
guidance with `empirical_validation: not_run`; no local SM100 numerical parity
or throughput run was performed.

## Hardware block-scaled formats vs Hopper software scaling

On Hopper SM90, fine-grained block-scaled FP8 GEMMs (such as DeepGEMM 1d1d or
CUTLASS SM90 block-wise scaling) perform partial WGMMA chunks and apply FP32
scales in software on CUDA cores. Blackwell SM100 moves block scaling directly
into the Tensor Core MMA instruction (`tcgen05.mma.kind::mxf8f6f4` and
`tcgen05.mma.kind::mxf4nvf4`):

| Format family | Element dtype | Scale dtype | Block size along K | Key engineering obligation |
| --- | --- | --- | --- | --- |
| **MXFP8** | `float8_e4m3fn` / `float8_e5m2` | `UE8M0` (power-of-two exponent scale) | 32 elements | Matches OCP Microscaling layout; verify whether quantization uses power-of-two rounding vs arbitrary float scales before substituting. |
| **MXFP4** | `float4_e2m1fn` (packed 2 per byte) | `UE8M0` | 32 elements | Halves operand bytes vs FP8; higher quantization noise on outlier channels requires full-layer and model-level quality gating. |
| **NVFP4** | `float4_e2m1fn` (packed 2 per byte) | `UE4M3` (FP8 scale per 16 elements) + optional per-tensor FP32 global scale | 16 elements | Finer block size and mantissa bits improve accuracy over MXFP4, but double scale metadata traffic and require tracking both block and tensor scales. |

## Contracts to verify before enabling block-scaled `tcgen05.mma`

1. **Physical scale-factor layout (swizzled MMA atom layout):**
   - Hardware block-scaled `tcgen05.mma` expects scale factors loaded into TMEM
     in a hardware-defined tiled/interleaved layout (not naive row-major
     `[M, K // block_size]`).
   - Reinterpreting a row-major scale tensor without matching the exact
     hardware scale-factor layout produces plausible-looking but numerically
     wrong outputs.
   - Always account for the online scale-factor swizzle/packing kernel in the
     measured latency boundary for dynamic activation quantization.
2. **Packed sub-byte alignment and tails:**
   - Two `float4_e2m1fn` elements share one byte; verify K-dimension alignment
     to both the sub-byte packing boundary and the hardware block size (16 or
     32) as well as TMA alignment requirements.
   - Non-divisible K or padded rows/columns must zero-fill padded elements and
     use safe finite scales so NaN/Inf values never leak into MMA partial sums.
3. **End-to-end quantization boundary:**
   - For decode (small M), NVFP4/MXFP4 weight storage directly shrinks the
     dominant HBM weight-read traffic; activation quantization overhead is
     small when M is tiny.
   - For prefill (large M), dynamic activation quantization + scale swizzling
     can erase a standalone GEMM speedup unless fused into the preceding
     RMSNorm / SwiGLU / residual-add kernel.

## Numerical validation and stop conditions

Before benchmarking a block-scaled SM100 kernel:

1. Compare against an explicit dequantize-then-FP32-matmul reference (matching
   the exact scale block size, rounding mode and global tensor scale) across
   normal, outlier-heavy, cancellation-heavy and non-divisible tail shapes.
2. Separate **kernel numerical parity** (against the quantized reference) from
   **model quantization error** (against the BF16/FP16 baseline). Do not treat a
   clean kernel parity test as proof of downstream model quality.
3. **Stop conditions:** non-finite outputs (`NaN`/`Inf`) on valid inputs,
   scale-layout mismatch across non-square/tail shapes, or an end-to-end step
   regression once activation quantization and scale packing are included in
   the timing boundary.
