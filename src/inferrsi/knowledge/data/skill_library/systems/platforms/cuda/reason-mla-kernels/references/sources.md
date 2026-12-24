# Source qualification and readset boundaries

All 22 primary-source files across three pinned upstream repositories were
retrieved and verified by Git blob SHA-1, byte count, and SHA-256 on
`2026-12-06`; see [source-inventory.json](source-inventory.json) for exact
per-file hashes. **No CUDA compilation, GPU execution, numerical parity test,
`ncu`/`nsys` profiling, Skill Eval, or benchmark run was performed
(`empirical_validation: not_run`).**

| ID | Repository @ pinned commit | License | Files | Inspected scope |
| --- | --- | --- | ---: | --- |
| `FMLA` | `https://github.com/deepseek-ai/FlashMLA` @ `98cea9223f942d0dac14e19a7151da860207d169` | MIT | 10 | `LICENSE`, `README.md`, `flash_mla/flash_mla_interface.py`, `csrc/api/{dense_fwd,sparse_decode,sparse_prefill}.cpp`, `csrc/cuda_kernels/kv_cache_format.h`, `csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu`, `csrc/cuda_kernels/smxx/decode/combine/combine.cu`, `docs/20250929-hopper-fp8-sparse-deep-dive.md` |
| `FI` | `https://github.com/flashinfer-ai/flashinfer` @ `e50e8b05f39ba231a03d93dbf38dd8b60a53d591` | Apache-2.0 | 8 | `LICENSE`, `flashinfer/mla/_batch_mla/{_auto_policy,_planning,_contracts,_decode_fp8_sm90}.py`, `flashinfer/mla/_batch_mla/_backends/_capabilities.py`, `flashinfer/mla/_sparse_mla_sm90.py`, `flashinfer/mla_kv_pack.py` |
| `CUTLASS` | `https://github.com/NVIDIA/cutlass` @ `fec108a57c92430cf2802ca970302ba12fe01e5d` | BSD-3-Clause | 4 | `LICENSE.txt`, `examples/77_blackwell_fmha/77_blackwell_mla.cu`, `examples/77_blackwell_fmha/kernel/{sm100_mla_tile_scheduler,sm100_fmha_mla_reduction}.hpp` |

## Readset exclusion and attribution boundaries

1. **Ascend kernel directory intentionally excluded (not claimed absent):**
   `FlashMLA/csrc/ascend_kernels/` exists upstream at commit `98cea922` (for
   Huawei Ascend 950 NPU / CANN 9.2.0+, noted in `README.md` and `#ifdef
   FLASH_MLA_IS_BUILD_ON_ASCEND` branches in `csrc/api/sparse_decode.cpp`). It
   is **excluded as a readset boundary**. This skill's `cuda` backend
   categorization establishes zero Ascend/NPU support or portability claims.
2. **Exact attribution of legacy `656 B/token` vs V4.1 `528 B`/`288 B` formats:**
   - The `2026.09.30` FlashMLA release removed Hopper (SM90) and DeepSeek
     V3/V3.2/V4.0 support; current `FlashMLA@98cea922`
     `csrc/cuda_kernels/kv_cache_format.h` contains **only** DeepSeek-V4.1
     SM100 `528 B` (`ModelType::V41`) and `288 B` (`ModelType::V41_FP4`).
   - Every claim about legacy Hopper V3.2 `fp8_ds_mla` **`656 B/token`** is
     attributed strictly to legacy FlashMLA commit
     `ba89a3466e9470ad08ab39738d4e7bb66989e1e7` (linked from `README.md#L3,L25`),
     the retained historical write-up
     `docs/20250929-hopper-fp8-sparse-deep-dive.md`, and the active runtime
     guard in `flashinfer/mla/_sparse_mla_sm90.py#L5-L6,L54-L59`.
3. **DSA vs NSA terminology contract:** All references to **DSA** denote
   **DeepSeek Sparse Attention (token-level top-k sparse MLA)**. Three-branch
   Native Sparse Attention (NSA) training kernels (compressed + selected +
   sliding window) are absent from this readset and out of scope.
4. **PDL/GDC multi-kernel overlap internals excluded:** Only FlashMLA
   `combine.cu#L88,L97` (`cudaGridDependencySynchronize()` + non-`__ldg` note)
   and FlashInfer `MLAPlanCapabilities.supports_enable_pdl` are cited at the
   MLA boundary; general Hopper/Blackwell PDL/GDC mechanics belong in a
   separate scoped proposal.
5. **Historical dependency cards untouched:** Existing packaged cards
   `records/flashinfer.cuda.llm.paged_decode_dispatch.json` (`3637083a`) and
   `records/flashattention.cuda.attention.generation_specific_dispatch.json`
   (`1fc02211`) are preserved verbatim.
6. **Independent anchors & author-reported figures:** Any throughput figures
   mentioned from upstream `README.md` or `docs/20250929-hopper-fp8-sparse-deep-dive.md`
   are author-reported historical context, never local verification. The three
   pinned snapshots are independently inspected source anchors and do not
   certify a tested combined runtime stack.
