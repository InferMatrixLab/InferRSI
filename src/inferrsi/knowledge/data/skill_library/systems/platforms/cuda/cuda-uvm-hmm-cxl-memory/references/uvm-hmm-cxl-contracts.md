# CUDA UVM, HMM, and CXL.mem Contracts

Source-derived contracts from `NVIDIA/open-gpu-kernel-modules@f6913565e860631c94879f463d0f3e0a7e7da9e2`
and `torvalds/linux@c912c0c963de8cfd561de2f7711a06eb3a623f6c`.
`empirical_validation: not_run`.

## 1. NVIDIA UVM / HMM (`kernel-open/nvidia-uvm/`)

| Parameter | Default | Pinned Contract | Line Reference |
| --- | --- | --- | --- |
| `uvm_disable_hmm` | `false` | Read-only (`0444`) bool; separate system and VA-space gates mean HMM stays disabled if build config lacks HMM or ATS conflicts. | `uvm_hmm.c:29-37, 142-165` |
| `uvm_perf_thrashing_*` sysfs visibility | — | Read-only via sysfs; sysfs shows supplied inputs only—invalid values fall back to defaults in internal `g_*` variables (e.g., `lapse_usec=0` -> `500`) and per-VA-space init derives effective timing. | `uvm_perf_thrashing.c:318-327, 355-387, 577-607` |
| `uvm_perf_thrashing_enable` | `1` | Enable/disable UVM thrashing prevention heuristics. | `uvm_perf_thrashing.c:244-247` |
| `uvm_perf_thrashing_threshold` | `3` | Consecutive thrashing events to initiate prevention. | `uvm_perf_thrashing.c:249-255` |
| `uvm_perf_thrashing_pin_threshold` | `10` | Consecutive throttling operations before remote mapping. | `uvm_perf_thrashing.c:257-263` |
| `uvm_perf_thrashing_lapse_usec` | `500` | Microseconds defining consecutive thrashing window and base unit for nap/epoch/pin. | `uvm_perf_thrashing.c:267-275` |
| `uvm_perf_thrashing_nap` | `1` | Multiplier of `lapse_usec` forbidding throttled processor from accessing page. | `uvm_perf_thrashing.c:283-288` |
| `uvm_perf_thrashing_epoch` | `2000` | Multiplier of `lapse_usec` after which thrashing is considered ended. | `uvm_perf_thrashing.c:290-294` |
| `uvm_perf_thrashing_pin` | `300` | Multiplier of `lapse_usec` before unpinning remote-mapped page (`0` = pinned forever). | `uvm_perf_thrashing.c:296-309` |

## 2. Linux CXL.mem (`Documentation/driver-api/cxl/theory-of-operation.rst`)

| Concept / Command | Pinned Contract | Line Reference |
| --- | --- | --- |
| HDM decoder hierarchy | `root` -> `port` -> `endpoint` (`struct cxl_port`) decodes SPA to DPA; enumerated on `cxl_pci` attach. | `theory-of-operation.rst:8-15, 183-198` |
| Interleave topology | Platform firmware exposes root-port interleave menu; switches can split interleave across downstream ports. | `theory-of-operation.rst:21-36` |
| `cxl list -BEMPu` / `-BDMu` | Lists bus/port/endpoint/memdev topology and per-device root decoders (`decoder<port_id>.<instance_id>`). | `theory-of-operation.rst:43, 203, 261, 312` |
