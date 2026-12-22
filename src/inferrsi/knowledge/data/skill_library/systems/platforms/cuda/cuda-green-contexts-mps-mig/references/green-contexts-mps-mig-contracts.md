# CUDA Green Contexts, MPS, and MIG Contracts

Source-derived contracts from `pytorch/pytorch@8ab8c8434c914357a2d4b0929be2177286e30eab`
and `NVIDIA/k8s-device-plugin@c1969123a5d3b48578b2f624871eed5b0a2273a3`.
`empirical_validation: not_run`.

## 1. PyTorch `SMPartition` and `GreenContext` (`torch/cuda/green_contexts.py`)

| Symbol / Parameter | Pinned Contract | Line Reference |
| --- | --- | --- |
| `SMPartition.from_device(device_id)` | Initializes CUDA driver via `cuInit(0)` and queries `CU_DEV_RESOURCE_TYPE_SM`. | `green_contexts.py:252-271` |
| `SMPartition.split(...)` | Requires CUDA driver/bindings 13.1+; calls `cuDevSmResourceSplit`. `num_sms=0` + `backfill=True` consumes all remaining SMs and must be the last group. | `green_contexts.py:304-354, 442-473` |
| `locality_domain_ids` / `include_supplemental_sms` | `locality_domain_ids` requires 13.4+; `include_supplemental_sms=True` requires non-`None` domain ID and 13.5+. | `green_contexts.py:334-345, 405-428` |
| Subdividing & disjointness | Siblings (including remainder) of **one** split are disjoint; separate splits of the same/overlapping input may overlap regardless of `sm_count`. Wrap returned partition/remainder in `GreenContext(sm_partition=rest)` and split `rest_ctx.sm_partition`. `ctx.sm_partition.coscheduled_sm_count` reports cluster alignment, not SM identity. | `green_contexts.py:283-286, 356-363` |
| `workqueue_scope` | `"device_ctx"` (`0`, shared) or `"balanced"` (`1`, non-overlapping with other balanced green contexts); `workqueue_concurrency_limit` requires `workqueue_scope`. | `green_contexts.py:37-40, 528-559` |
| `GreenContext.Stream()` | Bounded pool of 32 `CU_STREAM_NON_BLOCKING` streams (`cuGreenCtxStreamCreate`) reused round-robin; explicit CUDA events required for cross-stream sync. | `green_contexts.py:35, 501-503, 869-895` |
| `set_context()` / `pop_context()` | Deprecated (`FutureWarning`); use `GreenContext.Stream()` + `torch.cuda.stream(stream)`. | `green_contexts.py:42-46, 813-867` |
| `is_localization_supported()` | Pre-init NVML check (driver branch `>= 580`, CC major `10`, non-vGPU, MIG off) does not poison `fork()`; cannot predict later MPS attachment. | `green_contexts.py:99-115, 158-210` |

## 2. Kubernetes GPU Sharing (`NVIDIA/k8s-device-plugin` `README.md`)

| Mechanism | Pinned Contract | Line Reference |
| --- | --- | --- |
| `MIG_STRATEGY` (`--mig-strategy`) | Default `"none"`. `"mixed"` advertises `nvidia.com/mig-<slice_count>g.<memory_size>gb`. | `README.md:224, 254-267` |
| Time-slicing vs MPS | Mutually exclusive; same sharing method applies to all GPUs on a node (no per-GPU config). | `README.md:368-386` |
| `sharing.mps.resources` | Experimental (v0.15.0); unsupported on MIG-enabled devices; only full `nvidia.com/gpu` resources supported. | `README.md:522-541, 605-606` |
| MPS memory & compute cap | MPS control daemon limits each client to `1 / replicas` of total device memory and compute capacity. | `README.md:546-551, 601-603` |
| `renameByDefault: true` | Advertises shared resources as `<resource-name>.shared` (e.g., `nvidia.com/gpu.shared`). | `README.md:553-554, 578-599` |
