---
name: cuda-green-contexts-mps-mig
description: "Configure, diagnose, and verify CUDA Green Context SM partitioning (PyTorch SMPartition and GreenContext APIs, workqueue scope, locality domains) alongside Kubernetes NVIDIA GPU sharing boundaries (MIG strategies, CUDA MPS space partitioning, and time-slicing). Source-derived candidate guidance with empirical_validation not_run."
metadata:
  inferrsi: |
    {
      "profile": "local-skill-v1",
      "schema_version": 1,
      "kind": "skill",
      "origin": [
        "external"
      ],
      "status": "candidate",
      "empirical_validation": "not_run",
      "license": "BSD-3-Clause; Apache-2.0",
      "tags": [
        "cuda-green-contexts",
        "sm-partitioning",
        "cuda-mps",
        "mig",
        "time-slicing",
        "gpu-sharing",
        "workqueue-scope",
        "pytorch",
        "k8s-device-plugin"
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/pytorch/pytorch",
          "commit": "8ab8c8434c914357a2d4b0929be2177286e30eab",
          "paths": [
            "LICENSE",
            "torch/cuda/green_contexts.py"
          ],
          "readset": "references/sources.md",
          "license": "BSD-3-Clause",
          "scope": "PyTorch SMPartition, GreenContext, workqueue_scope, locality-domain helpers, NVML pre-init check, and GreenContext.Stream pool directly inspected; no GPU run executed."
        },
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/k8s-device-plugin",
          "commit": "c1969123a5d3b48578b2f624871eed5b0a2273a3",
          "paths": [
            "LICENSE",
            "README.md"
          ],
          "readset": "references/sources.md",
          "license": "Apache-2.0",
          "scope": "NVIDIA k8s-device-plugin MIG_STRATEGY, time-slicing vs CUDA MPS mutual exclusion, per-node sharing scope, and MPS replica memory/compute partitioning rules directly inspected; no cluster run executed."
        }
      ],
      "applicability": {
        "scope": "CUDA Green Context SM partitioning and workqueue isolation in PyTorch, plus node-level NVIDIA GPU sharing boundaries across MIG, CUDA MPS, and time-slicing in Kubernetes.",
        "hardware": "Linux hosts with NVIDIA GPUs supporting CUDA Green Contexts (driver/bindings 13.1+ for SMPartition.split, 13.4+ for locality domains, 13.5+ for supplemental SMs), CUDA MPS, or MIG",
        "workload": "Multi-tenant or co-located inference serving requiring SM partitioning, overlapping compute/communication streams, or Kubernetes GPU sharing",
        "prerequisites": [
          "Verify CUDA driver and cuda.bindings version before calling SMPartition.split (13.1+), locality_domain_ids (13.4+), or include_supplemental_sms (13.5+)",
          "Check whether GPUs on the node run MIG or MPS before enabling k8s-device-plugin sharing configs or caching pre-init is_localization_supported() results",
          "Ensure explicit CUDA event synchronization between GreenContext.Stream() and default or other custom streams"
        ],
        "refusal_point": "Refuse to combine CUDA MPS with MIG-enabled devices in k8s-device-plugin, mix time-slicing and MPS on the same node, subdivide raw SMPartition.split() outputs without wrapping in GreenContext first, or rely on deprecated GreenContext.set_context()/pop_context() instead of GreenContext.Stream().",
        "excluded_mechanisms": [
          "CUDA VMM cuMem* pluggable allocators and sleep/wake VRAM offload (covered by cuda-vmm-pluggable-allocator)",
          "CUDAGraph capture PrivatePool lifecycle and replay ordering (covered by cuda-cudagraph-pool-lifecycle)",
          "Linux CPU scheduler, IRQ affinity, and DVFS tuning (covered by linux-scheduler-irq-dvfs-tuning)",
          "NVIDIA UVM/HMM unified memory and CXL memory pooling (covered by cuda-uvm-hmm-cxl-memory)"
        ]
      },
      "recommendations": [
        "Use a single common SMPartition.from_device().split(...) call (or subdivide its returned partitions/remainder via GreenContext(sm_partition=rest).sm_partition.split(...)) to guarantee disjoint SM ownership: sibling partitions and the remainder from one split are disjoint, whereas separate splits of the same or overlapping input resources can overlap even with matching sm_count (torch/cuda/green_contexts.py:356-363, 678-720).",
        "Submit work on GreenContext.Stream() inside torch.cuda.stream(stream) with explicit CUDA events rather than deprecated set_context()/pop_context(); note that GreenContext.Stream() draws from a bounded pool of 32 CU_STREAM_NON_BLOCKING streams reused across calls rather than exclusively leased (torch/cuda/green_contexts.py:35, 42-46, 501-503, 869-895).",
        "Use workqueue_scope='balanced' when non-overlapping hardware workqueues are needed across sibling green contexts, and query is_localization_supported() again after attaching to an MPS server because the pre-init NVML heuristic cannot predict later MPS attachment (torch/cuda/green_contexts.py:99-115, 528-535).",
        "Respect k8s-device-plugin node-wide sharing boundaries: time-slicing and CUDA MPS are mutually exclusive, apply uniformly to all GPUs on a node, and MPS is unsupported on MIG-enabled devices (only full nvidia.com/gpu resources are supported for MPS, each client capped to 1/replicas of device memory and compute) (NVIDIA/k8s-device-plugin README.md:368-386, 522-606)."
      ],
      "validation_plan": [
        "Confirm that all isolated contexts originate from one common SMPartition.split() call or from subdividing its returned partitions via GreenContext(sm_partition=rest).sm_partition.split(); use ctx.sm_count and ctx.sm_partition.coscheduled_sm_count only to validate partition size and cluster grouping (counts alone do not prove SM disjointness across separate splits).",
        "Verify cross-stream ordering with CUDA events between GreenContext.Stream() and default streams under concurrent multi-threaded launches.",
        "In Kubernetes, verify kubectl describe node advertises expected nvidia.com/gpu, nvidia.com/gpu.shared, or nvidia.com/mig-<slice>g.<mem>gb capacities matching the chosen sharing or MIG_STRATEGY config."
      ],
      "provenance_readsets": [
        "references/green-contexts-mps-mig-contracts.md",
        "references/sources.md"
      ],
      "references": [
        "../cuda-vmm-pluggable-allocator/SKILL.md",
        "../cuda-cudagraph-pool-lifecycle/SKILL.md"
      ],
      "consumption_mode": "packaged",
      "limitations": [
        "Source-derived candidate guidance (empirical_validation: not_run); no GPU SM-partitioning, MPS, or MIG benchmark was executed.",
        "NVIDIA k8s-device-plugin marks MPS support as experimental as of v0.15.0 (README.md:524-525) and restricts MPS to full nvidia.com/gpu resources."
      ]
    }
---

# CUDA Green Contexts, MPS, and MIG Partitioning

Use this candidate skill to configure, diagnose, and verify CUDA Green Context
SM partitioning in PyTorch (`SMPartition`, `GreenContext`, `workqueue_scope`,
locality domains) and Kubernetes GPU sharing boundaries (`MIG_STRATEGY`,
time-slicing, and CUDA MPS). Contracts are **source-derived** from
`pytorch/pytorch` (`8ab8c8434c914357a2d4b0929be2177286e30eab`, BSD-3-Clause)
and `NVIDIA/k8s-device-plugin` (`c1969123a5d3b48578b2f624871eed5b0a2273a3`,
Apache-2.0); `empirical_validation` is **not_run**.

See [Green Contexts, MPS, and MIG contracts](references/green-contexts-mps-mig-contracts.md)
and [source qualification and readset boundaries](references/sources.md) for
exact API rules, version gates, and caveats.

## 1. PyTorch `SMPartition` and `GreenContext` contracts (`green_contexts.py`)

1. **Disjoint SM splitting (`green_contexts.py:304-364, 678-720`):**
   - `SMPartition.from_device(device_id).split(...)` (requires CUDA driver and
     bindings 13.1+) splits a device's SMs into disjoint groups plus an
     optional `remainder` (which does not inherit requested alignment).
   - `num_sms=0` requests discovery of the largest remaining group; combining
     `num_sms=0` with `backfill=True` consumes all remaining SMs and is only
     valid on the last group (`green_contexts.py:351-352, 442-447`).
   - **Single-split disjointness and subdividing (`green_contexts.py:356-363`):**
     disjointness is guaranteed only among siblings (including the remainder) of
     **one** split, or subdivisions of those returned partitions. Separate splits
     on the same or overlapping input resources may overlap even when both report
     the requested `ctx.sm_count` (and `ctx.sm_partition.coscheduled_sm_count`
     reports cluster grouping, not SM identity). To subdivide a returned
     partition or remainder, construct `GreenContext(sm_partition=rest)` first
     and split `rest_ctx.sm_partition`; CUDA drivers can reject raw split
     outputs as already partitioned.
2. **Stream submission over context stack (`green_contexts.py:35, 42-46, 501-503, 813-895`):**
   - `GreenContext.set_context()` and `pop_context()` are deprecated
     (`FutureWarning`). Create streams via `ctx.Stream()` and enter
     `with torch.cuda.stream(stream):`.
   - `ctx.Stream()` draws from a bounded pool of `_STREAMS_PER_GREEN_CONTEXT_POOL = 32`
     `CU_STREAM_NON_BLOCKING` streams reused across calls (not exclusively
     leased). Synchronize with other streams explicitly via CUDA events.
3. **Workqueue isolation (`green_contexts.py:37-40, 528-535, 783-807`):**
   - `workqueue_scope="device_ctx"` shares workqueues across contexts (default);
     `workqueue_scope="balanced"` requests non-overlapping workqueues with other
     balanced green contexts.
   - `workqueue_concurrency_limit` requires `workqueue_scope` to be set; query
     device capacity with `GreenContext.max_workqueue_concurrency(device_id)`.
4. **Locality domains and fork safety (`green_contexts.py:55-217`):**
   - `get_num_locality_domains()` and `get_num_sms_per_locality_domain()`
     initialize the CUDA driver (which can prevent CUDA use in subsequently
     forked children).
   - `is_localization_supported()` uses an NVML pre-init check (driver branch
     `>= 580`, compute capability major `10`, non-vGPU, MIG disabled) without
     poisoning `fork()`, but cannot predict a later MPS server attachment —
     re-query after attaching to MPS.

## 2. Kubernetes GPU sharing: MIG vs MPS vs Time-Slicing (`README.md`)

Verified against `NVIDIA/k8s-device-plugin@c1969123` (`README.md:224-267, 368-606`):

1. **MIG (`MIG_STRATEGY` / `--mig-strategy`, `README.md:224, 254-267`):**
   default is `"none"`. With `"mixed"`, Kubernetes exposes per-profile
   resources named `nvidia.com/mig-<slice_count>g.<memory_size>gb`.
2. **Node-wide mutual exclusion (`README.md:368-386`):** time-slicing and CUDA
   MPS are **mutually exclusive**, and the configured sharing method applies to
   **all GPUs on a node** (cannot be set per-GPU).
3. **CUDA MPS boundaries (`README.md:522-606`):**
   - Experimental as of v0.15.0; **not supported on MIG-enabled devices**; only
     supports full `nvidia.com/gpu` resources.
   - Unlike time-slicing, the MPS control daemon performs space partitioning and
     limits each client to an equal fraction (`1 / replicas`) of total device
     memory and compute capacity.
   - Setting `sharing.mps.renameByDefault: true` advertises
     `<resource-name>.shared` (e.g., `nvidia.com/gpu.shared`).

## 3. Refusal points

- Refuse to subdivide raw `SMPartition.split()` outputs directly without
  wrapping in `GreenContext` and reading `.sm_partition`.
- Refuse to use `GreenContext.set_context()` / `pop_context()` for new code
  instead of `GreenContext.Stream()` + `torch.cuda.stream(stream)`.
- Refuse to enable CUDA MPS on MIG-enabled GPUs or combine time-slicing and MPS
  on the same Kubernetes node.
- Refuse to reuse a pre-init `is_localization_supported()` result after
  attaching to an MPS server.
