# Source Qualification and Readset Boundaries (`ucx-transport-tuning`)

All technical claims in `ucx-transport-tuning` were verified directly via
GitHub API against the pinned upstream commit below on 2026-12-22. No UCX,
OpenMPI, or OSU bandwidth benchmark was executed
(`empirical_validation: not_run`).

## Pinned repository

1. **`openucx/ucx`** (`https://github.com/openucx/ucx`)
   - **Commit:** `4a6df22c6d4a228b9db06ac5b1905c89f7dce202` (2026-12)
   - **License:** BSD-3-Clause (`LICENSE`)
   - **Inspected paths:** `LICENSE`, `docs/source/running.md`,
     `docs/source/faq.md`, `docs/source/ucx_features.rst`.

## Overlap and external boundaries

1. **Overlap boundaries:** `rdma-roce-ib-fabric-tuning` owns RDMA verbs MR
   registration, RoCEv2 switch PFC/ECN, and `perftest`;
   `nccl-collective-transport` owns NCCL collective algorithms and `NCCL_IB_*`
   knobs; `pd-disaggregated-kv-transfer` owns serving-engine KV orchestration.
   This skill owns UCX (`UCP`/`UCT`) transport selection, multi-rail
   rendezvous, RoCE/IB QoS knobs, GPU memory/`dmabuf` rules, and
   OpenMPI/container deployment.
2. **External boundaries:** Low-level UCP/UCT C API programming and internal
   protocol-v2 cost-model thresholds are outside these pinned documentation
   files.
