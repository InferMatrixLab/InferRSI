# vLLM-Omni Diffusion Box Adapter

Box hot-patching adapter for `vllm-omni` Diffusion serving (`vllm serve --omni`)
on Ascend NPU and CUDA GPU, built on the shared Box transaction kernel
(`SCHEMA_VERSION = 1`) with AST first-line witness counting and on-demand
dynamic module registration.

## Scope (Single-Stage Eager T2VA, Single- and Multi-Rank)

This adapter covers:

- Single diffusion stage (`stage_id = 0`), single-replica (`data_parallel_size = 1`),
  explicit `distributed_executor_backend = "mp"`, and pure eager execution
  (`enforce_eager = True`, `diffusion_use_graph = False`):
  - **Ascend NPU** (`device_prefix = "npu"`, default): `num_gpus = PP x TP x SP x CFG`,
    HSDP refused.
  - **CUDA GPU** (`device_prefix = "cuda"`, PR-1 CPU contracts in `#1138`; device
    qualification in PR-2): `num_gpus = PP x TP x SP x CFG` or single-replica
    HSDP (`use_hsdp = True`, `data_parallel_size = 1`, `cfg_parallel_size = 1`,
    resolved `world_size = num_gpus`).
- Native `vllm serve --omni` HTTP serving via `NativeOmniServeLab` (selecting the
  backend extension from `device_prefix` and recording it in `launch.json`), gating
  public traffic through `OmniBoxAdmissionMiddleware` while exposing a private
  owner-only Unix domain socket inside `StageDiffusionProc` / `DiffusionEngine`.
- Quiesce drain across long-running `POST /v1/videos/sync` requests:
  - Already admitted requests complete under the old activation.
  - New requests arriving while draining receive HTTP `503`.
  - Box checks run in an exclusive one-time window token and return MP4 bytes
    digest, saved artifact path (when requested), and per-target AST witnesses.
  - `GET /v1/models` provides a zero-hit control workload.

- Single declared DiT denoise-graph profile (`#1139` PR-1 CPU contracts; single-card
  Ascend NPU device qualification in PR-2): `dit_graph.py` owns the Omni DiT graph
  adapter entry (not `AscendGraphEngine`), releases graphs through `vllm_omni/diffusion/graph.py`
  (`invalidate_denoise_graphs` / `release_denoise_graphs_after_denoise`), enforces
  unconditional fresh-pool teardown (`#1173`, zero deferred releases in `group_finalize`
  per `#1117`), proves three-state load-time and per-step replay witnesses, and leaves
  CUDA Graph interface-only via `DenoiseGraphDeviceOps`.
- Multi-stage vLLM-Omni coordinator (`#1140` PR-1 single-target + PR-2 Sub-stage 4
  simultaneous multi-stage CPU contracts; Ascend 910B1 device qualification in PR-3):
  `multistage.py` coordinates declared stages `0..N-1` (frozen first profile
  `minimax_h3_disaggregated`: stage 0 `ar_encoder` + stage 1 `dit_diffusion` via
  `SharedMemoryConnector`), addresses edits by `(stage_id, model_role)` without
  overloading `PatchSpec.role`, compares per-stage residency witnesses (PID,
  model-instance ID, weight-storage ID), performs whole-pipeline drain + versioned
  stage-buffer/KV/connector/RNG reset, rejects delayed cross-generation connector
  chunks, and enforces atomic commit/rollback/isolation (single target stage by
  default, or simultaneous multi-stage compound activation via `allow_compound=True`
  with a required non-empty `baseline_modules` manifest reusing the `#1133`
  `runtime_manifest_digest` contract; uninstalling a compound patch that created
  modules restores the prior manifest and verifies the created module keys are
  absent from the runtime). Module absence is proven per rank, not per stage lead:
  every rank of an affected stage must drop a created or removed module from its log,
  and a rank that exposes no `endpoint.log` fails closed with `in_doubt` and isolates
  the pipeline instead of being exempted from the parity and absence checks.

Data-parallel replicas and NPU/CUDA kernel or
controlled-config hot-swaps are tracked in follow-up slices under #863.

## Modules

| Module | Role |
| --- | --- |
| `config.py` | `VllmOmniConfig` (including optional `dit_graph_profile`), `extension_for_device_prefix`, and `parse_omni_workload` for `video_sync` and `models` checks. |
| `dit_graph.py` | Omni DiT denoise-graph adapter entry: `DitGraphProfile` / `DitGraphBucket`, `DenoiseGraphDeviceOps` / `AscendDenoiseGraphOps`, `DitDenoiseGraphController` (prepare-keeps-live-graph, upstream release + unconditional fresh-pool recapture, honest post-teardown rollback/isolation), and three-state `DitReplayWitness`. |
| `graphs.py` | Fail-closed eager, graph-profile, and topology guard (`restart_required` for unmanaged `_RUNNERS`/`_denoise_graph_runner`, non-profile graph capture, `torch.compile`, DP > 1, HSDP when not admitted by the backend or with CFG > 1, or inconsistent parallel factors), plus `hsdp_rank_groups` / `verify_hsdp_rank_groups`. |
| `multistage.py` | Multi-stage coordinator (`MultiStageCoordinator`, `MultiStagePipelineProfile`, `minimax_h3_disaggregated_profile`), compared `ResidencyWitness`, `VersionedStageConnector`, `StageResetState`, and route admission. |
| `backend.py` | Single per-device registry (`AscendDiffusionBackend`, `CudaDiffusionBackend`, `resolve_diffusion_backend`) validating `DiffusionWorker`, device context, synchronization, extension class, and HSDP capability. |
| `worker.py` | `DiffusionWorkerService`, `AscendDiffusionWorkerExtension`, and `CudaDiffusionWorkerExtension` (`worker_extension_cls`) exposing `box_boot` and `box_group_rpc`. |
| `engine_hook.py` | Opt-in `sitecustomize` import hook reading `device_prefix` from `launch.json`, injecting `worker_extension_cls` and `distributed_executor_backend`, and starting `DiffusionEngineHost` inside `DiffusionEngine`. |
| `host.py` | Private Unix socket control server and `DiffusionParticipants` coordinator inside the diffusion stage process. |
| `admission.py` | `OmniBoxAdmissionMiddleware` holding shared `flock` leases across `/v1/videos/sync` and returning HTTP `503` during drain. |
| `server_lab.py` | `NativeOmniServeLab` implementing `inferrsi.box.control.Lab` for an owned `vllm serve --omni` process domain. |

## Verification

### CPU Contracts

```bash
python -m pytest tests/box
ruff check src tests tools
```

Ascend 910B1 single-card and multi-rank eager qualification landed under `#937`.
CUDA GPU + HSDP device qualification on MiniMax-H3 Base T2VA is tracked
separately in PR-2 of `#1138`.
