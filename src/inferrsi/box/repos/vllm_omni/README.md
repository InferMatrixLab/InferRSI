# vLLM-Omni Diffusion Box Adapter

Box hot-patching adapter for `vllm-omni` Diffusion serving (`vllm serve --omni`)
on Ascend NPU, built on the shared Box transaction kernel (`SCHEMA_VERSION = 1`)
with AST first-line witness counting and on-demand dynamic module registration.

## Scope (Single-Stage Eager T2VA, Single- and Multi-Rank)

This adapter covers:

- Single diffusion stage (`stage_id = 0`), single-replica Ascend NPU topologies
  with `num_gpus = PP x TP x SP x CFG` (`data_parallel_size = 1`, HSDP refused),
  explicit `distributed_executor_backend = "mp"`, and pure eager execution
  (`enforce_eager = True`, `diffusion_use_graph = False`).
- Native `vllm serve --omni` HTTP serving via `NativeOmniServeLab`, gating
  public traffic through `OmniBoxAdmissionMiddleware` while exposing a private
  owner-only Unix domain socket inside `StageDiffusionProc` / `DiffusionEngine`.
- Quiesce drain across long-running `POST /v1/videos/sync` requests:
  - Already admitted requests complete under the old activation.
  - New requests arriving while draining receive HTTP `503`.
  - Box checks run in an exclusive one-time window token and return MP4 bytes
    digest, saved artifact path (when requested), and per-target AST witnesses.
  - `GET /v1/models` provides a zero-hit control workload.

Multi-stage switching, data-parallel replicas, HSDP sharding, DiT ACLGraph
recapture, and NPU kernel / controlled-config hot-swaps are tracked in follow-up
slices under #863.

## Modules

| Module | Role |
| --- | --- |
| `config.py` | `VllmOmniConfig` and `parse_omni_workload` for `video_sync` and `models` checks. |
| `graphs.py` | Fail-closed eager & topology guard (`restart_required` for non-eager, graph capture, `torch.compile`, DP > 1, HSDP, or inconsistent parallel factors). |
| `backend.py` | `AscendDiffusionBackend` validating `DiffusionWorker`, NPU device context, and synchronization. |
| `worker.py` | `DiffusionWorkerService` and `AscendDiffusionWorkerExtension` (`worker_extension_cls`) exposing `box_boot` and `box_group_rpc`. |
| `engine_hook.py` | Opt-in `sitecustomize` import hook injecting `worker_extension_cls`, `distributed_executor_backend`, and `DiffusionEngineHost` into `DiffusionEngine`. |
| `host.py` | Private Unix socket control server and `DiffusionParticipants` coordinator inside the diffusion stage process. |
| `admission.py` | `OmniBoxAdmissionMiddleware` holding shared `flock` leases across `/v1/videos/sync` and returning HTTP `503` during drain. |
| `server_lab.py` | `NativeOmniServeLab` implementing `inferrsi.box.control.Lab` for an owned `vllm serve --omni` process domain. |

## Verification

### CPU Contracts

```bash
python -m pytest tests/box
ruff check src tests tools
```

Device qualification on Ascend 910B1 with MiniMax-H3 Base T2VA is tracked
separately in PR-2 of #937 and remains `INCONCLUSIVE` until independent device
receipts are reviewed.
