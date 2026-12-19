# vLLM-Ascend Box Adapter

Unified, extensible Box adapter for `vllm-ascend`, built on the shared Box
transaction kernel (`SCHEMA_VERSION = 1`) with AST first-line witness counting
and on-demand dynamic module registration.

## Native vLLM serving

Use `inferrsi.box.repos.vllm_common.NativeHttpVllmLab(config, lease_id, launch)`
(the sole native `vllm serve` control plane, `native_serve.control_plane = "native_http"`)
with a `VllmAscendConfig` and the same owned process launcher used by
`VllmAscendLab`. Pass the Lab to `inferrsi.box.control.Box`. After Box starts,
the Lab exposes the native HTTP endpoint as `lab.base_url`. Use `box.close()`
to stop the owned process group and verify cleanup.

`NativeHttpVllmLab` has zero `EngineCoreProc` hooks, zero `sitecustomize`
bootstrapping, and zero custom ASGI admission middleware. It launches
`vllm serve` bound exclusively to an owner-only (`0700` dir / `0600` socket)
Unix domain socket (`--uds`) with `VLLM_SERVER_DEV_MODE=1`, exposes only a
non-privileged inference allowlist (`/v1/*`, `/tokenize`, `/detokenize`,
`/health`, `/version`, `/metrics`) on loopback `lab.base_url` (blocking all
privileged control routes with HTTP 403 and verifying that isolation at
startup), and drives quiescence and worker 2PC over the private UDS through
vLLM's public endpoints: `POST /pause?mode=wait&clear_cache=false` (escalating
to `mode=abort` on wait timeout, failing closed to `in_doubt` if abort fails),
`GET /is_paused`, `POST /reset_prefix_cache`, `POST /collective_rpc`
(`box_boot_json` / `box_group_rpc_json` on `--worker-extension-cls`), and
`POST /resume`.

**Deployment identity model (`native_http`):** `NativeHttpVllmLab` relies on a
single-principal OS-UID trust boundary. The `0700` UDS directory / `0600` socket
permissions isolate other OS users, and the loopback `_InferenceProxy` allowlist
blocks all privileged control routes with HTTP 403 for TCP clients using
`lab.base_url`. Harness stages launch benchmark workloads with `lab.base_url`
only and verify stage-owned completion counts through the proxy (corroborated by
`finished_reason`-filtered `/metrics` when exposed). If an untrusted workload
must be isolated from the controller UDS, run that workload under a distinct OS
user or container namespace rather than sharing the controller's UID.

Native vLLM handles completions, chat completions, tokenization, health, and
metrics. Quiesce drain (`POST /pause?mode=wait&clear_cache=false`) returns HTTP
503 for new inference requests during a change and waits for existing responses,
including the final SSE event, while health and metrics remain available. A
check pauses before arming, runs its HTTP requests inside an exclusive witness
window, and pauses again before collecting witnesses to settle SSE tails.
Generate checks accept `stream=True` and `concurrent=True` with a list of
prompts. Tokenization provides a zero-hit control for model-worker code.

Under one EngineCore, native serving supports tensor parallel workers and
optional expert parallelism. Use the declared worker count and visible devices
together. Data, pipeline, and context parallel sizes must be one (`DP=1, PP=1,
CP=1`), and edits are worker-only (`role="worker"`). EngineCore edits
(`role="core"` / `"all"`), `DP > 1`, and dynamic expert load balancing fail
closed with `restart_required`.

To use speculative decoding, pass the engine's `speculative_config` through
`VllmAscendConfig.engine_args`. vLLM-Ascend validates the method and its runtime
requirements. The Box profile's topology and graph checks still apply.

A single `CompoundPatchSpec(patch_id, edits=(...))` commits several worker
module edits together. Uninstall uses the compound patch ID. The group verifies
each participant's role, rank, process and transaction before settlement.
With prefix caching disabled, a partial commit can recover only after
every participant verifies reversal. A timeout closes admission until
the prior process group is empty and Box respawns.

Native check receipts include per-rank counts and aggregate witness proofs.
`witness_policy="any_rank"` treats a positive total as a hit for the policy.
`witness_policy="all_ranks"` requires a positive minimum across the ranks.
Inspect `policy_satisfied` on each target. Explicit Core witness targets use
`core@<module>:<target>`.

### Selective ACLGraph recapture

The native Lab supports V2 `FULL_DECODE_ONLY` with compilation mode
`NONE`. Use strict quiescence for this profile. Admitted workers use the
native model graph manager with one EngineCore and no encoder, inner,
piecewise, or microbatch capture. LoRA capture is outside this profile.

For a worker code edit, pass
`box.install(patch, rebuild=["recapture"], sizes=[1])`. The sizes select
already captured token buckets. Omit `sizes` to rebuild every original
bucket. Omitted buckets run eagerly with the installed code. Box requires
recapture for every worker edit in this profile because the initial graph
does not establish its Python dependencies. Core-only edits use the usual
transaction path.

The worker retains the prior graph pool, dispatcher references and
attention parameters for zero-recapture undo. Each live replay validates
its captured object and code/pool generation. Install receipts distinguish
`recorded_capture_calls` from all capture-period calls, including warmup.
Check receipts expose eager and replay hits and the native replay bucket
counts per rank. Prefix caching must be disabled to recover from a partial
recapture failure without respawning.

### Triton kernel edits

A loaded Triton JIT kernel can be a `PatchSpec` target by its Python
binding name. Source receipts identify it with `kind="triton_jit"`.
Box updates the native JIT object in place and invalidates the compiler
and tuning caches for the kernel and its loaded transitive callers.
A kernel's parameters, annotations, defaults and decorators must remain
the same. A patch can include its Python wrapper in the same transaction.

In eager mode, inference compiles the candidate lazily on its next launch.
With ACLGraph, use `rebuild=["recapture"]` so capture records candidate
binaries. Check receipts report native launch counts and compiled cache
entries separately from graph replays. Per-rank `triton_witnesses`
identify the launch sites. Undo restores the original graphs before it
restores their JIT state and cached binaries.

## Modules

| Module | Core abstraction | Role |
| --- | --- | --- |
| `config.py` | `VllmAscendConfig` | Passes through `engine_args` over single-NPU eager `mp` defaults; supports V1/V2 runners, optional `enable_prefix_caching`, `module_prefixes`, and opt-in `allowed_modules` / `allowed_targets` / `source_roots` / `expected_versions`. |
| `graph_engine.py` | `AscendGraphEngine` | Binds plain V2 FULL decode graph capture, replay and graph parameter transfer to Box. |
| `graphs.py` | `detect_graph_mode`, `validate_eager_worker` | Enforces the eager graph, compilation, and topology guards. Both eager and ACLGraph admit a standalone `enable_npugraph_ex` declaration under compilation mode `NONE` and reject `enable_static_kernel` because it can change worker shutdown. |
| `backend.py` | `AscendDeviceBackend` | Supplies Ascend device validation and synchronization to the shared vLLM worker. |
| `worker.py` | `AscendWorkerExtension` | Sole `--worker-extension-cls`, exposing unified mode-agnostic `box_*` RPC methods (`box_boot`, `box_prepare`, `box_cancel_prepare`, `box_exchange`, `box_arm`, `box_abort_arm`, `box_finish`) with dynamic module resolution and AST witness windows. |
| `runtime.py` | `VllmAscendFrontend` | Private `AsyncLLM` frontend supporting generic `check("generate", ...)` (`prompt` / `prompts`, optional `sampling_params`, optional `observe_targets`) and `check("tokenize", ...)`, conditional `reset_prefix_cache()`, and two-tier error isolation. |
| `adapter.py` | `VllmAscendLab` | Implements `inferrsi.box.control.Lab`, owns subprocess domain launch and Unix socket control channel, records `observed_versions` / `observed_paths`, and proves `domain_empty` cleanup. |

## Two-Tier Error Classification

- **Recoverable (does not isolate frontend or clear live prefix cache)**:
  malformed frames, invalid request payloads, syntax errors, forbidden AST
  edits, disallowed modules/targets, stale `base_hash`/`generation`, pre-commit
  client disconnects, and single-request workload exceptions (`workload_error`).
- **Unrecoverable (`in_doubt` + isolated until verified cleanup and `respawn`)**:
  failures after `reset_prefix_cache()` (even after worker bytecode rollback),
  RPC timeouts or mismatched responses, late receipts, and worker process loss.

## Verification

### CPU Contracts

```bash
python -m pytest tests/box
ruff check src tests tools
```

### External 6-Arm Ascend NPU Qualification

Strict container/model attestation, version pinning, and hot-vs-cold
deterministic comparisons live outside the adapter runtime in
`tests/box/repos/ascend_eager_attestation.py` and
`tests/box/repos/run_ascend_eager.py`.

1. On the host, create an isolated container with one mapped NPU, its default
   hostname, and a read-only model bind mount, then generate the owner proof
   before starting the container:

   ```bash
   python tests/box/repos/ascend_eager_attestation.py \
     --container <CONTAINER_NAME> \
     --model-mount <CONTAINER_MODEL_PATH> \
     --input-attestation <INPUT_ATTESTATION_JSON> \
     --attestation-sha256 <ATTESTATION_SHA256> \
     --output <OWNER_PROOF_JSON>
   ```

2. Inside each isolated container (with `PYTHONPATH=<CHECKOUT_ROOT>/src` and the
   CANN + vLLM-Ascend Python environment active), run one arm per fresh output
   directory:

   | Arm | Command selector | What it verifies |
   | --- | --- | --- |
   | 1 | `--arm hot` | Cross-module hot-patch closed loop (>= 2 modules), multi-token A/A, equivalent & visible rewrites, chained install/uninstall, `reset("state")`, and saved candidate artifacts. |
   | 2 | `--arm cold --candidate parent --reference <HOT_EVIDENCE>` and `--arm cold --candidate candidate --reference <HOT_EVIDENCE>` | Independent cold-start parity (`token_ids`, `text`, and canonical `code_hash`) against the hot arm. For `--candidate candidate`, bind-mount `sample_visible.py` read-only over `vllm_ascend/worker/v2/model_runner.py`. |
   | 3 | `--arm zero-witness --reference <HOT_EVIDENCE>` | Unentered target reports `hit=False, calls=0` on real `generate`; `tokenize` control reports zero model dispatch. |
   | 4 | `--arm config-variety --reference <HOT_EVIDENCE>` | Non-default config (`enable_prefix_caching=False`, `max_num_seqs=4`, multi-prompt, `max_tokens > 1`) completes `install` + witness + `uninstall` while honestly recording `prefix_cache_reset=False`. |
   | 5 | `--arm graph-refusal --reference <HOT_EVIDENCE>` | `enforce_eager=False` + `cudagraph_mode=FULL_DECODE_ONLY` via `engine_args` fails closed with `restart_required` and cleans up cleanly. |
   | 6 | `--arm fault-recovery --reference <HOT_EVIDENCE>` | Recoverable errors do not isolate the engine (subsequent valid hot patch succeeds); late-delivery fault isolates until verified `respawn` and `domain_empty` cleanup. |

Device qualification remains `INCONCLUSIVE` until all 6 arms are executed and
independently verified on an exclusive Ascend NPU.

## Managed serving frontend

The single-NPU eager runtime exposes `serve_eager_box` for the Harness managed
search service launcher. The launcher reads the private bootstrap from `INFERRSI_BOX_SERVICE`,
supplies a `VllmAscendConfig` whose source roots and allowlists enroll the
module in the materialized parent checkout, and passes the module name,
loaded revision and bootstrap startup deadline to the context.
The context verifies the eager worker, its process domain and parent source, then serves the
private Box route on the Executor-owned socket using the existing eager frontend
and worker extension. [Frontend bridge](serving.py)

For an enrolled compound profile, pass `modules=` with the full parent module
list and set `worker_check_evidence: true` in the profile. Harness checks worker
hits and the complete manifest with `Box.check()`, then binds each sampled
request to that activation through the frontend ledger. Created helpers must
resolve inside the registered parent checkout.

Route each ordinary generation request through `EagerBoxServing.generate`.
Pass the collector's stage ID when present and await the ordinary response
writer in the `emit(output, lineage)` callback. The admission scope runs
through final delivery. A cancelled or failed stream isolates the frontend and
aborts the engine request. Both ordinary generation and Box checks use the same
`AsyncLLM`. Harness runs the frozen benchmark and Evaluator.

Register a deployment with Harness only after independent profile qualification
for the exact model, versions, device, and serving workload. The device-free
bridge test exercises routing and drain behavior. It records no Ascend device
qualification.

### Qualify the eager Harness lifecycle

Run `tests/box/repos/run_ascend_eager_harness.py` in a new owned container with
one visible NPU. Use the same model input attestation and exclusive lease
as the independently reviewed eager receipts. Put the completed receipts at
`<EAGER_PROOFS>/<ARM>/evidence.json` for `hot`, `cold-parent`, `cold-equivalent`,
`cold-zeroed`, `fault-recovery`, and `graph-refusal`. The `cold-zeroed` run
uses `--candidate candidate` on the eager qualification driver. Prepare a
tracked-clean parent checkout at the attested Ascend source revision and two
direct child commits that differ only in the runner file. Their contents must
match `sample_equivalent.py` and `sample_visible.py` retained by the hot arm.

Freeze a Harness service-reuse settings document with a single latency scenario,
`latency_ms` measured in `ms`, and an absolute exact-output check
(`key: exact`, `threshold: 1`). Supply the approved latency gates and reference age or round limit in that
document. The runner provides the frozen stage commands. Set
`conditions.model` to the attested model revision and
`conditions.effective_config` to an object containing the `lease_id`.
The plan pins `settings_sha256`, `proofs` (all six receipt SHA-256 values),
`attestation_sha256`, `lease_id`, `device`, `vllm_revision`,
`ascend_revision`, `native_files` and `budget` (`max_minutes`,
`attempt_seconds`, and `final_reserve_seconds`). The native inventory maps
package-relative paths to size and SHA-256. Use the image's `_build_info.py`,
extension, `libengram_hixl.so` and every runtime file in the
`_cann_ops_custom` tree. The tracked root `.gitkeep` stays in the workspace.
The runner copies verified native files without replacing retained source.

```sh
python tests/box/repos/run_ascend_eager_harness.py \
  --plan <PLAN_JSON> --plan-sha256 <PLAN_SHA256> --settings <SETTINGS_JSON> \
  --eager-proofs <EAGER_PROOFS> --input-attestation <INPUTS_JSON> \
  --owner-proof <OWNER_JSON> --model <MODEL_MOUNT> --lease <LEASE_ID> \
  --lease-directory <DEVICE_LOCK_DIRECTORY> --vllm-root <VLLM_ROOT> \
  --native-root <ASCEND_IMAGE_SOURCE> --parent <PARENT_CHECKOUT> \
  --equivalent <EQUIVALENT_CHECKOUT> --zeroed <ZEROED_CHECKOUT> --output <NEW_OUTPUT_DIR>
```

The first two hot candidates go through one owned service. A third activation
resubmits the first candidate and uses a previous request receipt to exercise
the stale-sample check. The run compares native outputs with the eager
qualification references and retains the Harness assessments and owner cleanup evidence.
The round and final use their own services. A formal gain-gate failure stays
a failure, and measured outputs remain available for the functional comparison.
Managed device qualification for the delivered revision is `INCONCLUSIVE`
until the independent on-device run records the comparisons and cleanup.

## Ascend Zygote warm respawn (`session round` and `screening`, `vllm_ascend`)

For `vllm_ascend` Box workflows (single-card and multi-rank `TP/PP/DP`
topologies; vLLM-Omni is excluded from this path), `ZygoteCampaign` and
`ZygoteProcessDomain` provide a Tier 2 warm launcher for `NativeHttpVllmLab`.
Harness Box sessions (`NativeVllmBoxSearch`, `_ResidentSupervisor`, and
`_service_box`) maintain a session-scoped Zygote under `<session>/zygote/` with
`evaluation_settings["box_zygote"]["enabled"]` defaulting to `true` whenever
runtime capability detection (`zygote_platform_capabilities()`) confirms
fork/UDS/flock support and the built-in `npu-smi` HBM probe
(`probe_ascend_hbm_mb` / `resolve_ascend_physical_devices`, constrained to
container-mapped `/dev/davinci<N>` character devices when present via
`discover_ascend_container_devices()` and failing closed with
`physical_devices_not_mapped_in_container` if resolved devices fall outside the
container mapping) covers every
physical device in the topology (`len(physical_devices) >= TP * PP * DP`),
falling back safely to cold launch on unsupported hosts or incompatible
external launch prefixes when omitted, failing closed when explicitly enabled
without full capability/HBM coverage, and supporting
`"box_zygote": {"enabled": false}` opt-out. `session final` always retires and
HBM-verifies every reserved NPU against the pre-campaign baseline
(`hbm_baseline_kind == "pre_campaign"`) first and runs on an independent cold
service:

- **Forksafe layered pre-import (`forksafe_npu.py`, `zygote.py`):** Probes NPU
  properties once in a short helper subprocess and installs guards under
  `PYTORCH_HAL_BASED_NPU_CHECK=1` so pre-importing the frozen foundation
  (`DEFAULT_FROZEN_BASE_MODULES`) keeps `torch.npu.is_initialized() == False`
  while excluding candidate hot zones (`DEFAULT_HOT_ZONE_PREFIXES`) and
  preserving import-time environment mutations (such as `ASCEND_CUSTOM_OPP_PATH`).
  Each forked child uninstalls the forksafe guards in its CoW address space
  before executing engine code so real `torch.npu` calls run natively while the
  resident parent stays guarded.
- **Fail-closed routing (no `importlib.reload`):** `ZygoteCampaign.launcher()`
  and `ZygoteProcessDomain` default `changed_files=None`, failing closed to cold
  spawn unless the caller explicitly passes `()` or disjoint paths; any
  unresolvable path or overlap with live `preloaded_files` / `preloaded_modules`
  (including worktree-mapped relative paths) routes to `cold`. Lost spawn ACKs
  are reconciled by `request_id` (`spawn_status`) so a forked child is drained
  or the generation is fenced before any fallback launch.
- **Round/screening-only & all-rank HBM guard (`TP/PP/DP >= 1`):**
  `ZygoteCampaignConfig` permits `purpose in {"screening", "round"}` across any
  positive `tensor_parallel_size`, `pipeline_parallel_size`, and
  `data_parallel_size` while requiring `len(physical_devices) >= TP * PP * DP`
  with unique device IDs so every rank is HBM-monitored against both
  pre-campaign (`baseline_hbm_mb`) and post-ready (`resident_baseline_hbm_mb`)
  baselines, and continuing to reject `purpose="final"`. `session final` always
  retires the session Zygote (`hbm_baseline_kind == "pre_campaign"`) and runs
  on an independent cold spawn.
- **Campaign cleanup receipt & crash reconciliation (`zygote_campaign.py`):**
  Requires an `hbm_probe` returning finite readings for every reserved physical
  device, persists `campaign-owner.json` (generation, device, socket namespace,
  durable Linux process start-ticks, consumer PGIDs, pending/retired generations,
  and pre-campaign HBM baseline) before spawning any resident process, and
  refuses to overwrite an existing uncleaned record. `reconcile_campaign()` runs
  under an exclusive recovery lock, fences active generations, verifies durable
  process identity before signaling remaining PGIDs, short-circuits replay after
  verified cleanup, removes campaign sockets/SHM paths, requires positive finite
  post-cleanup HBM evidence within tolerance, and emits `CampaignCleanupReceipt`.
  Callers paired with `DeviceLease.guard()` confirm cleanup only when
  `receipt.cleanup_complete` is `True`; incomplete evidence keeps the device
  quarantined without disturbing unrelated campaigns.
