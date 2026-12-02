# vLLM-Ascend Box Adapter

Unified, extensible Box adapter for `vllm-ascend`, built on the shared Box
transaction kernel (`SCHEMA_VERSION = 1`) with AST first-line witness counting
and on-demand dynamic module registration.

## Native vLLM serving

Use `inferrsi.box.repos.vllm_common.NativeVllmServeLab(config, lease_id, launch)`
with a `VllmAscendConfig` and the same owned process launcher used by
`VllmAscendLab`. Pass the Lab to `inferrsi.box.control.Box`. After Box starts,
the Lab exposes the native HTTP endpoint as `lab.base_url`. Use `box.close()`
to stop the owned process group and verify cleanup.

Native vLLM handles completions, chat completions, tokenization, health, and
metrics. Box management uses an owner-only Unix socket. The default
`drain="quiesce"` returns HTTP 503 for new inference requests during a change
and waits for existing responses, including the final SSE event. Health and
metrics remain available. A check runs its own HTTP requests inside an
exclusive witness window. Generate checks accept `stream=True` and
`concurrent=True` with a list of prompts. Tokenization provides a zero-hit
control for model-worker code.

Use `drain="step_gap"` with prefix caching disabled to apply patches between
engine batches. Active requests can continue through the switch and span
generations. Checks and state reset still drain HTTP responses and the engine
before proceeding.

Under one EngineCore, native serving supports tensor parallel workers and
optional expert parallelism in eager mode. Use the declared worker count
and visible devices together. Data, pipeline, and context parallel sizes must
be one. Dynamic expert load balancing requires a separate profile.

Use `box.source(module, role="core")` and `PatchSpec(..., role="core")` to
update EngineCore Python code. The default role is `"worker"`. A single
`CompoundPatchSpec(patch_id, edits=(...))` commits several module edits
together. Uninstall uses the compound patch ID. The group verifies each
participant's role, rank, process and transaction before settlement.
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
| `graphs.py` | `detect_graph_mode`, `validate_eager_worker` | Returns `restart_required` when any graph/compilation mode (`cudagraph_mode`, `compilation_config`, `xlite`, `npugraph_ex`, active graph caches) or unsupported topology is active; admits pure eager (`enforce_eager=True`, or explicit `NONE` compilation/cudagraph modes with graph features disabled). |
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
