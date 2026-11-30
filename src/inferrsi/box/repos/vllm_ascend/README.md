# vLLM-Ascend single-NPU eager profile

The adapter uses an `AsyncLLM` frontend, an EngineCore process, and the native
`NPUWorker` extension on one visible Ascend device. The frontend owns request
admission. The worker verifies the loaded `NPUModelRunner.sample` binding in
the fixed plugin source root and applies direct Python function-body changes
with the shared Box kernel. Startup verifies the paired engine, plugin, Torch,
and TorchNPU versions and refuses unexpected workers, topology, compilation,
or graph paths. Record the image digest, CANN and HDK versions, device SKU, and
model revision with the run.

## Operations

- `source` reads the current source and binding from the actual worker.
- `install`, `uninstall`, and `reset(state)` pause the drained scheduler. The
  worker preflights ownership, binding, candidate compatibility, and stack
  state before synchronizing the selected NPU and authorizing prefix reset.
  Rejections at preflight preserve the activation and live prefix cache.
  After the confirmed cache clear, the worker synchronizes and proves the
  mutation at the clean boundary. A failure at that point isolates the
  process domain because the earlier physical cache contents cannot be
  restored. The reset scopes are `requests` and `prefix_cache`.
- `check("generate", {"prompt": ...})` arms the active worker binding,
  completes an ordinary engine request, and verifies the frontend collector's
  exact internal request ID against the sampler's batch IDs. The observation
  counts only the registered bindings in the active runner. Ordinary
  generation selects `NPUModelRunner.sample` by default. Include
  `"target": "NPUModelRunner.pool"` in the `generate` payload to select the
  unentered pooling binding on a real generation. It reports zero calls alongside
  a positive sampler witness and the generated token. The patch allowlist
  contains only `NPUModelRunner.sample`. The extra
  `check("tokenize", {"prompt": ...})` workload exercises the same frontend's
  tokenizer and completes with zero sampler calls and zero NPU model dispatch.
- An expired, interrupted, or inconsistent command quarantines the private
  frontend. Recovery requires an empty process domain and a fresh fixed-parent
  launch. The controller rejects receipts from the old instance and activation.

## Qualification

Run `python -m pytest tests/box` for the CPU contracts. To run on the device, use
the lease owner's isolated exact-image container with one explicitly mapped
NPU, local model weights, and a private artifact mount. The Lab's supervisor
runs **inside** the container so the ready PID is the actual frontend and the
cleanup receipt covers EngineCore and worker descendants. Use a working PID 1
reaper on hosts where Docker's init process is unavailable. The external
container owner separately verifies the owned container has exited and its
device resources have been released before returning the lease.

`tests/box/repos/run_ascend_eager.py` runs from an available source checkout
with its `src` on `PYTHONPATH`. Pass the absolute local model and editable
package roots, a verified lease ID, the allowed startup and command timeout,
and the four installed distribution versions. Give every arm a fresh output
directory. The driver records each process supervisor receipt and the
asserted case results in `evidence.json`.

Supply the frozen JSON input attestation with `--input-attestation` and its
SHA-256 with `--attestation-sha256`. The attestation pins the Docker image ID,
OCI repository manifest, model revision, and the exact model file sizes and
hashes. Create each isolated container with its default hostname and a
read-only model bind mount. Before starting it, run the host-side
`tests/box/repos/ascend_eager_attestation.py` with `--container`,
`--model-mount`, the same attestation arguments, and an `--output` file mounted
read-only into the container as `--owner-proof`. Use `--sudo` when Docker
requires it. The host helper reads the actual Docker container and image
identities and measures the model mount source. The in-container driver then
checks its container identity and measures the mounted bytes again. Supply
the successful hot arm as `--reference` to each independent arm. The driver
rejects differing model and image pins, package pair, request, or lease.

| Arm | What it exercises |
| --- | --- |
| `--arm hot` | Parent A/A, equivalent and intentionally changed candidates, stale base, real generation with a pool miss, optional tokenizer control, both uninstall forms, and state reset. Writes both complete candidate modules. |
| `--arm cold --candidate parent --reference <hot-evidence>` | Independent fixed-parent launch compared to the hot parent. |
| `--arm cold --candidate equivalent --reference <hot-evidence>` | Independent launch from the `equivalent.py` artifact. |
| `--arm cold --candidate zeroed --reference <hot-evidence>` | Independent launch from the `zeroed.py` artifact. |
| `--arm graph` | Asks the engine for graph mode and verifies the effective worker refuses the eager profile. |
| `--arm late` | Delivers a successful worker install receipt after the declared deadline, then verifies isolation, cleanup, new startup identity, and old-evidence rejection. |

For a candidate cold arm, mount its artifact read-only over
`vllm_ascend/worker/v2/model_runner.py` inside the separate container's editable
plugin checkout. The cold arm reads the module at startup and verifies the
source hash, binding code hash, and output tokens against the hot arm. Use the
same model, request, runtime, device lease, and flags across the comparison.

## HY4 Triton-Ascend iHC replacement

Set `GroupProfile.triton` to a trusted `TritonProfile` and choose its `eager`
or `aclgraph` mode. The latter uses the independently owned HY4 decode
domain described below. The registration matches the pinned HY4-Flash image,
the native `fused_ihc_post` call and `_ihc_post_kernel`, CANN 9.3.0,
Triton-Ascend 3.6.0.post2, and the live complete Ascend950DT SoC returned by
the Triton driver. The declared model fingerprint identifies the frozen
weight attestation. The owned launch must use those weights and the approved
topology and flags throughout the comparison.

Use the native full-module bytes and revision in the parent artifact. Each
candidate receipt includes its full source SHA-256, source revision, nonzero
unique integer marker, and the observed Triton specialization, compiler key,
entry point, and SHA-256 of the `npubin`. The compiler fingerprint combines
the SHA-256 of bisheng, bishengir-compile, bishengir-opt, and triton-mlir-opt
in that order with colons, then hashes the combined string. The backend
fingerprint is the SHA-256 of the current backend's `hash()` string. The
specialization SHA-256 binds Triton's packed signature, constexprs, alignment
attributes, and options hash. Freeze these fields from the actual target
runtime. A compiler-only run with a synthetic whole-chip policy supplies
preflight information.

The replacement source may edit the registered kernel and add the i32 marker
pointer after the output pointer. The output keeps the original BF16 residual
shape. The kernel writes its marker with one program instance to a dedicated
device buffer. In eager mode, an enrolled request uses the active device
binary. In graph mode, the candidate is selected only inside the owned
single-token decode capture. Eager prefill continues through a verified
resident parent specialization and an unexpected decode fallback blocks the
witness. Each graph transition reserves a new pool and proves real replay and
the device marker on every rank. The MoE binding remains at its enrolled
variant throughout the kernel transition.

For the independent comparison, first construct a profile with empty
`references`. Within the same frozen device and model conditions, create a
fresh `AscendGroupLab(profile, lease_id, launch, cold=True)` for the parent and
one fresh lab per candidate with `cold_source` set to its exact source text.
`cold_reference(timeout=...)` returns a reference and the correlated native
request receipt after the owned domain is empty. The independent candidate
activates the same selector before the first graph capture or eager request.
Supply the returned references when starting the hot profile. The controller
checks the exact generated tokens and text against the matching fresh
reference before admitting a new activation and after restoration.

The CPU contract exercises the owned transaction and graph replay with
simulated runtime boundaries. Device qualification requires the exclusive
lease, the native loaded binary and execution receipts, the independent
outputs, and repeated resource measurements on the frozen run combination.

### Run the HY4 iHC qualification

Use the lease owner's pinned image and editable source trees. Calibrate on
one explicitly mapped Ascend950DT using the native iHC source. Freeze the
single-token decode extent and the actual eager iHC prefill extent for
`IHC_PROMPT` with the chosen scheduler options. Supply each covered token
extent exactly once. The calibration measures the real driver SoC, compiler
and backend fingerprints, and the native binder and compiled `npubin`
identity for both sources.

```sh
PYTHONPATH=src python tests/box/repos/run_ascend_triton.py calibrate \
  --ascend-root <ASCEND_ROOT> --lease <LEASE_ID> --device <LOGICAL_NPU> \
  --marker <FROZEN_NONZERO_I32> --tokens 1 --tokens <PREFILL_EXTENT> \
  --output <NEW_CALIBRATION_DIR>
```

The command produces `candidate.py` and `calibration.json`. The candidate
retains the parent output and writes the marker. Treat the synthetic-input
compiler record as preflight. Retain both full-module source identities and
their source revisions before freezing the run.

Prepare a sharded input attestation and the read-only Docker owner proof
using `ascend_eager_attestation.py --sharded-model`. Use a fresh owned
container with all eight leased devices for the qualification. Freeze the
schema-version-1 plan with the following fields.

- `lease_id`, `attestation_sha256`, and the fixed `prompt` from `IHC_PROMPT`.
- `versions` and `engine_options` for the pinned engine pair. Use the
  attested local model configuration, tokenizer and weights.
- `cycles` for repeated install and undo, with a minimum of two complete
  cycles. Record the time allowance for the lease.
- `triton` containing `image_sha256`, `model_sha256`, `runtime`,
  `token_counts`, `parent`, and the one-element `candidates` list. Use the
  registered image SHA-256 and the sharded model content identity from the
  attestation without its `sha256:` prefix. Use the calibration runtime,
  token counts, and artifact rows, adding the actual distinct 40-hex source
  `revision` to each artifact.
- `sources` mapping `eager` and `aclgraph` to the corresponding
  `GroupProfile.expected_sources()` results for the same TP8/EP runtime.

```sh
PYTHONPATH=src python tests/box/repos/run_ascend_triton.py qualify \
  --plan <PLAN_JSON> --plan-sha256 <PLAN_SHA256> \
  --input-attestation <INPUT_ATTESTATION> --owner-proof <OWNER_PROOF> \
  --model <MODEL_MOUNT> --vllm-root <VLLM_ROOT> --ascend-root <ASCEND_ROOT> \
  --candidate <CALIBRATION_DIR>/candidate.py --timeout <SECONDS> --output <NEW_OUTPUT_DIR>
```

The runner serves the fixed prompt in fresh owned parent, candidate, and
hot instances for each mode. It retains the native per-rank binary, marker,
replay and output receipts, and checks that undo restores the original
resident generation. The ACLGraph arm also records memory, retired graph
ownership and new pools on every transition. The lease owner verifies
container exit and device release independently. Use the device record,
frozen criteria and independent review to adjudicate the acceptance issue.

## HY4 selective ACLGraph profile

Set `aclgraph=True` in `GroupProfile` and launch it with `AscendGroupLab`
inside an owned process domain. The profile requires the pinned HY4-Flash-FP8
checkpoint on one Ascend950DT host with TP8, EP enabled, PP1, DP1, and MRV2.
The effective HCCL TP and EP groups must each cover all eight enrolled ranks.
It enrolls
the single FULL target decode graph for one request with one token. It verifies
effective FULL_DECODE_ONLY, model compilation and speculative decoding disabled,
and the absence of extra target, encoder, draft, or breakable graph owners.
Record the immutable image and model identities alongside the engine source,
runtime versions, and cleanup receipts.

`source("vllm_ascend.models.hy_v4_flash.moe")` returns the effective source
registration and the bound instance identity for
`language_model.model.layers.1.mlp.forward`. Build a worker-scoped
`CompoundPatch` from the current source hash and Box activation. The trusted
`candidate_source` registry accepts `clone` and `contiguous_clone` based on
the fixed parent source. Both call the original forward, keep eager output,
and record a distinct canary in the native graph. The source registration
selects audited worker code. It is never executed as Python received over RPC.

`install` and `uninstall` drain before invalidating prefix and request state. Each
rank releases its own graph and attention workspace before writing its binding.
All releases must succeed before any binding write. All writes must succeed
before concurrent native capture into the newly reserved pools. A private
two-token generation then proves one actual decode and one native replay on
each rank. The graph and candidate markers, request ID, descriptor, and binding
must match. Python execution at the target during decode invalidates the proof.
Eager prefill runs normally. `check("generate", {"prompt": ...})` checks the same
per-rank decode and replay proof for the externally admitted request. Undo
rebuilds the previous callable and its graph, including when a second
installed candidate is removed. `reset("state")`
clears request state and preserves the current graph and binding.

An unknown native outcome isolates the frontend. Box requests process-domain
cleanup through the Executor and reports whether it proved the old domain
empty. `reset("respawn")` requires verified cleanup and a new startup identity.

The CPU tests drive the private group socket and all enrolled role and rank
receipts with controlled NPU and engine surfaces. Qualification on the immutable image requires serial, independent cold starts
from the fixed parent and the identical trusted candidate. Start the cold
candidate with its instance binding set before the first native capture.
Compare the hot candidate with the cold candidate and the restored output with
the cold parent on the same workload under the same eight-device lease. Record
per-rank replay and device markers, repeated pool turnover, and fault
isolation. Force the single decode step to take the eager path on all eight
ranks as a negative control. Replay qualification must fail even when output matches.
Keep these records distinct from CPU fixture results.

### Run the HY4 graph qualification

The device entry point is `tests/box/repos/run_ascend_aclgraph.py`. Run it
inside the owned exact-image container under the exclusive eight-device
lease. Use the host-side `ascend_eager_attestation.py --sharded-model`
before starting the container. It verifies the immutable Docker image ID,
OCI digest, read-only model mount, and every pinned checkpoint file. For a
sharded snapshot, set the attestation's `model_revision` to
`model_content_identity(files)` from the attestation helper. This produces
`sha256:<digest>` from the complete filename-to-size-and-SHA256 map serialized
as ASCII JSON with sorted keys and compact separators. The in-container entry
point verifies that proof, hashes the mounted inputs, and checks the shard
index before launching the first arm.

Pass `--plan` and `--plan-sha256` for the frozen qualification JSON. Its
schema version is 1. Supply `versions` for the four installed distributions,
the explicit `engine_options`, the fixed `lease_id`, `attestation_sha256`,
and the prompt `Complete the phrase with a city: the capital of France is`.
Supply `sources` from the fixed `GroupProfile.expected_sources()` and
`candidate_sha256` for `parent`, `clone`, and `contiguous_clone` from the
original MoE source and the corresponding `candidate_source` registrations.
Choose the engine options and time budget in the qualification plan before
starting. The allowed options set batch limits, KV cache dtype and memory,
async scheduling, and the Engram CPU offload and shared-memory booleans. The
engine resolves the config and tokenizer from the attested model directory and
uses its native model code. Supply `--input-attestation`, `--owner-proof`, `--model`, both
package source roots, `--timeout`, and a fresh private `--output` directory.

The runner starts each cold variant in a new process domain and selects the
registered instance binding before the first regular MRV2 capture. Each cold
process serves one request through a read-only qualification worker. It
records the generation-one capture, the binding fingerprint, and actual replay
for all eight ranks. The forced-eager control retains the clone's resident
graph, selects eager for the same request's only decode step on every rank,
and records the equal output and the unchanged native replay check's refusal.

After verifying that each old process domain is empty, the runner starts the
regular hot Box profile. It compares both candidates and both restore steps
against their independent cold references. The evidence records the per-rank
captures, graph generations, device markers, and process cleanup for each arm.

Include a `resources` object in the frozen plan to enable the fault and
resource arms. Set `cycles` to the number of complete clone install and undo
cycles, with a minimum of two. The optional `max_restored_growth_bytes`
contains the three issue-frozen byte limits `allocated_bytes`,
`reserved_bytes`, and `device_used_bytes`. The runner compares every
restored rank against its own second parent sample. A plan without limits
records the raw measurements and reports the memory gates as `unfrozen`.
A plan without the `resources` object runs the cold, hot, and forced-eager
controls.

| Arm | Evidence |
| --- | --- |
| Missing rank | The Core records all eight native capture receipts, withholds rank 7, and records the capture receipt collector's rejection of the seven remaining receipts before the transaction deadline. |
| Candidate capture failure | Rank 7 finishes and synchronizes the actual clone capture, then raises before publishing its graph. |
| Undo capture failure | The lab first installs and proves the clone. Rank 7 finishes and synchronizes the parent capture during uninstall, then raises before publication. |
| Resource cycles | A fresh lab records both stable parent controls and each settled install and undo. Each rank reports TorchNPU allocated and reserved bytes and device free and total bytes. The transition receipt records the retired graph, empty manager, newly reserved pool, and memory at the detached boundary. |

Each fault arm requires a correlated capture trace, closed admission, rejection
of the previous request evidence, and Executor confirmation that the owned
process domain is empty. The capture faults exercise the publication boundary
after the affected rank's native capture and device synchronization return. The resource
arm verifies the single enrolled bucket and a previously unused graph and
pool on every transition. The host lease owner separately verifies container
exit and device release. Retain supervisor logs and owner records privately
and review the evidence before sharing it. Record device qualification and
the independent review in the acceptance issue.

## Owned native rotary

The [native rotary profile](NATIVE_ROTARY.md) switches enrolled Ascend C or
ACLNN entries for the fixed A5 partial rotary adaptor in a dedicated eager
rank. Native device qualification and graph ownership use their own evidence.

## Controlled scheduler configuration and encoder reinitialization

The dense MRv2 eager TP group can opt into `GroupProfile.controlled_config` with a
`ConfigProfile`. Set `runner_slots` to an independently chosen boot capacity of at
least two and `initial_active_reqs` to an integer from one through that capacity.
The launch fixes both vLLM scheduler settings and uses synchronous scheduling.
The live setting is `Scheduler.max_num_active_reqs`. The Core owns that setting.
Every worker proves its boot capacity and enrolled topology, model layout and
allocation before a change can settle. Enrollment verifies that each loaded
native method matches its compiled source definition and pinned boot file.

- `source(SCHEDULER_SETTING)` reads the effective admission cap from the actual
  scheduler with source hashes, boot capacity, cache ownership and rank proofs.
- `install(SchedulerConfigPatch(patch_id, SCHEDULER_SETTING, box.identity, old, new))`
  compares the expected activation and old cap before applying the new integer.
  Eligible values range from one through the fixed boot slots. The transaction
  settles with actual prior, target and effective values.
- `check("generate", {"prompt": ...})` returns the normal request output and
  binding witnesses together with the effective configuration observed by the
  enrolled scheduler and workers.
- `uninstall(patch_id=None)` reverses the corresponding changes and recalls the
  scheduler value that preceded them. It activates the restored configuration
  with clean, rebuildable caches.
- `reset("state")` preserves the active cap and resets the registered state.
  `reset("encoder_cache")` explicitly requests the encoder-cache scope and
  requires its enrollment. `reset("respawn")` requires owner-verified process
  cleanup before restarting with the boot value.

Set `ConfigProfile.encoder_cache_capacity` to the independently recorded
scheduler encoder-cache capacity to enroll a compatible multimodal runtime.
Configuration-only enrollment uses a text runtime. The owner freezes the engine
pair, model, TP ranks, worker slots and encoder capacity as part of the launch.

In an encoder-enrolled transaction, the private frontend closes ingress and
drains. The Core verifies the actual scheduler queues and cache references.
Every worker then verifies its device, request slots, communication groups and
encoder owner. The native `EngineCore.reset_encoder_cache` clears the scheduler
manager and dispatches native worker reset handlers to all ranks. The ensuing
apply and settlement receipts prove the cache objects and allocation remain
enrolled and all encoder output entries are gone. The normal request, prefix
cache and device synchronization guarantees still apply. An unknown connector,
live or streaming request reference, graph dependency or layout change blocks
the transaction. A partial reset, missing rank or ambiguous rollback leaves the
owned process domain isolated for cleanup.

Run `python -m pytest tests/box/repos/test_ascend_config.py` for the controlled
contract. To replay the exact scheduler and native cache methods on CPU, use the
pinned engine image and its source checkout on the import path, a local Qwen3
configuration directory, and no device mappings.

```sh
PYTHONPATH=src python tests/box/repos/run_ascend_config_cpu.py --model-config <MODEL_CONFIG_DIR>
```

The replay constructs real schedulers with a fixed input sequence and uses real
encoder managers and rank cache objects with a controlled CPU transport.
Device qualification requires independent engine launches, actual served output,
native cross-rank cleanup and an acceptance issue recording the runtime and
resource pins. See [the controlled configuration issue](https://github.com/InferMatrixLab/InferRSI/issues/875).

### Admission qualification on an owned TP2 group

The device runner in `tests/box/repos/run_ascend_config_qualification.py` opens
a private group with the admission qualification workload enabled. It checks a
single live parent, hot candidate and restored configuration, then closes the
owned domain before opening a fresh engine at the candidate cap. The six fixed
text requests travel through ordinary AsyncLLM ingress. The native keep pause
holds them in the scheduler queue until the Core proves the full cohort is
queued. The receipt records the actual first and peak RUNNING counts, admitted
request IDs, output for every request, and sampled IDs from both enrolled ranks.

Freeze the runner plan and record its SHA-256 in the acceptance issue. The plan
contains `device_name`, `versions`, `runner_slots`, `parent_cap`, `target_cap`, and
`engine_options`. Freeze token and context budgets sufficient for the whole
cohort and use distinct caps below the cohort size. Supply the immutable image
and model input attestation and the matching Docker owner proof from
`tests/box/repos/ascend_eager_attestation.py`. The first text runner uses that
helper's direct single-file weights layout.

```sh
python tests/box/repos/run_ascend_config_qualification.py \
  --plan <PLAN_JSON> --plan-sha256 <PLAN_SHA256> \
  --input-attestation <INPUT_ATTESTATION_JSON> --attestation-sha256 <INPUT_ATTESTATION_SHA256> \
  --owner-proof <OWNER_PROOF_JSON> --output <NEW_OUTPUT_DIR> \
  --model <MODEL_MOUNT> --vllm-root <VLLM_ROOT> --ascend-root <ASCEND_ROOT> \
  --lease <LEASE_ID> --timeout <SECONDS>
```

The runner writes the hot and cold receipts and domain cleanup evidence to the
output directory. The threaded CPU test covers qualification orchestration and
receipt failures. Device findings require the separately approved exclusive
TP2 run and an independent evidence review.

### Encoder cache qualification on an owned TP2 group

The image runner uses three serial, independently owned launches of the same
dense eager MRv2 profile. The first serves one pinned image through AsyncLLM,
runs `reset("encoder_cache")`, verifies empty and drained scheduler and rank
caches at apply and settlement, and serves the same image again. Each image
request must start with empty caches. The scheduler must schedule its image
feature and both ranks must run the native encoder on that feature and cache
the tensor it returns. The runner compares the feature identifier, exact token
IDs and text with the first request and an independent cold launch.

The third launch drops worker 1's actual apply receipt at the controller after
the native reset. The runner records the withheld receipt and requires the
controller to identify worker 1's missing apply receipt for that transaction
before its deadline. Box must keep the previous activation isolated without
resuming ingress or serving another request. Each launch requires its process
domain to be proven empty before another may start.

Before measurement, record the exclusive device lease, immutable image, dense
multimodal model snapshot and the plan SHA-256 in [Issue #875](https://github.com/InferMatrixLab/InferRSI/issues/875).
Freeze a single public or synthetic RGB PNG and the model's rendered text
prompt with its image marker. The model must support native MRv2 image
generation and the enrolled cache owners. The available HY4 vision snapshot
uses MoE and is outside the registered dense profile. Device qualification
remains unverified pending compatible dense weights and a frozen lease.

The plan contains `device_name`, `versions`, `runner_slots`, `active_cap`, the
independently established scheduler `encoder_capacity`, `sources` from
`GroupProfile.expected_sources()` for the encoder-enrolled profile,
`lease_id`, `attestation_sha256`, `sharded_model`, `prompt`, `image_sha256`,
`engine_options` and a per-operation `timeout` in seconds. Use the model's
context and batch-token budgets and set `limit_mm_per_prompt` to one image and
zero for each other modality the model supports. The runner accepts the existing
single-file or sharded model attestation and verifies it against the Docker
owner proof. Model, tokenizer and configuration must resolve on the attested
mount. The runner rejects local model redirection. Use `--sharded-model` when
producing the owner proof for a snapshot with indexed shards.

```sh
python tests/box/repos/run_ascend_encoder_qualification.py \
  --plan <PLAN_JSON> --plan-sha256 <PLAN_SHA256> --image <PINNED_RGB_PNG> \
  --input-attestation <INPUT_ATTESTATION_JSON> --owner-proof <OWNER_PROOF_JSON> \
  --model <MODEL_MOUNT> --vllm-root <VLLM_ROOT> --ascend-root <ASCEND_ROOT> \
  --output <NEW_OUTPUT_DIR>
```

The runner writes request, reset, isolation and cleanup evidence to the output
directory. Run `python -m pytest tests/box/repos/test_ascend_encoder_qualification.py`
for the controlled CPU coverage. Keep that result and the independent device
evidence review separately recorded.

## Managed serving frontend

The single-NPU eager runtime exposes `serve_eager_box` for the Harness managed
search service launcher. The launcher reads the private bootstrap from `INFERRSI_BOX_SERVICE`,
supplies the registered `RuntimeProfile` for the materialized parent checkout,
and passes the loaded revision and bootstrap startup deadline to the context.
The context verifies the eager worker and its process domain, then serves the
private Box route on the Executor-owned socket using the existing eager frontend
and worker extension. [Frontend bridge](serving.py)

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
one visible NPU after the six #866 receipts have been independently reviewed.
Use the same model input attestation and exclusive lease. Put the ended
receipts at `<EAGER_PROOFS>/<ARM>/evidence.json` for `hot`, `cold-parent`,
`cold-equivalent`, `cold-zeroed`, `late`, and `graph`. Prepare a tracked-clean
parent checkout at the attested Ascend source revision and two direct child
commits that differ only in the runner file. Their contents must match
`equivalent.py` and `zeroed.py` retained by the hot arm.

Freeze a Harness service-reuse settings document with a single latency scenario,
`latency_ms` measured in `ms`, and an absolute exact-output check
(`key: exact`, `threshold: 1`). Supply the approved latency gates in that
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
the stale-sample check. The run compares native outputs with the #866
references and retains the Harness assessments and owner cleanup evidence.
The round and final use their own services. A formal gain-gate failure stays
a failure, and measured outputs remain available for the functional comparison.
