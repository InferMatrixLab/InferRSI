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

## Owned native rotary

The [native rotary profile](NATIVE_ROTARY.md) switches enrolled Ascend C or
ACLNN entries for the fixed A5 partial rotary adaptor in a dedicated eager
rank. Native device qualification and graph ownership use their own evidence.
