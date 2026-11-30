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
