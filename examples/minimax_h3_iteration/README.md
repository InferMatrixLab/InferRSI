# Compare iteration policies on MiniMax-H3

Use this controlled study to separate two questions. How long does it take to evaluate the same proposals? What does an independent agent actually deliver after the same search allowance?

The **cold** arm uses InferRSI's normal packaged-task launcher and a new Omni-RSI-Bench TP2 process group for each executable candidate. The **resident** arm uses a private queue, Box dispatch verification and an untimed FP32 diagnostic, rejects invalid candidates early, and can replay a successful public result for an identical snapshot. A worker measures one candidate at a time. Two host clients may enqueue snapshots. Closing the worker precedes final grading.

See the [task guide](../../docs/benchmarks/engineering-benchmarks.md#minimax-h3-on-cuda), [frozen plan](../../evidence/h3-dit-iteration-b300/plan/README.md) and [campaign evidence](../../evidence/h3-dit-iteration-b300/). Review all code before execution. This is a trusted local development harness. Source checks, worker epochs and a private directory cannot isolate malicious Python, GPU kernels or a malicious host. Do not expose the queue as a remote submission service.

## Setup

Use a disposable Linux worker, four idle NVLink B300s, an authorized native MiniMax-H3 checkpoint, the original vLLM-Omni source and the pinned Omni-RSI-Bench checkout. Keep model mounts read-only. The GPU runtime needs the dependency versions in Omni-RSI-Bench's B300 environment file. All paths below are absolute. Keep the root holding the results private.

Set `CONTROL` and `RELEASE` to two clean InferRSI checkouts. The measured study uses the revisions in the [patch record](../../evidence/h3-dit-iteration-b300/patch/README.md). For historical replay copy only the task folder and registry from the measured release to the control. Do not import the release's Harness from a shared editable installation in the control arm. Use the same native driver and dependency environment on both sides.

```bash
mkdir -p "$RUN"
chmod 700 "$RUN"
export PYTHONPATH="$VLLM_OMNI"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
unset OMNI_RSI_GPU_POOL
T=src/inferrsi/benchmark/tasks
cp -R "$RELEASE/$T/minimax-h3-dit-cuda" "$CONTROL/$T/"
cp "$RELEASE/$T/index.json" "$CONTROL/$T/index.json"
python "$OMNI/starter/runtime/inputs.py" "$MODEL_ROOT"
for tree in "$CONTROL" "$RELEASE"; do
  python evidence/h3-dit-iteration-b300/validator/check.py "$OMNI" "$tree/$T/minimax-h3-dit-cuda"
done
```

The historical source checker expects the files at the measurement revision. See the patch record for changes made after this freeze. For a new comparison, review and freeze a new plan instead of editing old evidence.

## Fixed replay and fresh search

```bash
common=(--model "$MODEL_ROOT" --omni "$OMNI" --control "$CONTROL" --release "$RELEASE" --left 0,1 --right 2,7)
python examples/minimax_h3_iteration/panel.py "${common[@]}" --out "$RUN/panel"
python examples/minimax_h3_iteration/search.py "${common[@]}" --out "$RUN/search" \
  --starter "$RUN/panel/visit-1/cold/starter/report.json"
python examples/minimax_h3_iteration/export_trace.py \
  --panel "$RUN/panel" --search "$RUN/search" --out "$RUN/export"
```

The fixed panel requires no agent credentials. The search consumes Codex quota and executes generated code after static screening. Use the approved agent login only on the controller. Each arm starts an InferRSI benchmark session, records a diagnosis, invokes session-scoped Find and Read and submits immutable files. The two prompts share the task, upstream excerpts, hardware, model and knowledge queries. The resident prompt additionally receives a Kineto summary and calibration. It starts proposal two during the first measurement, without assuming that the first proposal passed. Round three can use both results. An agent may decline a citation. Read receipts and self-declared citations are separate signals.

Each successful public sweep supplies two measured pairs at each of four lengths. The selected candidate in each arm runs on a cold worker with a new common final seed. Search and panel wall times exclude the independent final. Preserve incomplete runs before diagnosing an error. The export projects metadata from trusted native records. Inspect source, hypothesis text and the export for private information before distributing anything. Keep raw model transcripts, profiler captures and session paths private.

## Optional independent layer audit

After freezing both winners, choose an additional seed and lengths that were never provided to the agent. Run the reference and each selected file in separate clean processes, using the same environment and device pair. The following example expects a dedicated GPU allocation. Supply a new output directory each time.

```bash
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONPATH="$VLLM_OMNI:$OMNI"
audit=examples/minimax_h3_iteration/audit.py
for id in starter cold resident; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 "$audit" produce \
    --model "$MODEL_ROOT" --omni "$OMNI" --candidate "$WINNERS/$id.py" \
    --out "$RUN/audit/$id" --seed "$EXTRA_SEED" --lengths 2048 6144
done
for id in cold resident; do
  python "$audit" compare "$RUN/audit/starter" "$RUN/audit/$id"
done
```

Per-layer hashes test exact agreement for those inputs. A mismatch warrants inspection, even when a candidate meets the official end-of-stack tolerances. These observations and isolated per-layer CUDA events never modify the score. The script uses fresh process groups and a separate offline comparator. Filesystem or network isolation requires a separate execution environment.
