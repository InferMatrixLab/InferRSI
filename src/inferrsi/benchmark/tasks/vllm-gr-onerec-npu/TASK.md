# Offline OneRec inference on one Ascend NPU

Use `vllm-gr-onerec-npu` to compare a baseline and a proposed change to the
[vLLM-GR](https://github.com/vllm-project/vllm-gr) offline inference path.
The task runs both checkouts on the same NPU through the InferRSI Harness.
Supply two checkouts for a standalone comparison or use the
[native session](#optimize-with-a-native-session) to optimize a single
baseline. Keep the source trees unchanged throughout measurement.

Both modes allow changes only to regular Python files under
`vllm_gr/platforms/npu/`. Edit existing files without changing their execute
bits or add non-executable `.py` files. Keep all other package files identical.
The evaluator rejects deletions, execute-bit changes and symlinks. Preserve the
workload, graph counters, scoring rules and output contract.

## Workload

Run OneRec-1.7B in BF16 with catalog-constrained beam search. Each request
returns 128 distinct semantic IDs (SIDs). Each SID has three tokens between
the opening and closing markers. The evaluator compares all five token IDs.
The beam and candidate widths stay at 128 throughout. Prefix caching and
chunked Prefill are disabled. The workload covers all six combinations of
batch size 1, 4 or 8 and input length 128 or 1024 tokens per request, including
the opening SID marker. Each input has 127 or 1023 raw IDs. vLLM-GR
appends `<|sid_begin|>`, so a batch of eight 1024-token requests uses an
8192-token Prefill bucket. Each observation stores the ordered input
fingerprint and the raw and effective lengths of every request.

## Prepare the environment and inputs

Use a compatible vLLM-GR Ascend runtime with CANN, PyTorch, torch-npu, vLLM,
the native GR plugins and the required xLLM operators. Follow the
[Ascend setup guide](https://github.com/vllm-project/vllm-gr/blob/main/docs/getting_started/installation/npu.md)
for the revisions under test. Install InferRSI into the same environment and
reserve one idle NPU. Only run trusted checkouts. Both execute code on the host.

Record the following in the campaign plan before collecting results.

- Pin the InferRSI and vLLM-GR revisions, candidate diff, Python dependencies,
  CANN and xLLM builds. Record the Ascend device type and allocation. This
  task uses the native vLLM-GR Ascend backend. Note whether vLLM-Ascend is
  installed. Each trial records its distribution version or `absent` in
  `env.versions["vllm-ascend"]`. A missing field or a change between trials
  makes the comparison inconclusive.
- Pin the [OneRec-1.7B model and tokenizer](https://huggingface.co/OpenOneRec/OneRec-1.7B)
  and the [OpenOneRec-RecIF video data](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF)
  at their exact revisions. Both cards list Apache-2.0. Review the licenses
  at those revisions and follow the dataset's access conditions.
- Retain the source manifests and asset digests outside the repository.
  The task hashes the model files, tokenizer, ordered prompts, catalog,
  table and deployment settings. It cannot infer a license or a provider
  revision from a local file.

Use absolute paths throughout. Set `BASELINE` and `CANDIDATE` to the two
vLLM-GR checkouts, `ASSETS` to a separate directory and `OUTPUT` to a new
path outside both checkouts. Set `MODEL` to a local snapshot containing
`config.json`, `tokenizer.json`, tokenizer support files and safetensors
weights. Use the same assets and assigned NPU (`DEVICE`) for both arms.

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr_ascend,vllm_gr
export VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p "$ASSETS"
```

Run the engine in process so the worker can verify the loaded Python modules.
If your container already exposes a single device, use its device mapping.
Do not apply a second visibility filter with the host device number.

Make sure the engine imports come from the intended checkout. An editable
install can supply its own generated `vllm_gr._version` when the selected
checkout lacks this file. Prepare both trees with identical build metadata
from the same base revision or use a clean runtime without the other editable
install. Check both source trees before running.

```bash
for tree in "$BASELINE" "$CANDIDATE"; do
  (
    cd "$tree"
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -B - <<'PY'
import sys
from pathlib import Path
import vllm_gr

root = Path.cwd() / "vllm_gr"
for name in ("vllm_gr", "vllm_gr._version"):
    origin = getattr(sys.modules.get(name), "__file__", None)
    if origin and not Path(origin).resolve().is_relative_to(root):
        raise SystemExit(f"Unexpected source for {name}: {origin}")
print(vllm_gr.__file__, vllm_gr.__version__)
PY
  )
done
```

### Prepare the video catalog

If you already have a full video triples JSON, set `CATALOG` to its absolute
path, record its source and conversion procedure, and skip the next block.
Each entry in `triples` has the three token strings `a`, `b` and `c`.
The catalog must support 128 distinct valid results for every request.

To rebuild the catalog, accept the
[OpenOneRec-RecIF dataset terms](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF),
authenticate with `hf auth login` and install the baseline's data preparation
dependencies including pandas and PyArrow. Use its pinned video dataset and
conversion tools. Keep `$ASSETS/data/.onerec-manifest.json` with the
downloaded files for verification.

```bash
CATALOG="$ASSETS/video-triples.json"
(
  cd "$BASELINE"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python tools/AB_Tests/download_onerec_dataset.py \
    --tasks video --data-dir "$ASSETS/data"
  python tools/AB_Tests/download_onerec_dataset.py \
    --tasks video --data-dir "$ASSETS/data" --verify-only
  python benchmarks/open_one_rec/tools/create_task_catalog.py \
    -t video -d "$ASSETS/data" -o "$ASSETS/video-sids.json"
  python tools/constraints/build_constraint_triples.py \
    --catalog "$ASSETS/video-sids.json" --output "$CATALOG" \
    --begin '<|sid_begin|>' --end '<|sid_end|>'
)
```

### Build the constraint table and prompt rows once

Use the baseline's preparation command to write `setup.json` and
`constraint_table.safetensors`. The task reads the `gr` object in `setup.json`,
checks the artifact digest and applies its own fixed graph shapes.
The prompt file contains a `prompts` array of nonempty token ID arrays. The
following example creates eight rows locally with the same tokenizer.

```bash
(
  cd "$BASELINE"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  prompt=tests/resources/single_one_rec_prompt.txt
  python benchmarks/beam_search/measure_latency.py prepare \
    --model "$MODEL" --triples "$CATALOG" --prompt "$prompt" \
    --beam-width 128 --generated-steps 3 --batch-sizes 1 4 8 \
    --output-dir "$ASSETS"
  python - "$MODEL" "$prompt" "$ASSETS/prompts.json" <<'PY'
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

model, source, target = sys.argv[1:]
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
prompt = Path(source).read_text(encoding="utf-8").strip()
rows = [
    tokenizer.encode(f"{prompt}\nRequest {i}", add_special_tokens=False)
    for i in range(8)
]
Path(target).write_text(json.dumps({"prompts": rows}), encoding="utf-8")
PY
)
```

The worker repeats or truncates each row to leave one slot for the SID marker
and varies token IDs by request and iteration. Each arm receives the same
deterministic inputs. These synthetic requests check equivalence to the
baseline. They do not measure recommendation quality against labeled data.

## Run the evaluation

Use a separate output directory for each of these steps.

1. **Calibrate.** Run the command below with both checkout arguments pointing
   at `BASELINE` (A/A). Repeat the paired protocol on the same device with
   the planned warmup, sample count and pair order. Verify exact outputs and
   clean graph replays first. Use `pair_reductions_pct` to measure timing
   variation. The required threshold argument at this step is provisional.
   An A/A result cannot establish an optimization, even if timing varies.
2. **Compare.** Freeze a threshold above the observed noise before trying
   patches. Point `CANDIDATE` at the modified checkout. Keep the assets,
   environment, shapes, order and measurement budget fixed.
3. **Retest.** Run the selected patch independently in fresh processes
   against the same baseline. Require the same gates in the retest.

Set the following values for each evaluation. The threshold has no default.

| Variable | Required value |
| --- | --- |
| `WARMUP` | Positive number of warmup batches per shape in each trial |
| `SAMPLES` | Positive number of measured batches per shape in each trial |
| `PAIRS` | At least two pairs so each arm runs first at least once |
| `TIMEOUT_SECONDS` | Positive time budget for all trials combined, including preparation and model loading |
| `MIN_IMPROVEMENT_PCT` | Required latency reduction in percent, at least zero and less than 100 |

Identical package fingerprints identify an A/A control. After successful
quality and replay checks, both `evaluate` and `assess` report `control: true`
and `FAIL` (exit 1) for a control, even when timing beats the threshold.
Use its `pair_reductions_pct` for calibration. Investigate any other failure
before proceeding. The example captures the exit code under `set -e`.

```bash
status=0
inferrsi benchmarks run vllm-gr-onerec-npu evaluate \
  --baseline "$BASELINE" --candidate "$CANDIDATE" --model "$MODEL" \
  --prompts "$ASSETS/prompts.json" --catalog "$CATALOG" \
  --gr-config "$ASSETS/setup.json" \
  --constraint-table "$ASSETS/constraint_table.safetensors" \
  --warmup "$WARMUP" --samples "$SAMPLES" --pairs "$PAIRS" \
  --timeout-seconds "$TIMEOUT_SECONDS" \
  --min-improvement-pct "$MIN_IMPROVEMENT_PCT" --output-dir "$OUTPUT" || status=$?
printf 'Evaluation exit code: %s\n' "$status"
```

Pairs alternate baseline then candidate (AB) and candidate then baseline
(BA). Each pair runs two fresh processes, one per arm. Each process runs all
six shapes. For example, eight warmups and 32 measurements per shape over
two pairs give each arm 384 timed batches and 1,664 timed requests. The
`per_arm` summary counts one arm across all pairs. In this example each
arm has 384 Prefill and 768 Decode replays. Exclude warmups from latency
and replay counts. Keep the elapsed time and allocated
device-seconds for every trial, including startup. Budget separately for
calibration, search and the independent retest.

Timing starts after device synchronization and includes the offline beam
search call, materialization of IDs, scores and decoded text, and the final
device synchronization. Model loading, prompt preparation, warmup, graph
counter reads and validation are outside the timed interval. Inspect the
per-shape data as well as the combined metric. These timings describe
offline batch calls only. A claim about service latency or throughput
requires a separate serving evaluation.

## Check evidence and interpret the verdict

The evaluator fingerprints each checkout's entire `vllm_gr/` package, excluding
`__pycache__` directories. The fingerprint covers relative paths, file
contents and execute bits. Before the first trial, the evaluator prints
`plan_sha256=...` to standard error. Save that plan digest separately as
`PLAN_SHA256`. Keep `plan.json`, the `trials/` evidence and the completed
run's `result.json` together. Each trial contains `execution.json`,
`result.json` and `observations.json.gz`.
The latter stores the ordered outputs, text fingerprints, graph snapshots
and timings. Protect the raw output directory and review logs for local
paths before sharing any artifacts.

The plan fingerprints the six task files and the shared `artifacts.py`,
`metrics.py` and `summary.py` helpers. In a session the worker and grader
use the copies in the frozen directory. For standalone reassessment the
installed copies must match those fingerprints.

Reassess with the same task version and the original digest. This command
checks trial identities, inputs, outputs and replay counters, and recomputes
latencies on CPU. It needs neither the NPU nor the original weights.

```bash
status=0
inferrsi benchmarks run vllm-gr-onerec-npu assess \
  --output-dir "$OUTPUT" --plan-sha256 "$PLAN_SHA256" || status=$?
printf 'Assessment exit code: %s\n' "$status"
```

For each shape, both warmup and measured requests must match the baseline
exactly in request order, all 128 ranked catalog SIDs, decoded text and
cumulative scores. Compare returned Python floats with no tolerance and
keep the baseline order for ties. The text digest includes all beams in order.

Each fresh process reads `get_gr_beam_graph_runtime_stats` after warmup
for each shape (`before`) and after every timed batch (`graph_after`).
The grader subtracts consecutive snapshots. Each interval requires one
TND Prefill replay, two full xLLM Decode replays, the matching capture
shapes and KV bound, and zero new misses or fallbacks. Warmup and extra
replays in other batches cannot make up a shortfall. The shape's `after`
must match the last snapshot. Recollect both arms if old evidence contains
only per-shape totals.

For each arm of each pair, sum the six per-shape median batch latencies in
milliseconds. With baseline sum `A` and candidate sum `B`, the percentage
improvement is `100 * (A - B) / A`. Every pair must **strictly exceed** the
specified threshold. This deterministic rule makes no statistical confidence
claim. Inspect `quality_passed` and `graph_passed` separately.

- A confirmed output difference, graph miss, fallback or missing required
  replay in a candidate batch produces `FAIL` with no speed score. A candidate
  that passes both checks but misses the latency threshold also fails.
- Missing, malformed or inconsistent evidence, counter resets, incomplete
  pairs or unstable baseline repeats produce `INCONCLUSIVE`. Check every
  trial before attributing a failure to the candidate.
- Extra replays alone leave the result inconclusive. If the graph layout
  intentionally changed, freeze a revised plan and rerun both arms.

For a failed launch, inspect the affected trial's `execution.json`,
`stdout.log` and `stderr.log`. Retry in a new output directory after fixing
the cause.

Preserve both checkouts or their commits and local diffs. The task checks
package digests and input files, but does not bundle source trees,
CANN binaries, weights or the catalog. An offline reassessment checks
the recorded evidence for consistency. It cannot authenticate untrusted code
or replace an independent rerun.

| Verdict | Exit | Meaning |
| --- | --- | --- |
| PASS | 0 | A changed candidate passes all checks and exceeds the threshold in every pair. |
| FAIL | 1 | A control completed or the candidate failed a correctness, replay or latency check. |
| INCONCLUSIVE | 2 | A technical failure or incomplete evidence prevents a valid comparison. |

The package license covers the benchmark code. Model weights, datasets and
external checkouts remain subject to their respective terms.

## Optimize with a native session

Run this on the machine that owns the NPU. Install InferRSI there, keep the
same runtime for the whole session, and use the input files prepared above.
Only run reviewed candidates from a trusted Agent. Patch checks restrict
the location and form of changes. They do not sandbox code.

Set the round count (`ROUNDS`), total budget in minutes (`MINUTES`) and
per-evaluation limit (`EVAL_SECONDS`) before starting. Each round and the
independent final start two fresh processes per pair. Allow time for model
loading and compilation. Set `EVAL_SECONDS` above `TIMEOUT_SECONDS` and
reserve at least one full evaluation for the final. Set `SESSION` to a new
absolute output path, `BOTTLENECK` to a measured bottleneck and `EVIDENCE`
to a UTF-8 file summarizing the measurements. The commands assume Bash and
an allocated device.

```bash
ir=(python -B -m inferrsi)
args=$(python -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
  --baseline "$BASELINE" --model "$MODEL" --prompts "$ASSETS/prompts.json" \
  --catalog "$CATALOG" --gr-config "$ASSETS/setup.json" \
  --constraint-table "$ASSETS/constraint_table.safetensors" \
  --warmup "$WARMUP" --samples "$SAMPLES" --pairs "$PAIRS" \
  --timeout-seconds "$TIMEOUT_SECONDS" \
  --min-improvement-pct "$MIN_IMPROVEMENT_PCT")
"${ir[@]}" session start benchmark vllm-gr-onerec-npu \
  --session "$SESSION" --rounds "$ROUNDS" --max-minutes "$MINUTES" \
  --evaluation-timeout-seconds "$EVAL_SECONDS" \
  --condition current-agent-with-rsi --evaluation-args "$args"
cat "$SESSION/frozen/TASK.md"
"${ir[@]}" session diagnose --session "$SESSION" \
  --bottleneck "$BOTTLENECK" --evidence "$EVIDENCE"
```

Use measurements from the same workload to choose a change. Edit a
separate writable copy of the baseline and review the diff each round.
When using managed knowledge, run `inferrsi find` with `--session`, then
the selected read command. Pass each used delivery as a
`--knowledge-ref` to the round. The controller never launches a second Agent.

Use a clean Git checkout for `EDITABLE` with the same original package as
the baseline. Follow the NPU file restrictions above. Do not change the
baseline, device runtime, GPU code, online serving path or task files.
Store each cumulative diff against the original revision as one Python
string literal. Use `git add -N` for new files in the scratch copy. Set
`HYPOTHESIS`, `STRATEGY`, `ALTERNATIVE` and `REASON` to describe the
change, the strategy, an alternative and the reason for selecting it.

```bash
git -C "$EDITABLE" diff --no-renames HEAD -- vllm_gr/platforms/npu/ \
  > "$SESSION/work/change.diff"
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' \
  < "$SESSION/work/change.diff" > "$SESSION/work/candidate.py"
"${ir[@]}" session round --session "$SESSION" \
  --candidate "$SESSION/work/candidate.py" --hypothesis "$HYPOTHESIS" \
  --strategy "$STRATEGY" --alternative "$ALTERNATIVE" \
  --selection-reason "$REASON"
```

Inspect the retained plan, process logs and per-shape observations in each
round's `measurement/`. The Harness independently rebuilds the candidate
and rechecks all raw inputs and outputs. It binds the frozen source, the
candidate file and the decoded patch to the retained measurement plan.
Invalid patches fail the round. Incomplete runs and inconsistent evidence
block selection. A candidate that misses the threshold can finish
measurement successfully while remaining ineligible. Only a changed
candidate with exact outputs, valid graph replay and **every** pair above
the latency threshold can replace the incumbent. When the round budget
is exhausted, run

```bash
"${ir[@]}" session final --session "$SESSION"
```

The final remeasures the selected candidate in new processes with the same
frozen workload. Require the final verdict as well as the round decision
before recommending an optimization. If no candidate qualified, the original
`baseline.py` selects an A/A control. Its optimization score stays at 1.0
even if the two measurements differ. Check `summary.json`, the retained
rounds, `final/` and the generated delivery before reporting an outcome.
