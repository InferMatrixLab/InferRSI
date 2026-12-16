# Engineering benchmark tasks

The library contains executable optimization workloads. Each package
defines its inputs, measurement and validation protocol, and license.
All packages live directly under
`src/inferrsi/benchmark/tasks/`.

For a complete optimization benchmark driven by the current Agent, use the
[iterative session workflow](optimization-benchmarks.md) with
`minimax-h3-dit-cuda`, `moe-forward-npu`, `qwen21-denoise-npu` or
`vllm-omni-qwen-image-npu`. It binds knowledge delivery, candidate
snapshots, round feedback, selection, independent final evaluation and cumulative
usage exports.
The entries in the table below are the individual task measurement operations.
Tasks from public suites such as Φ-Bench are not packaged here; run them with
the [public benchmark adapter](public-benchmarks.md).

| Package | Optimization target | Execution entry |
| --- | --- | --- |
| `minimax-h3-dit-cuda` | MiniMax-H3 FL2VA dense 50-block forward on two B300s | `inferrsi benchmarks run minimax-h3-dit-cuda` |
| `omni-http-e2e` | Frozen upstream vLLM-Omni HTTP workloads against a project snapshot | `inferrsi benchmarks run omni-http-e2e` |
| `moe-forward-npu` | Complete expert-parallel forward with routing, shared expert and communication on two NPUs | `inferrsi benchmarks run moe-forward-npu` |
| `qwen21-denoise-npu` | Prefill and all denoising steps of a scaled Qwen-Image 2.1 DiT on one NPU | `inferrsi benchmarks run qwen21-denoise-npu` |
| `qwen3-tts-npu` | Real 1.7B CustomVoice text-to-audio generation and service scheduling on one NPU | `inferrsi benchmarks run qwen3-tts-npu` |
| `qwen4-35b-ttft-npu` | Real Qwen4-35B-A3B W4A8 128K cold-prefill TTFT serving optimization on vLLM-Ascend (TP2 on A2) | `inferrsi benchmarks run qwen4-35b-ttft-npu` |
| `vllm-omni-qwen-image-npu` | Full Qwen-Image 2.1 Turbo HTTP generation and independent image accuracy on one A2 | `inferrsi benchmarks run vllm-omni-qwen-image-npu` |

## Discover the tasks

Discovery reads packaged resources and works without device libraries.

```bash
inferrsi benchmarks list
inferrsi benchmarks list --iterative
inferrsi benchmarks show minimax-h3-dit-cuda
inferrsi benchmarks show omni-http-e2e
inferrsi benchmarks show moe-forward-npu
inferrsi benchmarks show qwen21-denoise-npu
inferrsi benchmarks show qwen3-tts-npu
inferrsi benchmarks show qwen4-35b-ttft-npu
inferrsi benchmarks show vllm-omni-qwen-image-npu
```

The library's `index.json` registers the packages. Common Python reads this
registry without embedding case names. The `--iterative` filter lists tasks
whose package root contains an `optimization.py` file. It checks only for the
file, so listing works without importing task code or probing a device.
`show` returns the task manifest and
the package's files without interpreting workload-specific fields.
`run <package> ...` executes that package's `benchmark.py` with the remaining
arguments unchanged. Each package owns its entry, measurement and assessment
code. Review the implementation and prepare the required runtime and
caller-managed accelerator allocation before execution.

## Run a candidate

Task-specific Python stays beside its definition and reference implementation.
The generic launcher resolves the installed package and forwards the caller's
arguments. Examples below display the task's own supported arguments.

```bash
inferrsi benchmarks run minimax-h3-dit-cuda --help
inferrsi benchmarks run omni-http-e2e --help
inferrsi benchmarks run moe-forward-npu --help
inferrsi benchmarks run qwen21-denoise-npu --help
inferrsi benchmarks run qwen3-tts-npu --help
inferrsi benchmarks run qwen4-35b-ttft-npu --help
inferrsi benchmarks run vllm-omni-qwen-image-npu --help
```

MoE owns `benchmark.py` (which holds its torchrun cleanup helper) and `grader.py`. The
application adapter injects the generic Harness executor into its entry. Python callers
provide the `execute_trial` argument explicitly. TTS owns one `benchmark.py` with its
CLI and evaluation, alongside its inference and service implementation. The image
and TTS entries also run directly by file path.

## MiniMax-H3 on CUDA

This registered [H3 task](../../src/inferrsi/benchmark/tasks/minimax-h3-dit-cuda/TASK.md)
uses a separate, pinned Omni-RSI-Bench checkout for the input generator, timer,
native weight loader, scorer and cold verifier. InferRSI supplies the task entry,
session lifecycle, retained snapshots and resident search worker. No model
weights or competition results are bundled. Use an isolated worker and reviewed
candidate files only. A private queue and static checks cannot sandbox Python.

Prepare the original B300 runtime and verify the weights using the
[Omni-RSI-Bench quickstart](https://github.com/InferMatrixLab/omni-rsi-bench/blob/2b684874bf3dc792f49e792217a2b5832aebad08/docs/quickstart.md).
Install InferRSI in that same environment. Keep the pinned vLLM-Omni source on
`PYTHONPATH`. Set `OMNI` to the absolute Omni-RSI-Bench checkout path,
`MODEL_ROOT` to the MiniMax-H3 root and `RUN` to a new absolute directory.
The examples use two idle physical GPU indices. For one cold trial:

```bash
mkdir -p "$RUN"
inferrsi benchmarks run minimax-h3-dit-cuda --mode cold \
  --omni "$OMNI" --model "$MODEL_ROOT" --gpus 0,1 \
  --candidate "$OMNI/starter/runtime/blocks.py" --out "$RUN/check"
```

For resident search, first start a worker in a separate terminal with the same
environment. Use a new queue directory under a private parent. Wait for
`$RUN/queue/ready.json` and keep the startup report for diagnosis.

```bash
inferrsi benchmarks run minimax-h3-dit-cuda --serve --profile \
  --omni "$OMNI" --model "$MODEL_ROOT" --gpus 0,1 \
  --queue "$RUN/queue" --out "$RUN/server"
```

Run the session commands below. Adapt the example budgets to your workload.
An unassisted cold session can omit the worker, use `--mode cold` and omit
`--queue`. Keep knowledge and proposal settings equal when isolating worker cost.

```bash
inferrsi session start benchmark minimax-h3-dit-cuda \
  --session "$RUN/session" --rounds 1 --max-minutes 30 \
  --evaluation-timeout-seconds 300 --condition h3-resident \
  --evaluation-args "--omni '$OMNI' --model '$MODEL_ROOT' --gpus 0,1 --mode resident --queue '$RUN/queue'"
# Use the startup profile and measurements to prepare a short diagnosis.
inferrsi session diagnose --session "$RUN/session" \
  --bottleneck '<measured bottleneck>' --evidence "$RUN/diagnosis.txt"
# Edit and review the session's working candidate before submission.
inferrsi session round --session "$RUN/session" \
  --candidate "$RUN/session/work/candidate.py" --hypothesis '<proposed change>'
inferrsi benchmarks run minimax-h3-dit-cuda --stop --queue "$RUN/queue"
# Wait for the worker to exit and release both GPUs.
inferrsi session final --session "$RUN/session"
```

Each successful assessment binds the candidate bytes and execution trace to
the complete paired timings. The final uses the retained winner and forces a
cold process with a fresh offset. To compare two sessions on matching held-out
inputs, include `--final-seed-file <absolute-path>` in both sets of evaluation
arguments. Keep that file outside the sessions and absent throughout search.
After both selections freeze, have the supervisor write a common random decimal
offset using `python -c 'import secrets; print(100000 + secrets.randbelow(2**30))'`.
Keep the file unchanged through both finals. The launch receipt records the offset.
Never publish a development measurement as a leaderboard score.

[Paired replay driver](../../examples/minimax_h3_iteration/) ·
[Measured B300 trace](../../evidence/h3-dit-iteration-b300/) ·
[Offline replay](../../evidence/h3-dit-iteration-b300/validator/replay.py)

## Directory ownership

[Benchmark](../../src/inferrsi/benchmark/README.md) owns task registration,
workloads and quality checks. [Apps](../guides/apps.md) resolves
and launches the selected entry with its original arguments and exit status.
[Harness](../../src/inferrsi/harness/README.md) freezes iterative task protocol
inputs and supplies the executor to entries that use it.

- [MoE forward](moe-forward-benchmark.md) runs a reviewed candidate through the
  existing external executor. The worker performs two-rank validation and
  interleaved baseline/candidate measurement, then the parent verifies samples,
  source identity and cleanup.
- [Qwen-Image denoising](qwen21-denoise-benchmark.md) can be copied out of the
  package and run directly. It checks every latent step against an independent
  FP32 reference and measures complete requests with paired samples. Its model
  uses scaled dimensions, random weights and supplied text embeddings.
- [Qwen3-TTS](tts-benchmark.md) provides `prepare / serve / collect / assess`.
  It retains real model weights, text and voice inputs, PCM audio and request
  timing. Independent ASR and speaker scores supply the quality evidence.
- [Qwen4-35B-A3B 128K TTFT](qwen4-35b-ttft-benchmark.md) provides
  `prepare / serve / collect / assess` targeting direct edits to a
  `vllm-ascend` source directory. It calibrates deterministic 128K prompts with
  unique leading prefix nonces, measures C1 cold-prefill SSE TTFT and gated
  decode TPOT, enforces mandatory prefix-cache accounting and service-identity
  parity, and verifies early/middle/late Needle recall.

## Use the result in RSI

```text
Freeze task and evaluation rules → Agent changes candidate
→ Run the task entry → Retain actual source, samples and costs
→ Assess the result → Caller advances the next round → Independent final
```

The caller selects Agent/model/knowledge settings, iteration count and search
policy. The task owns input semantics, measurement and correctness requirements.
The application supplies Harness execution and retained records to the task.
Profiling is available as a separate diagnostic when useful.

`session start benchmark` supplies the executable current-Agent handoff for the
iterative tasks. It enforces the declared number of rounds and an independent
final. It retains negative attempts and lets the caller collect a completed
attempt after an interrupted coordinator. Automatic launch of a separate Agent
remains a future application adapter.

Benchmark owns task preparation, worker measurement protocols and assessment.
The task packages ship as resources under `benchmark/tasks`, and
`benchmark/registry.py` handles discovery. Apps dispatches the selected task from
`apps/cli/` to `apps/workflows/benchmark_operations.py`, which launches it through
Harness. Each task documents the device and quality qualification for its entry
point.

## Qwen-Image 2.1 Turbo HTTP

The built-in task measures changes to `vllm_omni/` on a single Ascend 910B1.
The [Apache-2.0 engine and CI](https://github.com/Bounty-hunter/vllm-omni/tree/7b509700456d6e58bd5bebd61dd150de287458ba/tests/e2e/accuracy/qwen_image_21)
are pinned to the task owner's fork, tree `54e3cd4d4ae754a9fdce8112924c8b3ba2d1b6b8`.
Keep that commit available in a local clone or mirror. The
[task manifest](../../src/inferrsi/benchmark/tasks/vllm-omni-qwen-image-npu/task.json)
pins the [checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b)
and SHA-256 digests for all 14 required assets. Each measurement verifies them before
loading the model. Use a 64 GiB card. The model alone uses about 30.2 GiB.

### Prepare the ARM64 Docker host

Use a trusted host with the Ascend driver, Docker, canhazgpu and its host socket,
Python 3.12 and Git. Run from an InferRSI checkout. Stage the
build inputs on a connected machine if the device host is offline.

```bash
work=$(mktemp -d)
mkdir -p "$work/build/wheels"
cp tests/e2e/qwen_http/{Dockerfile,SHA256SUMS} "$work/build/"
curl -fL https://codeload.github.com/vllm-project/vllm/tar.gz/db9527a46873454610df6dbedf79a36d6bf1a7f6 \
    -o "$work/build/vllm.tar.gz"
python -m pip download --no-deps --only-binary=:all: --python-version 312 \
    --implementation cp --abi cp312 --platform manylinux_2_34_aarch64 \
    -d "$work/build/wheels" vllm-ascend==0.31.0rc1 torchmetrics==1.8.2 \
    lightning-utilities==0.15.2 pytest-asyncio==1.3.0
(cd "$work/build" && sha256sum -c SHA256SUMS)
docker build --network=none -t inferrsi-qwen-http:local "$work/build"
```

The [Dockerfile](../../tests/e2e/qwen_http/Dockerfile) pins the official
`quay.io/ascend/vllm-omni:v0.34.0` image by digest. Its CANN 9.3.0,
torch 2.10 and Diffusers 0.42.0 support the pinned reference. The branch needs
vLLM 0.31.0 and vLLM-Ascend 0.31.0rc1 with a keyword-only dataclass field.
Those dependencies live under `/opt/qwen`. Installed vLLM-Omni version metadata
can still say 0.34.0. The CI records the actual import path and Git revision.

### Run one optimization session

Prepare the pinned engine on the host. For offline use, supply a standalone
clone with the same commit. Keep the output directory outside both repositories.

```bash
git clone --single-branch --branch baseline/qwen-image-2.1-turbo-basic-1024 \
    https://github.com/Bounty-hunter/vllm-omni.git "$work/engine"
git -C "$work/engine" switch --detach 7b509700456d6e58bd5bebd61dd150de287458ba
export QWEN_REPO="$work/engine" QWEN_RUNTIME="$PWD/src"
export QWEN_IMAGE=inferrsi-qwen-http:local
export QWEN_MODEL=/dataset/models/Qwen-Image-2.1-Turbo
runner=tools/experiments/qwen_http_container.sh
bash "$runner" "$work/base"
bash "$runner" "$work/run" --shell "$work/base/result"
```

The [container runner](../../tools/experiments/qwen_http_container.sh) creates
a disposable offline environment. It mounts the model, engine and InferRSI
sources read-only. The first command measures a clean baseline and copies its
CI output to the host. The second opens a shell with that baseline mounted
read-only. On A2 installations that require driver capabilities, set
`QWEN_PRIVILEGED=1` before both calls. This grants container root broad host
device access. Use only trusted images, code and patches.

In the container shell, start a regular [optimization session](optimization-benchmarks.md).
The example requests four candidate rounds. Knowledge is enabled by default.
The scheduler prefix reserves one card for each evaluation, including the
independent final. Its 60-minute queue limit and 20-minute run limit fit within
the per-evaluation timeout. The total budget allows for five allocations.

```bash
ir=(python -B -m inferrsi)
session=/work/result/session
"${ir[@]}" session start benchmark vllm-omni-qwen-image-npu \
    --rounds 4 --session "$session" --condition current-agent-with-rsi \
    --max-minutes 480 --evaluation-timeout-seconds 4950 \
    --evaluation-prefix "$QWEN_EVAL_PREFIX" \
    --evaluation-args '--repo /opt/source --model /weights --reference /input/baseline'
cat "$session/frozen/TASK.md"
git clone --quiet --no-local /opt/source /work/engine
git -C /work/engine switch --detach 7b509700456d6e58bd5bebd61dd150de287458ba
```

The current Agent drives the session. Inspect the baseline under
`/input/baseline`, including `performance/server.log` and
`performance/summary.json`. Follow the [diagnosis and knowledge workflow](optimization-benchmarks.md#diagnose-the-bottleneck-and-propose-a-change).
Use the measured evidence to choose the next change. Keep any diagnostic
measurements separate from the scored requests.

Edit the writable clone under `/work/engine`. Package each cumulative change
against the pinned revision. Run these commands from `/work/result`, using
the hypothesis, approach, alternative and selection reason for this round.

```bash
git -C /work/engine add -A -- vllm_omni
git -C /work/engine diff --cached --no-renames HEAD -- vllm_omni > engine.patch
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' < engine.patch \
    > "$session/work/candidate.py"
"${ir[@]}" session round --session "$session" --candidate "$session/work/candidate.py" \
    --hypothesis "$hypothesis" --strategy "$strategy" \
    --alternative "$alternative" --selection-reason "$reason"
```

When a retrieved item informed the change, include its `--knowledge-ref`
receipt. Inspect the returned observation and best candidate before editing
again. After the requested rounds, independently retest the selected change.

```bash
"${ir[@]}" session final --session "$session"
exit
```

Exiting the shell exports `/work/result` to `$work/run/result` before removing
the container. Inspect `session/summary.json` and the retained round evidence
there. An incomplete copy leaves the container and its ID for recovery.
The runner also accepts `OUTPUT CANDIDATE.py BASELINE_CI` to measure one
existing patch in a fresh container.

### Measurement protocol

The pinned CI runs two warmups and six serial 1024×1024 BF16 requests with
eight native sampling steps. The client timer includes request construction,
queueing, inference, PNG encoding, transport and full JSON parsing. It excludes
startup, warmup, client image decoding and disk writes. A fresh server handles
the independent seed-42 image. Its prompt differs even from timed seed 42.
The quality gate covers that single case. The six timed PNGs receive format,
count and size checks. After shutdown a separate Diffusers
`QwenImage21Pipeline` process runs the same weights, sigmas and CPU seed on the
same card. Compare the decoded RGBA image using SSIM ≥ 0.99 and PSNR ≥ 40 dB.
A valid speedup below the 50% median latency reduction goal remains measurable.

## Candidate iteration tools

The [Harness modules](../../src/inferrsi/harness/README.md#accelerating-candidate-iteration)
support reusable A/B development screens. A packaged task opts in with
`public_ab: true`, a file baseline and the ordinary iterative evaluation protocol.
The CLI freezes the task, invokes its existing executor and assessor and records
each attempt. A screen has no authority to publish a leaderboard result.

Start a resident H3 server using the setup above. One process group owns two
idle GPUs, with no other writers in the private run directory. Add independent
block timing and kernel diagnostics outside full-model CUDA event intervals.

```bash
inferrsi benchmarks run minimax-h3-dit-cuda --serve --profile \
  --block-layer 7 --block-size 1024 --omni "$OMNI" --model "$MODEL_ROOT" \
  --gpus 0,1 --queue "$RUN/queue" --out "$RUN/server"
```

After readiness, use a second terminal. A block-only diagnostic replays the
selected zero-based layer on its actual input from the starter prefix. It
reports reference and candidate medians and per-rank samples. It bypasses both
full sweeps and result reuse and never returns a score.

```bash
inferrsi benchmarks run minimax-h3-dit-cuda --mode resident --block-only \
  --candidate "$OMNI/evidence/pilot/astra/blocks.py" --omni "$OMNI" \
  --model "$MODEL_ROOT" --gpus 0,1 --queue "$RUN/queue" --out "$RUN/block"
inferrsi benchmarks ab minimax-h3-dit-cuda \
  --candidate "A=$OMNI/evidence/pilot/astra/blocks.py" \
  --candidate "B=$OMNI/evidence/pilot/inferrsi/blocks.py" \
  --reverse --out "$RUN/ab" \
  --evaluation-args "--mode resident --queue '$RUN/queue' --omni '$OMNI' --model '$MODEL_ROOT' --gpus 0,1"
```

`--reverse` visits A, B, B, A. It forces fresh measurements. A one-way
panel permits reuse unless `--fresh` is set. Each repeat must retain the
complete earlier proof with the same epoch, protocol, digest, dispatch,
sweeps, rollback and report. Rejections cannot seed reuse. The queue bounds
admitted work. `summary.json` lists all attempts and the per-attempt folders
hold the measurement and assessment. The diagnostic under `block_gate`
includes anonymous per-symbol kernel times and differences against the
preloaded starter. A calibrated roofline is an estimate. Supply link traffic
and bandwidth to the Analyzer when modeling communication. The current H3
adapter supplies per-rank FLOPs and weight bytes.

For an ablation, derive two editable copies, make independent changes, then
combine. Reuse the same base for both operations. The merge is textual and
rejects ambiguous or overlapping edits. A raw edit outside a recorded variant
directory has only the caller's declaration of its base.

```bash
base="$OMNI/starter/runtime/blocks.py"
inferrsi benchmarks variants --base "$base" --new alpha --new beta --out "$RUN/work"
# Make separate source edits in work/alpha.py and work/beta.py before continuing.
inferrsi benchmarks variants --base "$base" --edit "alpha=$RUN/work/alpha.py" \
  --edit "beta=$RUN/work/beta.py" --leave-one-out --out "$RUN/combined"
inferrsi benchmarks ab minimax-h3-dit-cuda --out "$RUN/ablation" --fresh \
  --candidate "all=$RUN/combined/all.py" --candidate "alpha_off=$RUN/combined/minus-alpha.py" \
  --candidate "beta_off=$RUN/combined/minus-beta.py" \
  --evaluation-args "--mode resident --queue '$RUN/queue' --omni '$OMNI' --model '$MODEL_ROOT' --gpus 0,1"
inferrsi benchmarks run minimax-h3-dit-cuda --stop --queue "$RUN/queue"
```

Review each source before running it. For an independent final, use the native
session workflow above. Keep only the trusted judge, frozen inputs and selected
source in that new process.
