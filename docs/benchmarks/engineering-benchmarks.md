# Engineering benchmark tasks

The library contains executable optimization workloads. Each package
defines its inputs, measurement and validation protocol, and license.
All packages live directly under
`src/inferrsi/benchmark/tasks/`.

For a complete optimization benchmark driven by the current Agent, use the
[iterative session workflow](optimization-benchmarks.md) with
`qwen21-denoise-npu`, `vllm-omni-qwen-image-npu`, `vllm-omni-minicpmo-duplex-npu`,
`moe-forward-npu`, `qwen4-35b-ttft-npu`, `qwen4-35b-pd-decode-npu`, or
`vllm-gr-onerec-npu`. It binds knowledge delivery, candidate
snapshots, round feedback, selection, independent final evaluation and cumulative
usage exports. For `minimax-h3-t2va`, see the [four-device walkthrough](minimax-h3-t2va-benchmark.md).
The entries in the table below are the individual task measurement operations.
Tasks from public suites such as Φ-Bench are not packaged here; run them with
the [public benchmark adapter](public-benchmarks.md).

| Package | Optimization target | Execution entry |
| --- | --- | --- |
| `omni-http-e2e` | Frozen upstream vLLM-Omni HTTP workloads against a project snapshot | `inferrsi benchmarks run omni-http-e2e` |
| `minimax-h3-t2va` | MiniMax-H3 T2VA HTTP video+audio generation on vLLM-Omni, four same-host devices (Ascend 910B1 preferred or CUDA) with audio/video fidelity gate | `inferrsi benchmarks run minimax-h3-t2va` |
| `moe-forward-npu` | Complete expert-parallel forward with routing, shared expert and communication on two NPUs | `inferrsi benchmarks run moe-forward-npu` |
| `qwen21-denoise-npu` | Prefill and all denoising steps of a scaled Qwen-Image 2.1 DiT on one NPU | `inferrsi benchmarks run qwen21-denoise-npu` |
| `qwen3-tts-npu` | Real 1.7B CustomVoice text-to-audio generation and service scheduling on one NPU | `inferrsi benchmarks run qwen3-tts-npu` |
| `qwen4-35b-pd-decode-npu` | Real Qwen4-35B-A3B W4A8 1P1D disaggregated Decode output throughput optimization on vLLM-Ascend (4 NPUs on A2) | `inferrsi benchmarks run qwen4-35b-pd-decode-npu` |
| `qwen4-35b-ttft-npu` | Real Qwen4-35B-A3B W4A8 128K cold-prefill TTFT serving optimization on vLLM-Ascend (TP2 on A2) | `inferrsi benchmarks run qwen4-35b-ttft-npu` |
| `vllm-gr-onerec-npu` | Offline OneRec-1.7B constrained beam search on one Ascend NPU | `inferrsi benchmarks run vllm-gr-onerec-npu` |
| `vllm-omni-minicpmo-duplex-npu` | MiniCPM-o 4.5 full-duplex speech over a realtime WebSocket on one A2 | `inferrsi benchmarks run vllm-omni-minicpmo-duplex-npu` |
| `vllm-omni-qwen-image-npu` | Full Qwen-Image 2.1 Turbo HTTP generation and independent image accuracy on one A2 | `inferrsi benchmarks run vllm-omni-qwen-image-npu` |

## Discover the tasks

Discovery reads packaged resources and works without device libraries.

```bash
inferrsi benchmarks list
inferrsi benchmarks list --iterative
inferrsi benchmarks show omni-http-e2e
inferrsi benchmarks show minimax-h3-t2va
inferrsi benchmarks show moe-forward-npu
inferrsi benchmarks show qwen21-denoise-npu
inferrsi benchmarks show qwen3-tts-npu
inferrsi benchmarks show qwen4-35b-pd-decode-npu
inferrsi benchmarks show qwen4-35b-ttft-npu
inferrsi benchmarks show vllm-gr-onerec-npu
inferrsi benchmarks show vllm-omni-minicpmo-duplex-npu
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
caller-managed NPU allocation before execution.

## Run a candidate

Task-specific Python stays beside its definition and reference implementation.
The generic launcher resolves the installed package and forwards the caller's
arguments. Examples below display the task's own supported arguments.

```bash
inferrsi benchmarks run omni-http-e2e --help
inferrsi benchmarks run minimax-h3-t2va --help
inferrsi benchmarks run moe-forward-npu --help
inferrsi benchmarks run qwen21-denoise-npu --help
inferrsi benchmarks run qwen3-tts-npu --help
inferrsi benchmarks run qwen4-35b-pd-decode-npu --help
inferrsi benchmarks run qwen4-35b-ttft-npu --help
inferrsi benchmarks run vllm-gr-onerec-npu --help
inferrsi benchmarks run vllm-omni-minicpmo-duplex-npu --help
inferrsi benchmarks run vllm-omni-qwen-image-npu --help
```

MoE owns `benchmark.py` (which holds its torchrun cleanup helper) and `grader.py`. The
application adapter injects the generic Harness executor into its entry. Python callers
provide the `execute_trial` argument explicitly. TTS owns one `benchmark.py` with its
CLI and evaluation, alongside its inference and service implementation. The image
and TTS entries also run directly by file path.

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
- [OneRec offline inference](../../src/inferrsi/benchmark/tasks/vllm-gr-onerec-npu/TASK.md)
  compares two vLLM-GR checkouts across six batch and prompt shapes. It checks
  ranked semantic IDs, scores, decoded text and graph replays for each measured
  batch. Use `evaluate` for paired runs, `assess` to recheck saved results on CPU,
  or a native session to evaluate cumulative Ascend backend patches.
- [Qwen-Image denoising](qwen21-denoise-benchmark.md) can be copied out of the
  package and run directly. It checks every latent step against an independent
  FP32 reference and measures complete requests with paired samples. Its model
  uses scaled dimensions, random weights and supplied text embeddings.
- [Qwen3-TTS](tts-benchmark.md) provides `prepare / serve / collect / assess`.
  It retains real model weights, text and voice inputs, PCM audio and request
  timing. Independent ASR and speaker scores supply the quality evidence.
- [Qwen4-35B-A3B 1P1D Decode throughput](qwen4-35b-pd-decode-benchmark.md)
  provides `prepare / serve / collect / assess / verify-baseline / evaluate` and an
  iterative `optimization.py` protocol targeting cumulative `vllm_ascend/` Git patches in
  1P1D Prefill/Decode separation (Prefill + Decode + PD Proxy with `MooncakeConnectorV2`).
  It enforces 3-process live readiness and session continuity, measures concurrent Decode
  output throughput with gated TPOT and TTFT P95, verifies genuine P/D execution and phase
  counter continuity via Prometheus `/metrics`, and runs a deterministic Needle quality
  probe plus n-gram repetition guard.
- [Qwen4-35B-A3B 128K TTFT](qwen4-35b-ttft-benchmark.md) provides
  `prepare / serve / collect / assess / verify-baseline / evaluate` and an iterative
  `optimization.py` protocol targeting cumulative `vllm_ascend/` Git patches. It calibrates
  deterministic 128K prompts with unique leading prefix nonces, measures C1 cold-prefill
  SSE TTFT and gated decode TPOT, enforces mandatory prefix-cache accounting and
  service-identity parity, and verifies early/middle/late Needle recall.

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

## MiniCPM-o 4.5 full-duplex speech

Run from the InferRSI checkout on Linux with one allocated 64 GiB Ascend A2.
The [task manifest](../../src/inferrsi/benchmark/tasks/vllm-omni-minicpmo-duplex-npu/task.json)
pins the [Day 0 branch](https://github.com/Bounty-hunter/vllm-omni/tree/2098751c573ac3f86ad115d9605df2f8720b6e17),
the upstream `response_required_16k.wav` fixture and the
[model assets](https://modelscope.cn/models/OpenBMB/MiniCPM-o-4_5).
Use a trusted, read-only local checkpoint including `assets/HT_ref_audio.wav`
and `assets/token2wav/`. The server enables remote model code. Review patches
before execution and isolate the machine from credentials and unrelated data.

Load CANN and the matching NNAL ATB environment (`libatb.so`) before starting.
Prepare a vLLM 0.34.0 environment with torch 2.10, torch-npu 2.10.0.post7,
vllm-ascend 0.34.0rc1, Transformers 5.19.0, tokenizers 0.23.3, websockets,
soundfile, torchaudio, step-audio2 1.0.0, s3tokenizer 0.3.0, ONNX, ONNX Runtime
and HyperPyYAML. The baseline starts from [release/v0.34.0](https://github.com/vllm-project/vllm-omni/tree/438d9dc4f0ecef4611848403e189bf71199957e4).
It switches the Ascend deployment to eager single-step execution and disables
Code2Wav graphs, fusion and cross-bucket batching. It retains MRv2, duplex
fixes, the release sampling parameters, five flow steps and codec chunk size.
Day 0 describes this execution profile. The release still contains its optimized
implementations. Use a new baseline for this version of the benchmark.

```bash
work=$(mktemp -d)
task=vllm-omni-minicpmo-duplex-npu
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
git clone --filter=blob:none --no-checkout --single-branch \
    --branch baseline/minicpmo-4.5-duplex-day0-v0.34.0 https://github.com/Bounty-hunter/vllm-omni "$work/engine"
git -C "$work/engine" switch --detach 2098751c573ac3f86ad115d9605df2f8720b6e17
model=/path/to/MiniCPM-o-4_5
args=(--repo "$work/engine" --model "$model")
python -m inferrsi benchmarks run "$task" "${args[@]}" --output-dir "$work/base"
python -m inferrsi benchmarks run "$task" "${args[@]}" --reference "$work/base" \
    --candidate "src/inferrsi/benchmark/tasks/$task/baseline.py" --output-dir "$work/control"
```

Allow up to 20 minutes for server startup on a cold host. Use a fresh output
directory for every invocation. An offline source export
with the same `vllm_omni/` tree and fixture also works. Each run starts a fresh
three-stage server. The client streams 16 kHz mono PCM16 every 200 ms to
`/v1/realtime?duplex=1` and pads with silence to 14 seconds. It receives
concurrently and requires audio before the last append in each timed session.
The excluded warmup allows up to six minutes for lazy Code2Wav graph capture,
which can delay the first reply beyond the input window. The client validates
response IDs, PCM, transcript deltas, final transcript and session closure.
Keep `run.json` (client events and audio), `result.json` and `server.log` private.

Version 3 computes two client metrics across three timed sessions after one
warmup. Collect a new baseline when upgrading.

- **TTFP** runs from the end of active speech to the first returned audio
  packet. The fixed recording's last 10 ms window at or above −40 dBFS RMS
  ends at 5,190 ms. Capture starts at `input.start`. The block containing
  the last speech sample is due at 5,200 ms. The remaining 10 ms and any
  send delay count towards TTFP.
- **Sustained RTF** divides the interval from first to last received audio
  packet by the duration of the PCM after the first packet. This excludes
  startup and the wait for completion events.

The score is baseline median TTFP divided by candidate median TTFP. A patch
must improve TTFP and achieve median RTF below 1 to qualify. The second command
retests the empty patch as a control with score 1. Every timed session must
receive audio before both the scheduled and actual last input block.
This checks overlapping transport during silence padding. Simultaneous voiced
speech, interruption handling and speech quality are outside the test.

For an [iterative session](optimization-benchmarks.md), pass
`--evaluation-args "--repo $work/engine --model $model --reference $work/base"`
and the same task name. Keep the reference and engine clean. Edit a separate
checkout and encode the cumulative staged Git diff as a single Python string
literal in `candidate.py`, as in the Qwen example below. In addition to Python
source under `vllm_omni/`, the task permits only the NPU execution options
listed in [TASK.md](../../src/inferrsi/benchmark/tasks/vllm-omni-minicpmo-duplex-npu/TASK.md).

## Qwen-Image 2.1 Turbo HTTP

The built-in task measures changes to `vllm_omni/` on a single Ascend 910B1.
The [Apache-2.0 engine and CI](https://github.com/Bounty-hunter/vllm-omni/tree/7b509700456d6e58bd5bebd61dd150de287458ba/tests/e2e/accuracy/qwen_image_21)
are pinned to the task owner's fork, tree `54e3cd4d4ae754a9fdce8112924c8b3ba2d1b6b8`.
Keep that commit available in a local clone or mirror. The
[task manifest](../../src/inferrsi/benchmark/tasks/vllm-omni-qwen-image-npu/task.json)
pins the [checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b)
and SHA-256 digests for all 14 required assets. Each measurement verifies them before
loading the model. The default profile uses a 64 GiB card. The model alone
uses about 30.2 GiB.

The Buildkite single-card 910B4 profile passes `--cpu-offload` to both the
baseline and the session evaluation arguments. In each temporary checkout
the adapter enables CPU offload for native serving and model-level offload
for the independent Diffusers reference. The evaluator checks these settings
and retains the original HTTP workload, quality thresholds and latency target.
Compare results within the same profile only. Peak memory on a 32 GiB card
requires hardware validation.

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

## MiniMax-H3 T2VA HTTP

Use the [four-device walkthrough](minimax-h3-t2va-benchmark.md) for the native CUDA or
Ascend commands and the optional [Ascend A2 container runner](../../tools/experiments/minimax_h3_container.sh).
Like the Qwen-Image HTTP task, this package takes a clean engine checkout, a local
model and a cumulative patch. It generates the reference once, then requires the
same host, runtime and ordered physical devices for every evaluation.

The [task manifest](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json)
pins the upstream engine, model and two text-to-video-with-audio workloads.
Each runs one warmup and three timed requests to `POST /v1/videos/sync`.
Neither median may exceed its initial reference. Only candidates that pass the
[video and audio checks](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/TASK.md#quality)
receive a score: the geometric mean of both speedups in v2. The final
independently retests the selected patch. `--target-speedup` sets a separate
delivery goal; missing it does not erase a valid improvement.
Never compare a frozen v1 score directly with a v2 score.
