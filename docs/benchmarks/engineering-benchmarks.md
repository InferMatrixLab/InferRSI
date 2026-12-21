# Engineering benchmark tasks

The library contains executable optimization workloads. Each package
defines its inputs, measurement and validation protocol, and license.
All packages live directly under
`src/inferrsi/benchmark/tasks/`.

For a complete optimization benchmark driven by the current Agent, use the
[iterative session workflow](optimization-benchmarks.md) with
`qwen21-denoise-npu`, `vllm-omni-qwen-image-npu`, `minimax-h3-t2va`,
`moe-forward-npu`, `qwen4-35b-ttft-npu`, or `qwen4-35b-pd-decode-npu`. It binds knowledge delivery, candidate
snapshots, round feedback, selection, independent final evaluation and cumulative
usage exports.
The entries in the table below are the individual task measurement operations.
Tasks from public suites such as Φ-Bench are not packaged here; run them with
the [public benchmark adapter](public-benchmarks.md).

| Package | Optimization target | Execution entry |
| --- | --- | --- |
| `omni-http-e2e` | Frozen upstream vLLM-Omni HTTP workloads against a project snapshot | `inferrsi benchmarks run omni-http-e2e` |
| `minimax-h3-t2va` | MiniMax-H3 T2VA HTTP video+audio generation on vLLM-Omni with video fidelity gate (hardware not fixed) | `inferrsi benchmarks run minimax-h3-t2va` |
| `moe-forward-npu` | Complete expert-parallel forward with routing, shared expert and communication on two NPUs | `inferrsi benchmarks run moe-forward-npu` |
| `qwen21-denoise-npu` | Prefill and all denoising steps of a scaled Qwen-Image 2.1 DiT on one NPU | `inferrsi benchmarks run qwen21-denoise-npu` |
| `qwen3-tts-npu` | Real 1.7B CustomVoice text-to-audio generation and service scheduling on one NPU | `inferrsi benchmarks run qwen3-tts-npu` |
| `qwen4-35b-pd-decode-npu` | Real Qwen4-35B-A3B W4A8 1P1D disaggregated Decode output throughput optimization on vLLM-Ascend (4 NPUs on A2) | `inferrsi benchmarks run qwen4-35b-pd-decode-npu` |
| `qwen4-35b-ttft-npu` | Real Qwen4-35B-A3B W4A8 128K cold-prefill TTFT serving optimization on vLLM-Ascend (TP2 on A2) | `inferrsi benchmarks run qwen4-35b-ttft-npu` |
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

## MiniMax-H3 T2VA HTTP

The built-in task measures changes to vLLM-Omni's MiniMax-H3 text-to-video-with-audio
(T2VA) serving on four devices. Hardware is not fixed: run it on the vLLM-Omni environment
supplied with `--repo` (CUDA GPU or Ascend NPU). It packages the merged nightly protocol
(`trace/minimax_h3_nightly`, #1054) as an iterative benchmark task. The
[task manifest](../../src/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json) holds the
request, both scenarios (`8step`, `50step`), serve defaults, the frozen cap (`1.0`) and the
`strict`/`parity` video quality tiers. The
[minimax-h3-t2va benchmark](minimax-h3-t2va-benchmark.md) note summarizes its layout.

Candidates are cumulative Git patches relative to the pinned baseline revision recorded in
the reference, encoded as one Python string literal in `candidate.py`. The patch may change
`vllm_omni/` and the optional root `.h3-serve.json` (whitelisted serve overrides only).

Measure a clean reference on the target machine once, from a clean checkout at the
baseline commit, and pass the output directory as `--reference`:

```bash
inferrsi benchmarks run minimax-h3-t2va \
  --repo <clean-vllm-omni-checkout> --model <MiniMax-H3-dir> \
  --output-dir <new-reference-dir>
```

The directory holds `reference.json` (per-scenario timings, host, device identities, model
revision, pinned commit and retained video paths) and `reference/<scenario>_run1.mp4`.
A reference is bound to its host, device lease, workload fingerprint and model revision;
`benchmark.py` refuses one produced elsewhere.

Start an iterative session with the same reference directory:

```bash
inferrsi session start benchmark minimax-h3-t2va \
  --session <session-dir> \
  --rounds 6 --max-minutes 180 --evaluation-timeout-seconds 1200 \
  --condition current-agent-with-rsi \
  --evaluation-args '--repo <vllm-omni-checkout> --model <MiniMax-H3-dir> --reference <reference-dir>'
```

Each round times every scenario once warmup plus three timed `POST /v1/videos/sync`
requests, gates `gate_ratio = max_i(e2e_i / reference_i / cap_i)` with `cap_i = 1.0`, and
runs each scenario twice for determinism plus PSNR/SSIM against the retained reference
video (default tier `strict`: PSNR ≥ 40 dB, SSIM ≥ 0.99). `speedup = 1 / gate_ratio` is
the selection score. Exit codes are 0 for completed, 2 for rejected candidates (gate or
patch) and 1 for infrastructure or reference failures.
