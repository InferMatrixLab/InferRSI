# Engineering benchmark tasks

The library contains five executable optimization workloads. Each package
includes its task definition, baseline, input/model requirements, validation
protocol and license. All packages live directly under
`src/inferrsi/benchmark/tasks/`.

For a complete optimization benchmark driven by the current Agent, use the
[iterative session workflow](optimization-benchmarks.md) with
`qwen21-denoise-npu`, `vllm-omni-qwen-image-npu` or `moe-forward-npu`. It binds knowledge delivery, candidate
snapshots, round feedback, selection, independent final evaluation and cumulative
usage exports.
The entries in the table below are the individual task measurement operations.
Tasks from public suites such as Φ-Bench are not packaged here; run them with
the [public benchmark adapter](public-benchmarks.md).

| Package | Optimization target | Execution entry |
| --- | --- | --- |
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
caller-managed NPU allocation before execution.

## Run a candidate

Task-specific Python stays beside its definition and reference implementation.
The generic launcher resolves the installed package and forwards the caller's
arguments. Examples below display the task's own supported arguments.

```bash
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
an authenticated Codex CLI, Python 3.12 and Git. Run from an InferRSI checkout.
Keep experiments and the standalone plugin outside both source trees. Stage the
build inputs on a connected machine if the device host is offline.

```bash
python -m pip install -e .
work=$(mktemp -d)
python tools/plugins/build_codex_plugin.py --output "$work/plugin"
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

### Run the two optimizers

Set `QWEN_MODEL` to the local model directory and `CODEX_MODEL` to one available
model ID for both arms. The default is two submissions per arm and one pair.
For the full eight-step comparison use a fresh output directory.

```bash
pair=(python tools/experiments/qwen_http_pair.py
      --model-path "${QWEN_MODEL:?}" --plugin "$work/plugin" --model "${CODEX_MODEL:?}"
      --image inferrsi-qwen-http:local --privileged)
"${pair[@]}" --out "$work/smoke"
"${pair[@]}" --repo "$work/smoke/engine" --steps 8 --repeats 1 --out "$work/full"
```

The A2 example opts into `--privileged=true` for the baseline, candidates and
final retests. In this mode the engine runs as root with broad host device
access. Dropping capabilities can cause Ascend error -8020 on A2. Review inputs
and use only trusted hosts, images and patches. Omit `--privileged` on hosts where
explicit Ascend device mappings suffice. The runner records the effective mode.

By default the host clones `baseline/qwen-image-2.1-turbo-basic-1024` from
`Bounty-hunter/vllm-omni` into `<out>/engine` and checks out the pinned SHA
before starting any container. Both arms and all repeats use the same pin.
For an offline host or a manual measurement, supply a standalone clone with
`--repo "$work/engine"`. Prepare it on a connected host with

```bash
git clone --branch baseline/qwen-image-2.1-turbo-basic-1024 --single-branch \
    https://github.com/Bounty-hunter/vllm-omni.git "$work/engine"
git -C "$work/engine" switch --detach 7b509700456d6e58bd5bebd61dd150de287458ba
```

The host starts with a clean baseline. Each arm uses fresh ephemeral Codex turns
with the same budget and feedback format. Only the assisted arm receives the
plugin, reads the performance task, searches local knowledge and reads a result.
The driver checks separate successful CLI responses in order and matches the
read reference and revision to a local search hit. It checks the plugin files
against the frozen digests after each turn. This tests the plugin's
knowledge contribution with selection and grading held constant. The existing
Nightly agent task and the external suite adapter are separate workflows.

The [container runner](../../tools/experiments/qwen_http_container.sh) mounts
the host checkpoint at `/weights`, the Git clone at `/opt/source` and the evaluator
at `/opt/runtime`, all read-only. The grader checks out a separate writable copy
for each measurement. The runner labels the container with the host account and
binds the shared canhazgpu socket directory and executable read-only. It disables
networking and requests one device via `npu run` (60 min queue and 20 min
execution). In default mode, it switches to a non-root user before inference.
The host saves the log, image and container IDs, raw CI directory and exit status.
Each graded CI receipt binds the checkout, Git tree, change status and patch
digest to the hashes of the measured files. A failed
artifact copy retains the container for recovery. Keep logs and Codex event
streams private. If Codex runs on a different machine, replace `--image` with
`--transport <script.py> --reference <downloaded-clean-CI>`. The script receives
`CANDIDATE OUTPUT`, invokes the same runner with a fresh output directory, the
candidate and the clean CI on the device host, and returns its `result/` as
`OUTPUT`. Forward `QWEN_PRIVILEGED` (1 or 0) to the runner and use the same
setting when preparing the baseline. Use the built-in task's clean output including
`receipt.json`. Forward `QWEN_RUN_ID` and `QWEN_DEADLINE` (Unix seconds) to the
runner on the device host so its own timeout survives a controller disconnect.
Use synchronized clocks and GNU coreutils. Return `run-id`, `image-id`, `container-id`,
`privileged` and `exit-code` alongside `OUTPUT` and beside the downloaded clean
CI directory. The driver requires a zero exit, matching image ID and privilege
mode, and independent container and measurement IDs. On interruption inspect the
device-side runner log for that ID and confirm cleanup before resuming. Keep
credentials on the controller.

Each repeat restarts both histories. Sequential order alternates across repeats.
Use `--parallel` only with independent allocations and report contention.
The best strictly faster, quality-passing cumulative patch survives each step.
Ties keep the incumbent. With no improvement the original code is retested.
The independent final determines the reported speedup. Missing CI evidence stops
the run. Inspect `plan.json`, each arm's `steps.json`, `final/engine.patch`,
`summary.json` and the paired `comparison.json` with usage and the ratio of plain
to assisted final seconds. Baseline fallback has a speedup of 1 and retains the
raw retest ratio separately. For repeated pairs the benchmark summary uses
the geometric midpoint of the central ratios for even counts. An incomplete
series retains observed values and leaves its formal aggregate null.
One pair is descriptive. Use `--repeats N` to check
variation. Six requests establish no minimum detectable effect.

### Measure an individual patch

On an already allocated device in the prepared environment, omit both candidate
and reference to create a clean baseline. To pack a manual edit, stage just
the permitted engine files against the pinned revision. The grader parses a
string literal and applies the patch to a clean checkout.

```bash
task=(inferrsi benchmarks run vllm-omni-qwen-image-npu --repo "$work/engine" --model "$QWEN_MODEL")
"${task[@]}" --output-dir "$work/base"
git -C "$work/engine" diff --cached --no-renames HEAD -- vllm_omni > "$work/engine.patch"
python -c 'import sys; print(repr(sys.stdin.buffer.read().decode()))' \
    < "$work/engine.patch" > "$work/candidate.py"
"${task[@]}" --reference "$work/base" --candidate "$work/candidate.py" --output-dir "$work/result"
```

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
