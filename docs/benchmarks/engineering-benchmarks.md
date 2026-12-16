# Engineering benchmark tasks

The library contains five executable optimization workloads. Each package
includes its task definition, baseline, input/model requirements, validation
protocol and license. All packages live directly under
`src/inferrsi/benchmark/tasks/`.

For a complete optimization benchmark driven by the current Agent, use the
[iterative session workflow](optimization-benchmarks.md) with
`minimax-h3-dit-cuda`, `qwen21-denoise-npu` or `moe-forward-npu`. It binds knowledge delivery, candidate
snapshots, round feedback, selection, independent final evaluation and cumulative
usage exports.
The entries in the table below are the individual task measurement operations.
Tasks from public suites such as Φ-Bench are not packaged here; run them with
the [public benchmark adapter](public-benchmarks.md).

| Package | Optimization target | Execution entry |
| --- | --- | --- |
| `minimax-h3-dit-cuda` | MiniMax-H3 FL2VA dense 50-block forward on two B300s | `inferrsi benchmarks run minimax-h3-dit-cuda` |
| `moe-forward-npu` | Complete expert-parallel forward with routing, shared expert and communication on two NPUs | `inferrsi benchmarks run moe-forward-npu` |
| `qwen21-denoise-npu` | Prefill and all denoising steps of a scaled Qwen-Image 2.1 DiT on one NPU | `inferrsi benchmarks run qwen21-denoise-npu` |
| `qwen3-tts-npu` | Real 1.7B CustomVoice text-to-audio generation and service scheduling on one NPU | `inferrsi benchmarks run qwen3-tts-npu` |
| `qwen4-35b-ttft-npu` | Real Qwen4-35B-A3B W4A8 128K cold-prefill TTFT serving optimization on vLLM-Ascend (TP2 on A2) | `inferrsi benchmarks run qwen4-35b-ttft-npu` |

## Discover the tasks

Discovery reads packaged resources and works without device libraries.

```bash
inferrsi benchmarks list
inferrsi benchmarks list --iterative
inferrsi benchmarks show minimax-h3-dit-cuda
inferrsi benchmarks show moe-forward-npu
inferrsi benchmarks show qwen21-denoise-npu
inferrsi benchmarks show qwen3-tts-npu
inferrsi benchmarks show qwen4-35b-ttft-npu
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
inferrsi benchmarks run moe-forward-npu --help
inferrsi benchmarks run qwen21-denoise-npu --help
inferrsi benchmarks run qwen3-tts-npu --help
inferrsi benchmarks run qwen4-35b-ttft-npu --help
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

`session start benchmark` supplies the executable current-Agent handoff for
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
