# S4 text measurements on local vLLM V1

Use this adapter with the [multistage service protocol](../../docs/guides/service-reuse-campaigns.md#s4-request-matrix).
It provides a measurement client, scheduler counters and a local foreground
launcher. The task supplies readiness, warmup, profiling and cleanup commands.
The tested configuration uses vLLM 0.19.1, one synchronous engine, local KV
cache, greedy decoding and raw log probabilities. Keep the scheduler and the
collector under task-owner control. Results cannot independently validate a
candidate that changes those counters or the telemetry channel.

## Prepare the retained protocol

Copy [client.py](client.py), [launch.py](launch.py) and
[s4_scheduler.py](s4_scheduler.py) to the protocol directory.
Freeze a `workload.json` object containing `model` (the
served name) and `prompts` (32 distinct lists of production token IDs, in
matrix order). Include any required template and special tokens before
measuring lengths. Use representative, independent texts. For each M/P pair,
repeat exactly the first half and change the very next token. Check the data
before freezing it from the directory containing the two scripts.

```python
import json
from pathlib import Path
from client import validate_inputs
from inferrsi.harness.evaluator._s4_matrix import matrix

for r in matrix("mixed"):
    print(r.ordinal, r.kind, r.input_tokens, r.output_tokens, r.prefix_tokens)
validate_inputs("mixed", json.loads(Path("workload.json").read_text())["prompts"])
```

Use the guide's single text scenario, `geomean_e2e_rate` gain objective and
seven per-kind latency limits. The overall speedup compares complete matrices
using one equal vote per request kind. Select the deployment
from [task.json](task.json) before calling `configure` and freezing the protocol.
The sample uses TP1, DP1, PP1, EP disabled and a served name of `s4-qwen`.
Set the local model directory, vLLM executable and allocated port in the
task preparation script. Keep the task's own service command when it already
consumes the selected profile.

```python
from inferrsi.harness.executor.serving.hardware import configure_hardware

configure_hardware(settings, json.loads(Path("task.json").read_text()))
settings["conditions"]["effective_config"].update(
    model_path=str(local_model_dir), vllm=str(vllm_executable), port=allocated_port,
)
settings["commands"]["service"] = [
    "{python}", "{protocol}/launch.py", "{effective_config}", "{service_receipt}",
]
settings["commands"]["measure"] = [
    "{python}", "{protocol}/client.py", "{service_receipt}",
    "{result}", "{protocol}/workload.json",
]
```

Start with `profile="mixed"`, `stop="observe"`, `top_k=5`,
`concurrency=4`, `interval_ms=0` and `burst_gap_ms=0`. Omit `max_lag_ms`
for this fixed-concurrency run. Freeze calibrated probability, regression
and noise tolerances. Performance bounds are recorded for observation only.
Only a confirmed precision violation can stop dispatch under `stop="enforce"`.

## Connect the service

The example launcher adds the retained scheduler to the server's `PYTHONPATH`.
Set `S4_VLLM_TELEMETRY` for both server and client to a fresh absolute
task-owned directory outside the private ledger and the checkout. Preserve
the harness-provided `INFERRSI_ATTEMPT_REQUEST` in the engine. The launcher
publishes the loopback HTTP origin as `endpoint` in the service receipt.
The task's ready command must still wait for the model. Native HTTP Box
publishes its own proxy origin and controls the upstream Unix socket.
Keep this service exclusive to the campaign.

The scheduler checks the engine's TP, DP, PP and EP values against the
preselected profile at initialization. The task owns scheduling and batch
limits. Changing the input workload leaves those limits and the deployment
unchanged. Check input lengths and output headroom when preparing a new task.

The client checks echoed IDs, committed token probabilities, terminal usage
and one engine record per request. Distinct cache salts isolate repetitions
and unrelated prompts. The scheduler counts actual prefill iterations and
shared decode steps, and records cache reuse, KV progress and preemptions.
The client consumes the record before reporting completion. A missing record,
wrong service, preemption or unmet execution requirement invalidates the run.
An enforced stop drains dispatched requests and leaves the resident server
available to Box. The task can remove leftover telemetry after service cleanup.

Calibrate with repeated unchanged-model comparisons under the intended batch
schedule. In a local RTX 4060 smoke test with Qwen2.5-1.5B-Instruct, one
unchanged-model comparison had three first divergences and a maximum TV lower
bound near 0.042. Another had none. A zero-divergence budget or a 0.02 point
limit would have rejected the first run. These synthetic inputs exercise the
protocol only. Measure false rejections on the target workload before enforcement.

## Isolated mixed measurements

For a service with a task-owned prefix reset endpoint, follow the
[isolated mixed setup](../../docs/guides/service-reuse-campaigns.md#isolated-mixed-load)
before freezing. Keep the same measurement command. The workload file only
needs the served `model` in this mode. Prepare the two tokenized texts with
`s4.prepare_inputs`. Budget for all physical requests and both cold launches.

The example requires a successful JSON acknowledgement from
`POST /reset_prefix_cache?reset_running_requests=false` between classes.
It creates a fresh cache salt, primes P separately and checks scheduler
telemetry for every completion. An unavailable reset fails the measurement.
Native HTTP Box blocks this control route on the inference proxy. Use an
adapter with an owner-side reset for that deployment.

For a managed inline HTTP profiler, the same command can serve as
`commands.profile_workload` during automatic diagnostic captures. Configure
a separate diagnostic workload name and a request-count window large enough
for both selected kinds, including two decode peers for D and one extra
priming request for P. The task owns the
profiler configuration, trace validation and process cleanup. The example
does not enable extra server endpoints.
