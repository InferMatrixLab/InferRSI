# Agent optimization E2E

The test starts an InferRSI project session from the configured baseline.
A real agent diagnoses the baseline, submits candidates and requests
an independent final retest. Pytest requires a verified binding between the
selected candidate and the final result, and requires the frozen gates to pass.
The agent submits `round` and `final` requests through a local relay. The pytest
process runs those InferRSI commands with access to the NPU, while Codex edits
the candidate in its workspace sandbox.

Each Omni job selects its checked-in task JSON. Pytest looks for
vLLM-Omni at `/workspace/vllm-omni`, under the working directory or InferRSI
repository, then next to the InferRSI repository. For other locations, set
`INFERRSI_E2E_PROJECT`. Pytest creates a temporary run directory and generates
`intake.json`, `acceptance.yaml`, the protocol, and the reference guard in that
directory. The local acceptance file supplies the gates without a GitHub Issue.

Each Omni job streams redacted service stdout and stderr to Buildkite and
appends them to `buildkite-artifacts/*_server.log` across baseline, profiling,
candidate and final measurements. Each section identifies the attempt and
scenario. If startup fails, the log includes available device memory counters
and recent CANN errors from that scenario. Memory is sampled after the failure
and may already reflect worker cleanup. Pytest output stays in the console.

| Key | Value |
|---|---|
| `reference_guard` | Reference freshness policy staged by the driver. |
| `omni_bench` | Dataset identity, upstream pytest case names, metric directions and performance gate. The driver freezes these settings with the protocol. |
| `prompt` | Task-specific instructions sent to the optimization agent. |
| `platform` | Optional required Python platform, such as `linux`. |
| `session` | Managed campaign source includes, instructions, workload, sampling and budget. The driver supplies the Omni Bench metric and quality contract, plus the checkout, intake, protocol and commands. |
| `intake` | Task objective, framework, optimization plane and backend. The driver supplies shared intake fields from the session and benchmark settings. |
| `agent_command` | Argv for a real agent that reads the prompt from stdin and runs in the editable checkout. |
| `agent_timeout_seconds` | Optional additional timeout for the agent. It cannot extend the remaining session budget. |
| `model` | Hugging Face `repo_id` and optional `revision`. The test reuses or downloads one snapshot and supplies it as `INFERRSI_E2E_MODEL_SNAPSHOT`. |
| `device` | Device `model` and positive integer `count` for managed runs. The test derives the RSI device scope from these fields. The runner allocates the devices. |
| `final_accuracy` | Optional independent image regression on the verified final candidate. A skipped or incomplete test blocks delivery. |

## Qwen-Image 2.1 Turbo on one Ascend A2 card

The task uses the two NPU cases on [vLLM-Omni main](https://github.com/vllm-project/vllm-omni/blob/main/tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json)
for the [issue #192](https://github.com/JiusiServe/vllm-omni-project-manage/issues/192)
910C scenario. Both cases use the default Turbo weights, 1024?1024 output,
the native eight-step schedule and true CFG scale 1.0. Both enable eager
execution, step execution, VAE tiling and the upstream diffusion profiler.
The task selects both upstream cases through `omni_bench.upstream_cases`.
The driver freezes the original upstream tests and case definitions and
runs their `run_benchmark.py` directly. The upstream runner generates inputs,
starts and stops each server, and writes the raw Omni Bench JSON.

| Scenario | API | Slots | C1 measured requests | Warmups |
| --- | --- | ---: | ---: | ---: |
| Text-to-image (`random`) | `/v1/images/generations` | 8 | 20 | 8 per load |
| Single-image edit (`random-mm`, one 1024?1024 image) | `/v1/images/edits` | 4 | 20 | 8 per load |

Use a clean vLLM-Omni checkout and a compatible A2 runtime. Start the baseline
and candidates on the same reserved card. Use the configured protocol
directory to retain frozen task settings. There is no external benchmark
dataset to stage. Keep the weights and the `gpt2` tokenizer available through
the Hugging Face cache. The task's `model.revision` selects the exact cached
revision. The upstream case names retain their `a3` suffix.
The task freezes `--enable-cpu-offload` for both the baseline and candidate
servers on A2.

Each performance evaluation compares the measured mean end-to-end latency
and request throughput with the verified local baseline. The project driver reads
the primary metric, final improvement floor and regression tolerance from
`omni_bench.performance_gate`. Every scenario must meet the primary floor
and every metric must stay within the regression tolerance.
The sequential session uses `--quality-order after_performance`. The
`quality.requests_complete` check reads the current attempt's measured
receipts and requires all requests to succeed in both scenarios. It makes
no claim about the generated images.
After a verified candidate completes the independent performance retest,
including when it misses the performance target, the project driver runs the pinned A2 Turbo
`run_ci.sh ... accuracy` against the selected source before CI acceptance
or publication. The rolling image also uses the pinned tests, while the
engine comes from the rolling candidate. The reference worker alone uses Diffusers
0.42.0. The upstream test compares a seeded T2I RGBA render with an independent
reference. It does not verify image editing. The prefixed `accuracy.json`
records the thresholds, metrics and verdict. On failure or timeout the job
also uploads the redacted native server log as `*_accuracy-server.log` when
available. The JSON references this artifact or reports why it is missing.
A skipped test, missing evidence or timeout blocks delivery. The raw campaign
export covers performance and request completion. The final retest and
optimization metrics JSON files record the performance and accuracy verdicts
separately. Both must pass for delivery.

The exploratory session requires a zero per-step floor. A candidate must
strictly improve the retained score. The score is one plus the smallest
positive fractional primary gain when all scenarios improve within the
guardrails, and one otherwise. The frozen `protocol.target_value` applies
the configured floor to the independent final retest against the original
baseline. Qwen-Image, MiniCPM-o and HunyuanImage keep searching after a
candidate reaches that floor. The agent and pytest fallback both wait until
the round limit or search deadline before retesting the best retained candidate.
Diagnostic profiles are collected separately before each edit.
The project driver collects diagnostic traces one scenario at a time. If pytest fails,
a report is incomplete or the kernel timings are unusable, only the affected
scenario gets one replay within the original deadline. A second failure
stops the run. The profile log includes profiler warnings and errors plus
redacted pytest output from the retry. Timed measurements never use this retry.
On Linux the driver isolates profiling and final image checks in process groups.
A live process left in the profiling session or an unverified cleanup stops
further attempts. The profile log retains worker exits and SHMEM crash markers.

The project driver uses the Harness deadline from session start. Baseline
measurement, agent work and all profile attempts share the search window.
When only `session.final_reserve_seconds` remains, pytest stops the search
and checks whether the retained candidate can be independently retested.

The project driver asks the agent to evaluate multiple approaches before editing.
When pytest restarts Codex in an InferRSI session, it includes the latest
session feedback and bounded, redacted summaries from previous calls.
Repeated profile requests reuse evidence only for the same round, reference
epoch and retained source. A submission consumes that evidence even if the
candidate is rejected.

### Candidate errors in both test groups

Before requesting a measurement, both drivers check changed Python files
with Ruff in isolated mode. Syntax errors, new undefined names and new
references to unbound locals go back to the agent without using a round.
Both drivers check new top-level imports of vLLM submodules against the
installed package layout without loading the engine.
Optional imports and imports already present in the retained source are exempt.
Omni can reuse the current profile for these corrections. The packaged
driver gives each retry a fresh workspace containing the retained edits.

The drivers share traceback attribution and feedback. A measured candidate
failure uses one round and cannot replace the retained version. A Python
programming error or tensor input error must trace back to an edited line.
For failures inside `torch.nn`, the drivers track the nearest model call
site across PyTorch frames. A missing module or symbol must be named by the
failing import on the edited line.

An edit can also break an unchanged consumer in the same file. Qwen-Image
HTTP requires the same caller, failing frame, exception type and message
in both performance and accuracy startup logs for this case. It compares
message hashes locally and returns only the error type and source location.
The task binds both logs and the patch to the attempt. A single failed
launch at an unchanged line cannot establish this attribution.

Unrelated dependencies, out-of-memory errors and ambiguous runtime failures
still block the run. Omni also recognizes tensor device mismatches.
Its relay requires the agent
to restore the exact comparison parent and record a reason before resuming.
The next round profiles the retained version again. Missing evidence alone,
timeouts, unconfirmed cleanup and reference drift never authorize a retry.

If a packaged session is blocked with no pending work or unconfirmed cleanup,
the driver attempts to export the recorded steps before reporting the failure.
Step acceptance stays null when there are no assessed steps. The export
does not run a final retest or change the verdict.

### MiniCPM-o 4.5 on two Ascend 910B2 devices

With `NIGHTLY=1`, the real-agent group runs `minicpmo-4-5-agent-a2` by default.
It uses the rolling Omni image and the `910B2_2` queue.
The deployment hook owns allocation. The repository hook forwards its
comma-separated physical IDs. The upstream Turn configuration places the Thinker on device 1
and a Talker and Code2Wav replica on each device.

The Omni image installs `step-audio2==1.0.0` for the `cosyvoice2` classes loaded
from MiniCPM's `flow.yaml`. Do not install `stepaudio2-minicpmo` alongside it.
The offline build check imports the four flow classes, CAMPPlus, Whisper and
WavLM and runs a small English WER check. The dataset and scoring weights
use the shared Hugging Face cache at runtime.

The upstream two-card Turn case uses 1,088 English Seed-TTS requests at C64.
Keep speculative decoding and measure TTFT at the first streamed text delta.
Use the upstream two-device Turn deployment, including the benchmark's
KV cache settings and per-stage batch limits. The runner freezes these
settings for the local baseline, all candidates and the independent retest.
The `a3` in the upstream case name identifies the source workload.
The reference is measured on the same 910B2 pair as the candidates.
The agent aims to halve mean audio RTF.
The independent retest must reduce mean audio RTF by at least 5% against the
local baseline. Mean audio TTFP must not increase. Audio throughput and request
throughput must not decrease. Per-round profiling runs separately from timing.
The C64 runner scores all requests with Whisper large-v3 and WavLM base-plus
on logical NPU 0. After measurement, `quality.seed_tts_passed` checks every
scored sample against the committed initial baseline. Mean WER must not
increase and mean speaker similarity must not decrease. Missing scores or
incomplete request coverage block acceptance. This check reuses the same
receipts without launching the model again.
Each diagnostic replay disables scoring and skips the assertion
that the model accepted speculative tokens. Speculative decoding stays enabled.
The full C64 measurement requires token acceptance on the configured stage.
The driver profiles Thinker, Talker and Code2Wav one stage at a time on one
running service. Each stage receives the same eight-request replay
(`profiling.requests` per stage). Stopping a stage saves raw traces before
the next stage starts. Once upstream pytest exits and all stage reports
pass validation, the driver parses each worker separately with torch_npu.
`profiling.replicas` sets the expected worker count per stage and defaults
to one. All five workers must provide positive kernel time in the same
attempt. A collection or parsing failure retries the affected scenario once
within the original deadline. `profile-<evidence-id>.log` includes stage and
worker labels and bounded parser error excerpts. Timed runs omit profiling.
When `INFERRSI_E2E_PR_FORK`
is set, `minicpmo-4-5-agent-a2-publish` downloads only this experiment's
manifest and patch and publishes a draft independently of Qwen-Image.

### Qwen3-Omni 30B A3B on four Ascend 910B2 devices

During manual validation, set both `NIGHTLY=1` and `QWEN3_OMNI_CI=1` on a new
Buildkite build. With the temporary switch enabled, the uploader selects only
the shared image build, the Qwen3-Omni experiment and its conditional publication
step. It skips other models and the RSI Test group, regardless of `BENCHMARK_TASKS`.
Leave `QWEN3_OMNI_CI` unset for the regular Nightly run.
The `qwen3-omni-agent-a2` job shares the Omni image build and runs
the upstream `test_qwen3_omni_datasets_npu_async_prefix` Seed-TTS C32 case.
The upstream hardware label is A3. Measure the baseline and candidates on
the same four 910B2 devices. The Thinker uses logical devices 0 and 1,
Talker and Code2Wav share device 2, and Whisper and WavLM use device 3.
Keep async chunking, Thinker prefix caching and the upstream English
manifest and checksum. Use the shared model and dataset cache.

The four-round search targets half the baseline mean audio RTF. The
independent retest requires at least 5% lower mean RTF, no regression
in TTFP or either throughput, and complete WER and speaker similarity
coverage for all 1,088 samples with no quality regression. Only the eight
requests per stage in the separate profiling replay omit scoring. Expect
two Thinker workers and one each for Talker and Code2Wav. The
`qwen3-omni-agent-a2-publish` job uses the shared `INFERRSI_E2E_PR_FORK`
setting and only this experiment's artifacts.

### Packaged benchmarks in RSI Test

Both groups run pytest. The rolling project entry is `test_agent_optimization.py`.
The packaged entry is `test_benchmark_optimization.py`. For Qwen4 it invokes
`inferrsi benchmarks run qwen4-35b-ttft-npu prepare-baseline` and passes
the verified trial and service identity to the optimization session.

With `NIGHTLY=1`, both tasks below run by default. Set `BENCHMARK_TASKS`
to one task name to run only its four jobs, or to an empty string to skip
the packaged group. The Qwen4 search measures its own baseline.

Each task has four jobs. Strong uses the pipeline's `INFERRSI_CODEX_MODEL`,
weak uses the shared weak model in `test-nightly.yml`. Set different models.
Both need `INFERRSI_CODEX_BASE_URL` and access to the `YIBU_API_KEY` secret.
The controller owns the packaged session, up to four rounds and independent final.
Direct Codex gets the task, retained source and measurement feedback with
managed knowledge off. The RSI arm also retrieves guidance with Find and Read.
Both use the same task evaluator. Neither publishes an upstream PR.

Before measuring the baseline, both arms check that the read-only Codex shell
can find Git, Python and basic system tools by name. Only the image's Python
and system tool directories are added to the shell's search path.
The RSI arm also runs an offline `inferrsi find` against the mounted checkout
before loading the model. This checks Git 2.45+ and knowledge catalog access.
The probe discards the results and runs outside the optimization session.
Each round replays the retained source separately under Ascend msprof.
The replay covers startup as well as inference. Its summed operator durations
may overlap and are diagnostic only. The agent must cite the current evidence
ID before proposing a cumulative patch. Each job uploads a redacted agent log,
metrics with a stop reason, and a prefixed `round-profile-<round>.json` per replay.
The runner retries missing operator timings once and streams measurement logs.
A target hit does not stop search. All four rounds run before independent
retesting of the best retained candidate when the budget and execution permit.
If search is interrupted, only a session eligible for finalization with a
retained candidate can fall back to retesting. Pending work goes through
session recovery before continuing. Unconfirmed cleanup blocks further work.

The agent first returns a plain-text diagnosis of at most 4096 characters.
For each proposal the driver gives Codex a writable, disposable copy of
the retained source, with Git metadata outside the writable directory.
Codex edits the engine and supplies its hypothesis and strategy. The driver
generates the cumulative Git diff and encodes it as a Python string literal
in `candidate.py`. Each stage gets up to three attempts
within its original deadline. Overlong diagnoses, embedded patches, invalid
JSON, missing or blank fields and unchanged proposals trigger corrective
feedback before a round is submitted. The driver applies each proposed diff
to the original commit in a temporary Git index. A malformed diff or a tree
identical to the baseline or retained candidate goes back to the agent
without consuming a measurement round.

After three consecutive unchanged proposals the agent reanalyzes the current
profile and chooses a different optimization direction. The source has not
changed, so this uses the same trace. Each new measurement round still starts
with a fresh profile. Only RSI repeats the knowledge search and, when it finds
a match, reads guidance for the new diagnosis. The driver submits only the
references from the diagnosis that produced the edit.

Each round allows up to three directions with three edits attempted per
direction. Reanalysis and further edits share the first edit's one-hour
deadline and preserve the final retest reserve. The metrics record exhausted
directions in `empty_proposals`. If all directions produce no change, the
stop reason is `no_engine_changes`. The driver independently retests an
eligible retained candidate or leaves the run inconclusive if none exists.
Each job uploads a redacted `*_agent.log` alongside
its metrics, including rejected response diagnostics.

| Task | Queue | Preparation |
| --- | --- | --- |
| `vllm-omni-qwen-image-npu` | 910B4_1 | The CPU build prepares the packaged HTTP image. Each job loads the pinned snapshot from the shared HF cache and uses CPU offload. |
| `qwen4-35b-ttft-npu` | 910B4_2 | The image build resolves the installed vLLM-Ascend revision. Each job measures its own reference with the gates in `tests/e2e/qwen4_ttft/acceptance.json`. |

Each task has an independent CPU image build and SWR cache. Qwen4 uses the
dedicated A2 `qwen4-35b-a3b` image. The build checks the Qwen4 tool and
reasoning parsers and MoE config registration without allocating NPUs.
The Qwen4 build
records the pushed digest in Buildkite metadata. Its four jobs pull by digest
and pass the same immutable image identifier to the benchmark.
Each job saves benchmark metrics and observed Codex usage in
`buildkite-artifacts/<task>_<date>_<step>_optimization-metrics.json`.
For both RSI and Direct Codex, `rounds` is the count of settled rounds.
Each entry in `attempts` identifies the round, candidate, diagnostic profile,
selection outcome and evaluator verdict. Selection describes the decision at
that round and does not imply independent acceptance. Inspect
`attempts[].measurements[].benchmark_metrics` for the measured values.

- Qwen-Image records median `baseline_s` and `candidate_s`, percentage
  reduction, speedup, SSIM and PSNR.
- Qwen4 records `cases[]` by concurrency. Each case compares `baseline` and
  `candidate` TTFT, TPOT, end-to-end latency and Needle recall and includes
  `observed_speedup` and `ttft_improvement_pct`.

Rejected candidates retain their measurements. If the evaluator obtained no
measurements, the list is empty. The separate `final` object contains the
independent retest. Settled rounds remain in the report on handled failures.
When `session final` returns exit code 2 with a structured `blocked` status,
the driver still records the final assessment and exports the session before
failing the job. Check `session_state`, `final.reason` and the measured
values to distinguish a guardrail rejection from a missed performance target.

### Rolling vLLM-Omni group

The image uses vLLM-Omni main unless a reachable commit is supplied. Both
image builds read the Turbo suite repository and revision from the packaged
HTTP manifest. No Buildkite policy JSON or separate preparation run is needed.

The repository pre-command hook requests a Buildkite OIDC token for the
Omni project step. The mounted Git checkout must contain the exact commit
in the signed build claims. Pytest verifies the signature using Buildkite's
public keys, checks the job identity, and reads the step and its task from
that commit. Only trusted jobs on the infermatrixlab/inferrsi pipeline should
have access to the required secrets. The job must reach
`https://agent.buildkite.com/.well-known/jwks` and start the InferRSI session
before the two-hour token expires. Image pulls and model downloads count
toward this window. Missing or invalid identity stops automatic launch.

The driver prepares the intake and creates a temporary launch rule for that
job and scope. InferRSI checks the clean upstream main checkout, frozen
runner and launch scope. The rule file is removed after startup. The
authorization artifact records job provenance and digests without the token.
Local interactive sessions still use the regular project approval workflow.

After the independent retest passes, the test writes
`delivery/vllm-omni-optimization.patch`. Apply it with
`git apply -p2 <patch>` from a clean engine checkout at the recorded baseline
revision. Include the hardware, runtime, both scenarios and final evidence
in any upstream PR.

To publish from Buildkite, set `INFERRSI_E2E_PR_FORK` to a writable
`OWNER/vllm-omni` fork. After the independent retest and patch check pass, the
experiment job uploads the patch and a version 2 publication manifest with the
baseline revision, patch SHA-256, retest initiator and verified final measurements.
It also archives the final retest summary and the matched CI authorization
receipt without the policy contents. The dependent job on the `cpu` queue downloads
both files from that experiment step, verifies the patch, fetches the pinned
baseline and runs the publication script on the CPU runner using Python 3,
Git and the GitHub API. New draft PRs include the per-workload final retest
metrics, baseline and candidate values, signed changes, the retest initiator
and the Buildkite build link. It uploads
`<task>_<YYYYMMDD>_<experiment-step>_upstream-pr-url.txt` after opening or
finding the draft PR, using the experiment's original metrics prefix even
when publication runs the next day.
Concurrent jobs publishing the same patch can reuse an open draft PR with the
same fork branch and target branch. A closed or ready-for-review match is
reported by URL and the publication job fails.
The job downloads the patch and manifest into `buildkite-artifacts/` in
the checkout and writes the URL file there. Buildkite uploads only the URL
from the publication job. Downloaded files are removed by the next cleanup
of that checkout. The script removes its temporary Git checkout when it exits.

Retry the publication job to reuse the same accepted patch and its version 2
manifest. Earlier manifests require a new completed retest with the updated
experiment job. The job receives
`GH_TOKEN`, `INFERRSI_PR_GIT_NAME` and `INFERRSI_PR_GIT_EMAIL` as Buildkite Secrets.
Without a fork, Buildkite still retains the experiment artifacts.

Record the human contributor's explicit intent in `upstream_pr.contributor_intent`.
Include the outcome, highest-leverage variable, mechanism, and users served.
The experiment freezes these answers and gives them to the agent. The publisher
includes them in the draft PR. Review the launch digest when the intent changes.

## HunyuanImage 3.0 Distil on four Ascend 910B2 devices

On a Buildkite run with `NIGHTLY=1`, `hunyuan-image-3-agent-a2` runs the
[HunyuanImage task](hunyuan-image-3-agent.json) on `910B2_4` using the shared
Omni image. The queue must reserve four devices on one host. The task reuses
the [upstream INT8 DiT SP4 case](https://github.com/vllm-project/vllm-omni/blob/main/tests/dfx/perf/tests/test_hunyuan_image3_dit_sp4.json)
at C1 with two warmups and 16 random text-to-image requests, 1024×1024
resolution and eight steps. The A3 suffix identifies the upstream case.
Each run measures its own baseline on the allocated 910B2 devices.
The independent retest requires at least 5% lower mean HTTP E2E latency
and no throughput regression. Each diagnostic replay warms up one request before starting the profiler,
then captures two requests. The warmup report is kept outside the measured reports.
Both attempts request NPU Level0 by sending `experimental_config: null` to
`/start_profile`. This avoids Level1 kernel metadata collection at the 910
SHMEM barrier while preserving the copy engine. Level0 exposes fewer hardware
counters. Each worker still synchronizes its NPU around profiler start and stop.
Timed inference and image accuracy checks use the unmodified worker.
The first capture records tensor shapes. If collection fails, the existing retry
disables shape recording to help diagnose crashes during SHMEM communication.
Both attempts log the setting and require the same four workers and kernel timings.
After the server exits, the runner parses the four workers' raw Ascend traces
one at a time. Each worker must provide positive kernel timings.

After a verified candidate completes the retest, even if it misses the
performance target, the driver runs
[`test_hunyuan_image3_dit_tp4_it2i_online`](https://github.com/vllm-project/vllm-omni/blob/main/tests/e2e/accuracy/test_hunyuan_image3.py)
from the frozen upstream checkout against that candidate. It compares a
1280×720 BF16 TP4 edit with the upstream NPU reference using SSIM and PSNR.
This checks a separate image editing path. It does not establish pixel
equivalence for the timed INT8 generation workload. A separate CPU step builds the HunyuanImage
image from this build's shared Omni image. Qwen and MiniCPM use the shared
image directly, so a failed input download only blocks HunyuanImage.
The derived image stores the two
[upstream IT2I inputs](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0/tree/main/assets/demo_instruct_imgs)
in `/opt/inferrsi/hunyuan-inputs`. The builder rechecks its local BuildKit
cache across Omni revisions. For missing or invalid files it tries GitHub Raw
and then the GitHub Contents API,
validating SHA-256 before storing either file. The HunyuanImage job checks the
frozen `it2i.jsonl` URLs and cached bytes before measurement. The accuracy test
reads only these local inputs. If upstream changes them, review the URLs and
digests in `hunyuan_inputs.py` and rebuild the image.
The accuracy artifact records the scores, device profile, thresholds
and verdict. A mismatch between the metrics, pytest exit code and JUnit
result is inconclusive. Missing or unreadable failure logs are recorded
separately and do not change the quality verdict.

The step inherits the shared Omni agent sandbox and credentials. It follows
the group condition for all build sources. The separate Publish PR step runs
only when `INFERRSI_E2E_PR_FORK` is set to a nonempty value.

## Ascend A2 test container

Build the [E2E Dockerfile](../Dockerfile) from the repository root. The image
installs Codex, pytest and benchmark dependencies. Use `ASCEND_BASE_IMAGE` and `CODEX_VERSION` build args
when the approved task requires a different runtime.

```bash
docker build --build-arg ASCEND_BASE_IMAGE=<a2-runtime-image> \
  --build-arg VLLM_OMNI_COMMIT=<vllm-omni-commit-sha> -t inferrsi-agent-e2e:a2 tests/e2e
```

If the runner's PyPI downloads time out, pass an approved mirror via
`--build-arg PIP_INDEX_URL=<mirror-url>`.

Run the automated project driver through the trusted Buildkite steps.
The checkout and shared model cache are mounted by the queue presets.
For local optimization follow the project intake and approval instructions
in [the task intake guide](../../../docs/guides/task-intake.md).

## Buildkite Nightly

Set the pipeline's upload command to
`buildkite-agent pipeline upload .buildkite/pipeline.yml` and set
`NIGHTLY=1` for the scheduled or manually triggered build. Register a trusted
Linux A2 agent with Python 3 and PyYAML under queue `910B4_1`. The entry
pipeline expands the presets in `.buildkite/common/ci_mirror_hardwares.yml`
and uploads the Nightly steps. The `cpu` queue builds an ARM64 image from
`tests/e2e/Dockerfile`. Its runner needs native ARM64 or Docker ARM64 emulation.
The build step pushes an image tagged
with the Buildkite build ID. The test step waits for that push and pulls the
same tag through the Docker plugin and executes pytest directly.
After the test container exits, the A2 job removes its local build tag if no
container references the image. This leaves the registry tags and shared cache intact.
Each build imports and publishes an inline layer cache in the same SWR
repository. Keep the following tags available across builds.

| Job | Runtime or toolchain cache | Final image cache |
| --- | --- | --- |
| Omni | Included in the final image | `build-cache-arm64` |
| Qwen-Image HTTP | `build-cache-arm64-rsi-test-base` | `build-cache-arm64-rsi-test` |
| Qwen4 TTFT | `build-cache-arm64-qwen4-ttft-base` | `build-cache-arm64-qwen4-ttft` |

Each job uses its own intermediate image tag. The HTTP job caches verified
downloads and installs them offline. The standalone HTTP Dockerfile still
accepts pre-staged inputs by default. BuildKit also keeps pip downloads on
each builder. These downloads stay local even when image layers are shared
through SWR. A new builder can reuse published layers but needs to download
packages for a changed layer. If configured, `PIP_INDEX_URL` is passed as a
BuildKit secret. The Git upgrade runs after the expensive dependency steps.

Configure registry authentication on the agents. For Huawei Cloud SWR, inject
`SWR_USERNAME` and `SWR_PASSWORD` as host-side runner secrets. The `cpu`
preset includes SWR login. All A2 queue presets include Docker, SWR login
and local image cleanup. Set these secrets
with permissions appropriate for each job. Existing runner registry logins
also work when both secrets are unset. Set the image repository in the build
environment so it is available when the pipeline is uploaded. Device and
mount paths must match the assigned test agent.
The agent hook reserves one device for `910B4_1` and two devices for
`910B4_2` (Qwen4) or `910B2_2` (MiniCPM). The repository pre-command hook
exports the reserved IDs as `ASCEND_VISIBLE_DEVICES` so Ascend Docker Runtime
mounts those devices. CANN enumerates them using container-local IDs.
The hardware preset mounts the shared A2 model cache `/data/nvme1/models`
at `/opt/hf-cache`
and sets `HF_HOME` inside the container. All agents in the queue must expose the
same host cache path.

| Variable | Value |
| --- | --- |
| `INFERRSI_E2E_IMAGE_REPOSITORY` | Writable registry repository without a tag, such as `registry.example.com/inference/inferrsi-a2-e2e`. |
| `ASCEND_BASE_IMAGE` | Optional approved base image override. The Buildkite build defaults to `quay.io/atlas-ci/vllm-ascend:v0.36.0rc0`. |
| `INFERRSI_E2E_OMNI_COMMIT` | Optional full 40-character vLLM-Omni commit SHA. If unset, the build resolves the latest upstream `main` on every run. The same BuildKit builder can reuse Git objects from the previous shallow checkout. A missing or invalid cache triggers a fresh fetch. An older cached revision cannot replace the resolved commit. For a pinned commit the build also fetches upstream main's commit history for authorization. |
| `INFERRSI_CODEX_BASE_URL`, `INFERRSI_CODEX_MODEL` | API base URL and model ID for a custom Responses API provider. Set both to select the provider at runtime. |
| `HF_TOKEN` | Buildkite Secret for Hugging Face model downloads when the shared cache misses. |
| `YIBU_API_KEY` | Buildkite Secret used by the Codex agent's Yibu provider. |
| `INFERRSI_E2E_PR_FORK` | Optional fork, as `OWNER/vllm-omni`. When unset, the job exports a patch. |
| `GH_TOKEN`, `INFERRSI_PR_GIT_NAME`, `INFERRSI_PR_GIT_EMAIL` | Buildkite Secrets declared only by the publishing job selected when `INFERRSI_E2E_PR_FORK` is set. The identity supplies Author, Committer and DCO sign-off in the resulting commit. |

The project session calls `inferrsi benchmarks run omni-http-e2e` for snapshot
measurement, measured request and quality checks, and the diagnostic replay. The task
keeps its upstream case selection and per-scenario acceptance in the frozen protocol.

Metric JSON filenames use `<task>_<YYYYMMDD>_<step>_<report>.json`. The task
is the JSON filename without its extension. The date is fixed at test start
in Beijing time (UTC+8). Local runs without a Buildkite step key omit the
step segment. The publication manifest keeps its fixed name `publication.json`.

Both job types write `timing` in `*_optimization-metrics.json`, including on
handled failures. `total_seconds` covers the test run, excluding image build
and artifact upload. `optimization_seconds` covers agent work and orchestration
outside timed measurement calls. `performance_seconds` is the sum of
`baseline_seconds`, `round_seconds`, `resume_seconds` and `final_seconds`,
including service startup and cleanup. Do not add this subtotal twice.
Separate fields cover profiling, standalone accuracy, export and other work.
The ordered `events` list records exclusive seconds per call. Accuracy performed
inside a packaged evaluator is included in its measurement time.
The Omni report contains hash-verified upstream scalar measurements from the baseline, rounds
and final retest, along with per-scenario percentage changes and ratios. The final
speedup is the smallest primary metric ratio across verified accepted retest
samples. A latency ratio divides baseline time by candidate time. The report
also includes the Benchmark step-acceptance summary.
`*_agent-usage.json` records observed Codex input, cached input and output tokens
across completed turns. It reports partial coverage and leaves the complete
session total unset when a started turn has no usage. Both Omni and RSI Test
upload redacted logs as `<task>_<YYYYMMDD>_<step>_agent.log` using the same
prefix as the corresponding optimization metrics.

A task's optional `profiling` section enables a separate baseline diagnostic run.
Its `requests` field caps diagnostic requests per load point. The diagnostic
runner sets warmups to zero so these are the only captured requests. Profile summaries
are passed to the agent before the first candidate. Each run freezes the selected profile settings.

Buildkite Secret access policies control access for the scheduled and manual
jobs. Grant scheduled builds from protected `main` access to HF,
Yibu and SWR Secrets. To test a trusted PR, temporarily add its exact
`refs/pull/<number>/head` branch, the `ui` build source and an authorized
creator or team to those Secrets. Start the manual build with `NIGHTLY=1`
and leave `INFERRSI_E2E_PR_FORK` unset. Remove the temporary access entries
after testing. Keep GitHub publication credentials scoped to protected main.
The selected job uploads the accepted patch and PR URL when available.
