# Agent optimization E2E

The test starts an InferRSI project session from the configured baseline.
A real agent diagnoses the baseline, submits candidates and requests
an independent final retest. Pytest requires a verified binding between the
selected candidate and the final result, and requires the frozen gates to pass.
The agent submits `round` and `final` requests through a local relay. The pytest
process runs those InferRSI commands with access to the NPU, while Codex edits
the candidate in its workspace sandbox.

Use the checked-in `qwen-image-21-turbo-agent.json` directly. Pytest looks for
vLLM-Omni at `/workspace/vllm-omni`, under the working directory or InferRSI
repository, then next to the InferRSI repository. For other locations, set
`INFERRSI_E2E_PROJECT`. Pytest creates a temporary run directory and generates
`intake.json`, `acceptance.yaml`, the protocol, and the reference guard in that
directory. The local acceptance file supplies the gates without a GitHub Issue.

| Key | Value |
|---|---|
| `reference_guard` | Reference freshness policy staged by the driver. |
| `omni_bench` | Dataset identity, upstream pytest case names, metric directions and performance gate. The driver freezes these settings with the protocol. |
| `prompt` | Task-specific instructions sent to the optimization agent. |
| `platform` | Optional required Python platform, such as `linux`. |
| `session` | Managed campaign source includes, instructions, workload, sampling and budget. The driver supplies the Omni Bench metric and quality contract, plus the checkout, intake, protocol and commands. |
| `intake` | Task objective, framework, optimization plane and backend. The driver supplies shared intake fields from the session and benchmark settings. |
| `agent_command` | Argv for a real agent that reads the prompt from stdin and runs in the editable checkout. |
| `agent_timeout_seconds` | Optional override for the agent process timeout. Managed runs default to `session.max_minutes` converted to seconds. |
| `model` | Hugging Face `repo_id` and optional `revision`. The test reuses or downloads one snapshot and supplies it as `INFERRSI_E2E_MODEL_SNAPSHOT`. |
| `device` | Device `model` and positive integer `count` for managed runs. The test derives the RSI device scope from these fields. The runner allocates the devices. |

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
and request throughput with the verified local baseline. Both drivers read
the primary metric, final improvement floor and regression tolerance from
`omni_bench.performance_gate`. Every scenario must meet the primary floor
and every metric must stay within the regression tolerance.
The quality phase checks that the frozen pytest cases collect. The
measurement phase requires complete, successful requests at both scenarios.
Image quality requires a separately approved evaluation.

The exploratory session requires a zero per-step floor. A candidate must
strictly improve the retained score. The score is one plus the smallest
positive fractional primary gain when all scenarios improve within the
guardrails, and one otherwise. The frozen `protocol.target_value` applies
the configured floor to the independent final retest against the original
baseline. Diagnostic profiles are collected separately before each edit.
Both drivers collect diagnostic traces one scenario at a time. If pytest fails,
a report is incomplete or the kernel timings are unusable, only the affected
scenario gets one replay within the original deadline. A second failure
stops the run. The profile log includes profiler warnings and errors plus
redacted pytest output from the retry. Timed measurements never use this retry.

Both drivers ask the agent to evaluate multiple approaches before editing.
When pytest restarts Codex in an InferRSI session, it includes the latest
session feedback and bounded, redacted summaries from previous calls.
Repeated profile requests reuse evidence only for the same round, reference
epoch and retained source. A submission consumes that evidence even if the
candidate is rejected. Both image variants fetch full revision history.

Direct Codex can use up to three agent calls per retained snapshot if the
agent returns no new patch. Retries start from a clean copy of that snapshot
and reuse its profile. Only measured candidates consume round slots.
The driver passes the last eight attempts with redacted summaries and
measured outcomes to subsequent calls. Empty attempts still spend wall time
and tokens. Compare agent costs separately from measured candidate counts.
After three empty attempts, it stops searching and retests the best available patch, if any.

### Nightly comparison

The rolling group uses the current upstream main by default with the 0.35
image. The three RSI Test jobs share a pinned checkout and the compatible
0.31.0 image matching the baseline's NPU CI Dockerfile. The pinned jobs
share the dependency constraints in `tests/e2e/direct-codex-constraints.txt`.
Each job requests one card. The runner reserves distinct cards
and waits when none are available. The four jobs may run concurrently.

The pinned fork is a common starting point for the three RSI Test jobs.
Compare each candidate only against its own measured baseline. Results from
this fork cannot establish a gain on current upstream main. Record the approved
reference, its owner and the measured revision before publishing any claim.

| Job | CI rule |
| --- | --- |
| Rolling image build and agent | `qwen-a2-nightly` |
| Pinned image build and both InferRSI agents | `qwen-a2-baseline` |
| Direct Codex | `qwen-a2-direct-codex` |

Both CPU image builds and all four Qwen tests read the same `INFERRSI_E2E_CI_POLICY_JSON` secret (schema version 1).
The CPU builds require Python 3 and access to this secret. They read `upstream_repository` and
`upstream_ref` (default `refs/heads/main`) from the selected rule and pass only
the public HTTPS URL and branch name from that rule to Docker. Include the mirror prefix in that URL when using a mirror.
Direct Codex selects `rules.qwen-a2-direct-codex` via `INFERRSI_E2E_CI_RULE`.
Set `enabled` and `expires_at` on that rule.
Choose exactly one of `inferrsi_branch` (all commits on that trusted branch)
or `inferrsi_commit` (one revision). Restrict build sources and creators
through Buildkite Secret access policies. The RSI Test jobs share the full
vLLM-Omni SHA in `INFERRSI_E2E_OMNI_COMMIT`. Direct Codex verifies that the
image checkout matches this SHA and that it is reachable from the selected
branch recorded in the image. All three jobs share the image source declared
in `qwen-a2-baseline`. Direct Codex checks the checkout's origin and branch
against that rule. Optional source fields on the direct rule must also match.
Use the launch scope from the pinned baseline's own preflight, set `upstream_repository` to the
exact RSI Test Git URL and `upstream_ref` to
`refs/heads/baseline/qwen-image-2.1-turbo-basic-1024`. Rules without
`upstream_ref` continue to require upstream main. Branch authorization trusts pipeline
changes on that branch, including changes to the selected upstream SHA.

Direct Codex caps each baseline, candidate and retest measurement at the
smaller of `session.evaluation_timeout_seconds` and the remaining phase budget.
Profiling and agent edits share the search deadline.

Direct Codex runs three independent baseline/candidate pairs in AB/BA/AB
order. It compares the median per-sweep metrics. Baseline spread is the range
divided by the median for each scenario's primary metric. If the largest
spread exceeds the improvement floor, every scenario must beat that spread
or the verdict is INCONCLUSIVE. See `*_direct-final.json` for the samples or
interruption reason and `*_optimization-metrics.json` for the shared summary.

```bash
export INFERRSI_TEST_AGENT_TASK=tests/e2e/task/qwen-image-21-turbo-agent.json
export INFERRSI_E2E_PROJECT=/work/vllm-omni
INFERRSI_E2E_PREPARE_INTAKE=1 python -m pytest -sv --basetemp=/tmp/inferrsi-e2e tests/e2e/test_agent_optimization.py
# Supply a trusted policy containing the prepared launch digest.
INFERRSI_E2E_CI_RULE=qwen-a2-nightly INFERRSI_E2E_CI_POLICY_JSON="$(cat /path/to/ci-policy.json)" \
  python -m pytest -sv --basetemp=/tmp/inferrsi-e2e tests/e2e/test_agent_optimization.py
```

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

On a manual Buildkite run with `NIGHTLY=1`, `hunyuan-image-3-agent-a2` runs the
[HunyuanImage task](hunyuan-image-3-agent.json) on `910B2_4` using the shared
Omni image. The queue must reserve four devices on one host. The task reuses
the [upstream INT8 DiT SP4 case](https://github.com/vllm-project/vllm-omni/blob/main/tests/dfx/perf/tests/test_hunyuan_image3_dit_sp4.json)
at C1 with two warmups and 16 random text-to-image requests, 1024×1024
resolution and eight steps. The A3 suffix identifies the upstream case.
Each run measures its own baseline on the allocated 910B2 devices.
The independent retest requires at least 5% lower mean HTTP E2E latency
and no throughput regression. Each round profiles two separate requests.

After a verified candidate completes the retest, even if it misses the
performance target, the driver runs
[`test_hunyuan_image3_dit_tp4_it2i_online`](https://github.com/vllm-project/vllm-omni/blob/main/tests/e2e/accuracy/test_hunyuan_image3.py)
from the frozen upstream checkout against that candidate. It compares a
1280×720 BF16 TP4 edit with the upstream NPU reference using SSIM and PSNR.
This checks a separate image editing path. It does not establish pixel
equivalence for the timed INT8 generation workload. The runner needs access
to the two input images referenced by the upstream `it2i.jsonl`.
The prefixed `accuracy.json` records the scores, device profile, thresholds
and verdict.

Use the existing CI policy with a separate `hunyuan-image-3-910b2` rule
bound to the prepared task and the same upstream source as the rolling
image. Leave `INFERRSI_E2E_PR_FORK` empty. Scheduled HunyuanImage runs and
its upstream publisher are disabled under [the scope decision](https://github.com/InferMatrixLab/InferRSI/issues/1753#issuecomment-7911321614).

On 910B2, the Ascend expert-parallel selector calls `get_num_experts()`
during warmup. The upstream diffusion configuration must support that
call before the C1 baseline can run. A failed warmup leaves the result
**INCONCLUSIVE**.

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

Run on an Ascend A2 host with a compatible driver and one reserved NPU.
Set `A2_DEVICE_IDS` to the reserved device ID. The device and driver
mounts follow the [vLLM-Omni NPU container guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/npu/).
Mount the InferRSI checkout and a persistent Hugging Face cache. Use a writable
vLLM-Omni checkout in the image or mount one for local testing.
Provide agent authentication through the runner environment without storing
credentials in the image or task JSON.
The per-container seccomp and AppArmor options below allow Bubblewrap to create
its user and mount namespaces on the trusted A2 runner. Codex still applies its
workspace sandbox to agent commands.

```bash
: "${A2_DEVICE_IDS:?Set the reserved Ascend A2 device IDs}"
IFS=, read -r -a ids <<< "$A2_DEVICE_IDS"
devices=()
for id in "${ids[@]}"; do
  devices+=(--device "/dev/davinci$id")
done
docker run --rm --shm-size=64g "${devices[@]}" \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  -e CANHAZGPU_HOST_SOCKET=/run/canhazgpu/host.sock \
  --mount type=bind,src=/run/canhazgpu,dst=/run/canhazgpu \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount "type=bind,src=$PWD,dst=/workspace/inferrsi,readonly" \
  --mount "type=volume,src=inferrsi-hf-cache,dst=/opt/hf-cache" \
  -e HF_HOME=/opt/hf-cache \
  -e HF_TOKEN \
  -e YIBU_API_KEY -e INFERRSI_CODEX_BASE_URL -e INFERRSI_CODEX_MODEL \
  -e INFERRSI_TEST_AGENT_TASK=/workspace/inferrsi/tests/e2e/task/qwen-image-21-turbo-agent.json \
  -e INFERRSI_E2E_PREPARE_INTAKE \
  -e INFERRSI_E2E_CI_POLICY_JSON -e INFERRSI_E2E_CI_RULE \
  inferrsi-agent-e2e:a2 \
  python3 -m pytest -sv --basetemp=/tmp/inferrsi-e2e tests/e2e/test_agent_optimization.py
```

CI can execute the same command against a prebuilt image. The image uses the
mounted InferRSI source so each job tests its own checkout. Task model weights
are resolved at runtime and reused through the mounted cache.

## Buildkite Nightly

Set the pipeline's upload command to
`buildkite-agent pipeline upload .buildkite/pipeline.yml` and set
`NIGHTLY=1` for the scheduled or manually triggered build. Register a trusted
Linux A2 agent with Python 3 and PyYAML under `910B4_1` for Qwen.
The manual HunyuanImage task needs an agent under `910B2_4`. The entry
pipeline expands the presets in `.buildkite/common/ci_mirror_hardwares.yml`
and uploads the Nightly steps. The `cpu` queue builds an ARM64 image from
`tests/e2e/Dockerfile`. Its runner needs native ARM64 or Docker ARM64 emulation.
The build step pushes an image tagged
with the Buildkite build ID. The test step waits for that push and pulls the
same tag through the Docker plugin and executes pytest directly.
After the test container exits, the A2 job removes its local build tag if no
container references the image. This leaves the registry tags and shared cache intact.
The build also publishes an inline layer cache under the shared
`build-cache-arm64` tag in the same repository. Subsequent CPU runners can
reuse matching layers from that tag. Keep it available for future builds.
Configure registry authentication on the agents. For Huawei Cloud SWR, inject
`SWR_USERNAME` and `SWR_PASSWORD` as host-side runner secrets. The `cpu`, `910B4_1` and
`910B2_4` presets run the repository's SWR login plugin before their commands,
including the CPU publication step. Set these secrets
with permissions appropriate for each job. Existing runner registry logins
also work when both secrets are unset. Set the image repository in the build
environment so it is available when the pipeline is uploaded. Device and mount paths must match
the assigned test agent.
The host hook reserves one device for Qwen or four devices for HunyuanImage.
The repository pre-command hook passes the reserved physical IDs through
`ASCEND_VISIBLE_DEVICES`. CANN enumerates the mounted devices locally.
The hardware preset mounts the shared A2 model cache `/data/nvme1/models`
at `/opt/hf-cache`
and sets `HF_HOME` inside the container. All agents in the queue must expose the
same host cache path.

| Variable | Value |
| --- | --- |
| `INFERRSI_E2E_IMAGE_REPOSITORY` | Writable registry repository without a tag, such as `registry.example.com/inference/inferrsi-a2-e2e`. |
| `ASCEND_BASE_IMAGE` | Optional approved base image override. The Buildkite build defaults to `quay.io/atlas-ci/vllm-ascend:v0.35.0`. |
| `INFERRSI_E2E_OMNI_COMMIT` | Optional full 40-character vLLM-Omni commit SHA. If unset, the build resolves the latest upstream `main`. For a pinned commit the build also fetches upstream main's commit history for authorization. |
| `INFERRSI_E2E_CI_POLICY_JSON` | Rule collection shared by all four Qwen jobs. Grant access through Buildkite Secret access policies. |
| `INFERRSI_CODEX_BASE_URL`, `INFERRSI_CODEX_MODEL` | API base URL and model ID for a custom Responses API provider. Set both to select the provider at runtime. |
| `HF_TOKEN` | Buildkite Secret for Hugging Face model downloads when the shared cache misses. |
| `YIBU_API_KEY` | Buildkite Secret used by the Codex agent's Yibu provider. |
| `INFERRSI_E2E_PR_FORK` | Optional fork, as `OWNER/vllm-omni`. When unset, the job exports a patch. |
| `GH_TOKEN`, `INFERRSI_PR_GIT_NAME`, `INFERRSI_PR_GIT_EMAIL` | Buildkite Secrets declared only by the publishing job selected when `INFERRSI_E2E_PR_FORK` is set. The identity supplies Author, Committer and DCO sign-off in the resulting commit. |

The project session calls `inferrsi benchmarks run omni-http-e2e` for snapshot
measurement, upstream pytest collection and the diagnostic replay. The task
keeps its upstream case selection and per-scenario acceptance in the frozen protocol.

Metric JSON filenames use `<task>_<YYYYMMDD>_<step>_<report>.json`. The task
is the JSON filename without its extension. The date is fixed at test start
in Beijing time (UTC+8). Local runs without a Buildkite step key omit the
step segment. The publication manifest keeps its fixed name `publication.json`.

The Buildkite test job uploads `*_optimization-metrics.json` after campaign export.
It contains hash-verified upstream scalar measurements from the baseline, rounds
and final retest, along with per-scenario percentage changes and ratios. The final
speedup is the smallest primary metric ratio across verified accepted retest
samples. A latency ratio divides baseline time by candidate time. The report
also includes the Benchmark step-acceptance summary.
`*_agent-usage.json` records observed Codex input, cached input and output tokens
across completed turns. It reports partial coverage and leaves the complete
session total unset when a started turn has no usage. The raw agent log still
goes through the existing redaction path.

A task's optional `profiling` section enables a separate baseline diagnostic run.
Its `requests` field caps diagnostic requests per load point. The diagnostic
runner sets warmups to zero so these are the only captured requests. Profile summaries
are passed to the agent before the first candidate. Changing this section changes
the frozen launch inputs, so prepare and review the launch digest again.

Prepare the launch with `INFERRSI_E2E_PREPARE_INTAKE=1` in an A2 container using
the job's paths and options. The job selects a named rule from the appropriate
Buildkite Secret. Use `schema_version: 1` and a `rules` mapping. Each rule
specifies `enabled` and `expires_at` as a UTC timestamp or explicit `null`.
Set `enabled: false` to revoke a rule.

- **Rolling rule.** Set `qwen-a2-nightly.launch_scope_sha256` to the reviewed
  `ci_launch_scope_sha256` and set `upstream_repository` to the trusted Git
  repository URL. Leave `INFERRSI_E2E_OMNI_COMMIT` unset to use the current
  upstream main commit, or set it to a specific commit reachable from upstream
  main. Both use the same rule. RSI checks the clean checkout against the
  build-time main history and freezes the actual source and runner. The selected
  case configuration and the rest of the launch constraints stay bound.
  Refresh the authorization when those constraints change.
- **Fixed rule.** To review a single resolved launch, use `launch_sha256` with
  the reviewed `ci_launch_sha256` and pin `INFERRSI_E2E_OMNI_COMMIT`.

Buildkite Secret access policies control access for the scheduled and manual
jobs. Grant scheduled builds from protected `main` access to the policy, HF,
Yibu and SWR Secrets. To test a trusted PR, temporarily add its exact
`refs/pull/<number>/head` branch, the `ui` build source and an authorized
creator or team to those Secrets. Start the manual build with `NIGHTLY=1`
and leave `INFERRSI_E2E_PR_FORK` unset. Remove the temporary access entries
after testing. Keep GitHub publication credentials scoped to protected main.
The selected job uploads the accepted patch and PR URL when available.
