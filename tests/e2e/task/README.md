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

### Nightly comparison

The rolling group uses the current upstream main by default with the 0.35
image. The three RSI Test jobs share a pinned checkout and the compatible
0.34 image. Each job requests one card. The runner reserves distinct cards
and waits when none are available. The four jobs may run concurrently.

Set `INFERRSI_E2E_DIRECT_CODEX_POLICY_JSON` with `schema_version` 1, `enabled`
and `expires_at`.
Choose exactly one of `inferrsi_branch` (all commits on that trusted branch)
or `inferrsi_commit` (one revision). Restrict build sources and creators
through Buildkite Secret access policies. The RSI Test jobs share the full
vLLM-Omni SHA in `INFERRSI_E2E_OMNI_COMMIT`. Direct Codex verifies that the
image checkout matches this SHA and that it is reachable from the upstream
main history recorded in the image. Branch authorization trusts pipeline
changes on that branch, including changes to the selected upstream SHA.

Direct Codex runs three independent baseline/candidate pairs in AB/BA/AB
order. It compares the median per-sweep metrics. Baseline spread is the range
divided by the median for each scenario's primary metric. If the largest
spread exceeds the improvement floor, every scenario must beat that spread
or the verdict is INCONCLUSIVE. See `direct-final.json` for the samples or
interruption reason and `optimization-metrics.json` for the shared summary.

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
`upstream-pr-url.txt` after opening or finding the draft PR.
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
Linux A2 agent with Python 3 and PyYAML under queue `910B4_1`. The entry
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
`SWR_USERNAME` and `SWR_PASSWORD` as host-side runner secrets. The `cpu` and
`910B4_1` presets run the repository's SWR login plugin before their commands,
including the CPU publication step. Set these secrets
with permissions appropriate for each job. Existing runner registry logins
also work when both secrets are unset. Set the image repository in the build
environment so it is available when the pipeline is uploaded. Device and mount paths must match
the assigned `910B4_1` test agent.
The agent hook reserves one Ascend device. The repository pre-command hook
exports the reserved ID as `ASCEND_VISIBLE_DEVICES` so Ascend Docker Runtime
mounts that device. The A2 job lets CANN enumerate the single mounted NPU
using its container-local device ID.
The hardware preset mounts the shared A2 model cache `/data/nvme1/models`
at `/opt/hf-cache`
and sets `HF_HOME` inside the container. All agents in the queue must expose the
same host cache path.

| Variable | Value |
| --- | --- |
| `INFERRSI_E2E_IMAGE_REPOSITORY` | Writable registry repository without a tag, such as `registry.example.com/inference/inferrsi-a2-e2e`. |
| `ASCEND_BASE_IMAGE` | Optional approved base image override. The Buildkite build defaults to `quay.io/atlas-ci/vllm-ascend:v0.35.0`. |
| `INFERRSI_E2E_OMNI_COMMIT` | Optional full 40-character vLLM-Omni commit SHA. If unset, the build resolves the latest upstream `main`. For a pinned commit the build also fetches upstream main's commit history for authorization. |
| `INFERRSI_E2E_OMNI_GIT_URL` | Optional trusted vLLM-Omni Git mirror URL reachable from the build worker and Docker build network. It must support fetching the selected commit by SHA. |
| `INFERRSI_E2E_CI_POLICY_JSON` | Rule collection used by the Qwen job. Grant access through Buildkite Secret access policies. |
| `INFERRSI_CODEX_BASE_URL`, `INFERRSI_CODEX_MODEL` | API base URL and model ID for a custom Responses API provider. Set both to select the provider at runtime. |
| `HF_TOKEN` | Buildkite Secret for Hugging Face model downloads when the shared cache misses. |
| `YIBU_API_KEY` | Buildkite Secret used by the Codex agent's Yibu provider. |
| `INFERRSI_E2E_PR_FORK` | Optional fork, as `OWNER/vllm-omni`. When unset, the job exports a patch. |
| `GH_TOKEN`, `INFERRSI_PR_GIT_NAME`, `INFERRSI_PR_GIT_EMAIL` | Buildkite Secrets declared only by the publishing job selected when `INFERRSI_E2E_PR_FORK` is set. The identity supplies Author, Committer and DCO sign-off in the resulting commit. |

The project session calls `inferrsi benchmarks run omni-http-e2e` for snapshot
measurement, upstream pytest collection and the diagnostic replay. The task
keeps its upstream case selection and per-scenario acceptance in the frozen protocol.

The Buildkite test job uploads `optimization-metrics.json` after campaign export.
It contains hash-verified upstream scalar measurements from the baseline, rounds
and final retest, along with per-scenario percentage changes and ratios. The final
speedup is the smallest primary metric ratio across verified accepted retest
samples. A latency ratio divides baseline time by candidate time. The report
also includes the Benchmark step-acceptance summary.
`agent-usage.json` records observed Codex input, cached input and output tokens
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

## Recheck a Qwen-Image A2 report offline

Run the reader from a trusted checkout at the authorized verifier revision.
Use the current pin obtained **independently** from the protected resolver and
fetch the Check Run from the authorized repository at the PR HEAD:

```sh
python -I tests/e2e/a2_review.py pin.json check.json
```

The reader checks the Buildkite App, Check ID, HEAD and exact build and
publishing-job URL before comparing the report digest. It recomputes the
baseline medians and both scenarios using this checkout's frozen task and
Benchmark gate. Exit 0 prints the verified summary for either `PASS` or `FAIL`.
Exit 2 means `INCONCLUSIVE`; a successful Check means report delivery, not
experimental success. Quality means upstream pytest collection only.

### Producing a pin in the protected process

`a2_collect.resolve` is an offline reconciliation step, not a trust service.
It accepts three independently authenticated inputs and read-only roots on an
immutable job snapshot. See `_protected_inputs`, `_snapshot` and
`test_resolve_protected_record_and_recheck` in `../test_a2_review.py` for
executable fixtures. Never take the pin or any protected input from the PR,
its checkout, Check output, a comment or an artifact's self-description.

```python
pin, output, originals = resolve(
    authorization, build, origin, receipts=receipts, export=export, session=session,
)
```

- `authorization`: the **current active** grant for a reviewer-required A2
  invitation, including its ID, repository, PR, HEAD, verifier commit, specific
  build, pipeline, App ID, publisher step, approved policy and launch hashes,
  upstream revision and workload. The grant does not choose a historical job.
- `build`: the designated [Buildkite build](https://buildkite.com/docs/apis/rest-api/builds)
  with the default latest jobs, **not** a list filtered to successes. Each step
  must have exactly one effective successful script job, not a superseded job.
  Attempt is one plus `retries_count` (null means the first execution).
  A pending, failed or ambiguous retry invalidates the old pin.
- `origin`: a protected dispatcher record for that grant and build. Capture
  the protected main definition SHA, actual clean checkout SHA and build
  commit outside PR control. Bind the effective experiment job and attempt,
  distinct evidence publisher job, Check Run ID and private manifest digest.
  This is not the upstream patch publisher. Compute `originals_sha256` at
  capture as SHA-256 of sorted compact JSON mapping each original's relative
  name to its SHA-256 hex digest. Authenticate that record separately.
- The resolver verifies the retained intake decision, launch digest, optional
  rolling scope, frozen benchmark, diagnostic profile and upstream workload.
  Both receipts must identify the experiment job. It checks the initial
  reference and last final observation against the original measurement
  bytes and exported result. Counts come from `benchmark_metrics`; warmups
  are configured, not an independently measured count.

Keep `originals`, session files and dispatcher metadata private. Only `output`
may be displayed in the Check, with the same `summary` projected to discussion.
A copied summary never authenticates a result. Serve `pin` separately via the
protected channel only after reconciling delivery. Refresh all three inputs
before use and invalidate the previous pin on any error, revocation or retry.
An offline file pair cannot prove freshness or authenticate its own issuer.
This interface neither fetches credentials nor wires a production pipeline,
artifact upload, Check publication, review resumption or release decision.
