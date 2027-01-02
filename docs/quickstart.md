# Quickstart

This release uses CLI args and a **local executor on a prepared machine**. Install it directly on the remote machine where the target engine already works. It does not set up models, CUDA/ROCm/CANN, services, SSH workers or autonomous Agents.

## Agent setup

**No experiment machine required.** To list benchmarks, skip SSH unless the
user explicitly requests a connection. Don't ask for a machine, download
weights, allocate devices or start task intake, a campaign or an experiment.

1. Identify the client and check for an enabled InferRSI plugin. If the user
   requested a connection, also check for an existing connection Skill.
   Ask for any missing details in one question. Follow the client's guide:
   [Codex](guides/plugins/codex-plugin.md#install-from-the-release-zip),
   [DeepSeek Harness](guides/plugins/dsh-plugin.md),
   [WorkSwarm](guides/plugins/workswarm-plugin.md#download-and-install) or
   [Antigravity](guides/plugins/antigravity-plugin.md#build-and-install).
2. For a fresh Codex install, get the plugin ZIP and `SHA256SUMS` from the
   [latest stable release](https://github.com/InferMatrixLab/InferRSI/releases/latest).
   Verify the ZIP against its entry before import. Stop on a missing or
   mismatched checksum. `codex plugin add` doesn't take ZIP paths. If the
   client needs a manual step, report setup as pending and give only the next
   action, such as importing the verified ZIP in a client with archive support.
3. Once the client recognizes the enabled Skill, use **its** launcher with
   Python 3.10+ (start a new conversation if needed). For Codex, substitute
   the installed plugin root, not a checkout or an unpacked download:

   ```text
   python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" --plugin-info
   python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" benchmarks list
   ```

   Report the version and one task name from the output. If either command
   fails, show where it stopped. Listing tasks does not run them.

### Optional: check an existing machine

Replace the prompt's last sentence with “Check my SSH alias `<SSH_ALIAS>`
and remember it if successful.” This is a check by your coding agent, not
an InferRSI SSH worker or a change to the local executor.

Reuse the agent's connection tool or private Skill. Check only the specified
alias with a read-only command and strict host key verification. Never ask
for passwords or private keys, edit SSH configuration or `known_hosts`, or
fall back to local execution. On an unknown or changed host key, authentication
failure or disconnect, report the error and stop. Leave existing records intact.

Only after success and with explicit permission, remember **just the alias**
in the user's private Skill directory. If the directory is unknown, include
it in the question above; without a confirmed location, don't save anything.
If there is no existing Skill, adapt this `SKILL.md` template to the client:

```markdown
---
name: check-machine
description: Recheck the saved SSH alias when the user requests it.
---
Use the existing SSH tool to run a read-only identity check on `<SSH_ALIAS>`
only. Require a trusted host key. On failure, stop. Never update SSH files,
request credentials or run the check locally.
```

Give the user the absolute Skill path. In a new conversation, use only the
alias and that path to load the Skill and recheck the same target. If the
client can't find the Skill, say so and stop. After a successful check,
confirm the [target checkout and workload](#real-remote-experiment) and
[quality criteria](#establish-acceptance-criteria) before any later experiment.

## Install and smoke

Build from a clean checkout with Python 3.10+ and Git 2.45+. The build verifies
skill sources against the checked-out commit.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
inferrsi --help
inferrsi doctor --repo . --repo-type vllm_omni --backend cpu
```

With older Git or offline, replace `.` with the path to a
[release wheel](https://github.com/InferMatrixLab/InferRSI/releases). Installing
a wheel needs no Git. Stage dependencies locally for offline use. For offline
`find`, use a wheel with a knowledge snapshot or a full checkout.

To rebuild without Git, replace `.` with a sealed setuptools sdist built with
`python -m build --sdist` from a clean checkout. The build verifies the skill
library digest in the sdist. GitHub's automatic source archives lack this
digest and can omit skill files.

The base install supports `read --task <task-id>`, `find`, Case reads and
package-only knowledge operations. PyYAML is a core dependency, so it also supports
commands that parse skill frontmatter, including direct reads from a checkout or a
custom skill root, and the read-only [YAML task file](guides/task-input.md) commands
`inferrsi task validate|preview`. The `skills` extra remains as a compatibility alias.

For the maintained model examples, see [Qwen B300](field-notes/qwen-image-2.1-turbo-b300.md)
and [Qwen Ascend](field-notes/qwen-image-2.1-turbo-ascend.md). Continue below for the generic
benchmark/quality command contract; set the acceptance threshold from your plan.

## MLX discovery and source knowledge

On the target checkout, use its existing repo type to probe Apple Silicon and
list MLX dependency records in the installed catalog. A catalog without MLX
records returns an empty list.

```bash
inferrsi doctor --repo . --repo-type vllm_omni --backend mlx
inferrsi knowledge find --records --tier dependency --repo-type mlx --backend mlx --json
```

The probe reads chip and package metadata. See the
[MLX discovery options and limits](guides/operations.md#discover-mlx-hardware--doctor---backend-mlx).

## Discover knowledge and skills

For an inference engineering task, select the [primary skill for the user's
goal](guides/knowledge/knowledge-layout.md#seven-deliverables), run `inferrsi read --task <task-id>`
and read the returned procedure before searching. For example, when inference
succeeds but output quality regresses, load `inferrsi read --task task-accuracy`.
Use the observed run to choose supporting evidence. Standalone `find` ranks
supporting skills, imported records and casebook entries together:

```bash
inferrsi find 'cache per-step masks ran out of device memory'
inferrsi find '算子测过了但整图质量没过' --limit 3
```

Choose a relevant hit with an `open` command. Run it to inspect the entry,
source, applicability, limitations and revision. Add `--kinds case` to focus the search
on recorded observations and failed directions. On a base install, an indexed
Skill in the installed library opens its original text through the corresponding
package record.

Unmatched query terms do not exclude results that match other terms. If no
query terms match the index, `find` returns `no_match`. Read the reported state,
`scope` and bounds before acting on a hit. Run `inferrsi skills list --json` to
list registered Skills. See the [operation guide](guides/operations.md) for
command boundaries.

### Browse a release wheel with a sealed Knowledge generation

Run `knowledge find` without a query to browse Tasks and supporting entries.
For a short inventory, use `knowledge read --limit 2 --json`. Choose an item
and pass its `read_args` unchanged to `inferrsi` to read L0 at that revision.

```bash
inferrsi knowledge find
inferrsi knowledge read --limit 2 --json
```

These examples list Ascend records and export a cited CUDA selection from a
snapshot containing vLLM Omni. Filters can match different records or none in
another build.

```bash
inferrsi knowledge find --records --repo-type vllm_omni --backend ascend --json
inferrsi knowledge read --format markdown --repo-type vllm_omni --backend cuda --output context.md
```

### Assemble known material from a source build

Use these examples in a source checkout or a plain `pip install .` build
without a sealed Knowledge generation. The first command requests two Ascend
Skills within 65,536 bytes. The second opens a Case from the bundled library.
Copy the Case's returned `revision` into the third command to save its file.

```bash
inferrsi knowledge read --id package:inferrsi.ascend.skills.ascend_graph_mode \
  --id package:inferrsi.ascend.skills.ascend_device_health \
  --context-bytes 65536 --json
inferrsi read checkout:case.qwen-ascend-rejected-directions --installed-library --material
inferrsi knowledge read checkout:case.qwen-ascend-rejected-directions \
  --resource qwen-ascend-rejected-directions.md \
  --revision '<revision from read>' --installed-library --output case.md
```

For a local library, replace `--installed-library` with `--skill-root PATH`
on both Case commands, including when the CLI comes from a release wheel.
Use the same source for every follow-up. In a batch, pin each known revision
with `--revision 'ID=REV'`. Use `read --material` for the entrypoint or
`read --resource KEY` for a UTF-8 resource named in `content_resource`.

The Python [KnowledgeReader](knowledge-operations.md) also supports Collect,
exact reads and resources. A read-only `--store` needs its recorded skills
root if configured. Authorized local candidate Create/Update uses the Python
[KnowledgeStore](knowledge-store.md).

During a managed project or benchmark, use `find "<question>" --session <dir>`
after diagnosis when the frozen plan permits knowledge. The command records
the hits. Run a selected hit's scoped `read` command to receive the body and
record that delivery. It returns the selected material without automatically
adding linked files. To open an attachment, add `--resource PATH` to the
same read arguments. A byte cap supplied on an ordinary session search applies
to these attachments.
At candidate submission, cite the receipt for material that informed the decision.
A benchmark that specifies a required card supplies the frozen Find request;
read that card at the supplied byte limit before the first round.

## Establish acceptance criteria

Use criteria supplied by the user or their referenced accepted plan. If absent,
the agent uses the packaged ceiling-analysis skill to formulate targets.

```bash
inferrsi knowledge find "performance ceiling analysis" --json
```

Choose `performance-ceiling-analysis` and pass its `read_args` unchanged to
`inferrsi`. Use `next_read_args` if the body spans multiple pages. A sealed
generation returns an L0 overview for this hit. For the full procedure, see
the skill's [acceptance-criteria procedure](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/acceptance-criteria.md).
Preserve partial requirements; record derived targets with their baseline,
calibration, uncertainty and authority in the acceptance issue and frozen plan.
Missing evidence requires calibration, not a guessed threshold. This is agent
preparation: `plan`/`run` do not invoke the skill or infer acceptance criteria
from omitted flags. CLI defaults are not accepted campaign goals.

## The actual configuration interface

Use `inferrsi plan --help` or `inferrsi run --help` for the installed
version's flags. The [operation guide](guides/operations.md#intent-map) maps tasks to
commands. Use [YAML task input](guides/task-input.md) to validate or preview a saved
configuration.

Scenario/model/workload/Agent fields retain caller declarations. They do not start an Agent or automatically generate model recipes. The initial evaluator checks one positive numeric metric and the caller's validation command. It does not implement all SLO/quality metrics from the target design.

## Benchmark result contract

The benchmark writes JSON to `{result}` or `INFERRSI_RESULT_PATH`. Any flat or dotted positive numeric key is supported:

```json
{"metrics": {"latency_ms": 123.4}}
```

Existing vLLM-Omni diffusion benchmark JSON can be used directly with `--metric-key latency_mean --metric-unit s`, or `--metric-key throughput_qps --metric-unit requests/s --direction maximize`. No conversion file is required. Inspect the target revision because metric keys and flags can change.

## Real remote experiment

1. Reserve the exact devices, CPU/NUMA and fabric resources. Configure their visibility outside InferRSI. Do not run contending A/B servers on the same devices.
2. Prepare baseline and candidate checkouts/environments. Verify the imported module path matches each intended checkout. `--candidate-repo` changes cwd only; `--python` only inspects packages.
3. Create two reviewed trial scripts. Each script starts the intended engine/config, warms it up, runs the same fixed workload with profiling off, writes benchmark JSON and exits after its cleanup. A script can call the target's existing benchmark.
4. Create a quality script that compares outputs/tasks against the frozen reference and exits nonzero on a regression. Include the exact modes/shapes/steps/reference assets in that test.
5. Preview, then run:

```bash
inferrsi plan \
  --repo /work/vllm-omni-baseline --candidate-repo /work/vllm-omni-candidate \
  --repo-type vllm_omni --backend cuda --device-ids 0,1,2,3 --device-model B300 \
  --python /envs/baseline/bin/python --scenario diffusion.image_generation \
  --model Qwen/Qwen-Image-2.1-Turbo --model-revision MODEL_SHA --workload-id FIXED_WORKLOAD_SHA \
  --baseline-command '/envs/baseline/bin/python /work/trials/baseline.py --output {result}' \
  --candidate-command '/envs/candidate/bin/python /work/trials/candidate.py --output {result}' \
  --validation-command '/envs/candidate/bin/python /work/trials/validate_quality.py' \
  --metric-key latency_mean --metric-unit s --comparison-scope http_e2e \
  --direction minimize --repetitions 3 --min-improvement-pct "${TARGET_REDUCTION_PCT:?set from the frozen acceptance plan}" \
  --max-minutes 120 --output-dir /work/inferrsi-runs
```

Replace `plan` with `run` using the same flags after the plan matches your intended experiment. Script paths are templates that you supply; InferRSI does not create them. Start with one-variable, same-quality configuration optimization. Quantization, TeaCache, generation-step changes and adaptive exit require a quality-changing protocol and an explicit validation script.

On ROCm use `--backend rocm`; on Ascend use `--backend ascend`; on Moore Threads MUSA use `--backend musa` with `--repo-type vllm_musa` and `--python` pointing at the interpreter that has `pymtml`, because the probe runs there. The doctor retains raw backend output but does not certify device selection, model support or full topology. Record the actual driver/runtime/communication versions and topology with your experiment evidence.

## Native vLLM-Omni benchmark inside a trial script

The prepared trial can invoke the existing serving benchmark (confirm flags at your revision):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --base-url http://127.0.0.1:8099 --model MODEL \
  --task t2i --dataset random --num-prompts 10 \
  --output-file RESULT_PATH
```

`random` is a feasibility load, not representative production traffic or a quality evaluation. For performance claims freeze an actual input/trace cohort, request fields, seed, warmup, arrival rate/concurrency and successful-request counts. Prefer a materialized trace when comparing repeated trials. Save produced outputs for quality checks using the target's supported output-saving option.

A trial script can read `INFERRSI_RESULT_PATH` when it constructs the native `--output-file` argv. Do not substitute a latency-only benchmark for the separate quality script. Benchmarks of pre-existing external servers need their own process/environment identities and cleanup outside the runner.

## Results and handoff

`run` prints a run ID and evidence directory. Exit codes are 0 for PASS, 1 for FAIL and 2 for INCONCLUSIVE/input errors.

```bash
inferrsi status --run-id RUN_ID --output-dir /work/inferrsi-runs
inferrsi report --run-id RUN_ID --output-dir /work/inferrsi-runs
```

Read `report.html`, execution logs, per-trial `source.json`, `source_checks.json`, validation logs and raw results. Retain committed source revisions or dirty source files/patches separately. Ctrl-C records cancellation and cleans owned child jobs; there is no `cancel` or `resume` subcommand in this first release.

Use the [cited context export](guides/operations.md#export-cited-material-with-knowledge-read---format-markdown)
for manual review of source material. Qualify imported observations against
your target run before citing them as local evidence.

For per-trial completeness, lifecycle and graph qualification, see the
[Omni experiment contract](../src/inferrsi/knowledge/data/skill_library/workflows/governance/rsi-evidence/references/omni-experiments.md). These optional checks
are frozen in RunSpec and do not replace the quality command.
