---
name: inferrsi
description: Use InferRSI to look up inference mechanisms, facts and sources, or to carry out inference Tasks such as day-zero model support, performance optimization, CANN and vLLM-Ascend native operator development, debugging, accuracy repair, version alignment and runtime development.
---

# InferRSI

The agent investigates and edits. InferRSI executes and evaluates in the user's
target workspace.

For local calls, resolve `scripts/inferrsi.py` relative to this Skill. Run
`python -X utf8 "<launcher>" <args>` or `python3 -X utf8 "<launcher>" <args>`,
whichever runs Python 3.10+ on the host. Check `--plugin-info` and `--help` for
setup. The core bundle needs no pip install. If the launcher or interpreter
is missing, repair the installed bundle or select a compatible interpreter
before continuing.

Wait for the installed launcher command to finish and read its output. If the
command tool returns an active session, poll that same session until it exits.
Use the launcher for Task entry and Knowledge retrieval. Reading the runtime
archive or its extraction cache bypasses those operations.

For DSH, follow the [remote startup procedure](references/dsh-remote.md#cli-and-startup).

Run in the target workspace. For setup, check readiness without benchmarking
or probing hardware. Use `doctor` only when the task needs hardware inspection.

## Resolve the task's knowledge condition first

In an ordinary local task, bundled Knowledge is available by default. Use the
installed launcher with `--no-external` for local-only lookup. A request to
stay offline still permits bundled Knowledge unless local retrieval is also
disabled.

Use the assigned condition in a frozen task and check the campaign's
`plan.json` before retrieval in a managed session. An assignment of
`knowledge-off` or `knowledge_allowed: false` in the frozen plan disables
retrieval for the whole task. Skip the lookup workflows below, including the
pre-round constraint check and post-stagnation search. Do not invoke `find`
even for help or a probe, omit `--session` to search separately, or use another
tool to look up knowledge. Do not ask for external access or suggest searches
or sources in the handoff. Continue from the target checkout, diagnosis,
measurements and current run history. When these leave a decision open, report
the missing local evidence and the smallest check that could resolve it.

## Preflight a new native Ascend operator

A measured performance target on a working baseline starts with
`task-performance` and the read-only
[performance intake](#confirm-task-performance-intake), including when the
request also proposes a new operator. Otherwise, a request for a new CANN/ACLNN
operator or native vLLM-Ascend integration runs this preflight even if the
current turn ends after local inspection or reading the implementation guide.

1. Identify the intended checkout from the request, an existing Task binding,
   or project identity in the local build or package metadata. A matching tag
   alone is insufficient. If you cannot confirm the intended checkout, report
   the missing evidence and stay in read-only preparation. For an ordinary
   local turn with retrieval allowed, enter the Task from that checkout
   through the installed launcher using
   `read --task task-performance --native <cann|vllm-ascend> --target-checkout "<confirmed checkout root>" --target-revision <tag-or-full-commit> --target-context "<operator, SoC and toolchain versions>"`.
   Keep an explicit target revision from the request across preflight and
   retries. Use the inspected commit only when the request leaves the target
   revision open. The command checks the checkout against the confirmed root
   and revision before local Find and both pinned Reads.
2. Wait for the command to exit. Read the returned `instructions` and
   `native_preflight.guide`. Check the target versions, caller contract and
   authorized checks using the Task preflight. Keep source files unchanged
   until `native_preflight.status` is `guide_ready` (sealed generation) or
   `source_guide_ready` (unsealed library) for the requested revision
   and the guide applies to the checkout. Stay in read-only preparation while
   the command runs. On a checkout or revision failure, report the requested
   target and the observed checkout. Ask for the matching checkout or an
   explicit target change before proceeding. For other failures, report the
   missing preflight input and keep source files unchanged.
3. For a managed or frozen turn, enter with `read --task task-performance`
   and follow the assigned Knowledge condition. When allowed, use the
   [session-scoped Ascend guide handoff](references/knowledge-search.md#ascend-native-operator-guides)
   and complete its pinned Reads before editing. With retrieval disabled,
   complete preflight from the target checkout. Record the guide's source
   and revision when used. Run only the edits and checks authorized for
   this turn.

## Look up knowledge

Outside a campaign, for a mechanism, fact or source question, run `find "<question>" --json` through the installed launcher. Use
technical terms from the stack and mechanism. For local CANN/ACLNN or
vLLM-Ascend operator questions, run
`find "<question and target versions>" --backend ascend --no-external --json`
through the launcher without entering a development Task.
Choose a relevant hit and run its `read_args` exactly as returned through the
same launcher. Answer from the material and cite its source. Follow the
[search and read details](references/knowledge-search.md) for missing matches
and partial reads.

## Check a task without starting it

To check a task definition supplied as a file or draft, or for a `task.preview`
request, use the [read-only preview procedure](references/task-preview.md).
Codex and DSH local sessions run `plugin capabilities --json`, then
`task preview <authorized-file> --json` through the installed launcher and the
same interpreter. For an inline draft, use the documented stdin route. Return
`errors`, `blockers` and `sources` without filling missing requirements or
starting a session. DSH SSH does not support this operation; never handle a
remote path by falling back to local CLI.

## Load the primary inference task

Use this workflow when the user asks you to carry out an inference Task with
a deliverable below. Choose a row by the requested acceptance result. Execute
its Task entry command through the installed launcher and **read the returned
`instructions` before the first Task evidence search**.
If it fails, stop and report which Task is unavailable.

| Requested deliverable | Task entry command |
| --- | --- |
| Support a new model on day zero | `read --task task-day-0` |
| Implement a new CANN/ACLNN operator or integrate a new native operator in vLLM-Ascend | `read --task task-performance` |
| Meet a performance target on a working baseline | `read --task task-performance` |
| Diagnose a crash, hang or execution failure | `read --task task-debug` |
| Repair an accuracy or output-quality regression | `read --task task-accuracy` |
| Align engine, framework or plugin versions | `read --task task-version-alignment` |
| Build a fork retaining the parent engine's execution core | `read --task task-derived-engine` |
| Bring up an independently owned runtime on a target device and OS | `read --task task-independent-engine` |

Use the actual target stack, workload, acceptance criteria and authorized scope.
Follow the Task's directions to load supporting material only as needed. Frozen
evaluations use their assigned Task and knowledge condition, including
knowledge-off isolation. Setup, dashboard and explicit evidence-ID requests
use their own commands.

When the deliverable includes a measured performance target on a working
baseline, keep the initial preflight read-only. Complete the intake below and
get the brief approved before changing or building project code.

### Hand off an existing performance task to native development

For an approved edit to a measured operator bottleneck, follow the
`task-performance` route to `kernel-writing-guide`. Use the executed caller
to choose the Ascend or CUDA path, including for Triton. Only apply the
native steps below to CANN or vLLM-Ascend integration.

1. With retrieval enabled, first apply the [service rules](#service-sessions)
   in service campaigns. Follow the [Ascend guide handoff](references/knowledge-search.md#ascend-native-operator-guides)
   for the approved release, even in read-only preparation without a checkout.
   Keep `--session` throughout a campaign. Complete both pinned Reads.
2. Record the guide source and revision, any retrieval failure and any checkout
   mismatch in the handoff. Keep source files unchanged while the task is in
   preparation. Before authorized native source edits, apply the checkout and
   readiness checks in [native operator preflight](#preflight-a-new-native-ascend-operator)
   for the approved target revision.

## Confirm task-performance intake

For a measured performance campaign, start a fresh record after entering
`task-performance`. Before building, profiling, measuring or deciding gates, run
`task intake evaluate --task task-performance --record <record.json> --json`.
Use `--source prompt` only for supplied values, `--source repo_inspection`
for observed facts and `--frozen <user-selected-file>` for a user-selected plan.

For `needs_user_input`, ask the first related batch in the user's language
using `request_user_input_async` or `request_user_input` when available.
Wait for actual replies, record each with
`task intake answer --record <record.json> --question <id> --value <value>`
or `--unknown`, then re-evaluate. Confirm performance and quality targets
with direction, numeric bounds or tolerances and units. Confirm baseline,
benchmark versions and splits, workload, concurrency, profiling and budget.

Before freezing any project performance goal, apply the performance-ceiling-analysis
procedure to evaluate the proposed target against comparable baseline variation
and calibrated end-to-end headroom. Preserve the source of each target. Pass the
calibration and rationale to `session start project --target-review <file>`; the Harness
computes the feasibility decision before freezing. Revisit unsupported goals or
collect missing evidence without silently relaxing a user requirement.

For measurements, prepare the actual launch options with
`session start project --prepare-intake --intake <record.json>` before the
final brief. Resolve reported mismatches. Preparation starts no measurements.
For managed service start on a host with native cards, pass `--ask-box` during
preparation when the user's Box choice is missing. Present the returned
`protocol.hot_reload_box` question before the complete brief. Unattended
starts default to `off`. For `on`, use normal `session round`. Harness derives
local Box settings from the managed deployment. No separate profile, adapter
or prior qualification is required. Performance,
quality and selection use the existing formal workflow, and the final starts
independently. Explicit `screen_only` requires user confirmation of
`protocol.box_enrollment_mode` (`registered_profile` or
`ad_hoc_local_search_only`) and read-back of `task_brief.box_screening`
(`qualification: search_only`, no silent downgrade, mandatory cold baseline
and final).
At `brief_review: awaiting_confirmation`, read back the complete
`task_brief.conditions` and prepared `campaign_launch`. Use a separate native
card to ask for explicit approval even when the initial request was complete.
Wait for the reply and answer the returned `q:task_brief:...` with `approve`
or `revise`. Regenerate and show a revised brief for fresh approval. Keep
preparation read-only until approval. Start using the same record and options
with `session start project --intake <record.json>`.

## Optimize an ordinary user project

Use the current chat and `session start project --help`. Take the workload,
scripts, gates and budget from the approved intake. Choose an output directory
outside the editable project. Declare all execution inputs with `--include`,
freeze scripts and inputs with `--protocol`, and run the retained paths
`{candidate}`, `{baseline}` and `{protocol}` with `{result}` as applicable.
For AB/BA, pass the approved dataset version and split to `--quality-benchmark`
and have the quality script report `dataset`. Report the numeric score's `unit`
for AB/BA and service reuse, including percentage-point tolerance where approved.

Work in the returned candidate. When the frozen knowledge condition allows
retrieval, record the round's starting line in a separate tool call before the
first `find` in a Codex rollout and follow the
[managed-round evidence workflow](references/evidence-and-attribution.md#for-managed-rounds).
Submit each hypothesis and candidate with `session round`, read feedback and
retain failed rounds. When the approved brief enables Box `screen_only`,
`session screen-candidates` may screen `>= 1` committed single-module candidates
under an absolute `INFERRSI_BOX_LEASE_DIR` (`--box-profile` and optional
matching `--box-lease-dir` for `registered_profile`; frozen local spec without
`--box-profile` for `ad_hoc_local_search_only`) with no silent downgrade;
screening records stay `search_only` and require independent cold `session round`
and `session final`. When a Codex rollout captured searches, close that search
archive after the round using the linked procedure. Collect profiles within the
approved scope.
Use `up_to` for a limit or `exact` for fixed rounds. Reserve time for independent
`session final`. For early stop, supply `--reason <why>` to retest the retained
best candidate. `session recover` only collects existing work. Import observed
usage when available and leave missing values unknown.
After reporting the outcome, [offer trace feedback](#offer-trace-feedback).

### Offer an upstream draft when requested

If the user opts in to upstream contribution, reuse the target GitHub repository
and base branch they supplied. Ask only when the destination is still missing or
ambiguous. Use the host's existing question interaction, offering a candidate
from Git remotes or the GitHub default branch when available. An unresolved
destination leaves the optimization free to finish.

After `session final`, automatically prepare a review only when `delivery.conclusion`
reports `acceptance.delivery_accepted: true`, `acceptance.verdict: PASS` and
`outcome.kind: improved`. Use the returned `session` directory. Prepare one commit
on the measured baseline and a public PR title and body. Follow the upstream
contribution guide for required checks, sign-offs and disclosures. From the
framework checkout, run `upstream review --session <dir> --target
<owner/repo> --base <branch> --title <title> --body-file <file>` on the publishing
host. The command verifies the measured code and uses the active `gh` login.

Show the returned destination, fork, account, complete `patch`, evidence summary,
and full PR text. The saved review contains the same patch if the user needs to
open it locally. Inspect the patch and text for material that cannot be shared.
Offer publication only when the user can inspect the complete patch. Use
`request_user_input_async` or `request_user_input` when available to offer
“Create Draft PR” and “Defer”. Use a text question when a card is unavailable.
After an affirmative reply for that specific preview, run `upstream publish
--session <dir> --approved-review <review_id>` and show the returned PR link.
If the user requests a change, prepare and show a fresh preview and obtain a new
reply. On defer, retain the local preview for a later review. Run the GitHub write
from the host with the approved login and access to the retained files and Git objects.
If `publish` cannot verify that the personal fork protects the reviewed branch
from updates and deletion, keep the local preview and report the command's result.

## Complete an optimization task benchmark

Default to a fresh chat on the current host unless the user selects the current
one. Use `benchmarks list/show` and `agents prepare --prompt-file ...` with the
exact task and runtime revision, entry Skill, launcher, knowledge condition,
budgets, sampling, environment and output paths. Write a self-contained prompt
free of prior solutions and history. With `agents dispatch`, `may_create: true`
permits one native creation call with the exact returned prompt in the requested
workspace and host/model. Bind the native ID and creation receipt via
`agents bind`. Monitor with native tools, cancel there if needed and retain outputs
with `agents record`. If creation is unavailable or uncertain, report it and
verify any existing session before proceeding. The execution chat owns
measurement and final reporting and runs without delegating again.

In that chat, use `session start benchmark` with the assigned controls and
read the frozen `TASK.md`. When the frozen knowledge condition allows retrieval,
record the round's starting line in a separate tool call before the first
`find` in a Codex rollout and follow the
[managed-round evidence workflow](references/evidence-and-attribution.md#for-managed-rounds).
In that condition, run any required frozen Find request and read the named
card before submitting the first round.

For latency benchmarks, trace the timed request from the caller's start to
completion before the first edit. Mark which work each timer covers, including
preparation, transfers, output conversion and delivery. A gap between separate
medians is a clue. It cannot identify a stage or measure its cost.

While the target is unmet, revisit that path before each submission, even
after an improvement. Compare the likely additional time saved by the next
change in the current component with one concrete alternative elsewhere on
the path, if available. Check the executed code, overlap and remaining gap to
the target. Use the existing selection reason to explain the choice and any
uncertainty. Keep the frozen workload, output semantics and evaluation budget.

Submit each candidate and hypothesis with `session round`, inspect independent
feedback and retain failures. When a Codex rollout captured searches, close
that search archive after the round using the linked procedure. Complete the
frozen budget and `session final`.
Report `summary.json`, round data and observed usage. Recover an interrupted
attempt with `session recover`.
After reporting the outcome, [offer trace feedback](#offer-trace-feedback).

## Offer trace feedback

In the interactive reporting chat, after giving the user the final result of
a native project or benchmark optimization, ask once per run in their language,
even on failure or an interrupted run that has ended. Use a native question card
when available. Do not include trace data in the question.

> Would you like to share a redacted trace of this run with InferMatrixLab/InferRSI?
> You can preview it locally before deciding whether to open a public PR.
> Choose “Keep private” (default) or “Preview trace”.

Skip the question if already answered, sharing is disabled, the user requested
offline or private work, or the run is unattended. Never ask during setup,
search rounds, status checks or report replay. Do not block delivery on an answer.
On refusal or silence stop without exporting, contacting GitHub or uploading.
Only on opt-in, open the installed `inferrsi-feedback` skill for the reported
session. Public submission requires separate approval of the exact preview,
independent of any upstream code PR.

## Gather evidence for a Task

When retrieval is allowed, use `find` only for decisions with concrete
anchors (stage, symptom, error code or stack) that
source and measurements leave open. Inspect current code directly.
Skip broad pre-profiling queries. After two reformulated `no_match` queries,
run the smallest check that distinguishes the alternatives.

### Service sessions

When retrieval is allowed, check status (`receipt` if wrapped). In a
per-attempt service (`evaluation_mode=service_reuse`), keep `--session`.
These rules override Tasks, Skills and
`recommended_find_args`. Preserve stall evidence. Historical Cases are
unavailable. If needed, report that limit and use current evidence.

Require `native_preflight.status` already verified for this launcher and
knowledge source. If uncertain, report the gap and skip retrieval. Never
probe, switch tools or infer the source from errors or session mode.

- `guide_ready` (sealed). Only for a permitted Record question, pass known
  facts as JSON. For a change use
  `find "<query>" --session <dir> --kinds record --purpose action --conditions <facts.json> --no-external --json`.
  For an explanation use
  `find "<query>" --session <dir> --kinds record --purpose mechanism --conditions <facts.json> --no-external --json`.
- `source_guide_ready` (unsealed). Omit `--purpose`. Use
  `find "<query>" --session <dir> --kinds skill --no-external --json`
  or `--kinds record` if available.

Check the kind. Run the exact `read_args` with the same launcher and
verify delivery and applicability.

### Ordinary sessions and standalone questions

Ordinary managed `find` follows the frozen external grant and rejects
`--decision-cards`, `--external-source`, `--platform`, `--searchspace-coordinate`
and `--external-limit`.

| Need / observed signal | Mode | Command template |
| --- | --- | --- |
| Benchmark boundary, profiling or ceiling method | Managed | `find "<method topic>" --session <dir> --kinds skill --no-external` |
| Diagnosed bottleneck, prior wins or negative cases | Managed | `find "<stage> <symptom> <op>" --session <dir> --kinds case,record --no-external` |
| Vendor API or hardware error (with frozen external grant) | Managed | `find "<api_or_error>" --session <dir> --backend ascend` |
| Unresolved Ascend framework lookup via MindIE | Standalone | `find "<symptom>" --backend ascend --external-source mindie-agent` |
| Standalone lookup with L1 decision-card sizing | Standalone | `find "<api_or_symptom>" --backend ascend --decision-cards` |

Run each selected hit's `read_args` and `next_read_args` with the same
launcher. Treat external hits as `not locally verified`. Check local source
and installed versions before editing. Outside campaigns browse sealed
libraries with `knowledge navigation` and source builds with `knowledge list`.
For Codex capture record the starting line separately before the first
search. Run each `find` and `read` as a separate command.

- [Search, pinned reads and resources](references/knowledge-search.md)
- [MindIE for unresolved Ascend questions](references/mindie-lookup.md)
- [Research receipts and Codex search capture](references/evidence-and-attribution.md)

## Prepare and run a comparison

Load the [comparison procedure](references/comparison.md) before preparing a
comparison. Preserve the accepted criteria, candidate snapshot and SIAS plane.
Use `plan` for preview, then `run` within the authorized scope. Inspect the
existing process and evidence before retrying after an interruption.

## Open the optimization dashboard

Use the existing campaign or run directory. Locally run
`dashboard --input "<dir>" --live --port 0` and use the returned `dashboard`
URL. For offline HTML use `dashboard --input "<dir>" --output "<output.html>"`.
For DSH, follow the [remote dashboard procedure](references/dsh-remote.md#dashboard-and-cleanup).
Reuse an owned server for the same input. Retain its process or connection
identity for cleanup.

## Inspect and explain

Use `status --run-id <id> --output-dir <root>` for progress and `report` with
the same flags to regenerate HTML. Link the report and underlying evidence.
Report process state, PASS / FAIL / INCONCLUSIVE, and goal acceptance separately.
Limit claims to the verified scope. Use `evidence record` for legacy manual
campaigns and the managed session's receipts for managed campaigns. Promotion,
publication and new measurements require the user's scope.
