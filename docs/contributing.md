# Contributing

InferRSI connects optimization conditions, measurements and verdicts. Start with
[quickstart](quickstart.md), the [module boundaries](architecture.md), and the
[Qwen B300](field-notes/qwen-image-2.1-turbo-b300.md) or
[Qwen Ascend](field-notes/qwen-image-2.1-turbo-ascend.md) case that matches your hardware.

## Development

Find source-checkout commands and their offline checks in the
[repository tool index](../tools/README.md). Follow its admission rules
when changing an entry point or adding a tool.

Use a task branch and keep each change reviewable. Sign commits with DCO:

```bash
python -m pip install -e '.[dev,image]'
ruff check src tests tools
pytest
git commit -s
```

Issue-led ownership, review and completion conventions for humans and agents
are in [agent collaboration](agent-collaboration.md).

Apply [privacy and security rules](privacy-security.md) before capturing logs,
recording evidence or sharing changes. Use placeholders for private connection
details, inject credentials securely at runtime and review artifacts for leaks.

`image` is optional for the control CLI and required to run PNG quality tests.
Synthetic benchmark scripts belong in `tests/fixtures/`; historical validator
snapshots in `tests/fixtures/legacy/` remain byte-for-byte frozen. The
[`trace/`](../trace/) directory contains runnable protocols and examples,
including the Qwen B300 runner and validators. The
[CPU external-service walkthrough](../trace/external_service_cpu/README.md)
is a runnable integration example, with its verifier under `tests/repository/`;
it does not qualify a model or measure an accelerator.

Run the [Codex Qwen-Image E2E case](e2e-qwen-image-codex.md) on a prepared
Ascend A2 host to optimize the model and independently measure the delivered patch.

Git treats recorded bundles under `trace/evidence/` and `tests/fixtures/legacy/` as
exact bytes (`-text`), so checkout and add do not normalize their line endings.
The evidence README and reusable `_template/` remain ordinary LF text. This
policy does not renormalize existing blobs or authorize edits to frozen files.
Nightly checks cover Linux and Windows checkouts with `core.autocrlf` set to
`false`, `true` and `input`.

Use `harness/executor/serving` for a new model's server and request protocol and
`benchmark/metrics.py` with `benchmark/validators` for its metric and quality checks.
`harness/executor/trials/external.py` runs any external command as one trial and is the
same for every model. Use `apps/host/targets` with `resources/repo_packs` for
repositories, and
`apps/host/platforms` for hardware. A backend is registered in
`apps/host/platforms/__init__.py`; its probe command is defined in the
implementing module under `apps/host/platforms/`. That
module owns the command name and the discovery boundary. Reuse the common AB/BA loop,
cleanup and adjudication. See [extension contracts](architecture.md#where-to-extend).

For a finding, edit one [record](../src/inferrsi/knowledge/data/skill_library/records/README.md). For a procedure, edit its owner directory. A standard candidate needs only its `SKILL.md` and supporting files. Commit them before building. The ordinary build derives the registry, headers and hashes from the pinned checkout. See the [knowledge contribution workflow](guides/knowledge/knowledge-contribution-workflow.md).

Run `python tools/knowledge/build_skill_coverage.py` to generate a local
[coverage report](skill-coverage.md). Find computes SearchSpace coordinates in
memory on request. To export them from the same checkout, run
`python tools/knowledge/build_skill_coverage.py --searchspace-index`. Neither
file belongs in a commit. Add `--check` to compare an existing export without
writing. After switching branches, rerun the command for each export you use.
Find rejects a stale coordinate export.
The index records resource and lifecycle stage pairs from the
numbered matrix's Candidate Skills column. Supplementary,
unknown, explicitly excluded and conflicting Skills have no matchable pairs.
The Python reader `load_searchspace_index(checkout)` verifies both the source
digests and the generated entries against the same canonical projection. It
qualifies entries by Skill root, id and path. Coordinate verification reads
checkout Skill metadata with PyYAML, which is included in the core install.

To filter Find by a matrix coordinate, supply the checkout's Skill root explicitly:

```sh
inferrsi find "graph mode" --skill-root src/inferrsi/knowledge/data/skill_library --searchspace-coordinate SSD Diagnose
```

Find ranks the chosen corpus and applies the coordinate before the result limit.
The filter ranks the Skill inputs verified with the index and checks for source
changes before returning matches. In Python, pass `coordinate.index` to
`load_corpus(searchspace_index=...)` and the coordinate to `find`. External
channels receive the original query. JSON reports the selected pair and matrix,
registry and Skill source fingerprints. A wheel install can use the filter with
an explicit matching source checkout because the wheel does not include the
matrix or its generated index.

Protected changes also require a current-head
[knowledge authorship declaration](knowledge-model-policy.md). Every material AI
author must use an approved model at `xhigh` or `max`; human-only work is declared
explicitly. Mechanical/generated changes have no automatic exemption. The check
is a required status on `main`, so a failing declaration blocks merging; the
`protect-main` ruleset is the source of truth for that enforcement. A passing
check establishes declaration compliance only, not execution settings or results.

The [skill library](../src/inferrsi/knowledge/data/skill_library/README.md) owns complete
procedures, metadata, references and cases. The seven primary inference skills live in
`tasks/`. The main agent loads one before searching for evidence. The historical router
supports explicit reads. Categorize supporting knowledge by its primary purpose as
system-specific implementation, engineering playbook, cross-stage workflow or casebook. Follow the library navigation for its subcategory. Existing assignments remain
reviewed inputs. The [catalog builder](../tools/README.md) infers a new candidate's
backend from a supported path or reads an explicit local declaration. Keep all skill
content in the canonical library. Preserve source state and
`UNKNOWN` license declarations; moving content does not resolve licensing.

Keep all library content in English. Engine procedures belong under
`systems/engines/<engine>/` and the collection router under
`workflows/research/inference-engine-research/`, with their sub-skills and references.
Keep a skill's supporting Markdown and JSON in its owner directory. At the
library root, `README.md` describes the library. Place independent findings in
`records/` and shared search configuration in `config/`. Leave the historical
registry and compiled snapshot in place. The package carries its own derived copy.
See the [directory contract](guides/knowledge/knowledge-layout.md#directory-contract).
Catalog abstracts link to packaged bodies via `skill_documents.original` for
migrated skills or `skill_documents.en` for engine procedures. Update
affected source content and catalog records together. Source snapshot revisions
identify research evidence, not campaign defaults. Check linked resources,
licenses, local links and reads from a noneditable wheel installation.

## Documentation during a refactor

When a command, module or workflow changes owners, search the old name and path
across the checkout. Include module READMEs, CLI help, plugin builders, workflow
files, tests and generated indexes. Use each match in context. For example,
`SkillEval` names GitHub workflows, while local skill evaluation runs through
[`python -m tools.skill_eval.compare`](guides/skill-evaluation/local-skill-evaluation.md). Verify the
actual entry point before renaming it in a guide.

Update the owning module README or task guide in the same PR as the code.
Keep cross-module decisions in the [architecture](architecture.md) or the
relevant [contract](contracts/). Keep a proposed design in its issue until
adopted, then link the decision to the implementation and its tests. When a
design is superseded, move its surviving guidance to the current owner and
remove the obsolete page if no reader needs its path.

Keep recorded results, artifact hashes and names at their original revision.
Cite that commit or release alongside the successor. Check links in published
packages and frozen receipts. If they still use the old path, keep a short
page there linking to both revisions. In the PR, record the old and new entry
points, regenerate affected indexes, check incoming links and anchors, and
try the documented entry point.
Record any hardware, external service or historical run that was not verified.

### Checking documentation navigation

Run the offline check from the repository root with Python 3.10+ and Git 2.45+.
Authors use the first command after committing changes. Maintainers can use
the second to audit all findings at one revision.

```bash
python -B -E -S -m tools.doc_navigation --base origin/main --head HEAD
python -B -E -S -m tools.doc_navigation --head origin/main --report json
```

The first command compares the merge base with the committed head. It cannot
tell whether the remote has advanced. Pass `--expected-base <full-sha>` to
check the local base tip against a known commit. Fix new findings in the PR.
Existing and fixed findings have separate counts. Reviewers can reuse the
reported commits and tree IDs. For a CLI change, check the named section even
when it says `section touched`. An edit alone cannot confirm the example works.
An `unchecked` result (exit 2) gives the reason, such as a missing Git object.

When adding a navigation page, register its path, dependencies, coverage and
owner in the [entry list](../tools/doc_navigation/navigation.py) in the same PR.
Add a regression test and ask the module maintainer to check that scope. Only
the [Cases section](guides/prompt-cases/README.md#cases) must list every sibling
case. The report flags new unregistered READMEs as outside the pilot. Checks
cover local links, headings, tables and selected registry and CLI facts.
Review prose and external links separately.

## Acceptance checklist

Assess the feasibility of every new project performance target, including a value
supplied by the requester. Record the actual target, its origin, comparable baseline noise and
the attainable gain supported by calibration before freezing. See the
[mandatory project target review](guides/optimization-workflow-unification.md#performance-target-review).

Use user-provided acceptance criteria, including those in a referenced accepted
plan. When none are supplied, use
[performance-ceiling-analysis](../src/inferrsi/knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/acceptance-criteria.md)
to formulate evidence-backed targets. Retain partial requirements and label
derived fields; record their source, calibration, uncertainty and freeze
authority. Missing evidence stays unresolved, and estimates never lower an
existing gate. Freeze resolved criteria before candidate search.

For software packaging and automatic daily Releases, follow the
[release guide](release-notes/README.md). Release preparation is separate from campaign
acceptance and the four CI lanes.

Open an issue using the [acceptance form](../.github/ISSUE_TEMPLATE/campaign-acceptance.yml)
before claiming a result. Record:

1. Campaign name, owner, goal/non-goals and stop condition.
2. Pinned baseline/candidate revisions and the immutable RunSpec: repository,
   revision, backend, devices, model, scenario, execution environment and budget.
3. Workload, required validation levels, numeric gates and validator/input hashes
   frozen **before** candidate search.
4. One hypothesis and one declared Harness/Model/Infra plane per iteration.
5. Preparation, startup/readiness, warmups and measured work separately; identical
   controls and no unreported resource contention.
6. All attempted configurations, rejected changes, raw samples, quality outputs,
   source checks and process cleanup records. Keep slow and failed trials.
7. Evidence paths, verdict rationale and the exact downstream citation.

Keep campaign revisions and thresholds in the acceptance issue and frozen
campaign evidence, not workflow defaults, generic skills or reusable recipes.
Prioritize acceptance campaigns, blocking infrastructure, merge-ready work, then
research spikes.

## Evidence and claims

```text
trace/evidence/<campaign-id>/
  plan/        Hypothesis, RunSpec, frozen gates and environment
  results/     Metric summaries, complete trial index, archive references and rationale
  patch/       Candidate diff or exact revision pointer
  validator/   Frozen validation code, versions and inputs
```

Follow the [archiving contract](guides/evidence-archiving.md) and
[bundle template](../trace/evidence/_template/README.md). Keep large raw measurements,
logs, profiler data and generated inventories in versioned external archives.
The campaign's `results/artifacts.json` owns metadata; index every attempt and
retain executable replay and comparison criteria. Existing frozen evidence is
not rewritten to match the template.

| Verdict | Meaning |
| --- | --- |
| PASS | Pinned comparison, complete evidence and every required gate met |
| FAIL | Complete enough evidence shows a gate was not met |
| INCONCLUSIVE | Missing freeze, incomplete runs or unqualified/mismatched environment |

A public performance claim needs campaign-defined E2E evidence. Microbenchmarks,
operator parity and green CI do not establish service latency or image quality.
Use “on candidate versus baseline, under this RunSpec, we observed …” and link
the acceptance issue, exact revisions and artifacts. Preserve the distinction
between code-only comparisons and recipes that also change configuration.

Downstream PRs cite the same gates and evidence. Mark missing or stale results
unverified; never invent a new threshold. Label each repository/revision/backend/
device/model/scenario combination independently as validated, unsupported or
unverified. Imported reports do not become locally validated through CPU tests.
External demos or production-readiness claims require a completed acceptance
PASS and published evidence for the scope being claimed.

Execution status and campaign verdict answer different questions. A crashed or
interrupted measurement/validator leaves its execution status and error reason,
but incomplete comparison evidence is **INCONCLUSIVE**, including when the
available samples show a regression. A completed quality command rejecting its
gate, or a complete comparison missing the frozen gain threshold, remains FAIL.

Model integrity requires reading actual file bytes and comparing their SHA-256
with the frozen manifest. Equal size/mtime is only a metadata check. Validate
positive measured-image group coverage before accepting first-request quality;
a retained warmup image cannot substitute for the measured workload.

## Validation levels

Run `python tools/evidence/validate_evidence.py` for a read-only check of every committed
evidence bundle. [The inventory](../tools/evidence/evidence_inventory.json) declares
campaign, template, source-import, review-summary and external-archive layouts;
new directories and recognizable manifests require an explicit classification.
The nightly lane runs this CPU-only check. It verifies available bytes using
existing bundle SHA-256 maps, historical file mappings or archive SHA-256/size
records. Historical mappings point only to preserved snapshots, never current
implementations. Do not invent hashes or update frozen manifests to silence a
failure.

The JSON result separates structural/hash errors (nonzero exit) from unavailable
external dependencies. Remote archives are not downloaded; if supplied at their
declared inventory paths, their recorded size and digest are checked. A missing
locally required hashed file is an error. Raw outputs and original source files
not committed here remain explicitly unavailable. Successful inventory checks
do not verify those external bytes, replay validators, qualify hardware, or
change any campaign verdict. This inventory is editable validation policy;
the evidence it describes remains frozen.

Campaign acceptance evidence is classified `kind: campaign` in the inventory. A
`review` bundle records review summaries only and never satisfies a campaign
gate.

| Level | Evidence | Scope |
| --- | --- | --- |
| L0 | Operator correctness | Numerical contracts, edge cases and fallbacks |
| L1 | Microbenchmark | Fixed inputs, shapes, warmups and timing |
| L2 | Isolated scenario | Stage behavior and integration |
| L3 | Model/modality quality | Complete outputs under the frozen quality protocol |
| L4 | End-to-end service | Complete workload, latency/throughput/SLO and stability |

The issue specifies the required levels. Missing required evidence means
INCONCLUSIVE. Numeric bars belong to the campaign, not this ladder. Ordinary
repository tests check framework behavior; GPU/NPU acceptance runs remain
explicit, separately budgeted experiments.

## Shared-component review

- Keep framework dispatch generic. Model/backend policy belongs to its adapter;
  reuse existing configuration rather than duplicating selection knobs.
- Enumerate all direct and transitive consumers, including other models. Map
  dtype/layout, fast/fallback, hooks, gradients and encoder/decoder contracts to
  tests. One successful Qwen image run does not validate every shared consumer.
- Prefer ordinary imports at module scope. Keep imports lazy where a module's
  transitive optional backend dependencies would otherwise break unsupported
  platforms; document and test that exception.
- Reuse the owning shared helper for identical kernel eligibility predicates.
  Colocate a small ownership-only type with its consumer rather than creating a
  module for possible future members.
- Preserve eager rounding and reduction order in exact kernels. Operator checks
  must be followed by full-model output comparison before promotion. Explain
  BF16-to-FP32 round trips when they preserve materialized eager intermediates;
  removing those casts can change output despite equivalent real arithmetic.
- Record baseline failures and untested hardware honestly. Do not mark a failing
  suite green because the same failure also occurs on the baseline.
- Freeze new references when helpers change; replay historical evidence with its
  original bundle. Never rewrite old manifests to fit a new validator.

The [B300 guide](field-notes/qwen-image-2.1-turbo-b300.md#review-lessons-and-evidence) links the
review history and source-pinned evidence behind these rules.

## CI and repository reuse

Keep the existing four lanes:

| Lane | Purpose |
| --- | --- |
| [Draft](../.github/workflows/ci-draft.yml) | Lint and lightweight CPU smoke |
| [Ready](../.github/workflows/ci-ready.yml) | Full repository checks for PRs |
| [Merge](../.github/workflows/ci-merge.yml) | Manifest check and lightweight CPU smoke on main |
| [Nightly](../.github/workflows/ci-nightly.yml) | Scheduled lint/tests, evidence layout and label drift |

On draft PRs the Ready workflow defers Φ-Bench grading, parallel pytest and
both downstream full checks. Both wheel smoke tests still run as
`draft-wheel-smoke`. Neither those jobs nor the skipped full checks publish
the required `installed-package` or `full-check` names. PR references, knowledge
checks and advisory hosts still run. Marking the PR ready starts a fresh run
with both CPU grades, all pytest groups and both full checks. The same gates run
for new commits on reviewable PRs, reopened reviewable PRs and merge groups.

Ready CI builds the source distribution and wheel, installs the core wheel
without extras in a fresh virtual environment, and runs
`tests/repository/check_installed.py` outside the checkout with `PYTHONPATH` unset and Python
isolated mode enabled. This checks packaged knowledge, skill bodies, licenses,
helpers and CLI reads without installing any inference engine.
The ready test and installed-package jobs cover the declared minimum Python
3.10 alongside Python 3.11. This matrix does not certify later Python releases
or accelerator runtime compatibility.

Each required Ready `installed-package` job also grades the pinned Φ-Bench
CPU task in parallel with the pytest shards. After the isolated wheel smoke
step, the grader uses a separate development environment. Both Python
versions must execute and pass the task. The combined job has a 40-minute
timeout. A hard timeout can prevent upload of the grading artifacts.

Ready runs parallel pytest in eight module groups per Python version.
The [partition helper](../tests/repository/ready_shards.py) assigns whole files
by sorted path. Each boundary starts the next group, even if the named file is
renamed or removed. To rebalance, sum JUnit case times per module, take the
median across recent runs of both interpreters, then cut the sorted list near
equal cumulative weights. Check the busiest group on separate runs.

Workers skip other groups' `test_*.py` files before import, then filter collected
node IDs to cover custom file names. The reference collection has no filter
for groups. Each
`ready-pytest-<python>-parallel-<group>` artifact contains JUnit and log output,
plus the finished node IDs on success. The two required `full-check` jobs wait
for the entire matrix. Each compares its interpreter's reports with a fresh
unsharded collection, rejects missing, repeated or misplaced items and runs the
serial suite on its own runner. The separate architecture check remains advisory.
This trades extra runner starts and collection work for shorter elapsed time.

The reference collection and serial pass use native Python assertions with
`PYTHONOPTIMIZE=0`. Both passes import the full suite, so enabling pytest's
assertion rewriting in either one would rewrite every test module on the
summary runner. Serial failures retain the traceback and explicit assertion
messages. To see pytest's expanded comparisons, rerun `pytest -m serial`
locally. Parallel workers keep the default assertion rewriting.

The ready `host-compatibility` jobs on Windows and macOS are **advisory and
non-blocking**. They continue to run the selected host tests and installed-wheel
checks and retain available logs and artifacts, with job-level
`continue-on-error: true`. Failure, cancellation, queued or not-run status does
not block PR approval or merging; a successful rerun or equivalent host-validation
artifact is not an approval prerequisite. Keep these jobs out of branch-protection
and ruleset required checks, and do not make gating jobs depend on them. Reviewers
and integrators assess required checks individually rather than treating the
aggregate Ready workflow status as a merge gate. Preserve actual test outcomes:
an advisory failure or missing run does not establish host compatibility.

For non-draft PRs, the ready `dashboard-browser` job installs Playwright and
Chromium on Python 3.11 and runs the dashboard navigation and experiment browser
tests. Its verbose log identifies each executed case, and the
`dashboard-browser-results` artifact retains the JUnit report for 30 days.
These checks cover offline/live layouts, keyboard navigation and refresh/recovery;
they do not certify other browsers or replace independent review.
The `pr-references` job fails when the PR body uses GitHub closing syntax,
including a standalone closing line or a negated sentence. Use `Refs #N` and
follow the [closure rules](agent-collaboration.md#closure-authorization) for the
separate Issue closure. This advisory job reads the body at the triggering
event. The integrator rechecks the live body and GitHub closing links at merge.

The same job runs the [navigation check](#checking-documentation-navigation)
once per Ready PR event, including code-only changes. Body edits alone and
merge groups do not trigger it. With a successful checkout, the check runs
even if the reference step fails. Its result is advisory. Closing syntax
still fails the job and A9 contract scope still produces a warning.

Ready checks the effect of the PR on the simulated merge. At the merge checkout
the job sets `PR_BASE_SHA` and `PR_HEAD_SHA` from the event and runs
`python3 -B -E -S -m tools.doc_navigation --ready --base HEAD^1 --head HEAD`.
In Actions the checkout must match `GITHUB_SHA`. The job summary names the
comparison mode and the exact revisions checked.

- `ready` compares the event base with the merge. Both parents match the event
  base and PR head, in order. You can repeat this locally with the same inputs.
- `ready-merge` compares the actual first parent with the merge when only the
  event base differs. The event base remains unchecked. This requires a GitHub
  Actions `pull_request` targeting `main`, the exact PR head as second parent
  and a checkout matching both `GITHUB_SHA` and the fetched PR merge ref.
  To inspect the same trees locally, use the reported first parent and merge
  SHAs as `--base` and `--head` without `--ready`. This reproduces the diff
  without verifying the original run's identity.

Neither mode verifies the latest remote tip. Missing objects, an unexpected
PR head or an unverifiable base change leave the check incomplete. The summary
also reports an incomplete check on timeout (one minute) or a missing completion marker.
Cancelling the job or reaching its five-minute limit can prevent the summary.

The nightly `safety-net` job compares the repository labels with
[`labels.json`](../.github/labels.json) and fails on drift
([labels](agent-collaboration.md#labels)). It reads labels with `issues: read` and never
changes them.

The merge lane runs the same small smoke selection as draft on every main push,
including direct pushes. It is a post-push safety check, not a branch-protection
rule or a substitute for the full ready checks before merging. Required checks
and permission to push directly remain repository-owner settings.

Do not add default model downloads, GPU jobs or campaign thresholds to these
lanes. Dependency drift and hardware qualification require their own evidence.

When copying the repository, rename `src/inferrsi`, update package metadata,
imports and tests, and keep the three module boundaries explicit. Copy the
[evidence template](../trace/evidence/_template/) for each campaign. Reuse portable
[workflows](../src/inferrsi/knowledge/data/skill_library/workflows/) as workflow guidance; keep campaign pins out of them.

For a standalone engine delivery, start with the
[engine delivery template](template/README.md) in `docs/template/` instead of
copying the entire InferRSI runtime. It covers language-specific adaptation,
approved local brand assets, the four evidence segments and schema-v1 source
recipes for [InferMatrixLab/recipe](https://github.com/InferMatrixLab/recipe).
The engine owns implementation and recipes; catalog maintainers own collection,
schema and website; the acceptance owner owns performance verdicts. Follow the
template's copy, validation and catalog-registration steps. Missing hardware
verification remains explicit. Workbench experiments use the
[quickstart](quickstart.md) and [evidence template](../trace/evidence/_template/);
the four CI lanes retain their current roles.

For feedback-coupled models, stochastic audio and streaming/graph experiments,
use the [Omni experiment contract](../src/inferrsi/knowledge/data/skill_library/workflows/governance/rsi-evidence/references/omni-experiments.md) to select
reference, preflight and executable per-trial qualification checks.

## Recovering the Knowledge declaration check

If `knowledge-model-policy` is missing from the current PR head and the
[declaration workflow](../.github/workflows/knowledge-model-policy.yml) reports
`startup_failure` before any job starts, check its annotation and Actions
**Policy insights** for a blocked `pull_request_target` event. GitHub began
blocking that event by default in affected public repositories on December 2,
2026. See the [GitHub announcement](https://blog.github.com/changelog/2026-12-02-github-actions-will-block-pull-request-target-by-default-in-affected-public-repo/)
and [incident #982](https://github.com/InferMatrixLab/InferRSI/issues/982).

During an outage, a maintainer with workflow-dispatch access can run the existing
reconciliation on `main`. It checks open PRs targeting `main`.

```bash
repo=InferMatrixLab/InferRSI
gh workflow run knowledge-model-policy.yml --repo "$repo" --ref main
```

After the run finishes, read the required status on the current full PR head SHA.

```bash
pr=123 # Replace with the PR number.
head=$(gh pr view "$pr" --repo "$repo" --json headRefOid --jq .headRefOid)
gh api "repos/$repo/commits/$head/status" \
  --jq '.statuses[] | select(.context == "knowledge-model-policy") | {state, description, target_url}'
```

A reconciliation run can return different verdicts for different PRs. Check
the per-head verdict and its run link. A new PR head needs its own result. See
the [Knowledge policy](knowledge-model-policy.md) for verdicts and capacity limits.

To restore automatic triggering, a repository administrator reviews inherited
policies under **Settings → Actions → Policies**. The declaration workflow
reads PR metadata, runs code from trusted `main`, and writes the required
commit status. InferRSI uses two active **Restrict events** policies.

- **Knowledge declaration workflow events** (20934) matches only
  `.github/workflows/knowledge-model-policy.yml` and allows
  `pull_request_target`, `issue_comment`, `push`, and `workflow_dispatch`.
- **Block pull_request_target outside Knowledge declarations** (20933) matches
  every other workflow path. Its allowlist includes the other supported events
  and omits `pull_request_target`.

Apply and verify the pair together. During the rollout, applying only the
allow policy also admitted the Skill PR evaluation workflow.
See the [rollout record](https://github.com/InferMatrixLab/InferRSI/issues/982#issuecomment-7377769091)
and [GitHub's workflow execution policy guide](https://docs.github.com/en/actions/how-tos/administer/control-workflow-execution).

1. Open a docs-only fork draft PR or update its head. Let the automatic
   declaration run finish, then edit the PR body without changing the head.
   For both runs, record the run URL, full PR head SHA, status state and
   description, and the status's `target_url`. Expect a fresh
   `success / Not applicable` status pointing at each corresponding run.
2. After the manual-only workflow reaches `main`, record a PR update that
   touches a previously matched path such as `src/inferrsi/knowledge/data/skill_library/**`.
   Check the event time, PR head and Actions history for `skill-eval-pr.yml`.
   No `pull_request_target` run should appear for that event. With dispatch
   access, [request a manual plan](skill-eval-pr.md#run-a-manual-plan) on
   `main`. Record the run, the advisory revision and the skipped execution job.
   Leave the Actions policies unchanged.
3. Confirm that `protect-main` still requires `knowledge-model-policy` from
   GitHub Actions.

To roll back, restore the prior effective policy configuration. When removing
the pair, disable the allow policy before removing the restriction on the
other workflows. Keep the required status in `protect-main`. Existing commit
statuses remain on the SHAs they were written to. If the rollback blocks
automatic declaration runs, use the manual dispatch above for new heads until
automatic triggering is restored.
