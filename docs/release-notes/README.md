# Daily previews and weekly stable releases

The [release bot](../../.github/workflows/release.yml) runs on the default branch.
Both schedules use Asia/Shanghai time. GitHub may delay a scheduled run.

| Schedule | Version | Changes since | GitHub designation |
| --- | --- | --- | --- |
| Every day at 02:00 (18:00 UTC the previous day) | Next patch, e.g. v0.3.1 | Latest published numeric release | Pre-release |
| Sunday at 08:00 (00:00 UTC Sunday) | Next minor, e.g. v0.3.0, then v0.4.0 | Latest published numeric stable release | Latest |

After weekly activation, Sunday runs both channels. Each skips an unchanged source tree against its own
baseline. A preview can therefore become stable on the same commit. A published
stable release also satisfies the current Sunday-to-Saturday window on retries.
Drafts and reserved tags consume version numbers. Evidence archive tags are
outside the numeric sequence. Every channel requires a [verified A2 E2E run](#required-a2-e2e)
on the exact release commit and successful package checks before publication.
A stable release uses reviewed highlights from
`docs/release-notes/<tag>.md` when present. Otherwise the notes job generates a
summary from the channel baseline. GitHub's generated changelog covers that
same range. The daily publisher checks that the latest numeric release still
matches its plan. The weekly publisher checks that its stable baseline is
current and that its target is still the newest eligible version. An intervening
preview below that target can still precede the weekly release. A mid-week
hotfix reaches preview first and is eligible for stable on Sunday.

## Authority boundary

The bot's only repository mutations are creating a new `refs/tags/<version>`
at an existing reviewed commit and creating/uploading/publishing that version's
Release. It must not create code commits, edit repository files, create/update/
delete code branches, create/approve/merge PRs or enable auto-merge. Configuration
development and review are contributor work; they are not bot capabilities.

Plan, build, E2E and notes jobs have Contents read access. Only the publisher receives Contents
write; Pull requests permission is explicitly none. The publisher validates its
tag/SHA inputs and never checks out or executes repository code. Regression
tests execute its actual shell commands against a recording GitHub mock that
rejects non-publication writes.

This is an enforced workflow behavior contract, not a tag-only token scope.
GitHub's Contents write permission also authorizes
[file commits](https://docs.github.com/en/rest/repos/contents#create-or-update-file-contents)
and [PR merging](https://docs.github.com/en/rest/pulls/pulls#merge-a-pull-request);
setting Pull requests to none does not remove those Contents capabilities.
GitHub does not offer a separate tag/Release-only GITHUB_TOKEN permission.
Server-side branch restrictions need a separately scoped repository-policy
change: the GitHub Actions App identity is shared by other workflows, so this
configuration does not silently change their access or existing branch rules.

## Publication flow

1. Snapshot the default branch and inspect stable tags plus published Releases.
   Private drafts are not successful-release baselines. Compare exact
   source trees and reject a published source outside the default branch's
   history rather than silently release a rollback.
2. Create a local tag in a read-only build job. `setuptools-scm` derives both
   distribution and runtime versions from that tag. The build pins SCM's
   package-specific version override to the validated plan, avoiding ambiguous
   Git version discovery when failed reservations share a source commit.
   Tags point directly at the
   reviewed source commit; the bot does not write version commits to `main`.
3. Run CPU tests/lint, build the sdist and a wheel from the sdist, check metadata
   with `twine`, and run the complete installed-package checker in a clean wheel
   environment outside the checkout. Check tag/distribution/runtime parity and
   generate `SHA256SUMS`. `MANIFEST.in` limits sdist contents to package sources
   and build metadata; repository evidence/workflows are not release payload.
   Reuse `tools/plugins/build_codex_plugin.py` and `tools/plugins/build_workswarm_plugin.py` to
   build `inferrsi-codex-plugin-vX.Y.Z.zip` and
   `inferrsi-workswarm-plugin-vX.Y.Z.zip` from the same source revision.
   Each archive's generated host metadata, bundled runtime and tag must have
   the same version. Check its native entrypoints, verify every bundled runtime
   hash and exercise the extracted launcher/knowledge reads outside the checkout
   with isolated Python. These CPU checks do not run WorkSwarm's SDK or UI.
4. After a successful build, an optional read-only notes job calls the AI API
   with bounded change metadata for exactly the planned revision range. Its
   Markdown summary is transferred as a separate artifact. Missing credentials,
   API/validation errors and unavailable notes artifacts fall back to the
   existing GitHub-generated notes.
5. The read-only E2E job checks the planned commit against the Buildkite experiment
   and its final retest. It runs alongside the Windows replay and notes jobs.
6. A separate write job verifies the E2E commit, artifacts, source ancestry and release
   state again. It creates the remote tag only after validation, creates an
   internal draft, uploads wheel/sdist/both plugin ZIPs/checksums and automatically publishes
   after confirming the attachments and tag identity. It does not execute
   repository code. These operations stay in the same workflow: tag events
   created with `GITHUB_TOKEN` do not trigger another workflow.

All source-tree changes, including documentation, are eligible. The
[notes configuration](../../.github/release.yml) groups existing `enhancement`,
`bug` and `documentation` labels and includes other merged PRs. Notes use the
channel's previous published tag. A release describes
software changes; CPU/package checks do not establish campaign `PASS`, model
quality or service performance. Such claims retain the acceptance and evidence
requirements in [contributing](../contributing.md#evidence-and-claims).

## Required A2 E2E

Run the [Buildkite agent optimization task](../../tests/e2e/task/README.md#buildkite-nightly)
on the protected default branch before the release window. Use the full InferRSI
commit SHA, `NIGHTLY=1` and the authorized `qwen-a2-nightly` rule. Leave
`INFERRSI_E2E_PREPARE_INTAKE` and `INFERRSI_E2E_PR_FORK` unset. Allow time for the
image build, the real agent and the independent final retest. Buildkite scheduling
and compute authorization remain with the pipeline owner.

The Release bot reads the newest build for the planned branch and commit from
the [InferRSI pipeline](https://buildkite.com/infermatrixlab/inferrsi).
It does not launch an additional A2 run. If main advanced before planning,
run E2E for the new commit. A previously tested revision cannot qualify a later
one. When a run is still pending, retry the release after completion.

The build and its `qwen-image-agent-a2` job must both succeed. The
[verifier](../../tools/release/check_release_e2e.py) checks `ci-authorization.json`
and `final-retest.json` from that job. Both must identify the same job and
upstream baseline. The authorization must match the InferRSI revision and rule.
The final retest must record a verified binding, a matching attempt and initiator,
and a `PASS` verdict. Skipped or prepare-only runs, unavailable or expired
receipts, cancellations, failures and inconclusive results block the publisher
before it creates any remote tag. A newer unsuccessful run supersedes an older
success for the same commit. The E2E log identifies the accepted Buildkite
build. Keep the receipts in Buildkite through publication and any retry.

## AI release summaries

To enable AI summaries, add the Actions repository secret `DS_API_KEY` under
**Settings → Secrets and variables → Actions**. The key is injected only into
the notes step as the helper's internal `OPENAI_API_KEY` environment variable.
The workflow does not read or fall back to the old `OPENAI_API_KEY` repository
secret. Do not put the key in workflow source, command arguments, PR text or
logs. API access and usage are billed by the selected provider for that key;
GitHub Copilot access is not required.

The default API model is `deepseek-flash`, documented by DeepSeek as
[DeepSeek-V4.1-Flash-1017](https://api-docs.deepseek.com/quick_start/pricing/)
when this configuration was added. This is a provider-managed alias, not a
version pin; DeepSeek may upgrade its target. Set the optional Actions repository variable
`OPENAI_RELEASE_NOTES_MODEL` to another model available to your API account and
compatible with the Responses API. Set `OPENAI_BASE_URL` to select the approved
HTTPS provider: `https://api.deepseek.com` (the fallback),
`https://api.openai.com/v1` or `https://yibuapi.com/v1`. This repository uses
DeepSeek's official API and sends the configured key only to its `/responses`
endpoint. The existing `OPENAI_*` setting names also apply to DeepSeek; use a key
issued by the selected provider. The configured API model ID is sent unchanged;
the helper does not substitute a model when it is unavailable. Trailing slashes
are normalized; other hosts,
HTTP, userinfo, query strings and fragments are rejected before sending a key.
Redirects remain disabled. Additional providers require a reviewed allowlist
change. Without the secret, the workflow skips AI generation and continues ordinary
publication.

The [notes helper](../../tools/release/generate_release_notes.py) sends bounded commit
subjects, source links and file-change statistics from the previous successful
tag through the planned commit. It omits author metadata, commit bodies and raw
patches. Recognizable email/IP literals, URLs, personal paths and common
credential forms in selected metadata are replaced with labeled placeholders
before transmission; generated canonical commit links remain available. This
targeted redaction supplements the repository's privacy rules for source
metadata. Inputs are treated as source data, not executable instructions.
The prompt asks for a concise English overview of software features, fixes and
compatibility changes, with at most six bullets, 250 words of prose and one
supplied commit link per bullet. It must not invent performance/quality or campaign PASS
claims. The response is labeled **AI-generated summary** and prepended to the
original GitHub changelog, preserving its PR links and source/evidence notice.
When source metadata is truncated, the helper appends a fixed coverage notice
from the source flags. The model is asked to leave coverage statements to the helper.
Model output is read as a file and never executed as shell code.
Explicit URLs and Markdown links in model output must be simple inline links to
canonical commit URLs present in the supplied source. Images, reference links,
bare URL/email autolinks and unsupported or unverified link forms cause fallback.
This gate validates generated link syntax; GitHub's own reference and custom
autolink rendering remains repository policy.

The helper makes one request using the
[Responses API](https://api-docs.deepseek.com/guides/responses_api/), with
bounded input/output (at most 3,200 output tokens), a timeout, no tools and
`store: false`. DeepSeek requests
set reasoning effort to `none` for the short summary. DeepSeek ignores `store`
and documents stateless Responses compatibility; this setting does
not establish zero data retention. Missing credentials, failed/incomplete/refused
or unusable responses leave no summary. The optional notes job or artifact may
fail without skipping an otherwise valid publication; failed package checks and
workflow cancellation still prevent publication. The AI job has no repository
write permission, and the publisher receives no API key. There is no AI code
commit, merge, account installation or update to an existing public Release.

Each Release contains a Python wheel, source distribution, the versioned Codex
and WorkSwarm plugin ZIPs and `SHA256SUMS` covering all four packages. Choose
the archive for your host and follow the
[Codex guide](../guides/plugins/codex-plugin.md#install-from-the-release-zip) or
[WorkSwarm guide](../guides/plugins/workswarm-plugin.md#download-and-install).
Each ZIP contains one standalone plugin, complete bundled runtime and knowledge,
licenses and an installation README. The hosts use different manifests; their
ZIPs are not interchangeable. Either plugin's build failure or a missing/corrupt
installer blocks publication. Publication does not update a plugin branch,
account installation or marketplace listing. No marketplace catalog or
installation wrapper is packaged.

## Setup and manual checks

Merge the configuration into the default branch. GitHub Actions and the listed
actions must be allowed by organization policy, and the publisher needs
`contents: write`. Configure the Actions secret `INFERRSI_BUILDKITE_READ_TOKEN`
with read-only access to the InferRSI pipeline
([read_builds](https://buildkite.com/docs/apis/rest-api/builds#list-builds-for-a-pipeline)
and [read_artifacts](https://buildkite.com/docs/apis/rest-api/artifacts)).
Only the E2E verification step receives it. No Buildkite write access is required.
Missing access blocks publication. AI summaries additionally use the optional
`DS_API_KEY` secret described above. The workflow guards the canonical
repository and default branch; copies must deliberately update that repository
guard.

Under **Actions → Release bot → Run workflow**, select the default branch and
leave **dry_run** checked. Select **weekly** to rehearse the stable path.
For an eligible commit, check that the E2E job reports the expected commit
and Buildkite build number and the publisher is skipped. A rehearsal with no
eligible changes skips E2E and cannot verify setup.
If a stable release already exists in the current Sunday-to-Saturday window,
the dry run reports a skip before building, even if new commits have landed.
When a build uses generated notes and `DS_API_KEY` is configured, the dry run
also requests a summary and uploads it for inspection.

Before the first weekly publication, run the following command after the
workflow reaches the default branch. The release owner records the successful
build, notes and skipped publisher in [the activation issue](https://github.com/InferMatrixLab/InferRSI/issues/554),
then enables the Actions repository variable `INFERRSI_WEEKLY_RELEASE_ENABLED=true`.
While the variable is unset or false, both scheduled and manually requested
live weekly runs report a skip. Daily previews and manual dry runs remain available.

```bash
gh workflow run release.yml --repo InferMatrixLab/InferRSI --ref <default-branch> \
  -F weekly=true -F dry_run=true
```

For the first Atomic Knowledge release, leave `INFERRSI_ATOMIC_RELEASE_APPROVAL`
unset while running the official dry run. Record its successful four-package
build and Windows replay, including the planned source commit and installation
generation. Set the repository variable to `<commit>@<generation>` for the first
live run. Both scheduled and manual publication check this approval against the
built source and generation. After verifying the first published release, set
the variable to `automatic` to resume routine publication. Clear the approval
to hold publication while keeping dry runs available.

Actions artifacts are retained for seven days. Package versions come from Git
tags/build-generated `_version.py`; plain unbuilt source imports report
`0+unknown`. Build from a full checkout or the supplied sdist. Git archives use
the exported `.git_archival.txt`; when multiple tags share a commit, use the
uploaded wheel/sdist or explicitly select the SCM build version. Development
builds without a stable tag may
have a development version and are not stable releases.

Plugins built from a source checkout without `--release-version` report
`0.0.0+source` as their own version (the Codex and WorkSwarm builders and the
DSH bundle, which has no release mode). Only the release workflow's
`--release-version` stamps the tag version. A clean tag checkout does not
resolve to its tag version by itself.

## Failure and concurrency behavior

Runs are serialized across schedule and manual dispatch. A failed build creates
no remote tag or Release. A later tag/upload/publication failure can leave an
unused tag or private incomplete draft. The bot never moves tags, overwrites
notes/assets or uses `--clobber`. On a later eligible run it allocates the next
unused version for the selected channel, so failures may leave gaps in version numbers. Failed
attempts do not advance the successful-release baseline or suppress retry of
unreleased source. Old drafts remain for an authorized maintainer to inspect.

Tag creation and public publication are separate GitHub operations. Client
checks cannot lock out concurrent owner actions; manage tag protection/immutable
releases separately if needed. Public release corrections use a new version.
No PyPI upload, native installer, automatic merge, hardware experiment or new CI
lane is added. The existing four lanes remain unchanged.

## Sources and verification limits

[JiuwenSwarm v0.2.7](https://github.com/openJiuwen-ai/jiuwenswarm/releases/tag/v0.2.7)
shows bot-authored release notes and downloadable packages. Its publisher is a
[private GitHub App](https://github.com/apps/openjiuwen-release-bot); its pipeline
is not public. InferRSI uses its own built-in-token workflow following GitHub's
[token/trigger rules](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow),
[generated notes](https://docs.github.com/en/repositories/releasing-projects-on-github/automatically-generated-release-notes),
and [publication CLI](https://cli.github.com/manual/gh_release_edit), plus the
[setuptools-scm build/archive contract](https://setuptools-scm.readthedocs.io/latest/usage/).
Remote scheduled execution, repository policy and actual publication remain
unverified until observed in an actual release run.

## Historical one-off formal v0.2.0

The existing workflow accepts `release_v020=true` only through manual dispatch.
It plans exactly v0.2.0 with `prerelease=false`, rejects any already reserved
v0.2.0 or later numeric version, and retains the default-branch, ancestry,
build, package, checksum and no-overwrite guards. Explicit promotion may reuse
the latest preview tree; ordinary runs still skip unchanged trees. Start with
`dry_run=true`; publication requires a separately authorized dispatch with
`dry_run=false` after review and validation. Do not push the tag manually.

The reviewed notes in [v0.2.0 highlights](v0.2.0.md) and generated
changelog use v0.1.1 as their comparison baseline. The live publication race
check still uses the actual latest release, not that historical notes baseline.
This one-off notes path does not call the model API. Wheel, sdist, Codex ZIP,
WorkSwarm ZIP and SHA256SUMS remain bound to the planned source commit.

The daily patch planner continued with v0.2.1 after this promotion.
If a failed one-off attempt has reserved v0.2.0, the planner stops. Inspect the
reservation and obtain a new release decision from the maintainer before retrying.
The recurring Sunday channel now handles subsequent minor releases.
