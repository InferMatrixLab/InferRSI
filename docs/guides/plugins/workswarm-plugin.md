# InferRSI plugin for WorkSwarm (Developer Preview)

Use InferRSI from **openJiuwen JiuwenSwarm / WorkSwarm v0.2.7** to research an
inference bottleneck, prepare a comparison or inspect existing evidence. This
is the openJiuwen adapter slice of [RFC #152](https://github.com/InferMatrixLab/InferRSI/issues/152).
DSH, three-host acceptance and measured usability remain separate work.

## Download and install

From the [GitHub Releases](https://github.com/InferMatrixLab/InferRSI/releases)
page, download `inferrsi-workswarm-plugin-v<version>.zip` and `SHA256SUMS` for
the same version. Verify the archive's SHA-256 against that file. Select the
WorkSwarm archive; the Codex ZIP has a different native manifest. Release builds
stamp the native manifest and bundled runtime with the same release version.

For a local build from the InferRSI source checkout:

```text
python tools/plugins/build_workswarm_plugin.py
```

The local deliverable is `dist/workswarm-plugin.zip`. Its inspectable package
directory is `dist/workswarm-plugin/inferrsi/`. Both local and release ZIPs have
exactly one native package root:

```text
inferrsi/
  manifest.json
  assets/infermatrix-icon.png
  tools/runtime_info_tool.py
  tools/knowledge_tool.py
  skills/inferrsi/SKILL.md
  skills/inferrsi/scripts/inferrsi.py
  skills/inferrsi-feedback/SKILL.md
  skills/inferrsi-feedback/scripts/
  runtime/manifest.json
  runtime/payload.zip
  runtime/launcher.py
  LICENSE
  README.md
```

The plugin listing avatar uses the same InferMatrix symbol packaged for the
Codex plugin. The native manifest declares `package_type: plugin`,
`id: inferrsi`, `avatar: assets/infermatrix-icon.png`, two
skills with `mode: all`, the `inferrsi_find` and `inferrsi_read` tools for
standalone knowledge, and the read-only `inferrsi_runtime_info` locator. Use
the archive built for your host. Both builders copy the same canonical runtime,
knowledge, resource notices and shared launcher. WorkSwarm keeps that runtime
tree inside `runtime/payload.zip`, so its importer never copies deep resource
paths. The entry bootstrap verifies every payload file, its content identity
and the shared launcher before using a private per-user runtime cache. The
source template alone is incomplete.
Choose a fresh `--output <directory>` for another build; existing outputs and
archives are never overwritten. Building does not register the plugin in a host.

After an interactive optimization the agent offers to keep the run private
or preview a redacted trace. You can also ask `inferrsi-feedback` to preview
one native run later. Local preview uses the installed launcher and omits
prompts and measurements by default. Publishing requires Git, authenticated
GitHub CLI and separate approval of the exact files and public PR.

In the WorkSwarm v0.2.7 web/desktop UI:

1. Open **Extensions (扩展) → My extensions (我的扩展) → Plugins (插件)**.
2. Choose **Create (创建) → Upload file (上传文件创建)** and select the WorkSwarm ZIP.
3. Confirm import and installation, then check that InferRSI is installed.
4. In a conversation in your target project, choose **+ → Extensions → Plugins**
   and select InferRSI.

The v0.2.7 dialog selects a path on the **backend service's filesystem**. For a
remote backend, transfer the ZIP there first; a browser-local file path does not
identify a remote file. Native import and installation are separate backend
operations (`plugin_packages.import_local`, then `plugin_packages.install`).
Import alone does not make a package active. Conversation selection uses
`plugin_names`; there is no package-wide enable switch in this contract.
The legacy TUI `/plugin install <path>` uses skill import and is not the native
package installation route. Public Hub publication is separate.

The bundled core needs Python 3.10+; WorkSwarm v0.2.7 itself needs Python
3.11–3.13. Select an interpreter on the execution host and keep using it.
Core knowledge operations need no InferRSI pip install. PyYAML is optional for
filesystem skill operations; image validators and target engines retain their
own dependencies. The host's model connection is still required for chat.

## Look up knowledge

After selecting InferRSI, ask “Use InferRSI to explain how Diffusers group
offloading overlaps transfers with compute.” You can name a backend if it
matters. The model uses `inferrsi_find` and `inferrsi_read` directly through
WorkSwarm's Python runtime and the bundle's integrity checks.

In a sealed Record v2 release, `query` alone discovers Skills and Cases.
For a mechanism, the model supplies `purpose` and the facts needed to select
an applicable Record. For example, to explain the CUDA implementation:

```json
{"query":"Diffusers group offloading", "purpose":"mechanism", "conditions":{"backend":"cuda"}}
```

A named example is not evidence about the user's deployment. For a target-specific
question, use known facts or ask for missing ones. Changing only the wording
of `query` does not set `conditions`. Source builds without a sealed generation
do not support scoped Record decisions.

Find returns up to three readable hits. `no_match` means no `read.target`
was returned, not that the mechanism does not exist. Check `scope_hint` and
`omissions`. If an encoded target exceeds the reported character limit, use
concise conditions that preserve the same facts. Pass a relevant `read.target`
unchanged to Read and cite the source at that revision.

For an explicit trial, set `INFERRSI_WORKSWARM_OPERATION_MODES=1` in the
host environment before starting WorkSwarm. Each tool call uses the bundled
[standalone mode](runtime-protocol.md#opt-in-to-find-and-read) and stops if
the launcher cannot negotiate it. Tool inputs and `read.target` stay the same.
Optional `scope_hints` describe limits of the available evidence, including
when other matches remain. They confer no permission to open a missing target.
Unset the variable to restore the default tools for future requests.

## First task and execution

To prepare a managed comparison, open your target repository and ask:

> Use InferRSI to research this engine's memory bottleneck. Cite relevant
> knowledge and prepare a comparison without starting an experiment.

Or provide an existing run and ask InferRSI to explain its verdict, missing
evidence and next action. After `skill_tool` loads the entry skill, call
`inferrsi_runtime_info({})`. Its model-facing JSON includes `success` and the
installed absolute `launcher` path. The host hides `skill_directory` from the
rendered skill result; neither that metadata nor the basename-only directory
appendix is a bootstrap path. The locator derives the path from its installed
module, accepts no arguments, writes no files and executes no command. If it
fails, reinstall/select the built native plugin rather than guessing a profile
path. The adapter keeps the target as cwd and delegates to existing research,
Collect/Read/Resource, plan/run and status/report operations. For manual diagnosis:

```text
python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" --plugin-info
python -X utf8 "<PLUGIN_ROOT>/skills/inferrsi/scripts/inferrsi.py" --help
```

`--plugin-info` reports runtime/plugin versions and the build's content identity.
The WorkSwarm bootstrap verifies the payload and cached files before every
invocation. The bundle manifest records per-file SHA-256 values. A missing or
modified runtime fails with a repair message. Knowledge
reads retain their qualified identity, exact revision and attribution; stale
revisions are rejected rather than silently replaced.

`plan` previews a specification and starts no experiment. Freeze validators and
accepted gates before candidate search. Installation grants no new experiment
authority. Use the existing local executor on a prepared target; the adapter
does not install engines, download weights or dispatch SSH jobs.

For swarm work, designate one execution owner for a comparison. Other agents
must not duplicate its runs, edit measured sources/frozen validators or contend
for allocated devices. Carry workspace, interpreter, selected revisions and
existing process/run identities across a handoff. A RunSpec snapshot is not a
distributed device lease.

Keep execution attached to the host's process tool. Cancellation must reach
that process and its cleanup path. After a timeout, disconnect or reconnect,
inspect process state and existing evidence before another invocation; never
silently retry. Existing-run inspection does not resume execution. Preserve
PASS / FAIL / INCONCLUSIVE and distinguish synthetic integration checks from
model-quality or service-performance evidence.

## Update, stop selecting and uninstall

Deselect InferRSI in the conversation selector to stop selecting it. Start a
new conversation if its prior instructions are already in context; deselection
does not erase messages or stop an existing process.

For updates, finish or inspect owned work, deselect and uninstall the old
package, then import/install the fresh ZIP and select it in a new conversation.
Duplicate package IDs are rejected; do not bypass the host registry. Use the
native uninstall action to remove the package. Keep experiment evidence outside
the package directory. Uninstall does not cancel an owned run or delete evidence
in target directories. The adapter adds no service, hook or scheduler.

The verified runtime cache is under `%LOCALAPPDATA%/InferRSI/workswarm-runtime/`
on Windows, or `~/.cache/InferRSI/workswarm-runtime/` elsewhere. It is independent
of the host profile and target repository. Content-addressed entries are
published atomically and verified before use, including concurrent first use.
The shared launcher runs in the same foreground process, preserving cancellation,
cwd and exit codes. The cache persists after commands and uninstall so paths
returned by `skills reference` and `skills resource` remain usable. After all
owned invocations finish, that cache directory can be removed to reclaim space;
the next invocation rebuilds its required entry. Modified cache entries are
rejected rather than executed. Remove the affected entry and retry from a
verified package to repair it. No host configuration or Windows policy is changed.

## Compatibility and verification

The native contract is based on the released **v0.2.7** host, rather than an
assumed universal openJiuwen SDK/plugin format:

- [Manifest specification](https://github.com/openJiuwen-ai/jiuwenswarm/blob/v0.2.7/jiuwenswarm/resources/agent/workspace/skills/plugin-creator/references/manifest-spec.md)
- [Import/install lifecycle](https://github.com/openJiuwen-ai/jiuwenswarm/blob/v0.2.7/jiuwenswarm/server/runtime/extension_package_manager.py)
- [UI import/install flow](https://github.com/openJiuwen-ai/jiuwenswarm/blob/v0.2.7/jiuwenswarm/channels/web/frontend/src/stores/pluginPackageStore.ts)

Run the host's validator in its prepared environment against the built package:

```text
python -X utf8 "<HOST_SOURCE>/jiuwenswarm/resources/agent/workspace/skills/plugin-creator/scripts/validate_plugin.py" "<BUILT_PACKAGE>"
```

`--no-hot-load` checks only structure/quality. A skipped hot-load layer does not
establish actual loading. The host validator's L0/L1/L2 labels refer to plugin
validation, independently of InferRSI's campaign validation ladder.

For the native backend lifecycle, use the host's prepared interpreter from a
scratch directory outside either checkout:

```text
python -X utf8 "<INFERRSI_SOURCE>/tests/apps/check_workswarm_installed.py" --host-source "<HOST_SOURCE>" --archive "<BUILT_ZIP>"
```

The probe also supports the v0.2.10 packaged backend. On macOS, set
`<BACKEND>` to the app's `Contents/Resources/backend` directory. Use absolute
paths and a fresh, disposable `JIUWENSWARM_DATA_DIR` for the outer process:
the executable initializes its own working directory before the script runs.
It takes a script directly, without Python interpreter flags.

```text
"<BACKEND>/workswarm" "<BACKEND>/_internal/jiuwenswarm/resources/agent/workspace/skills/workswarm-builtin/references/capabilities/plugin-creator/scripts/validate_plugin.py" "<BUILT_PACKAGE>"
"<BACKEND>/workswarm" "<INFERRSI_SOURCE>/tests/apps/check_workswarm_installed.py" --host-source "<BACKEND>/_internal" --archive "<BUILT_ZIP>"
```

The check creates its own temporary profile, verifies the host data and local
plugin roots before changing the registry, imports and installs the archive,
checks selected/empty conversation metadata and the installed launcher, then
uninstalls and reinstalls it. It verifies installed runtime hashes, exact reads,
stale-revision rejection, and preservation of an unrelated registry entry and
existing evidence. A real `DeepAgent` loads the native package and dispatches
`skill_tool` followed by `inferrsi_runtime_info` through `AbilityManager.execute`.
The launcher is parsed only from the resulting model-facing `ToolMessage`.
With a standard interpreter the probe invokes it from an external target
workspace using isolated Python. A packaged backend uses its embedded Python
and may reset the process working directory. Structured path metadata is
discarded. Extension unload is also checked. The probe runs in a disposable
subprocess so its SDK log handles close before the parent removes the temporary
profile. The replay invokes no model and does not change the desktop user's profile.

Windows v0.2.7's importer stages and copies the entire package under its data
root. The earlier unpacked layout reproduced `WinError 206` / missing-file
errors in the desktop's ordinary profile. The compact outer package avoids
those deep import paths; the bootstrap uses extended-length paths only for
its own verified Windows cache. Native lifecycle checks use an ordinary data
root without a `\\?\` prefix, rather than masking the importer failure by
changing the host environment.

Validation on **2026-11-03, Windows / Python 3.12**:

| Check | Observed scope |
| --- | --- |
| Official v0.2.7 validator | Quality, static checks and real hot-load passed with zero errors/warnings; one skill and one read-only locator bound |
| Native backend lifecycle | Ordinary isolated data-root import/install/uninstall replay; reinstall, selection metadata and unrelated registry/evidence preservation checks |
| Model-facing bootstrap | Native skill discovery and locator ToolMessages resolve the installed launcher; isolated CLI invocation, unknown-argument rejection and extension unload checked without calling a model |
| Extracted runtime | Both host distributions exercise canonical bytes/notices, isolated exact knowledge reads, stale-revision rejection, optional dependency guidance, preview without execution and synthetic CPU run/status/report for all three verdicts |
| Running desktop backend | Compact ZIP imported and installed through the running desktop's native RPCs in its unchanged default profile; installed launcher and resource reads checked |
| Desktop click workflow, LLM dispatch, cancellation/reconnect | UI error text inspected; click automation unavailable, so a complete UI installation journey and model/cancellation tests remain unverified |

Plain unbuilt source reports runtime version `0+unknown`; `--plugin-info`
reports that development state explicitly. A versioned build can use
`--release-version <version>` only when the already-built runtime agrees;
this stamps generated host metadata without modifying canonical source bytes.
A build without it is a source build, not a release: `manifest.json` `version`
and `plugin_version` in `runtime/manifest.json` and `--plugin-info` are
`0.0.0+source`, while `runtime_version` still reports the bundled runtime. The
marker does not identify the source; compare builds by `content_sha256` and the
source commit.

Actual end-to-end desktop/LLM journeys,
cancellation/reconnect, other host releases and Linux/macOS installation require
their own verification. Packaging or hot-load success alone does not complete
the RFC or demonstrate a usability improvement.
