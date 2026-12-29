# InferRSI for OpenCode

Install the [InferRSI 0.4.18 wheel](https://github.com/InferMatrixLab/InferRSI/releases/tag/v0.4.18) in a clean virtual environment. Use Python 3.12 and OpenCode 1.19.6 for the tested setup. The adapter accepts stable 0.4.x versions starting at 0.4.18; other versions fail before navigation. It ships no runtime or knowledge data.

From the directory containing this guide, set `project` to an existing trusted workspace:

```sh
export INFERRSI_BIN=/absolute/path/to/venv/bin/inferrsi
project=/absolute/path/to/project
mkdir -p "$project/.opencode/plugins"
cp -i inferrsi.js "$project/.opencode/plugins/"
cd "$project"
opencode debug config
opencode
```

Look for `inferrsi` in the resolved commands. OpenCode supplies `@opencode-ai/plugin`. An existing command of the same name wins. Without `INFERRSI_BIN`, the executable is resolved on PATH. Remove only the copied file and restart OpenCode to uninstall.

Try `/inferrsi Investigate KV cache pressure`. The command asks the agent to plan, not to edit or benchmark. It does not restrict other OpenCode tools. `inferrsi_task` lists installed tasks when called without arguments and returns the full `instructions` for a selected `task`. `inferrsi_find` accepts a `query`, not CLI options. Both require the sealed catalog from `inferrsi knowledge find`. No checkout, alternate host, external source or catalog flags are forwarded. The adapter drops `INFERRSI_KNOWLEDGE_GENERATION`, `PYTHONPATH` and `PYTHONHOME` in child processes.

Find uses `--no-external` and reports the generation and release source (0.4.18 omits the source field, so the adapter checks the catalog generation and installed hits). Pinned `read_args` are data only. No follow-up Read tool or shell execution is provided. Empty hits have `no_match: true`; missing CLI, failed commands, malformed JSON and unexpected sources fail the tool instead. Restart after changing the CLI environment.

## Reproduce the checks

In a scratch directory with Node 22.12+ and npm, copy `inferrsi.js` and `adapter.test.mjs` together. Do not put tests in the host plugin directory.

```sh
npm install --ignore-scripts @opencode-ai/plugin@1.19.6
node --test adapter.test.mjs
INFERRSI_SMOKE=1 INFERRSI_BIN=/absolute/path/to/venv/bin/inferrsi node --test adapter.test.mjs
```

The first run uses an offline POSIX fixture. The second compares all seven procedures and the pinned KV cache results with the installed CLI. Tested on macOS arm64 only; host registration and direct SDK calls do not establish live model tool selection. Other OS, CLI and OpenCode versions are unverified.
