# InferRSI plugin for Antigravity (Developer Preview)

Use InferRSI from an Antigravity conversation in your target repository:
research a bottleneck, prepare a controlled comparison, or inspect an existing
run or campaign.

## Build and install

Build and verify the Antigravity ZIP manually from the same InferRSI source
checkout. The tag workflow publishes plugin ZIPs for Codex and WorkSwarm only.

```bash
python tools/plugins/build_antigravity_plugin.py
python tools/release/check_release.py feedback dist/antigravity-plugin.zip --host antigravity
```

The second command compares both skills, the launcher and the three feedback
helpers with the build checkout. It rejects missing or extra helpers and
checks that the manifest lists exactly their SHA-256 digests.
The local deliverable is `dist/antigravity-plugin.zip`, and its inspectable
package directory is `dist/antigravity-plugin/`. Both contain one `inferrsi/`
plugin root:

```text
inferrsi/
  plugin.json
  assets/infermatrix-icon.png
  skills/inferrsi/SKILL.md
  skills/inferrsi/scripts/inferrsi.py
  skills/inferrsi-feedback/SKILL.md
  skills/inferrsi-feedback/scripts/
  skills/inferrsi-grilling/SKILL.md
  skills/inferrsi-grilling/references/grilling.md
  skills/inferrsi-grilling/references/brief-template.md
  skills/inferrsi-grilling/references/grilling-LICENSE
  runtime/manifest.json
  runtime/inferrsi/
  LICENSE
  README.md
```

The bundle includes the canonical InferRSI runtime and knowledge corpus, so no
separate `pip install` is required for core knowledge and harness operations.
Requires Python 3.10 or newer on the execution host.

After delivering an interactive optimization result, the agent asks once
whether to preview a redacted trace locally. The run stays private by default.
If you decline or do not reply, the agent stops without exporting anything.
It skips the question for private, offline or unattended work. You can still
invoke `inferrsi-feedback` later for one native run.

A public PR requires Git, authenticated GitHub CLI and separate approval of
the exact files, PR text and destination repository.

### Install into Antigravity

Using the Antigravity CLI (`agy`):

```bash
agy plugin validate --strict dist/antigravity-plugin
agy plugin install dist/antigravity-plugin
agy plugin enable inferrsi
```

Or copy the built `dist/antigravity-plugin` directory to
`~/.gemini/config/plugins/inferrsi/` and open a new conversation in your target
workspace. Antigravity loads the plugin automatically on the next turn.

## Verify the runtime

From a conversation in your target repository, ask Antigravity to check the
InferRSI plugin or run:

> Use InferRSI to research an inference bottleneck in this repository.

You can also verify the bundled launcher directly:

```bash
python -X utf8 ~/.gemini/config/plugins/inferrsi/skills/inferrsi/scripts/inferrsi.py --plugin-info
```

## Notes and scope

- **Primary tasks and grilling**: Both `inferrsi` and the opt-in
  `inferrsi-grilling` interview skill are bundled.
- **Dashboard**: Run `dashboard --input <dir> --live --port 0` locally through
  the bundled launcher and open the printed loopback URL in your browser.
- **Transcript attribution**: `read_window` automatically detects Antigravity
  `transcript.jsonl` / `transcript_full.jsonl` files and attributes
  `run_command` and `read_file` corpus observations as well as assistant
  decisions (`PLANNER_RESPONSE.content`). Truncated tool outputs are marked
  `runtime_truncated` and kept in `uncertain`.
