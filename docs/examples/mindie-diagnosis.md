# Read an offline MindIE step prediction in the dashboard

## First diagnosis

With [base installed](verified-wheels.md#user-installation), run these commands
in an empty directory. No Git checkout, project grant, network, model weights,
simulator or device is needed.

```sh
inferrsi mindie import --sample --campaign demo
inferrsi dashboard --input demo
```

Open `demo/dashboard.html`. The sample is illustrative. Omit `--campaign demo`
for an automatically named directory. The version 1 JSON result includes
`campaign`, `candidate_id`, `invocation_id`, `provenance`, `summary`, two
`source_refs` and the exact `dashboard` command as an argument array.
Errors go to stderr with a nonzero exit. Use a fresh destination under a
trusted local parent with exclusive directory publication support.

## Import a caller's result

With the same base install, bring the caller's `trial-1/receipt.json` and
unmodified `trial-1/stdout.json`. Obtain the independent expected identity
from the trusted caller before accepting the result. This example keeps it
in `trial-1/identity.json`. Protect that file separately from the supplied
results. To make a new prediction, first follow [the caller steps](#run-the-simulator-as-the-caller).

```sh
set -eu
id=$(python -I - <<'PY'
import json
with open("trial-1/identity.json") as source:
    expected = json.load(source)
if expected["candidate_id"] != "trial-1":
    raise SystemExit("Wrong candidate")
print(expected["invocation_id"])
PY
)
inferrsi mindie import --candidate trial-1 --invocation "$id" \
    --receipt trial-1/receipt.json --stdout trial-1/stdout.json --campaign report
inferrsi dashboard --input report
```

The dashboard shows one diagnosis for `trial-1`. The first source is the
request with its bound receipt. The second is the raw process stdout.
[External records](../dashboard/dashboard-external-records.md) carry
`metrics=[]`, quality `NOT_RUN` and performance `INCONCLUSIVE`. There is no
ranking, device measurement or gain. Changed evidence hides the diagnosis
on the next read. An exported HTML file is static.

## Run the simulator as the caller

Only for a **new** prediction. In another empty directory, follow the
[installation steps](verified-wheels.md#user-installation) using `profile=mindie`.
Keep `BUNDLE` set. Run this complete block once in that directory. The caller
controls a private, freshly installed environment and the working directory.
It validates the pinned wheel, module and installed launcher before invoking
the absolute script with isolated Python. A different `mindie` on PATH is ignored.
No InferRSI command launches the simulator.

```sh
set -eu
unset PYTHONPATH
bin="$PWD/env/bin"
"$bin/python" -I - "$BUNDLE" <<'PY'
import base64, hashlib, importlib.metadata as md, importlib.util, json
import platform, subprocess, sys, zipfile
from pathlib import Path

bin_dir = Path(sys.executable).parent
cli, simulator = bin_dir / "inferrsi", bin_dir / "mindie"
revision = "63a266c0085edbd0126b95924413f566fcf15371"
expected_hash = "bfca20a2a9140f9479ff7239dca80adb4ed0faa562cf62f12ae0b8da00d1705d"
wheel = Path(sys.argv[1]) / "mindie_agent-0.2.0-py3-none-any.whl"
repair = "Use Linux x86-64, Python 3.11 and reinstall profile=mindie in a new venv."

def require(ok, message):
    if not ok:
        raise SystemExit(f"{message}. {repair}")

require(sys.platform == "linux" and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 11), "Unsupported caller platform")
require(wheel.is_file() and hashlib.sha256(wheel.read_bytes()).hexdigest() == expected_hash,
        "Missing or unexpected simulator wheel")
try:
    dist = md.distribution("mindie-agent")
except md.PackageNotFoundError:
    raise SystemExit("Missing mindie-agent. " + repair)
require(dist.version == "0.2.0", "Wrong simulator version")
spec = importlib.util.find_spec("mindie_agent")
require(spec and spec.origin == str(dist.locate_file("mindie_agent/__init__.py")),
        "Unexpected module path")
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if name.startswith("mindie_agent/") and not name.endswith("/"):
            installed = dist.locate_file(name)
            require(installed.is_file() and installed.read_bytes() == archive.read(name),
                    f"Unexpected module {name}")
entry = next((p for p in dist.files or () if p.locate().resolve() == simulator.resolve()), None)
require(simulator.is_file() and not simulator.is_symlink() and entry and entry.hash
        and entry.hash.mode == "sha256" and entry.hash.value == base64.urlsafe_b64encode(
            hashlib.sha256(simulator.read_bytes()).digest()).decode().rstrip("="),
        "Unverified console script")
version = subprocess.check_output([sys.executable, "-I", simulator, "--version"], text=True)
require(version.strip() == "mindie-agent 0.2.0", "Unexpected simulator version")

trial = Path("trial-1")
trial.mkdir()
candidate = trial.name
request = trial / "request.json"
start = json.loads(subprocess.check_output(
    [cli, "mindie", "request", "--candidate", candidate, "--output", request]))
argv = ("mindie sim predict --model qwen3-32b --hardware a3 --tp 4 --step "
        "--phase decode --bs 32 --ctx 8192 --stdout-only --json").split()
require(start["candidate_id"] == candidate and start["revision"] == revision
        and start["version"] == version.strip() and start["argv"] == argv,
        "Unexpected prediction request")
invocation = start["invocation_id"]
identity = dict(candidate_id=candidate, invocation_id=invocation, program=str(simulator),
                revision=revision, version=version.strip(), wheel_sha256=expected_hash)
with (trial / "identity.json").open("x") as out:
    json.dump(identity, out)
raw = trial / "stdout.json"
with raw.open("xb") as out:
    rc = subprocess.run([sys.executable, "-I", simulator, *argv[1:]], stdout=out).returncode
subprocess.run([cli, "mindie", "bind", "--candidate", candidate, "--invocation", invocation,
                "--request", request, "--returncode", str(rc), "--stdout", raw,
                "--output", trial / "receipt.json"], check=True)
sys.exit(rc)
PY
```

Return to [import](#import-a-callers-result). You can use the base environment
and remove the caller environment first. Keep the private install report,
identity, request, receipt and exact stdout together in your evidence store
with independent access control for the identity.

### What was checked

The trusted caller retains a fresh request and independent identity before
prediction. It immediately binds the original request digest, invocation,
actual return code, raw stdout digest and operation ID when available.
`bind` records even a nonzero process exit. A successful bind means the
receipt was written. Only the caller can attest how a response was produced.
Never recreate bindings from loose files.

`import` validates the expected candidate and invocation, exact pinned
revision, version, command, receipt and bytes, successful envelope, step
profile digest and matching time units. It rejects a nonzero exit, a wrong
profile, a substituted response or an existing destination. Keep failed
captures for inspection and start a fresh trial. Do not reuse a previous result.

| Linux reference input | Process | Expected import |
| --- | --- | --- |
| Qwen3-32B, simulated A3, TP4, decode, BS32, context 8192 | 0 | `45.306954` ms, `hbm_shared`, `structural_probe` |
| Change only TP to 0 | 2 | `INVALID_ARGUMENTS`, no campaign |
| Change only TP to 2 | 0 | Different profile, no campaign |

These observations use MindIE-Agent 0.2.0 at `63a266c0`. Operation and
invocation IDs vary. [Offline tests](../../tests/examples/test_mindie_diagnosis.py)
cover knowledge grants, response swaps and interrupted publication.
[CLI tests](../../tests/examples/test_mindie_cli.py) compare the compatibility
launcher and the installed interface. The checkout-only
`python -m tools.experiments.mindie_diagnosis CAMPAIGN --capture FILE …`
now forwards to the same publisher. Replace it with
`inferrsi mindie import --campaign CAMPAIGN --receipt FILE …`.
Apps will remove the launcher after one release cycle without regressions.
