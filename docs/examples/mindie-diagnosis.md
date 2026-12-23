# Read an offline MindIE step prediction in the dashboard

The caller explicitly launches one simulation and saves its request and result.
The [converter](../../tools/experiments/mindie_diagnosis.py) runs offline and
only publishes a diagnosis. The agent decides whether to act on it. This example
accepts one profile, on simulated A3 hardware.

```sh
mindie sim predict --model qwen3-32b --hardware a3 --tp 4 --step --phase decode --bs 32 --ctx 8192 --stdout-only --json
```

## Capture once per invocation

Start at the root of this InferRSI checkout in a fresh Python 3.11 environment
on Linux. The setup needs network access or a local cache. Use a trusted
MindIE-Agent checkout and ensure its installed executable comes first on PATH.
The caller records the revision used for the build. The version string alone
cannot identify a checkout. No agent plugin, host installation, project grant,
model weights or device is required.

```sh
set -eu
work=$(mktemp -d)
revision=63a266c0085edbd0126b95924413f566fcf15371
git clone --no-checkout https://gitcode.com/Ascend/MindIE-Agent.git "$work/mindie"
git -C "$work/mindie" checkout --detach "$revision"
test "$(git -C "$work/mindie" rev-parse HEAD)" = "$revision"
python -m pip install "$work/mindie" pytest
export PYTHONPATH="$PWD/src:$PWD"
mindie --version
cat > "$work/caller.py" <<'PY'
import subprocess
import sys
from pathlib import Path

from inferrsi.contracts.json_v1 import decode
from tools.experiments.mindie_diagnosis import COMMAND, begin, finish

directory = Path(sys.argv[1])
revision = sys.argv[2]
directory.mkdir()
version = subprocess.check_output(["mindie", "--version"], text=True).strip()
argv = list(COMMAND)
argv[argv.index("--tp") + 1] = sys.argv[3]
request = begin("trial-1", version, revision, argv)
(directory / "request.json").write_bytes(request)
result = subprocess.run(argv, capture_output=True)
(directory / "stdout.json").write_bytes(result.stdout)
binding = finish(request, result.returncode, result.stdout)
(directory / "capture.json").write_bytes(binding)
print(decode(request)["invocation_id"])
sys.exit(result.returncode)
PY
trial="$work/good"
id=$(python "$work/caller.py" "$trial" "$revision" 4)
import_prediction() {
    python -m tools.experiments.mindie_diagnosis "$1/campaign" \
        --candidate trial-1 --invocation "$2" \
        --capture "$1/capture.json" --stdout "$1/stdout.json"
}
import_prediction "$trial" "$id"
python -m inferrsi dashboard --input "$trial/campaign" --output "$trial/report.html"
```

Use a fresh directory for each call. The trusted caller saves the canonical
request **before** launch and immediately binds that request to the process
return code, response `op_id` and SHA-256 of the untouched stdout bytes.
Preserve the expected candidate and invocation ID separately. Never reconstruct
a capture later by joining loose files. Hashes detect substitutions after
capture. Only the caller can attest that a process actually produced the pair.

## Check the candidate and evidence

Open `$trial/report.html` locally. The diagnosis is attached to `trial-1`.
The converter checks the pinned version, revision, exact argv, invocation,
request and response digests, exit status, result envelope and step profile.
The expected `spec_digest` also rejects a different simulator configuration
even if the wrong output was bound at capture. Nanoseconds and milliseconds
must agree.

```sh
python - "$trial" <<'PY'
import json
import sys
from pathlib import Path
from inferrsi.apps.views.dashboard import dashboard_snapshot

directory = Path(sys.argv[1])
data = dashboard_snapshot(directory / "campaign")["data"]
row, = data["candidates"]
assert row["candidate_id"] == "trial-1" and row["external"]["metrics"] == []
assert row["verdict"] == "INCONCLUSIVE" and row["external"]["quality_verdict"] == "NOT_RUN"
assert row["improvement_pct"] is None and data["overview"]["best_improvement_pct"] is None
sources = row["external"]["source_refs"]
assert len(sources) == 2 and all(source["state"] == "present" for source in sources)
assert "45.306954" in (directory / "report.html").read_text(encoding="utf-8")
print("Dashboard", row["candidate_id"], row["verdict"], row["external"]["metrics"])
capture = json.loads((directory / "capture.json").read_bytes())
print("Capture", capture["receipt"])
print("Simulation", json.loads((directory / "stdout.json").read_bytes())["payload"]["span_ms"])
PY
```

Observed on Linux x86-64 with Python 3.11.2 and Windows with Python 3.13.12,
MindIE-Agent `0.2.0` at [63a266c0](https://gitcode.com/Ascend/MindIE-Agent/tree/63a266c0085edbd0126b95924413f566fcf15371)
and InferRSI `b7d286cc` plus this example. The invocation and operation IDs
vary. Retain the full bytes privately. These are the sanitized input and
output values for comparison.

| Input | Process | Result |
| --- | --- | --- |
| Above command | 0, succeeded | `mindie.result/1`, `mindie-sim.predict-step/2`, decode, 45.306954 ms, `hbm_shared`, `structural_probe` |
| Change only TP to 0 | 2, failed | `INVALID_ARGUMENTS`, no new campaign |
| Change only TP to 2 | 0, succeeded | 85.877468 ms for a different profile, rejected |

The [external record](../dashboard/dashboard-external-records.md) has two
SHA-256 source references in order, the request with its receipt
(`capture.json`) and the raw response. The record refers to the candidate
and `candidate.json` links back with `external_record_ref`. A single new
campaign is published only after validation and staging. Existing directories
are never updated. Use a trusted local parent on a filesystem that supports
exclusive directory publication.

The estimate is a diagnosis event. It leaves `metrics=[]`, quality `NOT_RUN`
and performance `INCONCLUSIVE`. It supplies no measured gain or ranking.
Changing either source or the record later hides the diagnosis on the next
dashboard read. An already exported HTML report is a static snapshot.

## Check rejection and isolation

Run this in the same shell. Expect a converter error and no new campaign.
The pinned TP 0 command exits 2 with a JSON error envelope. If stdout is
empty or malformed, `finish()` raises before saving a capture. Keep the raw
files for inspection and skip the import in that case.
Discard the failed invocation for diagnosis. Do not fall back to a prior one.

```sh
bad="$work/bad"
rc=0
bad_id=$(python "$work/caller.py" "$bad" "$revision" 0) || rc=$?
test "$rc" = 2
grep -q 'INVALID_ARGUMENTS' "$bad/stdout.json"
rc=0
import_prediction "$bad" "$bad_id" || rc=$?
test "$rc" = 2
test ! -e "$bad/campaign"
python -m pytest -q tests/examples/test_mindie_diagnosis.py
```

The [offline tests](../../tests/examples/test_mindie_diagnosis.py) also swap
two successful outputs, alter bytes or candidate identity and interrupt
publication. Real reader processes use a disposable offline Knowledge fixture.
Both `knowledge find/read` and legacy `find/read` keep their original grant
behavior. Reading knowledge grants no simulation authority. Conversion never
starts a worker, runs a device test or changes grants.

Apps maintains this caller example. Compare the same inputs, verdicts and
rejections through both paths before retiring it for a future entry point.
