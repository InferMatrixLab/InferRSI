#!/usr/bin/env bash
# Produce the frozen reference for the MiniMax-H3 nightly on THIS machine.
#
# Reads every path from the environment; nothing is baked in. Prints each resolved value
# before launching and refuses to overwrite an existing reference unless H3_FORCE=1.
#
# Required:
#   H3_PYTHON          interpreter with vllm-omni installed
#   H3_MODEL_ROOT      MiniMax-H3 snapshot directory
#   H3_BASELINE_TREE   vllm-omni checkout at the frozen baseline commit
#   H3_PROTOCOL        protocol directory (contains measure.py, workload.json, ...)
# Optional:
#   H3_OUT             where reference.json lands (default: $H3_PROTOCOL)
#   H3_STATE_DIR       scratch for logs, state and MP4s (default: $H3_OUT/setup-state)
#   H3_PORT            service port (default: 19710)
#   H3_FORCE           set to 1 to replace an existing reference

set -euo pipefail

: "${H3_PYTHON:?set H3_PYTHON}"
: "${H3_MODEL_ROOT:?set H3_MODEL_ROOT}"
: "${H3_BASELINE_TREE:?set H3_BASELINE_TREE}"
: "${H3_PROTOCOL:?set H3_PROTOCOL}"

H3_OUT=${H3_OUT:-$H3_PROTOCOL}
H3_STATE_DIR=${H3_STATE_DIR:-$H3_OUT/setup-state}
H3_PORT=${H3_PORT:-19710}
H3_FORCE=${H3_FORCE:-0}

REFERENCE="$H3_OUT/reference.json"

echo "resolved H3_PYTHON       = $H3_PYTHON"
echo "resolved H3_MODEL_ROOT   = $H3_MODEL_ROOT"
echo "resolved H3_BASELINE_TREE= $H3_BASELINE_TREE"
echo "resolved H3_PROTOCOL     = $H3_PROTOCOL"
echo "resolved H3_OUT          = $H3_OUT"
echo "resolved H3_STATE_DIR    = $H3_STATE_DIR"
echo "resolved H3_PORT         = $H3_PORT"

for path in "$H3_PROTOCOL/measure.py" "$H3_PROTOCOL/client_bench.py" \
            "$H3_PROTOCOL/workload.json" "$H3_BASELINE_TREE"; do
  [ -e "$path" ] || { echo "FATAL: missing $path"; exit 10; }
done
if [ -e "$REFERENCE" ] && [ "$H3_FORCE" != "1" ]; then
  echo "FATAL: $REFERENCE exists; set H3_FORCE=1 to replace it"
  exit 11
fi

# The engine is usually provided by the checkout on PYTHONPATH rather than installed into
# the interpreter, so the check runs with the same import path the measurement will use.
PYTHONPATH="$H3_BASELINE_TREE${PYTHONPATH:+:$PYTHONPATH}" "$H3_PYTHON" - <<'PY' || exit 12
import importlib.util, shutil, sys
for name in ("vllm_omni", "torch"):
    if importlib.util.find_spec(name) is None:
        sys.exit(f"FATAL: {name} not importable with {sys.executable}")
missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
if missing:
    sys.exit("FATAL: missing tools " + ", ".join(missing))
print("interpreter and media tools present")
PY

mkdir -p "$H3_STATE_DIR" "$H3_PROTOCOL/reference"
RESULT="$H3_STATE_DIR/reference_measured.json"

echo "[$(date '+%F %T')] measuring the frozen baseline"
"$H3_PYTHON" "$H3_PROTOCOL/measure.py" \
  --project "$H3_BASELINE_TREE" \
  --result "$RESULT" \
  --python "$H3_PYTHON" \
  --model-root "$H3_MODEL_ROOT" \
  --port "$H3_PORT" \
  --state-dir "$H3_STATE_DIR/run"   --no-gate

"$H3_PYTHON" - "$RESULT" "$REFERENCE" "$H3_PROTOCOL" "$H3_BASELINE_TREE" "$H3_MODEL_ROOT" <<'PY'
import json, os, shutil, subprocess, sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(sys.argv[3]))
import h3bench

result_path, reference_path, protocol, tree, model_root = sys.argv[1:6]
measured = json.load(open(result_path, encoding="utf-8"))
scenarios = measured.get("scenarios", {})
values = {name: record.get("median_s") for name, record in scenarios.items()}
if not values or not all(isinstance(v, (int, float)) and v > 0 for v in values.values()):
    sys.exit(f"FATAL: incomplete measurement: {values}")

def git(*args):
    try:
        return subprocess.check_output(["git", "-C", tree, *args], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

model_index = os.path.join(model_root, "model_index.json")
if not os.path.isfile(model_index):
    sys.exit(f"FATAL: missing model manifest {model_index}")

policy_path = os.path.join(protocol, "quality-policy.json")
policy = json.load(open(policy_path, encoding="utf-8"))
retained = policy.setdefault("reference_videos", {})
for name, record in scenarios.items():
    source = record.get("mp4_run1")
    if not source or not os.path.isfile(source):
        sys.exit(f"FATAL: missing reference video for {name}: {source}")
    target = os.path.join("reference", f"{name}_run1.mp4")
    shutil.copyfile(source, os.path.join(protocol, target))
    retained.setdefault(name, target)
json.dump(policy, open(policy_path, "w", encoding="utf-8"), indent=2)

document = {
    "e2e": values,
    "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "host": h3bench.host_name(),
    "gpus": h3bench.gpu_list(),
    "workload_sha256": h3bench.workload_sha256(),
    "model_index_sha256": h3bench.sha256_file(model_index),
    "build": {"commit": git("rev-parse", "HEAD"), "describe": git("describe", "--always", "--dirty")},
    "serve_args": measured.get("serve_args"),
    "source_result": os.path.abspath(result_path),
}
json.dump(document, open(reference_path, "w", encoding="utf-8"), indent=2)
print(json.dumps(document, indent=2))
PY

echo "[$(date '+%F %T')] reference written to $REFERENCE"
