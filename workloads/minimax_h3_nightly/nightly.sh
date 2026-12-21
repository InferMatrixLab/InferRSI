#!/usr/bin/env bash
# MiniMax-H3 nightly e2e optimization driver (general scaffold).
#
# Stage 1 (implemented): take the campaign lock, derive tonight's threshold and per-scenario
#   caps from the accepted-result record, and start one project session.
# Stage 2 (placeholder): run a headless coding agent that drives start -> round -> final.
#   Set H3_AGENT_CMD to enable; it is intentionally unset here.
#
# Required environment:
#   H3_PROJECT        vllm-omni tree of the current incumbent
#   H3_CAMPAIGN_ROOT  writable directory for sessions, results and state
#   H3_PROTOCOL       this protocol directory (a copy, not the live one)
#   H3_PYTHON         interpreter that has inferrsi and vllm-omni installed
#   H3_MODEL_ROOT     model snapshot directory
# Required to start a session (not to stage one):
#   H3_TARGET_REVIEW  target review JSON calibrated against tonight's staged protocol;
#                      the freeze rejects a review that does not match those files
#   H3_DEVICE_SCOPE   device model and topology, for example "4xH100 NVLink"
#   H3_INTAKE         approved intake record for this campaign shape; the CLI refuses to
#                      start a project campaign without one
#   H3_REFERENCE_GUARD  approved reference freshness JSON, required for the default
#                      reference_then_candidate comparison
# The driver runs in two steps. Without H3_TARGET_REVIEW it stages tonight's protocol
# (including caps.json) and prints the path and the command to continue. Calibrate that
# staged directory, write the review, then re-run with the same H3_STAMP and the review.
# Optional:
#   H3_ROUNDS (6), H3_MAX_MINUTES (180), H3_EVAL_TIMEOUT (1200)
#   H3_QUALITY_TIER (strict), H3_IMPROVEMENT (5)
#   H3_INCLUDE (vllm_omni)  space-separated paths inside H3_PROJECT that the session
#                            freezes and measures; an edit outside them is invisible
#   H3_STAMP  fixed timestamp for a replay or test; defaults to the wall clock
#   H3_AGENT_CMD (unset)
#
# state.json shape (written after an accepted night):
#   {"best": {"8step": 0.94, "50step": 0.97}}   normalized against protocol/reference.json

set -euo pipefail

: "${H3_PROJECT:?set H3_PROJECT}"
: "${H3_CAMPAIGN_ROOT:?set H3_CAMPAIGN_ROOT}" "${H3_PROTOCOL:?set H3_PROTOCOL}"
: "${H3_PYTHON:?set H3_PYTHON}" "${H3_MODEL_ROOT:?set H3_MODEL_ROOT}"

ROUNDS=${H3_ROUNDS:-6}
MAX_MINUTES=${H3_MAX_MINUTES:-180}
EVAL_TIMEOUT=${H3_EVAL_TIMEOUT:-1200}
QUALITY_TIER=${H3_QUALITY_TIER:-strict}
IMPROVEMENT=${H3_IMPROVEMENT:-5}
INCLUDES=${H3_INCLUDE:-vllm_omni}

mkdir -p "$H3_CAMPAIGN_ROOT"
STATE="$H3_CAMPAIGN_ROOT/state.json"
CAPS="$H3_CAMPAIGN_ROOT/caps.json"
STAMP=${H3_STAMP:-$(date +%Y%m%d-%H%M%S)}
SESSION="$H3_CAMPAIGN_ROOT/session-$STAMP"
NIGHT_PROTOCOL="$H3_CAMPAIGN_ROOT/protocol-$STAMP"
LOG="$H3_CAMPAIGN_ROOT/nightly-$STAMP.log"

# One nightly at a time. A second invocation exits 75 instead of corrupting a lease.
exec 9>"$H3_CAMPAIGN_ROOT/.nightly.lock"
if ! flock -n 9; then
  echo "another nightly holds $H3_CAMPAIGN_ROOT/.nightly.lock; exiting"
  exit 75
fi

# Each night freezes its own copy of the protocol, so a cap cannot change under a session
# that already started: the measurement command names {protocol}, and that is the frozen
# copy. Caps only tighten. Tonight's cap is the smaller of the accepted value and the last
# issued one, clamped to the reference at 1.0; a later state file cannot loosen an earlier
# limit. The last issued caps are kept in the campaign root as tomorrow's floor.
CAPS_TMP="$H3_CAMPAIGN_ROOT/caps-$STAMP.json"
"$H3_PYTHON" - "$STATE" "$CAPS" "$CAPS_TMP" <<'PY'
import json, sys
state_path, floor_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    accepted = json.load(open(state_path, encoding="utf-8")).get("best") or {}
except FileNotFoundError:
    accepted = {}
try:
    floor = json.load(open(floor_path, encoding="utf-8"))
except FileNotFoundError:
    floor = {}
caps = {}
for name in sorted(set(accepted) | set(floor)):
    caps[name] = min(float(accepted.get(name, 1.0)), float(floor.get(name, 1.0)), 1.0)
json.dump(caps, open(out_path, "w", encoding="utf-8"), indent=2)
json.dump({**floor, **caps}, open(floor_path, "w", encoding="utf-8"), indent=2)
print("caps:", caps or "first night, all 1.0")
PY

if [ -d "$NIGHT_PROTOCOL" ]; then
  # Staging is what the review was calibrated against. If state changed since then, the
  # caps would differ from the reviewed files, so refuse instead of mutating them.
  if ! cmp -s "$CAPS_TMP" "$NIGHT_PROTOCOL/caps.json"; then
    echo "state.json changed after $NIGHT_PROTOCOL was staged; re-stage with a new H3_STAMP and recalibrate" >&2
    exit 2
  fi
  rm -f "$CAPS_TMP"
else
  mkdir -p "$NIGHT_PROTOCOL"
  cp -a "$H3_PROTOCOL/." "$NIGHT_PROTOCOL/"
  mv "$CAPS_TMP" "$NIGHT_PROTOCOL/caps.json"
fi

if [ -z "${H3_TARGET_REVIEW:-}" ]; then
  echo "[$(date '+%F %T')] staged $NIGHT_PROTOCOL" | tee -a "$LOG"
  echo "calibrate that protocol, write its target review, then re-run with:"
  echo "  H3_TARGET_REVIEW=<review.json> H3_STAMP=$STAMP bash $0"
  exit 0
fi

: "${H3_DEVICE_SCOPE:?set H3_DEVICE_SCOPE}" "${H3_INTAKE:?set H3_INTAKE}"
: "${H3_REFERENCE_GUARD:?set H3_REFERENCE_GUARD}"

echo "[$(date '+%F %T')] threshold=${IMPROVEMENT}% vs incumbent, tier ${QUALITY_TIER}" | tee -a "$LOG"

MEASURE="\"{python}\" \"{protocol}/measure.py\" --project \"{candidate}\" --result \"{result}\" --model-root \"$H3_MODEL_ROOT\" --caps \"{protocol}/caps.json\""
QUALITY="\"{python}\" \"{protocol}/quality.py\" --project \"{candidate}\" --reference \"{baseline}\" --result \"{result}\" --model-root \"$H3_MODEL_ROOT\" --tier \"$QUALITY_TIER\""

run_session() {
  local include_args=()
  for path in $INCLUDES; do include_args+=(--include "$path"); done
  "$H3_PYTHON" -m inferrsi session start project \
    --intake "$H3_INTAKE" \
    --repo "$H3_PROJECT" \
    "${include_args[@]}" \
    --protocol "$NIGHT_PROTOCOL" \
    --instructions "$NIGHT_PROTOCOL/task.md" \
    --target-review "$H3_TARGET_REVIEW" \
    --device-scope "$H3_DEVICE_SCOPE" \
    --reference-guard "$H3_REFERENCE_GUARD" \
    --measure-command "$MEASURE" \
    --quality-command "$QUALITY" \
    --metric-key gate_ratio --metric-unit ratio --direction minimize \
    --quality-key passed \
    --quality-benchmark "$("$H3_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset"])' "$NIGHT_PROTOCOL/quality-policy.json")" \
    --scope "4 GPU, every scenario in workload.json, client e2e" \
    --min-improvement-pct "$IMPROVEMENT" \
    --warmups 0 --repetitions 1 --decision point --round-mode up_to \
    --rounds "$ROUNDS" --max-minutes "$MAX_MINUTES" \
    --evaluation-timeout-seconds "$EVAL_TIMEOUT" \
    --python "$H3_PYTHON" \
    --knowledge on \
    --session "$SESSION"
}

# Stage 2 hook. Left empty on purpose: the executing agent, its host and its credentials
# are not decided yet. When chosen, wrap run_session in that agent's headless invocation,
# for example `claude -p "$(cat "$H3_PROTOCOL/task.md")" --max-turns N` or `codex exec`.
if [ -n "${H3_AGENT_CMD:-}" ]; then
  echo "[$(date '+%F %T')] agent mode: $H3_AGENT_CMD" | tee -a "$LOG"
  H3_AGENT_CMD="$H3_AGENT_CMD" bash -c "$H3_AGENT_CMD" 2>&1 | tee -a "$LOG"
else
  echo "[$(date '+%F %T')] no H3_AGENT_CMD: starting the campaign only" | tee -a "$LOG"
  run_session 2>&1 | tee -a "$LOG"
fi

# After a PASS, record the accepted normalized values so tomorrow's caps tighten. The driver
# keeps the smaller of this value and the last issued cap, so an edit can tighten a cap but
# never loosen one:
#   {"best": {"8step": <e2e/reference>, "50step": <e2e/reference>}}
echo "[$(date '+%F %T')] nightly finished; session at $SESSION" | tee -a "$LOG"
