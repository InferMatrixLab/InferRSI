#!/usr/bin/env bash
# MiniMax-H3 nightly e2e optimization driver.
#
# Stage 1 (implemented): take the campaign lock, compute tonight's threshold from the
#   record of accepted results, and start one project session. The session prints the next
#   action; an operator or an agent continues from there.
# Stage 2 (placeholder): run a headless coding agent that drives start -> round -> final.
#   Set H3_AGENT_CMD to enable; it is intentionally unset here.
#
# Required environment:
#   H3_REPO           InferRSI checkout
#   H3_PROJECT        vllm-omni tree of the current incumbent
#   H3_CAMPAIGN_ROOT  writable directory for sessions, results and state
#   H3_PROTOCOL       this protocol directory (a copy, not the live one)
#   H3_PYTHON         interpreter that has inferrsi and vllm-omni installed
#   H3_MODEL_ROOT     model snapshot directory
# Optional:
#   H3_ROUNDS (6), H3_MAX_MINUTES (180), H3_EVAL_TIMEOUT (1200)
#   H3_QUALITY_TIER (strict), H3_BASE_IMPROVEMENT (5), H3_NIGHTLY_GROWTH (5)
#   H3_AGENT_CMD (unset)

set -euo pipefail

: "${H3_REPO:?}" "${H3_PROJECT:?}" "${H3_CAMPAIGN_ROOT:?}" "${H3_PROTOCOL:?}"
: "${H3_PYTHON:?}" "${H3_MODEL_ROOT:?}"

ROUNDS=${H3_ROUNDS:-6}
MAX_MINUTES=${H3_MAX_MINUTES:-180}
EVAL_TIMEOUT=${H3_EVAL_TIMEOUT:-1200}
QUALITY_TIER=${H3_QUALITY_TIER:-strict}
BASE_IMPROVEMENT=${H3_BASE_IMPROVEMENT:-5}
NIGHTLY_GROWTH=${H3_NIGHTLY_GROWTH:-5}

mkdir -p "$H3_CAMPAIGN_ROOT"
STATE="$H3_CAMPAIGN_ROOT/state.json"
STAMP=$(date +%Y%m%d-%H%M)
SESSION="$H3_CAMPAIGN_ROOT/session-$STAMP"
LOG="$H3_CAMPAIGN_ROOT/nightly-$STAMP.log"

# One nightly at a time. A second invocation exits 75 instead of corrupting a lease.
exec 9>"$H3_CAMPAIGN_ROOT/.nightly.lock"
if ! flock -n 9; then
  echo "another nightly holds $H3_CAMPAIGN_ROOT/.nightly.lock; exiting"
  exit 75
fi

# Tonight's threshold: base improvement on the first night, then continue growing from
# the best accepted gate_ratio. baseline ratio is 1.0 by construction.
read -r TARGET_PCT LAST_RATIO < <("$H3_PYTHON" - "$STATE" "$BASE_IMPROVEMENT" "$NIGHTLY_GROWTH" <<'PY'
import json, sys
state_path, base, growth = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
try:
    state = json.load(open(state_path, encoding="utf-8"))
except FileNotFoundError:
    state = {}
best = state.get("best_gate_ratio")
if best is None:
    print(f"{base:.3f} 1.000000")
else:
    best = float(best)
    target = best * (1 - growth / 100)
    print(f"{(1 - target) * 100:.3f} {best:.6f}")
PY
)

echo "[$(date '+%F %T')] target=${TARGET_PCT}% (best ratio ${LAST_RATIO}), quality tier ${QUALITY_TIER}" | tee -a "$LOG"

MEASURE="\"{python}\" \"{protocol}/measure.py\" --project \"{candidate}\" --result \"{result}\" --model-root $H3_MODEL_ROOT"
QUALITY="\"{python}\" \"{protocol}/quality.py\" --project \"{candidate}\" --reference \"{baseline}\" --result \"{result}\" --model-root $H3_MODEL_ROOT --tier $QUALITY_TIER"

run_session() {
  H3_QUALITY_TIER="$QUALITY_TIER" "$H3_PYTHON" -m inferrsi session start project \
    --repo "$H3_PROJECT" \
    --include src/inferrsi \
    --protocol "$H3_PROTOCOL" \
    --instructions "$H3_PROTOCOL/task.md" \
    --measure-command "$MEASURE" \
    --quality-command "$QUALITY" \
    --metric-key gate_ratio --metric-unit ratio --direction minimize \
    --quality-key passed \
    --quality-benchmark minimax-h3-t2va-1344x768-8step-209f-20261204 \
    --scope "4 GPU, 8step/209f and 50step/124f, client e2e" \
    --min-improvement-pct "$TARGET_PCT" \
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

# Record the accepted ratio for tomorrow. The session's final record names the number;
# until an automated reader exists, the operator updates state.json after a PASS.
echo "[$(date '+%F %T')] nightly finished; session at $SESSION" | tee -a "$LOG"
