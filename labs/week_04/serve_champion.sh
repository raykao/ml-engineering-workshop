#!/usr/bin/env bash
# Day 17: serve the current champion over REST with `mlflow models serve`, score it with curl,
# then shut it down. Run from the repository root after day_017_model_registry.py:
#
#   bash labs/week_04/serve_champion.sh
#
# Uses the same tracking store as the labs (labs/week_04/output/mlflow.db) unless
# MLFLOW_TRACKING_URI is already set. PORT defaults to 5001 (5000 is the tracking server).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
PORT="${PORT:-5001}"
MODEL_URI="${MODEL_URI:-models:/build-failure-predictor@champion}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///$REPO_ROOT/labs/week_04/output/mlflow.db}"
export MLFLOW_DISABLE_AGENT_HINT=1
LOG="$REPO_ROOT/labs/week_04/output/serve.log"
mkdir -p "$(dirname "$LOG")"

# --env-manager local: reuse this virtualenv instead of building a fresh one from requirements.txt.
"$UV" run mlflow models serve -m "$MODEL_URI" --env-manager local --host 127.0.0.1 -p "$PORT" \
  >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

echo "waiting for $MODEL_URI on :$PORT ..."
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$PORT/ping" >/dev/null; then break; fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/ping" >/dev/null || { echo "server did not start"; cat "$LOG"; exit 1; }

echo "GET /version -> $(curl -s "http://127.0.0.1:$PORT/version")"

echo "POST /invocations (dataframe_split, two runs):"
curl -s "http://127.0.0.1:$PORT/invocations" -H 'Content-Type: application/json' -d '{
  "dataframe_split": {
    "columns": ["repo","language","runner_os","branch_type","lines_added","lines_deleted",
                "files_changed","tests_changed","dependency_update","author_tenure_days",
                "author_recent_failures","hour_of_day","day_of_week","repo_flaky_tests","cache_hit"],
    "data": [["svc-users","go","ubuntu","main",12,3,2,1,0,1500,0,14,2,1,1.0],
             ["svc-auth","rust","windows","feature",900,300,25,0,0,30,3,23,4,6,null]]
  }
}'
echo

echo "POST /invocations (dataframe_records, one run):"
curl -s "http://127.0.0.1:$PORT/invocations" -H 'Content-Type: application/json' -d '{
  "dataframe_records": [{"repo":"svc-web","language":"typescript","runner_os":"macos",
    "branch_type":"dependabot","lines_added":20,"lines_deleted":18,"files_changed":2,
    "tests_changed":0,"dependency_update":1,"author_tenure_days":900,
    "author_recent_failures":1,"hour_of_day":3,"day_of_week":4,"repo_flaky_tests":2,
    "cache_hit":0.0}]
}'
echo

echo "POST /invocations (missing columns -> schema error):"
curl -s -o /dev/null -w "HTTP %{http_code}\n" "http://127.0.0.1:$PORT/invocations" \
  -H 'Content-Type: application/json' -d '{"dataframe_records": [{"repo": "svc-web"}]}'
