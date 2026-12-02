#!/usr/bin/env bash
# Retry the errored items of an API compare run, then rewrite and check its manifest.
#
#   bash scripts/retry_api_compare.sh eval/results/api_compare_<stamp> [TOOL_TIMEOUT_S]
#
# Meant to run inside tmux, so it outlives the terminal that started it:
#   tmux new -d -s api_retry "bash scripts/retry_api_compare.sh <run dir> 2>&1 | tee <run dir>/retry.log"
#
# Each file is retried with the settings it was run with (the bench refuses a mismatch), and a
# longer tool timeout: default 7200 s, as in the local-model runs. `bench run --retry-errors`
# replaces only the errored rows and keeps the replaced rows and retry settings in the header.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a

RUN_DIR="${1:?usage: retry_api_compare.sh <run dir> [tool timeout s]}"
TIMEOUT="${2:-7200}"
JUDGE="muse-glimmer"

curl -sf -m 5 localhost:8001/v1/models | grep -q "\"$JUDGE\"" \
  || { echo "judge $JUDGE is not served on :8001 (scripts/serve_local_models.sh)" >&2; exit 1; }

retry_file() {  # file provider model temperature
  local file="$1" provider="$2" model="$3" temperature="$4"
  local rc=0
  uv run chatqec eval bench run compare \
    --provider "$provider" --model "$model" --system chatqec \
    --judge-model "$JUDGE" --temperature "$temperature" \
    --tool-timeout "$TIMEOUT" --retry-errors --out "$file" \
    >"${file%.jsonl}.retry.log" 2>&1 || rc=$?
  echo "$(date '+%F %T') retried: $(basename "$file") (exit $rc)"
}

n=0
for file in "$RUN_DIR"/compare_chatqec_*_r*.jsonl; do
  grep -q '"error": "[^"]' "$file" || continue  # nothing errored in this file
  case "$file" in
    *claude-sonnet-4-6*) retry_file "$file" anthropic claude-sonnet-4-6 0 & ;;
    *gemini-3.1-pro-preview*) retry_file "$file" gemini gemini-3.1-pro-preview 1.0 & ;;
    *) echo "skipping $file: unknown model" >&2; continue ;;
  esac
  n=$((n + 1))
done
echo "$(date '+%F %T') retrying $n files in parallel (tool timeout ${TIMEOUT}s)"
wait

uv run python scripts/check_api_compare.py --write "$RUN_DIR"
