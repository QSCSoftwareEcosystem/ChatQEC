#!/usr/bin/env bash
# Rerun Table 3 (ChatQEC versus the bare model) for the API models.
#
#   bash scripts/run_api_compare.sh [REPEATS]       # default 3 repeats per config
#
# Four configs: {bare, chatqec} x {Claude Sonnet 4.6, Gemini 3.1 Pro Preview}. Bare and chatqec
# use the same answering model (the bench refuses a mismatch). Temperature is pinned: 0 for
# Claude, 1.0 for Gemini (Google's recommended setting for Gemini 3; lower values can degrade
# it). API models are not bit-for-bit deterministic either way, so each config runs REPEATS
# times and the table reports the mean and the range. The definition and should-refuse items
# are graded by a local judge (muse-glimmer on :8001, started by scripts/serve_local_models.sh), the same judge
# as the local-model runs; each row stores its verdict, so `chatqec eval bench rescore` replays
# the grading without any model call.
#
# Every result file carries a provenance header (git commits, benchmark pins, gold sha256,
# role models, temperature). The script ends by writing $OUT/manifest.json with each file's
# sha256 and summary; `uv run python scripts/check_api_compare.py $OUT` verifies it later.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a

REPEATS="${1:-3}"
JUDGE="muse-glimmer"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="eval/results/api_compare_${STAMP}"
mkdir -p "$OUT"

curl -sf -m 5 localhost:8001/v1/models | grep -q "\"$JUDGE\"" \
  || { echo "judge $JUDGE is not served on :8001 (scripts/serve_local_models.sh)" >&2; exit 1; }

run_provider() {  # provider model temperature: all systems and repeats for one API, in sequence
  local provider="$1" model="$2" temperature="$3"
  for r in $(seq 1 "$REPEATS"); do
    for system in bare chatqec; do
      uv run chatqec eval bench run compare \
        --provider "$provider" --model "$model" --system "$system" \
        --judge-model "$JUDGE" --temperature "$temperature" \
        --out "$OUT/compare_${system}_${model}_r${r}.jsonl" \
        >"$OUT/compare_${system}_${model}_r${r}.log" 2>&1
      echo "done: $system $model r$r"
    done
  done
}

# The two APIs run in parallel; each config's items run one at a time.
run_provider anthropic claude-sonnet-4-6 0 &
run_provider gemini gemini-3.1-pro-preview 1.0 &
wait

uv run python scripts/check_api_compare.py --write "$OUT"
