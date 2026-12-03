#!/usr/bin/env bash
# Run the 73 compare-extra items (ChatQEC versus the bare model) on all four models.
#
#   tmux new -d -s compare_extra "bash scripts/run_compare_extra.sh 2>&1 | tee -a <log>"
#   bash scripts/run_compare_extra.sh [REPEATS] [OUT_DIR]   # rerun with OUT_DIR to resume
#
# Everything runs on GPU 0, which holds one local model at a time:
#   A  Muse served: Claude Sonnet 4.6 (temperature 0) and Gemini 3.1 Pro Preview (1.0) graded
#      live by Muse; Muse answering with its verdicts deferred.
#   B  Gemma served on GPU 0: Gemma answering (verdicts deferred), then Gemma grades the
#      Muse files (`bench rescore --judge-model gemma-4`).
#   C  Muse served again: Muse grades the Gemma files. Muse stays up.
# At most 3 chatqec processes run at once (each loads a ~2.4 GB reranker next to the served
# model); bare runs use no GPU. Files are run with --resume, so rerunning with the same
# OUT_DIR finishes what is missing. Ends by writing and checking $OUT/manifest.json.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a

REPEATS="${1:-3}"
OUT="${2:-eval/results/compare_extra_$(date +%Y%m%d_%H%M%S)}"
BENCH="compare-extra"
TIMEOUT=7200
MEM_UTIL=0.80  # Muse on GPU 0
# Gemma needs 7.1 GiB of KV cache for a 32k context: 0.80 leaves 4.3 GiB, 0.87 enough. The
# ~6 GB left then fits one chatqec process (a reranker plus decoder headroom).
GEMMA_MEM_UTIL=0.87
PHASE="${PHASE:-A}"  # PHASE=B resumes from the Gemma phase (phase A files complete)
mkdir -p "$OUT"

log() { echo "$(date '+%F %T') $*"; }

wait_served() {  # port model: wait up to 20 min for vLLM to serve model
  for _ in $(seq 240); do
    curl -sf -m 5 "localhost:$1/v1/models" | grep -q "\"$2\"" && { log "$2 up on :$1"; return 0; }
    sleep 5
  done
  log "FATAL: $2 did not come up on :$1"; exit 1
}

stop_served() {  # port: stop the vLLM server on that port and wait for GPU 0 to empty
  local pid
  pid=$(pgrep -f "[v]llm serve .*--port $1" || true)
  [ -n "$pid" ] && kill $pid
  for _ in $(seq 120); do
    [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 3000 ] \
      && { log "GPU 0 free (stopped :$1)"; return 0; }
    sleep 5
  done
  log "FATAL: GPU 0 still busy after stopping :$1"; exit 1
}

run() {  # system provider model judge repeat [temperature]
  local system="$1" provider="$2" model="$3" judge="$4" r="$5" temp="${6:-}" rc=0
  local f="$OUT/compare_${system}_${model}_r${r}"
  uv run chatqec eval bench run "$BENCH" --provider "$provider" --model "$model" \
    --system "$system" --judge-model "$judge" ${temp:+--temperature "$temp"} \
    --tool-timeout "$TIMEOUT" --resume --out "$f.jsonl" >>"$f.log" 2>&1 || rc=$?
  log "done: $system $model r$r (exit $rc)"
}

rescore() {  # judge file...: grade deferred verdicts in place
  local judge="$1" f rc; shift
  for f in "$@"; do
    rc=0
    uv run chatqec eval bench rescore "$BENCH" "$f" --judge-model "$judge" --out "$f.tmp" \
      >>"${f%.jsonl}.log" 2>&1 && mv "$f.tmp" "$f" || rc=$?
    log "rescored $(basename "$f") with $judge (exit $rc)"
  done
}

lane() {  # system provider model judge [temperature]: the repeats in sequence
  for r in $(seq 1 "$REPEATS"); do run "$1" "$2" "$3" "$4" "$r" "${5:-}"; done
}

log "out: $OUT  repeats: $REPEATS  tool timeout: ${TIMEOUT}s"
while pgrep -f '[r]etry-errors' >/dev/null; do sleep 60; done  # the API retries share GPU 0
log "no retries running"

if [ "$PHASE" = A ]; then
# A: Muse on GPU 0
wait_served 8001 muse-glimmer
lane chatqec anthropic claude-sonnet-4-6 muse-glimmer 0 &
lane chatqec gemini gemini-3.1-pro-preview muse-glimmer 1.0 &
lane chatqec local muse-glimmer deferred &
(
  lane bare anthropic claude-sonnet-4-6 muse-glimmer 0
  lane bare gemini gemini-3.1-pro-preview muse-glimmer 1.0
  lane bare local muse-glimmer deferred
) &
wait
log "phase A done"
fi

# B: Gemma on GPU 0
stop_served 8001
GEMMA_GPU=0 GPU_MEM_UTIL=$GEMMA_MEM_UTIL scripts/serve_local_models.sh gemma
wait_served 8002 gemma-4
lane bare local gemma-4 deferred &
pids=()
for r in $(seq 1 "$REPEATS"); do  # one chatqec process at a time
  run chatqec local gemma-4 deferred "$r" & pids+=($!)
  if [ ${#pids[@]} -eq 1 ]; then wait "${pids[@]}"; pids=(); fi
done
wait
rescore gemma-4 "$OUT"/compare_*_muse-glimmer_r*.jsonl
log "phase B done"

# C: Muse back on GPU 0, grades Gemma
stop_served 8002
MUSE_GPU=0 GPU_MEM_UTIL=$MEM_UTIL scripts/serve_local_models.sh muse
wait_served 8001 muse-glimmer
rescore muse-glimmer "$OUT"/compare_*_gemma-4_r*.jsonl
log "phase C done"

uv run python scripts/check_api_compare.py --write "$OUT"
log "finished"
