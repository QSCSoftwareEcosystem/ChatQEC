#!/usr/bin/env bash
# Ingest a queue of sources unattended, then embed them and refresh sources/INGESTED.md.
#
# Usage (in tmux):
#   tmux new -s ingest 'bash scripts/overnight_ingest.sh sources/ingest_queue_20261203.tsv'
#
# Prereqs: Qdrant running (scripts/qdrant_local.sh); GEMINI_API_KEY in .env.
# Figures: the vision model (Llama-3.2-11B-Vision) needs ~24 GB free on GPU 0. Stop Muse first
# to get figure descriptions; otherwise the script ingests text only and logs that.
# Safe to rerun: sources already in the registry are skipped. One failure never stops the run.
# Do not commit while it runs (it appends to sources/registry.jsonl).

set -uo pipefail
cd "$(dirname "$0")/.."

QUEUE="${1:?usage: overnight_ingest.sh <queue.tsv>}"
STAMP="$(date +%Y%m%d_%H%M)"
LOG="logs/overnight_ingest_${STAMP}.log"
STATUS="logs/overnight_ingest_${STAMP}.tsv"
PDF_DIR="data/pdfs"
PER_ITEM_TIMEOUT="${PER_ITEM_TIMEOUT:-2400}"   # seconds per source
mkdir -p logs "$PDF_DIR"

set -a; . ./.env; set +a
export CUDA_VISIBLE_DEVICES=0                   # GPU 0 only; leave the others for colleagues

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
if [ "${free_mib:-0}" -ge 24000 ]; then
  FIG="--describe-figures"
else
  FIG="--no-describe-figures"
  echo "GPU 0 has ${free_mib} MiB free (<24000): text only, no figure descriptions." | tee -a "$LOG"
fi

cp sources/registry.jsonl "sources/registry.jsonl.bak_${STAMP}"
echo -e "kind\tsource\tresult\tseconds" > "$STATUS"

in_registry() {  # $1 = string to look for (id or url)
  grep -qF "\"$1\"" sources/registry.jsonl
}

run() {  # $1 kind, $2 label, rest = chatqec ingest args
  local kind="$1" label="$2"; shift 2
  local t0=$SECONDS
  echo "=== $(date +%T) $kind $label" | tee -a "$LOG"
  if timeout "$PER_ITEM_TIMEOUT" uv run chatqec ingest "$@" >>"$LOG" 2>&1; then
    echo -e "$kind\t$label\tok\t$((SECONDS - t0))" >> "$STATUS"
  else
    echo -e "$kind\t$label\tFAILED($?)\t$((SECONDS - t0))" >> "$STATUS"
    echo "    FAILED: $kind $label (see $LOG)" | tee -a "$LOG"
  fi
}

while IFS=$'\t' read -r kind a b c; do
  [[ -z "${kind// }" || "$kind" == \#* ]] && continue
  case "$kind" in
    arxiv)
      if in_registry "arxiv:$a"; then echo -e "arxiv\t$a\tskipped(exists)\t0" >> "$STATUS"; continue; fi
      run arxiv "$a" --arxiv "$a" --full-text $FIG ;;
    url)
      if in_registry "$a"; then echo -e "url\t$a\tskipped(exists)\t0" >> "$STATUS"; continue; fi
      run url "$a" --url "$a" ;;
    github)
      if in_registry "github:$a@${b:0:8}"; then echo -e "github\t$a\tskipped(exists)\t0" >> "$STATUS"; continue; fi
      run github "$a" --github "$a" --commit-sha "$b" --github-paths "$c" ;;
    pdf)
      if grep -qF "$b" sources/registry.jsonl; then echo -e "pdf\t$b\tskipped(exists)\t0" >> "$STATUS"; continue; fi
      f="$PDF_DIR/$(basename "$a")"
      [ -s "$f" ] || curl -sL -A 'Mozilla/5.0' -o "$f" "$a"
      run pdf "$b" --pdf "$f" --title "$b" --pdf-author "$c" \
        --source-license "Lecture notes; indexed locally, not redistributed" $FIG ;;
    *) echo "unknown kind: $kind" | tee -a "$LOG" ;;
  esac
done < "$QUEUE"

echo "=== $(date +%T) embedding all pending sources" | tee -a "$LOG"
uv run chatqec embed --all-pending >>"$LOG" 2>&1 || echo "EMBED FAILED (see $LOG)" | tee -a "$LOG"
uv run python scripts/make_sources_list.py | tee -a "$LOG"

echo "=== $(date +%T) done" | tee -a "$LOG"
awk -F'\t' 'NR>1{split($3,r,"(");n[r[1]]++} END{for(k in n) print k, n[k]}' "$STATUS" | tee -a "$LOG"
echo "status: $STATUS   log: $LOG"
