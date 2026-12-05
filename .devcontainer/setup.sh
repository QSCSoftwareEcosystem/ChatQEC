#!/usr/bin/env bash
# One-time setup on Linux x86_64: uv, Qdrant, the app, the CPU tools, and the corpus index.
# Run from a clone:  bash .devcontainer/setup.sh
set -euo pipefail

QDRANT_VERSION="1.12.0"   # same as docker-compose.yml
# CPU-only tool extras. Left out: cudaq (needs a GPU), mle (Gurobi licence),
# guppy (runs user programs; off by default anyway).
TOOL_EXTRAS="lightstim,tsim,ibm,decoders,paulice,ft,deltakit,decoderbench,ftprimitive"

cd "$(dirname "$0")/.."
# Keys may live in .env (as the README suggests); load them for this script too.
if [ -f .env ]; then set -a; . ./.env; set +a; fi
mkdir -p "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"

echo "==> uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

echo "==> qdrant $QDRANT_VERSION"
if ! command -v qdrant >/dev/null; then
  curl -fsSL "https://github.com/qdrant/qdrant/releases/download/v${QDRANT_VERSION}/qdrant-x86_64-unknown-linux-gnu.tar.gz" \
    | tar -xz -C "$HOME/.local/bin" qdrant
fi

echo "==> ChatQEC app"
uv sync

echo "==> QEC tools (chatqec-tools)"
uv tool install --force --python 3.11 "./packages/chatqec-tools[${TOOL_EXTRAS}]"

echo "==> IQM environment"
# iqm-client pins versions that conflict with the other tool extras, so the
# iqm_* tools call it in its own Python environment.
if [ -n "${IQM_TOKEN:-}" ]; then
  bash packages/chatqec-tools/scripts/setup_iqm_env.sh
else
  echo "No IQM_TOKEN set, so the IQM environment was skipped. To add it later:"
  echo "  bash packages/chatqec-tools/scripts/setup_iqm_env.sh"
fi

echo "==> corpus index"
if [ -n "${CHATQEC_INDEX_SNAPSHOT:-}" ]; then
  uv run chatqec bootstrap --snapshot "$CHATQEC_INDEX_SNAPSHOT"
elif [ -n "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ]; then
  uv run chatqec bootstrap
else
  echo "No GEMINI_API_KEY set, so the index was not built. Put it in .env (or export it)"
  echo "and run:  uv run chatqec bootstrap"
fi

echo "==> done. Start the app with:  bash .devcontainer/start.sh"
