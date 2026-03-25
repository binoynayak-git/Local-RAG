#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export RAG_LLM="${RAG_LLM:-ollama}"
export OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
MODEL="${OLLAMA_MODEL:-llama3.2}"

if ! curl -sf "${OLLAMA_URL}/api/tags" >/dev/null; then
  echo "Ollama is not reachable at ${OLLAMA_URL}."
  echo "On macOS: open the Ollama app, or run: ollama serve"
  exit 1
fi

echo "Pulling model ${MODEL} (skip if already present)..."
ollama pull "${MODEL}"

if [[ ! -d "$ROOT/.venv" ]]; then
  echo "Create venv first: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
echo "Starting API with RAG_LLM=${RAG_LLM} OLLAMA_MODEL=${MODEL}"
exec uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
