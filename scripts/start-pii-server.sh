#!/usr/bin/env bash
# Start PII server with the fine-tuned DeBERTa model on Desktop.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_PATH="${PII_MODEL_PATH:-$HOME/Desktop/pii_ner_final (1)}"

if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "Model folder not found or missing config.json: $MODEL_PATH" >&2
  echo "Set PII_MODEL_PATH to your model directory." >&2
  exit 1
fi

export PII_MODEL_PATH="$MODEL_PATH"

if [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [ -x "$MODEL_PATH/.venv/bin/python" ]; then
  PYTHON="$MODEL_PATH/.venv/bin/python"
else
  PYTHON="python3"
fi

cd "$ROOT"
exec "$PYTHON" -m uvicorn server.main:app --host 127.0.0.1 --port "${PORT:-8000}"
