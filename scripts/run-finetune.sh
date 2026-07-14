#!/usr/bin/env bash
# Fine-tune PIIBench → collapsed 7-type NER model.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# --- config (edit these) ---
TRAIN_FILE="${TRAIN_FILE:-/Users/elina.jain/Desktop/train.jsonl}"
VALIDATION_FILE="${VALIDATION_FILE:-}"   # leave empty to auto-split 2% from train
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/storage/models/pii-ner-finetuned}"
BASE_MODEL="${BASE_MODEL:-Pritesh-2711/piibench-deberta-base}"

# Quick smoke test: MAX_TRAIN_SAMPLES=2000 MAX_VAL_SAMPLES=500 ./scripts/run-finetune.sh
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-5000}"

PYTHON="${PYTHON:-python3}"
if [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

ARGS=(
  --train-file "$TRAIN_FILE"
  --output-dir "$OUTPUT_DIR"
  --base-model "$BASE_MODEL"
  --epochs 3
  --batch-size 16
  --grad-accum 2
  --max-val-samples "$MAX_VAL_SAMPLES"
  --eval-steps 1000
  --save-steps 1000
  --logging-steps 100
)

if [ -n "$VALIDATION_FILE" ]; then
  ARGS+=(--validation-file "$VALIDATION_FILE")
fi
if [ -n "$MAX_TRAIN_SAMPLES" ]; then
  ARGS+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi
if command -v nvidia-smi &>/dev/null; then
  ARGS+=(--fp16)
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
echo "Training with: ${ARGS[*]}"
exec "$PYTHON" -m training.finetune "${ARGS[@]}"
