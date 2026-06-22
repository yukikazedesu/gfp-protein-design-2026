#!/usr/bin/env bash
set -euo pipefail

: "${ESM3_API_KEY:?Export ESM3_API_KEY before running}"
: "${INPUT_CSV:?Set INPUT_CSV}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/scoring/esm3_large_combo}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"

nohup conda run --no-capture-output -n esm3_7b \
  python scripts/model_scoring/score_esm3_large_combo.py \
  --input-csv "$INPUT_CSV" \
  --output-csv "$OUTPUT_DIR/scores.csv" \
  --ranked-output-csv "$OUTPUT_DIR/scores_ranked.csv" \
  --resume \
  > "$LOG_DIR/esm3_large_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/esm3_large_${STAMP}.log"
