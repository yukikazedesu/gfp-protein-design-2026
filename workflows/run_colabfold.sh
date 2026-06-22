#!/usr/bin/env bash
set -euo pipefail

: "${INPUT_FASTA:?Set INPUT_FASTA}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/colabfold}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"

nohup conda run --no-capture-output -n colabfold \
  colabfold_batch "$INPUT_FASTA" "$OUTPUT_DIR" \
  > "$LOG_DIR/colabfold_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/colabfold_${STAMP}.log"
