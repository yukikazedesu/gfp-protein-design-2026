#!/usr/bin/env bash
set -euo pipefail

: "${INPUT_CSV:?Set INPUT_CSV}"
: "${THERMOMPNN_DIR:?Set THERMOMPNN_DIR to the ThermoMPNN-D checkout}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/thermompnn}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"

nohup conda run --no-capture-output -n esm3_7b \
  python scripts/model_scoring/score_total_with_thermompnn_d.py \
  --input-csv "$INPUT_CSV" \
  --pdb data/reference/2B3P_sfGFP238_core_2_232_mpnn.pdb \
  --reference-sequence data/reference/sfgfp.txt \
  --thermompnn-dir "$THERMOMPNN_DIR" \
  --output-csv "$OUTPUT_DIR/scores.csv" \
  --summary-json "$OUTPUT_DIR/summary.json" \
  > "$LOG_DIR/thermompnn_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/thermompnn_${STAMP}.log"
