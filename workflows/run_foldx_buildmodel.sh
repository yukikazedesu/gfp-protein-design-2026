#!/usr/bin/env bash
set -euo pipefail

: "${FOLDX_BIN:?Set FOLDX_BIN to the licensed FoldX executable}"
: "${PDB_FILE:?Set PDB_FILE to a repaired PDB filename}"
: "${MUTANT_FILE:?Set MUTANT_FILE to an individual_list file}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/foldx}"
LOG_DIR="${LOG_DIR:-logs}"
NUMBER_OF_RUNS="${NUMBER_OF_RUNS:-5}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"

nohup "$FOLDX_BIN" \
  --command=BuildModel \
  --pdb="$PDB_FILE" \
  --mutant-file="$MUTANT_FILE" \
  --numberOfRuns="$NUMBER_OF_RUNS" \
  --output-dir="$OUTPUT_DIR" \
  > "$LOG_DIR/foldx_buildmodel_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/foldx_buildmodel_${STAMP}.log"
