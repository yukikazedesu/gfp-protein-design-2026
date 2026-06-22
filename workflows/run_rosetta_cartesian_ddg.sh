#!/usr/bin/env bash
set -euo pipefail

: "${ROSETTA_CARTESIAN_DDG:?Set ROSETTA_CARTESIAN_DDG to the licensed executable}"
: "${PDB_FILE:?Set PDB_FILE}"
: "${MUTFILE:?Set MUTFILE}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/rosetta}"
LOG_DIR="${LOG_DIR:-logs}"
ITERATIONS="${ITERATIONS:-3}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"
OUT_FILE="$OUTPUT_DIR/$(basename "$MUTFILE" .mutfile).ddg"

nohup "$ROSETTA_CARTESIAN_DDG" \
  -s "$PDB_FILE" \
  -ddg:mut_file "$MUTFILE" \
  -ddg:iterations "$ITERATIONS" \
  -ddg:dump_pdbs false \
  -ddg:bbnbrs 1 \
  -fa_max_dis 9.0 \
  -score:weights ref2015_cart \
  -ddg:output_file "$OUT_FILE" \
  > "$LOG_DIR/rosetta_cartesian_ddg_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/rosetta_cartesian_ddg_${STAMP}.log"
