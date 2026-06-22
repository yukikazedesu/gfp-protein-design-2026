#!/usr/bin/env bash
set -euo pipefail

: "${PROTEIN_MPNN_DIR:?Set PROTEIN_MPNN_DIR to the upstream checkout}"
: "${JSONL_PATH:?Set JSONL_PATH}"
: "${CHAIN_ID_JSONL:?Set CHAIN_ID_JSONL}"
: "${FIXED_POSITIONS_JSONL:?Set FIXED_POSITIONS_JSONL}"

OUT_DIR="${OUT_DIR:-outputs/mpnn}"
LOG_DIR="${LOG_DIR:-logs}"
SEED="${SEED:-42}"
NUM_SEQUENCES="${NUM_SEQUENCES:-1000}"
mkdir -p "$OUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"

nohup conda run --no-capture-output -n mpnn \
  python "$PROTEIN_MPNN_DIR/protein_mpnn_run.py" \
  --jsonl_path "$JSONL_PATH" \
  --chain_id_jsonl "$CHAIN_ID_JSONL" \
  --fixed_positions_jsonl "$FIXED_POSITIONS_JSONL" \
  --out_folder "$OUT_DIR" \
  --num_seq_per_target "$NUM_SEQUENCES" \
  --seed "$SEED" \
  > "$LOG_DIR/mpnn_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/mpnn_${STAMP}.log"
