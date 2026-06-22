#!/usr/bin/env bash
set -euo pipefail

: "${ESM3_API_KEY:?Export ESM3_API_KEY before running}"
: "${TASKS_CSV:?Set TASKS_CSV to a prepared double- or multi-mask task table}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/generation/complement/esm3}"
LOG_DIR="${LOG_DIR:-logs}"
TEMPERATURE="${TEMPERATURE:-0.8}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
STAMP="$(date +%F_%H%M%S)"
PREFIX="$OUTPUT_DIR/shard_${SHARD_INDEX}_of_${NUM_SHARDS}"

nohup conda run --no-capture-output -n esm3_7b \
  python scripts/generation/complement/generate_masked_sequences.py \
  --tasks-csv "$TASKS_CSV" \
  --output-csv "${PREFIX}_raw.csv" \
  --unique-output-csv "${PREFIX}_unique.csv" \
  --unique-output-fasta "${PREFIX}_unique.fasta" \
  --temperature "$TEMPERATURE" \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD_INDEX" \
  --forbid-mask-wt \
  --resume \
  > "$LOG_DIR/complement_generate_${STAMP}.log" 2>&1 &

echo "PID=$! log=$LOG_DIR/complement_generate_${STAMP}.log"
