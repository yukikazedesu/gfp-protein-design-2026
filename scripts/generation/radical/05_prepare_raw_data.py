#!/usr/bin/env python3
"""Prepare Route A raw candidate files for downstream funnels.

This step does not run any model. It deduplicates candidates by exact sequence
and removes candidates whose sequence is present in the project exclusion list.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROUTE_DIR = Path(os.environ.get("RADICAL_ROUTE_DIR", PROJECT_ROOT / "outputs/generation/radical/A"))
RAW_DIR = ROUTE_DIR / "raw_data"
EXCLUSION_CSV = Path(os.environ.get("EXCLUSION_CSV", PROJECT_ROOT / "data/private/Exclusion_List_new.csv"))

INPUTS = [
    (
        ROUTE_DIR / "route_A_single_group_blocks_ranked.csv",
        "route_A_first_batch_blocks_raw",
        "first_batch_single_group_block",
    ),
    (
        ROUTE_DIR / "route_A_second_batch_combos.csv",
        "route_A_second_batch_combos_raw",
        "second_batch_block_combo",
    ),
]


def normalize_sequence(sequence: object) -> str:
    return str(sequence).strip().upper().replace(" ", "")


def load_exclusion_sequences() -> set[str]:
    exclusion = pd.read_csv(EXCLUSION_CSV)
    if "Sequence" not in exclusion.columns:
        raise SystemExit(f"Missing Sequence column in {EXCLUSION_CSV}")
    return {
        normalize_sequence(seq)
        for seq in exclusion["Sequence"].dropna()
        if normalize_sequence(seq)
    }


def write_fasta(rows: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in rows.itertuples(index=False):
            mutation_code = getattr(row, "mutation_code", "")
            handle.write(f">{row.variant_id}|{mutation_code}\n{row.sequence}\n")


def process_input(
    input_csv: Path,
    output_stem: str,
    candidate_stage: str,
    exclusion_sequences: set[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not input_csv.exists():
        raise SystemExit(f"Missing input CSV: {input_csv}")

    df = pd.read_csv(input_csv)
    required = {"variant_id", "mutation_code", "sequence"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"{input_csv} missing required columns: {missing}")

    df = df.copy()
    df["candidate_stage"] = candidate_stage
    df["source_input_csv"] = str(input_csv)
    df["_normalized_sequence"] = df["sequence"].map(normalize_sequence)
    if df["_normalized_sequence"].eq("").any():
        raise SystemExit(f"{input_csv} contains empty sequences")

    input_rows = len(df)
    input_unique_sequences = int(df["_normalized_sequence"].nunique())

    deduped = df.drop_duplicates("_normalized_sequence", keep="first").copy()
    duplicate_rows_removed = input_rows - len(deduped)

    excluded_mask = deduped["_normalized_sequence"].isin(exclusion_sequences)
    excluded_rows_removed = int(excluded_mask.sum())
    filtered = deduped.loc[~excluded_mask].copy()
    filtered = filtered.drop(columns=["_normalized_sequence"])

    output_csv = RAW_DIR / f"{output_stem}.csv"
    output_fasta = RAW_DIR / f"{output_stem}.fasta"
    filtered.to_csv(output_csv, index=False)
    write_fasta(filtered, output_fasta)

    summary = {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "output_fasta": str(output_fasta),
        "candidate_stage": candidate_stage,
        "input_rows": input_rows,
        "input_unique_sequences": input_unique_sequences,
        "duplicate_rows_removed": duplicate_rows_removed,
        "exclusion_rows_removed": excluded_rows_removed,
        "output_rows": len(filtered),
        "output_unique_sequences": int(filtered["sequence"].map(normalize_sequence).nunique()),
    }
    return filtered, summary


def write_candidate_universe(raw_tables: list[pd.DataFrame]) -> dict[str, object]:
    combined = pd.concat(raw_tables, ignore_index=True, sort=False)
    combined["_normalized_sequence"] = combined["sequence"].map(normalize_sequence)

    input_rows = len(combined)
    input_unique_sequences = int(combined["_normalized_sequence"].nunique())
    universe = combined.drop_duplicates("_normalized_sequence", keep="first").copy()
    duplicate_rows_removed = input_rows - len(universe)
    universe = universe.drop(columns=["_normalized_sequence"])

    output_csv = RAW_DIR / "route_A_radical_candidate_universe.csv"
    output_fasta = RAW_DIR / "route_A_radical_candidate_universe.fasta"
    universe.to_csv(output_csv, index=False)
    write_fasta(universe, output_fasta)

    stage_counts = universe["candidate_stage"].value_counts().sort_index().to_dict()
    return {
        "output_csv": str(output_csv),
        "output_fasta": str(output_fasta),
        "input_rows": input_rows,
        "input_unique_sequences": input_unique_sequences,
        "duplicate_rows_removed": duplicate_rows_removed,
        "output_rows": len(universe),
        "output_unique_sequences": int(universe["sequence"].map(normalize_sequence).nunique()),
        "candidate_stage_counts": {str(key): int(value) for key, value in stage_counts.items()},
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    exclusion_sequences = load_exclusion_sequences()

    raw_tables = []
    summaries = []
    for input_csv, output_stem, candidate_stage in INPUTS:
        filtered, output_summary = process_input(input_csv, output_stem, candidate_stage, exclusion_sequences)
        raw_tables.append(filtered)
        summaries.append(output_summary)

    universe_summary = write_candidate_universe(raw_tables)

    summary = {
        "exclusion_csv": str(EXCLUSION_CSV),
        "exclusion_unique_sequences": len(exclusion_sequences),
        "outputs": summaries,
        "candidate_universe": universe_summary,
    }
    summary_path = RAW_DIR / "route_A_raw_data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
