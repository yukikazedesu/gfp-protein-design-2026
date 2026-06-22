#!/usr/bin/env python3
"""Build FoldX-derived single and double mutation universes."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEQUENCE = PROJECT_ROOT / "data/reference/sfgfp.txt"
DEFAULT_FOLDX_TABLE = PROJECT_ROOT / "data/route_inputs/conservative/foldx_positionscan_ddg.csv"
DEFAULT_SINGLE_OUT = PROJECT_ROOT / "outputs/generation/conservative/raw_single.csv"
DEFAULT_DOUBLE_OUT = PROJECT_ROOT / "outputs/generation/conservative/raw_double.csv"
DEFAULT_COLUMNS = ["variant_id", "group", "variant_index", "mutation_code", "num_mutations", "sequence", "full_position", "mpnn_position", "wt_aa", "aa"]
AA20 = "ACDEFGHIKLMNPQRSTVWY"


def read_sequence(path: Path) -> str:
    sequence = "".join(path.read_text().split()).upper()
    bad = sorted(set(sequence) - set(AA20))
    if bad:
        raise ValueError(f"Unsupported residue(s) in {path}: {bad}")
    return sequence


def mutation_code(wt: str, position: int, mut: str) -> str:
    return f"{wt}{position}{mut}"


def mutate_sequence(sequence: str, mutations: tuple[tuple[int, str, str], ...]) -> str:
    chars = list(sequence)
    for position, wt, mut in mutations:
        current = chars[position - 1]
        if current != wt:
            raise ValueError(
                f"WT mismatch at position {position}: sequence has {current}, expected {wt}"
            )
        chars[position - 1] = mut
    return "".join(chars)


def empty_rows(columns: list[str], n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series([""] * n_rows, dtype=object) for column in columns})


def fill_common_columns(
    frame: pd.DataFrame,
    group: str,
    records: list[tuple[tuple[int, str, str], ...]],
    wt_sequence: str,
    variant_prefix: str,
) -> pd.DataFrame:
    for idx, mutations in enumerate(records, start=1):
        positions = [position for position, _, _ in mutations]
        wt_aas = [wt for _, wt, _ in mutations]
        mut_aas = [mut for _, _, mut in mutations]
        codes = [mutation_code(wt, position, mut) for position, wt, mut in mutations]

        frame.at[idx - 1, "variant_id"] = f"{variant_prefix}_var{idx:06d}"
        frame.at[idx - 1, "group"] = group
        frame.at[idx - 1, "variant_index"] = idx
        frame.at[idx - 1, "mutation_code"] = ",".join(codes)
        frame.at[idx - 1, "num_mutations"] = len(mutations)
        frame.at[idx - 1, "sequence"] = mutate_sequence(wt_sequence, mutations)
        frame.at[idx - 1, "full_position"] = ";".join(str(x) for x in positions)
        frame.at[idx - 1, "mpnn_position"] = ";".join(str(x - 1) for x in positions)
        frame.at[idx - 1, "wt_aa"] = ";".join(wt_aas)
        frame.at[idx - 1, "aa"] = ";".join(mut_aas)
    return frame


def exclude_sequences(frame: pd.DataFrame, excluded_sequences: set[str]) -> tuple[pd.DataFrame, int]:
    keep = ~frame["sequence"].isin(excluded_sequences)
    removed = int((~keep).sum())
    return frame.loc[keep].reset_index(drop=True), removed


def build_single_records(foldx: pd.DataFrame, wt_sequence: str) -> list[tuple[tuple[int, str, str], ...]]:
    stable_positions = sorted(foldx.loc[foldx["ddg"] < 0, "position"].unique())
    records: list[tuple[tuple[int, str, str], ...]] = []
    for position in stable_positions:
        wt = wt_sequence[position - 1]
        for mut in AA20:
            if mut == wt or mut == "C":
                continue
            records.append(((position, wt, mut),))
    return records


def build_double_records(foldx: pd.DataFrame) -> list[tuple[tuple[int, str, str], ...]]:
    stabilizing = (
        foldx.loc[foldx["ddg"] < -0.5, ["position", "wt", "mut", "ddg"]]
        .sort_values(["position", "mut"])
        .reset_index(drop=True)
    )
    stabilizing = stabilizing[stabilizing["mut"] != "C"].reset_index(drop=True)
    single_mutations = [
        (int(row.position), str(row.wt), str(row.mut)) for row in stabilizing.itertuples()
    ]

    records: list[tuple[tuple[int, str, str], ...]] = []
    for first, second in combinations(single_mutations, 2):
        if first[0] == second[0]:
            continue
        ordered = tuple(sorted((first, second), key=lambda item: item[0]))
        records.append(ordered)
    return records


def write_universe(
    records: list[tuple[tuple[int, str, str], ...]],
    columns: list[str],
    group: str,
    variant_prefix: str,
    wt_sequence: str,
    excluded_sequences: set[str],
    output_path: Path,
) -> tuple[int, int, int]:
    frame = empty_rows(columns, len(records))
    frame = fill_common_columns(frame, group, records, wt_sequence, variant_prefix)
    before = len(frame)
    frame, removed = exclude_sequences(frame, excluded_sequences)
    frame["variant_index"] = range(1, len(frame) + 1)
    frame["variant_id"] = [f"{variant_prefix}_var{idx:06d}" for idx in frame["variant_index"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return before, removed, len(frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE)
    parser.add_argument("--foldx-table", type=Path, default=DEFAULT_FOLDX_TABLE)
    parser.add_argument("--universe-header", type=Path, default=None)
    parser.add_argument("--exclusion", type=Path, default=None)
    parser.add_argument("--single-out", type=Path, default=DEFAULT_SINGLE_OUT)
    parser.add_argument("--double-out", type=Path, default=DEFAULT_DOUBLE_OUT)
    args = parser.parse_args()

    wt_sequence = read_sequence(args.sequence)
    foldx = pd.read_csv(args.foldx_table)
    columns = list(pd.read_csv(args.universe_header, nrows=0).columns) if args.universe_header else DEFAULT_COLUMNS
    excluded_sequences: set[str] = set()
    if args.exclusion:
        exclusion = pd.read_csv(args.exclusion)
        if "Sequence" not in exclusion.columns:
            raise ValueError(f"Expected column 'Sequence' in {args.exclusion}")
        excluded_sequences = set(exclusion["Sequence"].dropna().astype(str))

    single_records = build_single_records(foldx, wt_sequence)
    double_records = build_double_records(foldx)

    single_before, single_removed, single_after = write_universe(
        records=single_records,
        columns=columns,
        group="foldx_ddg_lt0_single",
        variant_prefix="foldx_single",
        wt_sequence=wt_sequence,
        excluded_sequences=excluded_sequences,
        output_path=args.single_out,
    )
    double_before, double_removed, double_after = write_universe(
        records=double_records,
        columns=columns,
        group="foldx_ddg_lt_minus0p5_double",
        variant_prefix="foldx_double",
        wt_sequence=wt_sequence,
        excluded_sequences=excluded_sequences,
        output_path=args.double_out,
    )

    print(f"Single records before exclusion: {single_before}")
    print(f"Single records removed by exclusion list: {single_removed}")
    print(f"Single records written: {single_after}")
    print(f"Single output: {args.single_out}")
    print(f"Double records before exclusion: {double_before}")
    print(f"Double records removed by exclusion list: {double_removed}")
    print(f"Double records written: {double_after}")
    print(f"Double output: {args.double_out}")


if __name__ == "__main__":
    main()
