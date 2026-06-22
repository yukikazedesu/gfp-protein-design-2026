#!/usr/bin/env python3
"""Select 1500 candidates using basic and ESM3-large combo scores."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/screening/complement/esm3_large_ranked.csv"
DEFAULT_OUT_DIR = ROOT / "outputs/screening/complement/foldx"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-n", type=int, default=1500)
    parser.add_argument("--core-n", type=int, default=1350)
    parser.add_argument("--group-floor", type=int, default=5)
    return parser.parse_args()


def rankloss(values: pd.Series, higher_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise")
    return numeric.rank(
        ascending=not higher_is_better,
        method="average",
        pct=True,
    )


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["foldx_select_basic_rankloss"] = rankloss(out["basic_score_rank"], False)
    out["foldx_select_large_mean_rankloss"] = rankloss(
        out["esm3_large_combo_delta_mean_vs_wt"], True
    )
    out["foldx_select_large_min_rankloss"] = rankloss(
        out["esm3_large_combo_delta_min_vs_wt"], True
    )
    out["foldx_select_large_combo_rankloss"] = (
        0.65 * out["foldx_select_large_mean_rankloss"]
        + 0.35 * out["foldx_select_large_min_rankloss"]
    )
    out["foldx_select_composite_rankloss"] = (
        0.65 * out["foldx_select_basic_rankloss"]
        + 0.35 * out["foldx_select_large_combo_rankloss"]
    )
    return out


def select(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    ordered = df.sort_values(
        ["foldx_select_composite_rankloss", "basic_score_rank", "variant_id"],
        kind="stable",
    ).index.tolist()
    selected = ordered[: args.core_n]
    selected_set = set(selected)
    reasons = {idx: "global_core" for idx in selected}

    # Preserve a small exploratory floor without materially diluting the score-selected core.
    for group in sorted(df["group_id"].dropna().unique()):
        current = sum(df.at[idx, "group_id"] == group for idx in selected)
        for idx in ordered:
            if current >= args.group_floor:
                break
            if idx not in selected_set and df.at[idx, "group_id"] == group:
                selected.append(idx)
                selected_set.add(idx)
                reasons[idx] = "group_floor"
                current += 1

    for idx in ordered:
        if len(selected) >= args.target_n:
            break
        if idx not in selected_set:
            selected.append(idx)
            selected_set.add(idx)
            reasons[idx] = "global_fill"

    if len(selected) < args.target_n:
        raise ValueError(f"Only {len(selected)} candidates available; requested {args.target_n}")
    out = df.loc[selected[: args.target_n]].copy()
    out["foldx_select_reason"] = [reasons[idx] for idx in selected[: args.target_n]]
    out = out.sort_values(
        ["foldx_select_composite_rankloss", "basic_score_rank", "variant_id"],
        kind="stable",
    ).reset_index(drop=True)
    out.insert(0, "foldx_select_rank", range(1, len(out) + 1))
    # Compatibility field required by the established validated FoldX runner.
    out["route_A_full_mutation_code"] = out["mutation_code"]
    return out


def foldx_mutation_list(code: str) -> str:
    mutations = []
    for token in str(code).replace(",", " ").split():
        match = MUTATION_RE.fullmatch(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token: {token!r}")
        wt_aa, pos, new_aa = match.groups()
        if wt_aa != new_aa:
            mutations.append(f"{wt_aa}A{pos}{new_aa}")
    if not mutations:
        raise ValueError(f"No real mutations in {code!r}")
    return ",".join(mutations) + ";"


def validate(df: pd.DataFrame) -> None:
    if df["variant_id"].duplicated().any() or df["sequence"].duplicated().any():
        raise ValueError("Selected candidates contain duplicate IDs or sequences")
    for row in df.itertuples(index=False):
        sequence = str(row.sequence).strip().upper()
        if len(sequence) != 238 or set(sequence) - AA20:
            raise ValueError(f"{row.variant_id} has an invalid sequence")
        mutations = str(row.mutation_code).replace(",", " ").split()
        if len(mutations) != int(row.num_mutations):
            raise ValueError(f"{row.variant_id} mutation count mismatch")
        for token in mutations:
            match = MUTATION_RE.fullmatch(token)
            if not match:
                raise ValueError(f"{row.variant_id} has invalid mutation {token!r}")
            _, pos, new_aa = match.groups()
            if sequence[int(pos) - 1] != new_aa:
                raise ValueError(f"{row.variant_id} mutation {token} disagrees with sequence")


def main() -> None:
    args = parse_args()
    if not 0 < args.core_n <= args.target_n:
        raise ValueError("Require 0 < --core-n <= --target-n")
    if args.group_floor < 0:
        raise ValueError("--group-floor must be non-negative")

    df = pd.read_csv(args.input_csv, low_memory=False)
    required = {
        "variant_id", "sequence", "mutation_code", "num_mutations", "source_dataset",
        "group_id", "basic_score_rank", "esm3_large_combo_delta_mean_vs_wt",
        "esm3_large_combo_delta_min_vs_wt",
    }
    if missing := sorted(required - set(df.columns)):
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) < args.target_n:
        raise ValueError(f"Input has {len(df)} rows; requested {args.target_n}")
    if df["variant_id"].duplicated().any() or df["sequence"].duplicated().any():
        raise ValueError("Input contains duplicate IDs or sequences")

    selected = select(add_scores(df), args)
    validate(selected)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"finale_complement_selected_for_foldx_top{args.target_n}"
    full_csv = args.out_dir / f"{stem}.csv"
    fasta = args.out_dir / f"{stem}.fasta"
    mutant_list = args.out_dir / f"{stem}_foldx_individual_list.txt"
    map_csv = args.out_dir / f"{stem}_foldx_individual_list_map.csv"
    summary_json = args.out_dir / f"{stem}.summary.json"

    selected.to_csv(full_csv, index=False)
    map_rows = []
    with fasta.open("w") as fasta_handle, mutant_list.open("w") as list_handle:
        for row in selected.itertuples(index=False):
            foldx_code = foldx_mutation_list(row.mutation_code)
            fasta_handle.write(f">{row.variant_id}|rank={row.foldx_select_rank}|{row.mutation_code}\n{row.sequence}\n")
            list_handle.write(foldx_code + "\n")
            map_rows.append({
                "foldx_list_index": row.foldx_select_rank,
                "variant_id": row.variant_id,
                "mutation_code": row.mutation_code,
                "foldx_individual_list": foldx_code,
            })
    pd.DataFrame(map_rows).to_csv(map_csv, index=False)

    summary = {
        "input_csv": str(args.input_csv),
        "input_rows": len(df),
        "selected_rows": len(selected),
        "unique_variant_ids": int(selected["variant_id"].nunique()),
        "unique_sequences": int(selected["sequence"].nunique()),
        "weights": {
            "basic_score_rank": 0.65,
            "esm3_large_combo": 0.35,
            "esm3_large_combo_components": {
                "delta_mean_vs_wt": 0.65,
                "delta_min_vs_wt": 0.35,
            },
        },
        "selection_policy": {
            "core_n": args.core_n,
            "group_floor": args.group_floor,
            "target_n": args.target_n,
        },
        "selection_reason_counts": selected["foldx_select_reason"].value_counts().sort_index().to_dict(),
        "source_dataset_counts": selected["source_dataset"].value_counts().sort_index().to_dict(),
        "num_mutations_counts": {
            str(k): int(v) for k, v in selected["num_mutations"].value_counts().sort_index().items()
        },
        "group_counts": {
            str(k): int(v) for k, v in selected["group_id"].fillna("single_all_positions").value_counts().sort_index().items()
        },
        "outputs": {
            "selected_csv": str(full_csv),
            "fasta": str(fasta),
            "foldx_individual_list": str(mutant_list),
            "foldx_individual_list_map": str(map_csv),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
