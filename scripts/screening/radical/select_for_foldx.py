#!/usr/bin/env python3
"""Select Route A candidates for downstream FoldX combo ddG."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROUTE_DIR = PROJECT_ROOT / "outputs/screening/radical/A"
DEFAULT_INPUT = ROUTE_DIR / "initial/route_A_initial_funnel_scores.csv"
DEFAULT_OUT_DIR = ROUTE_DIR / "selected_for_foldx"

WEIGHTS = {
    "mlp_selected": 0.18,
    "mlp_full": 0.12,
    "esm3_combo": 0.25,
    "mpnn_score_only": 0.20,
    "route_generation_prior": 0.15,
    "single_additive_foldx_prior": 0.10,
}

REQUIRED_COLUMNS = {
    "variant_id",
    "candidate_stage",
    "group",
    "plan",
    "mutation_code",
    "route_A_full_mutation_code",
    "sequence",
    "num_mutations",
    "mlp_selected_score",
    "mlp_full_score",
    "esm3_combo_relative_percentile",
    "mpnn_score_only_mean",
    "site_score_mean",
    "combo_block_score_mean",
    "foldx_ddg_sum",
    "combo_foldx_ddg_sum",
}

MINIMAL_COLUMNS = [
    "foldx_select_rank",
    "variant_id",
    "candidate_stage",
    "selection_bucket",
    "foldx_select_reason",
    "num_mutations",
    "mutation_code",
    "route_A_full_mutation_code",
    "sequence",
    "foldx_select_composite_score",
    "mlp_selected_score",
    "mlp_full_score",
    "esm3_combo_relative_rank",
    "esm3_combo_relative_percentile",
    "esm3_combo_delta_vs_wt_mean",
    "esm3_combo_mut_mean_nll",
    "mpnn_score_only_mean",
    "foldx_select_mlp_selected_pct",
    "foldx_select_mlp_full_pct",
    "foldx_select_esm3_combo_pct",
    "foldx_select_mpnn_score_only_pct",
    "foldx_select_route_generation_prior_pct",
    "foldx_select_single_additive_foldx_prior_pct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-n", type=int, default=3000)
    parser.add_argument("--global-top-n", type=int, default=2400)
    parser.add_argument("--bucket-floor", type=int, default=50)
    parser.add_argument("--high-mutation-floor", type=int, default=50)
    parser.add_argument("--high-mutation-min", type=int, default=11)
    parser.add_argument("--high-mutation-max", type=int, default=16)
    return parser.parse_args()


def percentile_high(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True)


def percentile_low(values: pd.Series) -> pd.Series:
    return (-values).rank(method="average", pct=True)


def require_columns(df: pd.DataFrame, path: Path) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns in {path}: {missing}")


def numeric(df: pd.DataFrame, columns: list[str]) -> None:
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="raise")


def compute_selection_scores(df: pd.DataFrame) -> pd.DataFrame:
    numeric(
        df,
        [
            "num_mutations",
            "mlp_selected_score",
            "mlp_full_score",
            "esm3_combo_relative_percentile",
            "mpnn_score_only_mean",
            "site_score_mean",
            "combo_block_score_mean",
            "foldx_ddg_sum",
            "combo_foldx_ddg_sum",
        ],
    )

    first = df["candidate_stage"].eq("first_batch_single_group_block")
    second = df["candidate_stage"].eq("second_batch_block_combo")
    if not (first | second).all():
        bad = sorted(df.loc[~(first | second), "candidate_stage"].dropna().unique())
        raise SystemExit(f"Unexpected candidate_stage values: {bad}")

    route_prior = pd.Series(index=df.index, dtype=float)
    route_prior.loc[first] = percentile_low(df.loc[first, "site_score_mean"])
    route_prior.loc[second] = percentile_low(df.loc[second, "combo_block_score_mean"])

    foldx_prior = pd.Series(index=df.index, dtype=float)
    foldx_prior.loc[first] = percentile_low(df.loc[first, "foldx_ddg_sum"])
    foldx_prior.loc[second] = percentile_low(df.loc[second, "combo_foldx_ddg_sum"])

    df["foldx_select_mlp_selected_pct"] = percentile_high(df["mlp_selected_score"])
    df["foldx_select_mlp_full_pct"] = percentile_high(df["mlp_full_score"])
    df["foldx_select_esm3_combo_pct"] = percentile_high(df["esm3_combo_relative_percentile"])
    df["foldx_select_mpnn_score_only_pct"] = percentile_low(df["mpnn_score_only_mean"])
    df["foldx_select_route_generation_prior_pct"] = route_prior
    df["foldx_select_single_additive_foldx_prior_pct"] = foldx_prior

    score = pd.Series(0.0, index=df.index)
    for name, weight in WEIGHTS.items():
        score += weight * df[f"foldx_select_{name}_pct"]
    df["foldx_select_composite_score"] = score

    df["selection_bucket"] = df["plan"].where(
        df["plan"].notna(),
        "first_batch_" + df["group"].fillna("NA").astype(str),
    )
    return df


def ordered_indices(df: pd.DataFrame) -> list[int]:
    return df.sort_values(
        ["foldx_select_composite_score", "variant_id"],
        ascending=[False, True],
    ).index.tolist()


def add_candidates(
    ordered: list[int],
    selected: list[int],
    selected_set: set[int],
    reasons: dict[int, str],
    reason: str,
    limit: int,
    predicate,
) -> None:
    added = 0
    for idx in ordered:
        if idx in selected_set or not predicate(idx):
            continue
        selected.append(idx)
        selected_set.add(idx)
        reasons[idx] = reason
        added += 1
        if added >= limit:
            break


def choose_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    ordered = ordered_indices(df)
    selected: list[int] = []
    selected_set: set[int] = set()
    reasons: dict[int, str] = {}

    add_candidates(
        ordered,
        selected,
        selected_set,
        reasons,
        "global_top",
        min(args.global_top_n, args.target_n),
        lambda _idx: True,
    )

    for bucket in sorted(df["selection_bucket"].dropna().unique()):
        current = sum(1 for idx in selected if df.at[idx, "selection_bucket"] == bucket)
        need = max(0, min(args.bucket_floor, args.target_n) - current)
        if need:
            add_candidates(
                ordered,
                selected,
                selected_set,
                reasons,
                "bucket_floor",
                need,
                lambda idx, bucket=bucket: df.at[idx, "selection_bucket"] == bucket,
            )

    for count in range(args.high_mutation_min, args.high_mutation_max + 1):
        current = sum(1 for idx in selected if int(df.at[idx, "num_mutations"]) == count)
        need = max(0, min(args.high_mutation_floor, args.target_n) - current)
        if need:
            add_candidates(
                ordered,
                selected,
                selected_set,
                reasons,
                "high_mutation_floor",
                need,
                lambda idx, count=count: int(df.at[idx, "num_mutations"]) == count,
            )

    if len(selected) < args.target_n:
        add_candidates(
            ordered,
            selected,
            selected_set,
            reasons,
            "global_fill",
            args.target_n - len(selected),
            lambda _idx: True,
        )

    if len(selected) < args.target_n:
        raise SystemExit(f"Only selected {len(selected)} rows; target was {args.target_n}")

    out = df.loc[selected[: args.target_n]].copy()
    out["foldx_select_reason"] = [reasons[idx] for idx in selected[: args.target_n]]
    out["foldx_select_rank"] = range(1, len(out) + 1)
    return out


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in df.itertuples(index=False):
            handle.write(f">{row.variant_id}|rank={row.foldx_select_rank}|mutations={row.mutation_code}\n")
            handle.write(f"{row.sequence}\n")


def foldx_mutation_list(mutation_code: str) -> str:
    items = []
    for mutation in str(mutation_code).split(","):
        mutation = mutation.strip()
        if not mutation:
            continue
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mutation)
        if not match:
            raise ValueError(f"Cannot parse mutation code for FoldX: {mutation}")
        wt, pos, mut = match.groups()
        if wt == mut:
            continue
        items.append(f"{wt}A{pos}{mut}")
    if not items:
        raise ValueError(f"No real mutations for FoldX: {mutation_code}")
    return ",".join(items) + ";"


def write_foldx_individual_list(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    map_rows = []
    list_path = out_dir / f"{stem}_foldx_individual_list.txt"
    map_path = out_dir / f"{stem}_foldx_individual_list_map.csv"

    with list_path.open("w") as handle:
        for row in df.itertuples(index=False):
            mutation_list = foldx_mutation_list(row.mutation_code)
            handle.write(mutation_list + "\n")
            map_rows.append(
                {
                    "foldx_list_index": row.foldx_select_rank,
                    "variant_id": row.variant_id,
                    "mutation_code": row.mutation_code,
                    "foldx_individual_list": mutation_list,
                }
            )
    pd.DataFrame(map_rows).to_csv(map_path, index=False)


def summarize(df: pd.DataFrame, args: argparse.Namespace, paths: dict[str, str]) -> dict:
    return {
        "input_csv": str(args.input_csv),
        "target_n": args.target_n,
        "selected_rows": int(len(df)),
        "unique_variant_id": int(df["variant_id"].nunique()),
        "unique_sequences": int(df["sequence"].nunique()),
        "weights": WEIGHTS,
        "selection_policy": {
            "global_top_n": args.global_top_n,
            "bucket_floor": args.bucket_floor,
            "high_mutation_floor": args.high_mutation_floor,
            "high_mutation_range": [args.high_mutation_min, args.high_mutation_max],
        },
        "selection_reason_counts": df["foldx_select_reason"].value_counts().sort_index().to_dict(),
        "candidate_stage_counts": df["candidate_stage"].value_counts().sort_index().to_dict(),
        "selection_bucket_counts": df["selection_bucket"].value_counts().sort_index().to_dict(),
        "num_mutations_counts": df["num_mutations"].value_counts().sort_index().astype(int).to_dict(),
        "score_ranges": {
            col: {
                "min": float(df[col].min()),
                "median": float(df[col].median()),
                "max": float(df[col].max()),
            }
            for col in [
                "foldx_select_composite_score",
                "mlp_selected_score",
                "mlp_full_score",
                "esm3_combo_relative_percentile",
                "mpnn_score_only_mean",
            ]
        },
        "outputs": paths,
    }


def main() -> None:
    args = parse_args()
    if args.global_top_n > args.target_n:
        raise SystemExit("--global-top-n cannot exceed --target-n")

    df = pd.read_csv(args.input_csv, low_memory=False)
    require_columns(df, args.input_csv)
    if df["variant_id"].duplicated().any():
        raise SystemExit("Duplicate variant_id values in input table")
    if df["sequence"].duplicated().any():
        raise SystemExit("Duplicate sequence values in input table")

    scored = compute_selection_scores(df)
    selected = choose_candidates(scored, args)
    if selected["sequence"].duplicated().any():
        raise SystemExit("Duplicate sequence values in selected table")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"route_A_selected_for_foldx_top{args.target_n}"
    full_csv = args.out_dir / f"{stem}.csv"
    minimal_csv = args.out_dir / f"{stem}_minimal.csv"
    fasta = args.out_dir / f"{stem}.fasta"
    summary_json = args.out_dir / f"{stem}.summary.json"

    selected.to_csv(full_csv, index=False)
    minimal_cols = [col for col in MINIMAL_COLUMNS if col in selected.columns]
    selected[minimal_cols].to_csv(minimal_csv, index=False)
    write_fasta(selected, fasta)
    write_foldx_individual_list(selected, args.out_dir, stem)

    paths = {
        "full_csv": str(full_csv),
        "minimal_csv": str(minimal_csv),
        "fasta": str(fasta),
        "foldx_individual_list": str(args.out_dir / f"{stem}_foldx_individual_list.txt"),
        "foldx_individual_list_map": str(args.out_dir / f"{stem}_foldx_individual_list_map.csv"),
        "summary_json": str(summary_json),
    }
    summary = summarize(selected, args, paths)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
