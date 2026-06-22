#!/usr/bin/env python3
"""Merge finale_complement basic score tables and rank candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "outputs/screening/complement/initial"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-csv", type=Path, default=BASE_DIR / "finale_complement_basic_score_input.csv")
    parser.add_argument("--mlp-csv", type=Path, default=BASE_DIR / "mlp/finale_complement_basic_score_mlp_scores.csv")
    parser.add_argument("--thermo-csv", type=Path, default=BASE_DIR / "thermompnn_d/finale_complement_thermompnn_d.csv")
    parser.add_argument(
        "--esm-csv",
        type=Path,
        default=BASE_DIR / "esm3_small_combo/finale_complement_esm3_small_combo_ranked.csv",
    )
    parser.add_argument("--mpnn-csv", type=Path, default=BASE_DIR / "mpnn_score_only/finale_complement_mpnn_score_only.csv")
    parser.add_argument("--output-csv", type=Path, default=BASE_DIR / "finale_complement_basic_scores.csv")
    parser.add_argument("--ranked-output-csv", type=Path, default=BASE_DIR / "finale_complement_basic_scores_ranked.csv")
    parser.add_argument("--top-csv", type=Path, default=BASE_DIR / "finale_complement_basic_scores_top500.csv")
    parser.add_argument("--top-fasta", type=Path, default=BASE_DIR / "finale_complement_basic_scores_top500.fasta")
    parser.add_argument("--summary-json", type=Path, default=BASE_DIR / "finale_complement_basic_scores.summary.json")
    parser.add_argument("--top-n", type=int, default=500)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def require(path: Path, allow_missing: bool) -> bool:
    if path.exists():
        return True
    if allow_missing:
        return False
    raise FileNotFoundError(f"Missing required score table: {path}")


def merge_score_table(
    base: pd.DataFrame,
    path: Path,
    cols: list[str],
    allow_missing: bool,
    optional_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not require(path, allow_missing):
        return base, {"path": str(path), "status": "missing_allowed"}

    score = pd.read_csv(path, usecols=lambda col: col == "variant_id" or col in cols, low_memory=False)
    optional = set(optional_cols or [])
    missing_cols = sorted(set(cols) - optional - set(score.columns))
    if missing_cols:
        raise ValueError(f"{path} missing expected columns: {missing_cols}")
    if score["variant_id"].duplicated().any():
        examples = score.loc[score["variant_id"].duplicated(), "variant_id"].head(10).tolist()
        raise ValueError(f"{path} has duplicate variant_id values: {examples}")

    keep_cols = ["variant_id"] + [col for col in cols if col in score.columns and col not in base.columns]
    before = len(base)
    out = base.merge(score[keep_cols], on="variant_id", how="left", validate="one_to_one")
    if len(out) != before:
        raise ValueError(f"Merge changed row count for {path}: {before} -> {len(out)}")

    added_cols = [col for col in keep_cols if col != "variant_id"]
    nonnull = {col: int(out[col].notna().sum()) for col in added_cols}
    return out, {"path": str(path), "status": "merged", "nonnull": nonnull}


def normalized_rank(series: pd.Series, higher_is_better: bool) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    out = pd.Series(float("nan"), index=series.index)
    valid = values.notna()
    if not valid.any():
        return out
    ranks = values[valid].rank(method="average", ascending=not higher_is_better)
    if valid.sum() <= 1:
        out.loc[valid] = 0.0
    else:
        out.loc[valid] = (ranks - 1) / (valid.sum() - 1)
    return out


def add_thermo_relevant_ddg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "thermompnn_relevant_ddg" in out.columns:
        return out
    out["thermompnn_relevant_ddg"] = pd.NA
    nmut = pd.to_numeric(out["num_mutations"], errors="coerce")
    if "thermompnn_additive_ddg_mean" in out.columns:
        out.loc[nmut.eq(1), "thermompnn_relevant_ddg"] = out.loc[nmut.eq(1), "thermompnn_additive_ddg_mean"]
        out.loc[nmut.eq(2), "thermompnn_relevant_ddg"] = out.loc[nmut.eq(2), "thermompnn_additive_ddg_mean"]
    if "thermompnn_d_epistatic_ddg_mean" in out.columns:
        epi = pd.to_numeric(out["thermompnn_d_epistatic_ddg_mean"], errors="coerce")
        out.loc[nmut.eq(2) & epi.notna(), "thermompnn_relevant_ddg"] = out.loc[
            nmut.eq(2) & epi.notna(), "thermompnn_d_epistatic_ddg_mean"
        ]
    return out


def add_basic_rank(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    out = add_thermo_relevant_ddg(df)
    candidate_weights: list[tuple[str, float, bool]] = [
        ("mlp_selected_score", 0.20, True),
        ("mlp_full_score", 0.15, True),
        ("esm3_combo_delta_vs_wt_mean", 0.20, True),
        ("esm3_combo_mut_mean_nll", 0.10, False),
        ("mpnn_score_only_mean", 0.10, False),
        ("thermompnn_relevant_ddg", 0.25, False),
    ]

    used: dict[str, dict[str, object]] = {}
    score_sum = pd.Series(0.0, index=out.index)
    weight_sum = pd.Series(0.0, index=out.index)
    for col, weight, higher in candidate_weights:
        if col not in out.columns or pd.to_numeric(out[col], errors="coerce").notna().sum() == 0:
            continue
        rank_col = f"basic_rankloss_{col}"
        out[rank_col] = normalized_rank(out[col], higher)
        valid = out[rank_col].notna()
        score_sum.loc[valid] += weight * out.loc[valid, rank_col]
        weight_sum.loc[valid] += weight
        used[col] = {"weight": weight, "higher_is_better": higher, "rankloss_col": rank_col}

    if not used:
        raise ValueError("No score columns available for ranking.")
    out["basic_score_weight_sum"] = weight_sum
    out["basic_score_rankloss"] = score_sum / weight_sum
    out = out.sort_values(["basic_score_rankloss", "variant_id"]).reset_index(drop=True)
    out.insert(0, "basic_score_rank", range(1, len(out) + 1))
    return out, used


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for _, row in df.iterrows():
            handle.write(f">{row['variant_id']}|{row['mutation_code']}|rank={row['basic_score_rank']}\n")
            seq = str(row["sequence"])
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def main() -> None:
    args = parse_args()
    base = pd.read_csv(args.base_csv, low_memory=False)
    if "variant_id" not in base.columns:
        raise ValueError(f"{args.base_csv} missing variant_id")
    if base["variant_id"].duplicated().any():
        raise ValueError(f"{args.base_csv} has duplicate variant_id values")

    merged = base.copy()
    summaries = {}
    merged, summaries["mlp"] = merge_score_table(
        merged,
        args.mlp_csv,
        ["mlp_selected_score", "mlp_full_score"],
        args.allow_missing,
    )
    merged, summaries["thermompnn_d"] = merge_score_table(
        merged,
        args.thermo_csv,
        [
            "thermompnn_single_ddg_mean",
            "thermompnn_single_ddg_std",
            "thermompnn_additive_ddg_mean",
            "thermompnn_additive_ddg_std",
            "thermompnn_d_epistatic_ddg_mean",
            "thermompnn_d_epistatic_ddg_std",
            "thermompnn_d_epistasis_ddg_mean",
        ],
        args.allow_missing,
        optional_cols=[
            "thermompnn_d_epistatic_ddg_mean",
            "thermompnn_d_epistatic_ddg_std",
            "thermompnn_d_epistasis_ddg_mean",
        ],
    )
    merged, summaries["esm3_small_combo"] = merge_score_table(
        merged,
        args.esm_csv,
        [
            "esm3_combo_model",
            "esm3_combo_scoring",
            "esm3_combo_scored_positions",
            "esm3_combo_mut_logp_sum",
            "esm3_combo_mut_mean_logp",
            "esm3_combo_mut_mean_nll",
            "esm3_combo_mut_min_logp",
            "esm3_combo_delta_vs_wt_sum",
            "esm3_combo_delta_vs_wt_mean",
            "esm3_combo_delta_vs_wt_min",
            "esm3_combo_top1_match_count",
            "esm3_combo_top1_match_frac",
            "esm3_combo_relative_rank",
            "esm3_combo_relative_percentile",
            "esm3_combo_worst_mutations_json",
            "esm3_combo_per_mutation_json",
        ],
        args.allow_missing,
    )
    merged, summaries["mpnn_score_only"] = merge_score_table(
        merged,
        args.mpnn_csv,
        [
            "mpnn_score_only_mean",
            "mpnn_score_only_std",
            "mpnn_global_score_only_mean",
            "mpnn_global_score_only_std",
            "mpnn_score_samples",
        ],
        args.allow_missing,
    )

    ranked, used_rank_columns = add_basic_rank(merged)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_csv, index=False)
    ranked.to_csv(args.ranked_output_csv, index=False)

    top = ranked.head(args.top_n).copy()
    top.to_csv(args.top_csv, index=False)
    write_fasta(top, args.top_fasta)

    summary = {
        "base_csv": str(args.base_csv),
        "output_csv": str(args.output_csv),
        "ranked_output_csv": str(args.ranked_output_csv),
        "top_csv": str(args.top_csv),
        "top_fasta": str(args.top_fasta),
        "rows": int(len(ranked)),
        "top_n": int(len(top)),
        "sources": summaries,
        "rank_note": "Lower basic_score_rankloss is better. Missing metric values are not counted in a row's weight_sum.",
        "used_rank_columns": used_rank_columns,
    }
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    preview_cols = [
        "basic_score_rank",
        "variant_id",
        "source_dataset",
        "mutation_code",
        "basic_score_rankloss",
        "basic_score_weight_sum",
        "mlp_selected_score",
        "mlp_full_score",
        "thermompnn_relevant_ddg",
        "esm3_combo_delta_vs_wt_mean",
        "mpnn_score_only_mean",
    ]
    print(ranked[[col for col in preview_cols if col in ranked.columns]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
