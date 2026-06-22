#!/usr/bin/env python3
"""Merge Route A initial funnel score outputs into one table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FUNNEL_DATA = PROJECT_ROOT / "outputs/screening/radical/A/initial"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-csv", type=Path, default=PROJECT_ROOT / "data/private/radical_A_funnel_input.csv")
    parser.add_argument(
        "--mlp-csv",
        type=Path,
        default=FUNNEL_DATA / "mlp/route_A_radical_candidate_universe_mlp_scores.csv",
    )
    parser.add_argument(
        "--esm-csv",
        type=Path,
        default=FUNNEL_DATA / "esm3_small_combo/route_A_radical_candidate_universe_esm3_small_combo_ranked.csv",
    )
    parser.add_argument(
        "--mpnn-csv",
        type=Path,
        default=FUNNEL_DATA / "mpnn_score_only/route_A_radical_candidate_universe_mpnn_score_only.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=FUNNEL_DATA / "route_A_initial_funnel_scores.csv",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=FUNNEL_DATA / "route_A_initial_funnel_scores.summary.json",
    )
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def require(path: Path, allow_missing: bool) -> bool:
    if path.exists():
        return True
    if allow_missing:
        return False
    raise FileNotFoundError(f"Missing required score table: {path}")


def merge_score_table(base: pd.DataFrame, path: Path, cols: list[str], allow_missing: bool) -> tuple[pd.DataFrame, dict]:
    if not require(path, allow_missing):
        return base, {"path": str(path), "status": "missing_allowed"}
    score = pd.read_csv(path, usecols=lambda col: col == "variant_id" or col in cols, low_memory=False)
    missing_cols = sorted(set(cols) - set(score.columns))
    if missing_cols:
        raise ValueError(f"{path} missing expected columns: {missing_cols}")
    before = len(base)
    out = base.merge(score, on="variant_id", how="left", validate="one_to_one")
    if len(out) != before:
        raise ValueError(f"Merge changed row count for {path}: {before} -> {len(out)}")
    nonnull = {col: int(out[col].notna().sum()) for col in cols}
    return out, {"path": str(path), "status": "merged", "nonnull": nonnull}


def main() -> None:
    args = parse_args()
    base = pd.read_csv(args.base_csv, low_memory=False)
    if "variant_id" not in base.columns:
        raise SystemExit(f"{args.base_csv} missing variant_id")

    summaries = {}
    merged = base.copy()
    merged, summaries["mlp"] = merge_score_table(
        merged,
        args.mlp_csv,
        ["mlp_selected_score", "mlp_full_score"],
        args.allow_missing,
    )
    merged, summaries["esm3_small_combo"] = merge_score_table(
        merged,
        args.esm_csv,
        [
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
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_csv, index=False)
    summary = {
        "base_csv": str(args.base_csv),
        "output_csv": str(args.output_csv),
        "rows": int(len(merged)),
        "unique_sequences": int(merged["sequence"].nunique()) if "sequence" in merged.columns else None,
        "thermompnn_d": "excluded from initial Route A funnel; candidates contain fixed Q69L,N164Y,F223D and are not total single/double mutants",
        "sources": summaries,
    }
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
