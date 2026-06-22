"""Final candidate selection rules for the complement and radical routes."""

from __future__ import annotations

import re

import pandas as pd


def rank_loss(series: pd.Series, higher_is_better: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="raise")
    return values.rank(method="average", pct=True, ascending=not higher_is_better)


def mutation_positions(code: str) -> set[int]:
    return {int(value) for value in re.findall(r"\d+", str(code))}


def select_complement(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["final_brightness_rankloss"] = (
        0.50 * rank_loss(out["mlp_selected_score"], True)
        + 0.50 * rank_loss(out["mlp_full_score"], True)
    )
    out["final_sequence_rankloss"] = (
        0.20 * rank_loss(out["esm3_combo_delta_vs_wt_mean"], True)
        + 0.10 * rank_loss(out["esm3_combo_mut_mean_nll"])
        + 0.25 * rank_loss(out["esm3_large_combo_delta_mean_vs_wt"], True)
        + 0.15 * rank_loss(out["esm3_large_combo_delta_min_vs_wt"], True)
        + 0.30 * rank_loss(out["mpnn_score_only_mean"])
    )
    stability = (
        0.25 * rank_loss(out["foldx_combo_ddg"])
        + 0.45 * rank_loss(out["rosetta_cartesian_ddg_mean"])
        + 0.15 * rank_loss(out["rosetta_cartesian_ddg_min"])
    )
    stability_weight = pd.Series(0.85, index=out.index)
    thermo = pd.to_numeric(out["thermompnn_relevant_ddg"], errors="coerce")
    has_thermo = thermo.notna()
    stability.loc[has_thermo] += 0.15 * thermo.rank(
        method="average", pct=True, ascending=True
    ).loc[has_thermo]
    stability_weight.loc[has_thermo] += 0.15
    out["final_stability_rankloss"] = stability / stability_weight
    out["final_structure_rankloss"] = (
        0.25 * rank_loss(out["mean_plddt"], True)
        + 0.15 * rank_loss(out["core_2_232_mean_plddt"], True)
        + 0.15 * rank_loss(out["mean_pae"])
        + 0.10 * rank_loss(out["max_pae"])
        + 0.35 * rank_loss(out["core_ca_rmsd_to_repaired_wt"])
    )
    out["final_selection_rankloss"] = (
        0.35 * out["final_brightness_rankloss"]
        + 0.25 * out["final_sequence_rankloss"]
        + 0.30 * out["final_stability_rankloss"]
        + 0.10 * out["final_structure_rankloss"]
    )
    eligible = out[
        (out["mean_plddt"] >= 95.0)
        & (out["core_2_232_mean_plddt"] >= 97.0)
        & (out["ptm"] >= 0.90)
        & (out["core_ca_rmsd_to_repaired_wt"] <= 1.0)
        & (out["rosetta_cartesian_ddg_mean"] <= 0.0)
    ].sort_values(["final_selection_rankloss", "variant_id"], kind="stable")
    if len(eligible) < 2:
        raise ValueError("Fewer than two complement candidates passed final filters")
    primary = eligible.iloc[0]
    primary_positions = mutation_positions(primary["mutation_code"])
    alternatives = eligible[
        eligible["mutation_code"].map(
            lambda code: not bool(mutation_positions(code) & primary_positions)
        )
    ]
    if alternatives.empty:
        raise ValueError("No position-disjoint complement backup is available")
    selected = pd.DataFrame([primary, alternatives.iloc[0]]).reset_index(drop=True)
    selected.insert(0, "final_candidate_rank", [1, 2])
    selected.insert(
        1,
        "final_candidate_id",
        ["finale_complement_candidate_01", "finale_complement_candidate_02"],
    )
    return selected


def select_radical(df: pd.DataFrame) -> pd.DataFrame:
    passed = df[
        (df["rosetta_cartesian_ddg_mean"] <= 0.0)
        & (df["foldx_combo_ddg"] <= 0.0)
        & (df["prediction_mean_plddt"] >= 96.0)
        & (df["prediction_ptm"] >= 0.91)
        & (df["prediction_max_pae"] <= 30.5)
    ].copy()
    if len(passed) < 2:
        raise ValueError("Fewer than two radical candidates passed final filters")
    passed["final_candidate_score"] = (
        0.70 * rank_loss(passed["final_selection_score"])
        + 0.18 * rank_loss(passed["prediction_mean_plddt"], True)
        + 0.06 * rank_loss(passed["prediction_ptm"], True)
        + 0.06 * rank_loss(passed["prediction_max_pae"])
    )
    selected = passed.sort_values(
        [
            "final_candidate_score",
            "final_selection_score",
            "prediction_mean_plddt",
            "rosetta_cartesian_ddg_mean",
            "foldx_combo_ddg",
        ],
        ascending=[True, True, False, True, True],
    ).head(2).copy()
    selected.insert(0, "final_candidate_rank", [1, 2])
    selected.insert(
        1,
        "final_candidate_id",
        ["radical_final_candidate_01", "radical_final_candidate_02"],
    )
    return selected
