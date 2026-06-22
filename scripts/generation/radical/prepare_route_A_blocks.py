#!/usr/bin/env python3
"""Prepare Route A mutation blocks from complete single-mutant scores.

This script does not run any model. It reads the complete single-mutant
catalog, adds WT pseudo-candidates per site, ranks site candidates, enumerates
Route A blocks, and writes CSV/FASTA files for the next screening stage.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROUTE_DIR = Path(os.environ.get("RADICAL_ROUTE_DIR", PROJECT_ROOT / "outputs/generation/radical/A"))
CATALOG_CSV = Path(os.environ.get("RADICAL_CATALOG_CSV", PROJECT_ROOT / "data/route_inputs/radical/single_mutation_score_catalog.csv"))
FIXED_CSV = PROJECT_ROOT / "data/route_inputs/radical/literature_fixed_mutations.csv"
WT_MPNN_SCORE = 1.1126254796981812
WT_MLP_SELECTED = 0.12883449
WT_MLP_FULL = 0.0566234

BASE_FIXED_SET_ID = "A_core_muGFP_like"
BASE_FIXED_MUTATIONS = ["Q69L", "N164Y", "F223D"]
BASE_SOURCE_MODULE = "muGFP-like fixed base Q69L,N164Y,F223D"

GROUPS = {
    "G4": [57, 207, 216, 218],
    "G8": [149, 151, 200, 227, 228],
    "G9": [154, 156, 159, 195, 196],
    "G10": [166, 168, 176, 178, 180],
    "G12p": [40, 41, 43, 221],
}

GROUP_RISK_NOTES = {
    "G4": "surface patch; moderate risk",
    "G8": "lower-cap/N149-adjacent patch; monitor folding and brightness",
    "G9": "side-barrel patch including 195; moderate interaction risk",
    "G10": "surface charge/hydrophobic patch; moderate interaction risk",
    "G12p": "interface-proximal G12 extension without 223; exploratory branch",
}

SITE_TOP_N = 5
SINGLE_GROUP_TOP_N = 100

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"

SITE_SCORE_WEIGHTS = {
    "mpnn_conditional_rank_mean": 2.0,
    "mpnn_backbone_rank_mean": 0.75,
    "esm3_small_single_delta_vs_wt": 1.0,
    "thermompnn_single_ddg_mean": 1.0,
    "foldx_positionscan_ddg": 1.0,
    "mpnn_single_score_only_delta_vs_wt": 0.75,
    "single_mlp_selected_score": 0.75,
    "single_mlp_full_score": 0.75,
}


def parse_mutation(mutation: str) -> tuple[str, int, str]:
    return mutation[0], int(mutation[1:-1]), mutation[-1]


def mutation_sort_key(mutation: str) -> tuple[int, str]:
    _, pos, mut = parse_mutation(mutation)
    return pos, mut


def source_module_for_groups(groups: list[str]) -> str:
    return BASE_SOURCE_MODULE + " + " + " + ".join(f"{group} top-ranked block" for group in groups)


def risk_note_for_groups(groups: list[str], num_total_mutations: int) -> str:
    notes = [GROUP_RISK_NOTES[group] for group in groups]
    if "G12p" in groups:
        notes.append("keep separate from main G4/G8/G9/G10-only shortlist")
    if num_total_mutations > 10:
        notes.append("total mutations exceed initial 5-10 target; use only as expanded screening pool")
    return "; ".join(notes)


def read_base_sequence() -> str:
    fixed = pd.read_csv(FIXED_CSV)
    row = fixed.loc[fixed["fixed_set_id"] == BASE_FIXED_SET_ID]
    if len(row) != 1:
        raise SystemExit(f"Expected one {BASE_FIXED_SET_ID} row in {FIXED_CSV}")
    return str(row.iloc[0]["sequence"]).strip()


def apply_mutations(sequence: str, mutations: list[str]) -> str:
    seq = list(sequence)
    seen_positions: set[int] = set()
    for mutation in sorted(mutations, key=mutation_sort_key):
        wt, pos, mut = parse_mutation(mutation)
        if pos in seen_positions:
            raise ValueError(f"Duplicate mutation position in {mutations}: {pos}")
        seen_positions.add(pos)
        if seq[pos - 1] != wt:
            raise ValueError(f"{mutation} expects {wt} at {pos}, found {seq[pos - 1]}")
        seq[pos - 1] = mut
    return "".join(seq)


def rank_numeric(series: pd.Series, higher_is_better: bool) -> pd.Series:
    return series.rank(method="average", ascending=not higher_is_better)


def normalized_rank(series: pd.Series, higher_is_better: bool) -> pd.Series:
    ranks = rank_numeric(series, higher_is_better=higher_is_better)
    if len(ranks) <= 1:
        return pd.Series(0.0, index=series.index)
    return (ranks - 1) / (len(ranks) - 1)


def load_wt_score() -> float:
    return WT_MPNN_SCORE


def load_wt_mlp_scores() -> tuple[float, float]:
    return WT_MLP_SELECTED, WT_MLP_FULL


def build_candidate_pool() -> pd.DataFrame:
    catalog = pd.read_csv(CATALOG_CSV)
    needed_positions = sorted({pos for positions in GROUPS.values() for pos in positions})
    catalog = catalog[catalog["position"].isin(needed_positions)].copy()

    wt_score = load_wt_score()
    wt_mlp_selected, wt_mlp_full = load_wt_mlp_scores()
    wt_rows = []
    for pos in needed_positions:
        rows = catalog[catalog["position"] == pos]
        if rows.empty:
            raise SystemExit(f"No scored mutations found for position {pos}")
        wt = str(rows.iloc[0]["wt_aa"])
        prob_rows = rows[rows["mut_aa"] == wt]
        if not prob_rows.empty:
            raise SystemExit(f"Unexpected WT mutation row already exists for {wt}{pos}{wt}")

        all20 = pd.read_csv(PROJECT_ROOT / "data/route_inputs/conservative/complete197_mpnn_conditional_probability_all20.csv")
        back20 = pd.read_csv(PROJECT_ROOT / "data/route_inputs/conservative/complete197_mpnn_backbone_probability_all20.csv")
        cond = all20[(all20["full_position"] == pos) & (all20["aa"] == wt)]
        back = back20[(back20["full_position"] == pos) & (back20["aa"] == wt)]
        if len(cond) != 1 or len(back) != 1:
            raise SystemExit(f"Missing WT probability for {wt}{pos}{wt}")
        cond = cond.iloc[0]
        back = back.iloc[0]
        wt_rows.append(
            {
                "mutation_code": f"{wt}{pos}{wt}",
                "position": pos,
                "wt_aa": wt,
                "mut_aa": wt,
                "foldx_positionscan_ddg": 0.0,
                "foldx_positionscan_ddg_class": "wt_reference",
                "mpnn_single_score_only_mean": wt_score,
                "mpnn_single_global_score_only_mean": wt_score,
                "single_mlp_selected_score": wt_mlp_selected,
                "single_mlp_full_score": wt_mlp_full,
                "esm3_small_single_delta_vs_wt": 0.0,
                "thermompnn_single_ddg_mean": 0.0,
                "thermompnn_additive_ddg_mean": 0.0,
                "mpnn_conditional_probability_mean": float(cond["probability_mean"]),
                "mpnn_conditional_log_probability_mean": float(cond["log_probability_mean"]),
                "mpnn_conditional_rank_mean": float(cond["rank_mean"]),
                "mpnn_conditional_rank_min": float(cond["rank_min"]),
                "mpnn_conditional_rank_max": float(cond["rank_max"]),
                "mpnn_conditional_top5_seed_count": int(cond["top5_seed_count"]),
                "mpnn_backbone_probability_mean": float(back["backbone_probability_mean"]),
                "mpnn_backbone_log_probability_mean": float(back["backbone_log_probability_mean"]),
                "mpnn_backbone_rank_mean": float(back["backbone_rank_mean"]),
                "mpnn_backbone_rank_min": float(back["backbone_rank_min"]),
                "mpnn_backbone_rank_max": float(back["backbone_rank_max"]),
                "mpnn_backbone_top5_seed_count": int(back["backbone_top5_seed_count"]),
            }
        )

    pool = pd.concat([catalog, pd.DataFrame(wt_rows)], ignore_index=True, sort=False)
    pool["is_wt_choice"] = pool["wt_aa"] == pool["mut_aa"]
    pool["mpnn_single_score_only_delta_vs_wt"] = pool["mpnn_single_score_only_mean"] - wt_score

    score_parts = []
    used_weight = 0.0
    for col, weight in SITE_SCORE_WEIGHTS.items():
        if col not in pool.columns or pool[col].isna().any():
            continue
        higher = col in {"esm3_small_single_delta_vs_wt"}
        if col in {"single_mlp_selected_score", "single_mlp_full_score"}:
            higher = True
        rank_col = f"{col}_norm_rank"
        pool[rank_col] = pool.groupby("position", group_keys=False)[col].apply(
            lambda s: normalized_rank(s, higher_is_better=higher)
        )
        score_parts.append(pool[rank_col] * weight)
        used_weight += weight
    if not score_parts:
        raise SystemExit("No usable score columns found for site ranking")
    pool["site_score"] = sum(score_parts) / used_weight
    pool["site_rank"] = (
        pool.sort_values(
            [
                "position",
                "site_score",
                "mpnn_conditional_rank_mean",
                "thermompnn_single_ddg_mean",
                "foldx_positionscan_ddg",
                "mutation_code",
            ],
            ascending=[True, True, True, True, True, True],
        )
        .groupby("position")
        .cumcount()
        + 1
    )

    def route_group_for_position(pos: int) -> str:
        hits = [name for name, positions in GROUPS.items() if pos in positions]
        if len(hits) != 1:
            raise ValueError(f"Position {pos} has group hits {hits}")
        return hits[0]

    pool["route_group"] = pool["position"].map(route_group_for_position)
    return pool.sort_values(["route_group", "position", "site_rank", "mutation_code"]).reset_index(drop=True)


def write_fasta(rows: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in rows.itertuples(index=False):
            handle.write(f">{row.variant_id}|{row.mutation_code}\n{row.sequence}\n")


def block_from_choices(group: str, choices: tuple[pd.Series, ...], base_sequence: str) -> dict:
    real_mutations = [str(choice.mutation_code) for choice in choices if not bool(choice.is_wt_choice)]
    all_choices = [str(choice.mutation_code) for choice in choices]
    block_mutation_code = ",".join(sorted(real_mutations, key=mutation_sort_key))
    block_choice_code = ",".join(sorted(all_choices, key=mutation_sort_key))
    additional_mutations = sorted(real_mutations, key=mutation_sort_key)
    total_mutations = sorted(BASE_FIXED_MUTATIONS + additional_mutations, key=mutation_sort_key)
    sequence = apply_mutations(base_sequence, additional_mutations)

    return {
        "route": "A",
        "group": group,
        "block_choice_code": block_choice_code,
        "block_mutation_code": block_mutation_code if block_mutation_code else "WT_BLOCK",
        "additional_mutation_code": ",".join(additional_mutations),
        "mutation_code": ",".join(total_mutations),
        "num_block_mutations": len(additional_mutations),
        "num_total_mutations": len(total_mutations),
        "source_module": source_module_for_groups([group]),
        "risk_note": risk_note_for_groups([group], len(total_mutations)),
        "site_score_mean": float(np.mean([choice.site_score for choice in choices])),
        "site_score_sum": float(np.sum([choice.site_score for choice in choices])),
        "conditional_probability_mean": float(np.mean([choice.mpnn_conditional_probability_mean for choice in choices])),
        "conditional_rank_mean": float(np.mean([choice.mpnn_conditional_rank_mean for choice in choices])),
        "thermompnn_ddg_sum": float(np.sum([choice.thermompnn_single_ddg_mean for choice in choices])),
        "foldx_ddg_sum": float(np.sum([choice.foldx_positionscan_ddg for choice in choices])),
        "esm_delta_sum": float(np.sum([choice.esm3_small_single_delta_vs_wt for choice in choices])),
        "mpnn_score_only_delta_sum": float(np.sum([choice.mpnn_single_score_only_delta_vs_wt for choice in choices])),
        "mlp_selected_score_mean": float(np.mean([choice.single_mlp_selected_score for choice in choices])),
        "mlp_full_score_mean": float(np.mean([choice.single_mlp_full_score for choice in choices])),
        "sequence": sequence,
    }


def enumerate_single_group_blocks(site_top5: pd.DataFrame, base_sequence: str) -> pd.DataFrame:
    rows = []
    for group, positions in GROUPS.items():
        choices_by_position = []
        for pos in positions:
            choices = site_top5[(site_top5["route_group"] == group) & (site_top5["position"] == pos)]
            if len(choices) != SITE_TOP_N:
                raise SystemExit(f"{group} position {pos} has {len(choices)} top choices")
            choices_by_position.append([row for row in choices.itertuples(index=False)])
        for combo in itertools.product(*choices_by_position):
            row = block_from_choices(group, combo, base_sequence)
            rows.append(row)

    blocks = pd.DataFrame(rows)
    blocks = blocks[blocks["num_block_mutations"] > 0].copy()
    blocks = blocks.sort_values(
        ["group", "site_score_mean", "num_block_mutations", "conditional_rank_mean", "block_mutation_code"]
    ).reset_index(drop=True)
    blocks["group_block_rank"] = blocks.groupby("group").cumcount() + 1
    blocks["variant_id"] = blocks.apply(
        lambda row: f"A1_{row['group']}_block{int(row['group_block_rank']):05d}", axis=1
    )
    return blocks[
        [
            "variant_id",
            "route",
            "group",
            "group_block_rank",
            "block_choice_code",
            "block_mutation_code",
            "additional_mutation_code",
            "mutation_code",
            "num_block_mutations",
            "num_total_mutations",
            "source_module",
            "risk_note",
            "site_score_mean",
            "site_score_sum",
            "conditional_probability_mean",
            "conditional_rank_mean",
            "thermompnn_ddg_sum",
            "foldx_ddg_sum",
            "esm_delta_sum",
            "mpnn_score_only_delta_sum",
            "mlp_selected_score_mean",
            "mlp_full_score_mean",
            "sequence",
        ]
    ]


def combine_blocks(blocks: pd.DataFrame) -> pd.DataFrame:
    plans = [
        ("G12p_G4_top30x30", ["G12p", "G4"], 30),
        ("G12p_G8_top30x30", ["G12p", "G8"], 30),
        ("G12p_G4_G8_top20x20x20", ["G12p", "G4", "G8"], 20),
    ]

    for groups in itertools.combinations(["G4", "G8", "G9", "G10"], 2):
        plans.append((f"{'_'.join(groups)}_top30x30", list(groups), 30))
    for groups in itertools.combinations(["G4", "G8", "G9", "G10"], 3):
        plans.append((f"{'_'.join(groups)}_top20x20x20", list(groups), 20))
    plans.append(("G4_G8_G9_G10_top10x10x10x10", ["G4", "G8", "G9", "G10"], 10))

    out_rows = []
    for plan_name, groups, top_n in plans:
        group_tables = []
        for group in groups:
            sub = blocks[(blocks["group"] == group) & (blocks["group_block_rank"] <= top_n)].copy()
            if len(sub) < top_n:
                raise SystemExit(f"{group} has only {len(sub)} blocks for top{top_n}")
            group_tables.append([row for row in sub.itertuples(index=False)])

        for combo_index, combo in enumerate(itertools.product(*group_tables), start=1):
            additional: list[str] = []
            block_ids = []
            block_codes = []
            scores = []
            cond_probs = []
            cond_ranks = []
            thermos = []
            foldxs = []
            esms = []
            mpnns = []
            mlp_selected = []
            mlp_full = []
            for block in combo:
                block_ids.append(block.variant_id)
                block_codes.append(block.block_mutation_code)
                scores.append(block.site_score_mean)
                cond_probs.append(block.conditional_probability_mean)
                cond_ranks.append(block.conditional_rank_mean)
                thermos.append(block.thermompnn_ddg_sum)
                foldxs.append(block.foldx_ddg_sum)
                esms.append(block.esm_delta_sum)
                mpnns.append(block.mpnn_score_only_delta_sum)
                mlp_selected.append(block.mlp_selected_score_mean)
                mlp_full.append(block.mlp_full_score_mean)
                if block.additional_mutation_code:
                    additional.extend(block.additional_mutation_code.split(","))
            additional = sorted([m for m in additional if m], key=mutation_sort_key)
            if len({parse_mutation(m)[1] for m in additional}) != len(additional):
                raise ValueError(f"Overlapping positions in plan {plan_name}: {additional}")

            total_mutations = sorted(BASE_FIXED_MUTATIONS + additional, key=mutation_sort_key)
            num_total_mutations = len(total_mutations)
            out_rows.append(
                {
                    "variant_id": f"A2_{plan_name}_var{combo_index:06d}",
                    "route": "A",
                    "plan": plan_name,
                    "groups": ",".join(groups),
                    "top_n_per_group": top_n,
                    "source_block_ids": ";".join(block_ids),
                    "source_block_codes": ";".join(block_codes),
                    "additional_mutation_code": ",".join(additional),
                    "mutation_code": ",".join(total_mutations),
                    "num_additional_mutations": len(additional),
                    "num_total_mutations": num_total_mutations,
                    "source_module": source_module_for_groups(groups),
                    "risk_note": risk_note_for_groups(groups, num_total_mutations),
                    "combo_block_score_mean": float(np.mean(scores)),
                    "combo_conditional_probability_mean": float(np.mean(cond_probs)),
                    "combo_conditional_rank_mean": float(np.mean(cond_ranks)),
                    "combo_thermompnn_ddg_sum": float(np.sum(thermos)),
                    "combo_foldx_ddg_sum": float(np.sum(foldxs)),
                    "combo_esm_delta_sum": float(np.sum(esms)),
                    "combo_mpnn_score_only_delta_sum": float(np.sum(mpnns)),
                    "combo_mlp_selected_score_mean": float(np.mean(mlp_selected)),
                    "combo_mlp_full_score_mean": float(np.mean(mlp_full)),
                }
            )

    combos = pd.DataFrame(out_rows)
    combos = combos.sort_values(
        ["plan", "combo_block_score_mean", "num_additional_mutations", "combo_conditional_rank_mean", "mutation_code"]
    ).reset_index(drop=True)
    combos["plan_rank"] = combos.groupby("plan").cumcount() + 1
    base_sequence = read_base_sequence()
    combos["sequence"] = combos["additional_mutation_code"].apply(
        lambda text: apply_mutations(base_sequence, [m for m in str(text).split(",") if m])
    )
    return combos


def write_explain(
    site_top5: pd.DataFrame,
    blocks: pd.DataFrame,
    combos: pd.DataFrame,
) -> None:
    group_counts = blocks.groupby("group").size().to_dict()
    plan_counts = combos.groupby("plan").size().to_dict()
    lines = [
        "# Route A preparation",
        "",
        "Route A uses the muGFP-like fixed base:",
        "",
        "```",
        "Q69L + N164Y + F223D",
        "```",
        "",
        "The block search uses G4, G8, G9, G10, and G12p. G12p is G12 with position 223 removed, because F223D is already fixed in the Route A base.",
        "",
        "WT is included as a normal per-site candidate, encoded as self substitutions such as Q69Q. This lets a site naturally remain unchanged if WT ranks in the top 5.",
        "",
        "Per-site top 5 candidates are ranked by a weighted composite of:",
        "",
        "- ProteinMPNN conditional rank",
        "- ProteinMPNN backbone-only rank",
        "- ESM3-small delta vs WT",
        "- ThermoMPNN-D single ddG",
        "- FoldX PositionScan ddG",
        "- ProteinMPNN score-only delta vs WT",
        "- selected MLP brightness score",
        "- full MLP brightness score",
        "",
        "MLP scores are treated as higher-is-better terms. The current run uses both selected and full MLP scores from the complete single-mutant MLP output. If those columns are entirely missing, the script skips MLP automatically.",
        "",
        "First-batch single-group block counts:",
    ]
    for group in GROUPS:
        lines.append(f"- {group}: {group_counts.get(group, 0)} non-empty blocks")
    lines.extend(["", "Second-batch combination counts:"])
    for plan, count in plan_counts.items():
        lines.append(f"- {plan}: {count}")
    lines.extend(
        [
            "",
            "Main files:",
            "",
            "- route_A_site_candidate_pool_with_wt.csv: all single-site candidates plus WT pseudo-candidates",
            "- route_A_site_top5_with_wt.csv: top 5 choices per site",
            "- route_A_single_group_blocks_all.csv: first-batch single-group block enumeration",
            "- route_A_single_group_blocks_top100.csv: top 100 blocks per group for inspection",
            "- route_A_second_batch_combos.csv: second-batch combined block enumeration",
            "- route_A_second_batch_combos.fasta: FASTA for downstream scoring",
            "- route_A_first_batch_single_group_blocks_all.fasta: FASTA for first-batch scoring if needed",
            "",
            "Ranking columns are heuristic pre-filters. They are intended to select candidate sequence sets for the next model layers, not to replace downstream FoldX combo ddG, Rosetta, ESM-large, or ColabFold validation.",
            "",
            f"Per-site top5 rows: {len(site_top5)}",
            f"First-batch block rows: {len(blocks)}",
            f"Second-batch combo rows: {len(combos)}",
        ]
    )
    (ROUTE_DIR / "expain.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    base_sequence = read_base_sequence()

    config_rows = []
    for group, positions in GROUPS.items():
        config_rows.append(
            {
                "route": "A",
                "group": group,
                "positions": ",".join(map(str, positions)),
                "site_top_n": SITE_TOP_N,
                "base_fixed_mutations": ",".join(BASE_FIXED_MUTATIONS),
            }
        )
    pd.DataFrame(config_rows).to_csv(ROUTE_DIR / "route_A_config.csv", index=False)

    pool = build_candidate_pool()
    pool.to_csv(ROUTE_DIR / "route_A_site_candidate_pool_with_wt.csv", index=False)
    site_top5 = pool[pool["site_rank"] <= SITE_TOP_N].copy()
    site_top5.to_csv(ROUTE_DIR / "route_A_site_top5_with_wt.csv", index=False)

    blocks = enumerate_single_group_blocks(site_top5, base_sequence)
    blocks.to_csv(ROUTE_DIR / "route_A_single_group_blocks_all.csv", index=False)
    top100 = blocks[blocks["group_block_rank"] <= SINGLE_GROUP_TOP_N].copy()
    top100.to_csv(ROUTE_DIR / "route_A_single_group_blocks_top100.csv", index=False)
    write_fasta(blocks, ROUTE_DIR / "route_A_first_batch_single_group_blocks_all.fasta")
    write_fasta(top100, ROUTE_DIR / "route_A_first_batch_single_group_blocks_top100.fasta")

    combos = combine_blocks(blocks)
    combos.to_csv(ROUTE_DIR / "route_A_second_batch_combos.csv", index=False)
    write_fasta(combos, ROUTE_DIR / "route_A_second_batch_combos.fasta")

    for plan, sub in combos.groupby("plan", sort=False):
        safe = plan.replace("'", "").replace("/", "_")
        sub.to_csv(ROUTE_DIR / f"route_A_second_batch_{safe}.csv", index=False)

    write_explain(site_top5, blocks, combos)

    print(f"site_top5_rows={len(site_top5)}")
    print(f"single_group_blocks={len(blocks)}")
    print(f"second_batch_combos={len(combos)}")
    print(f"wrote={ROUTE_DIR}")


if __name__ == "__main__":
    main()
