#!/usr/bin/env python3
"""Generate FoldX/MLP complement enumeration layers."""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations, product
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
AA20 = "ACDEFGHIKLMNPQRSTVWY"
MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference/sfgfp.txt")
    parser.add_argument(
        "--foldx-table",
        type=Path,
        default=ROOT / "data/route_inputs/conservative/foldx_positionscan_ddg.csv",
    )
    parser.add_argument("--total-csv", type=Path, default=ROOT / "data/private/conservative_total.csv")
    parser.add_argument("--wt-mlp-csv", type=Path, default=ROOT / "data/private/sfGFP_original_scores.csv")
    parser.add_argument("--exclusion-csv", type=Path, default=ROOT / "data/private/Exclusion_List_new.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "outputs/generation/complement/enumeration_layers")
    parser.add_argument("--brightness-top-n", type=int, default=20)
    parser.add_argument("--conservative-ddg-cutoff", type=float, default=-0.5)
    parser.add_argument("--middle-ddg-cutoff", type=float, default=0.0)
    return parser.parse_args()


def read_sequence(path: Path) -> str:
    seq = "".join(line.strip() for line in path.read_text().splitlines() if line.strip()).upper()
    bad = sorted(set(seq) - set(AA20))
    if bad:
        raise ValueError(f"Unsupported residue(s) in {path}: {bad}")
    return seq


def parse_mutation(code: str) -> tuple[str, int, str]:
    match = MUT_RE.match(str(code))
    if not match:
        raise ValueError(f"Bad mutation code: {code!r}")
    wt, pos, mut = match.groups()
    return wt, int(pos), mut


def mutation_code(muts: list[tuple[int, str, str]]) -> str:
    return ",".join(f"{wt}{pos}{mut}" for pos, wt, mut in muts)


def mutate_sequence(wt_seq: str, muts: list[tuple[int, str, str]]) -> str:
    chars = list(wt_seq)
    for pos, wt, mut in muts:
        found = chars[pos - 1]
        if found != wt:
            raise ValueError(f"WT mismatch at {pos}: sequence has {found}, expected {wt}")
        chars[pos - 1] = mut
    return "".join(chars)


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in df.itertuples(index=False):
            handle.write(f">{row.variant_id}|{row.layer}|{row.mutation_code}\n")
            seq = str(row.sequence)
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def make_rows(
    records: list[dict[str, object]],
    wt_seq: str,
    excluded_sequences: set[str],
) -> pd.DataFrame:
    rows = []
    seen_seq = set()
    for item in records:
        muts = sorted(item["mutations"], key=lambda x: x[0])  # type: ignore[index]
        if len({pos for pos, _, _ in muts}) != len(muts):
            continue
        seq = mutate_sequence(wt_seq, muts)
        if seq in excluded_sequences or seq in seen_seq:
            continue
        seen_seq.add(seq)
        positions = [pos for pos, _, _ in muts]
        rows.append(
            {
                **{k: v for k, v in item.items() if k != "mutations"},
                "mutation_code": mutation_code(muts),
                "num_mutations": len(muts),
                "sequence": seq,
                "full_position": ";".join(str(x) for x in positions),
                "mpnn_position": ";".join(str(x - 1) for x in positions),
                "wt_aa": ";".join(wt for _, wt, _ in muts),
                "aa": ";".join(mut for _, _, mut in muts),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out.insert(0, "variant_id", [f"{out.loc[i, 'layer']}_var{i + 1:06d}" for i in range(len(out))])
    return out


def select_brightness_top20(total_csv: Path, wt_mlp_csv: Path, top_n: int) -> pd.DataFrame:
    wt = pd.read_csv(wt_mlp_csv).iloc[0]
    wt_selected = float(wt["mlp_selected_score"])
    wt_full = float(wt["mlp_full_score"])
    total = pd.read_csv(
        total_csv,
        usecols=[
            "source_table",
            "variant_id",
            "group",
            "mutation_code",
            "num_mutations",
            "sequence",
            "full_position",
            "wt_aa",
            "aa",
            "mlp_selected_score",
            "mlp_full_score",
            "mpnn_score_only_mean",
            "esm3_mut_mean_delta_vs_wt",
            "esm3_mut_min_delta_vs_wt",
        ],
        low_memory=False,
    )
    single = total[total["num_mutations"].astype(int).eq(1)].copy()
    single["mlp_selected_score"] = pd.to_numeric(single["mlp_selected_score"], errors="coerce")
    single["mlp_full_score"] = pd.to_numeric(single["mlp_full_score"], errors="coerce")
    single = single[
        (single["mlp_selected_score"] > wt_selected)
        & (single["mlp_full_score"] > wt_full)
        & single["mutation_code"].notna()
    ].copy()
    single["mlp_margin_sum"] = (
        single["mlp_selected_score"] - wt_selected + single["mlp_full_score"] - wt_full
    )
    single = single.sort_values(
        ["mlp_margin_sum", "mlp_selected_score", "mlp_full_score", "variant_id"],
        ascending=[False, False, False, True],
    )
    single = single.drop_duplicates("mutation_code", keep="first").head(top_n).reset_index(drop=True)
    single.insert(0, "brightness_rank", range(1, len(single) + 1))
    single["wt_mlp_selected_score"] = wt_selected
    single["wt_mlp_full_score"] = wt_full
    return single


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    wt_seq = read_sequence(args.reference)
    foldx = pd.read_csv(args.foldx_table)
    exclusion = pd.read_csv(args.exclusion_csv)
    excluded_sequences = set(exclusion["Sequence"].dropna().astype(str))

    foldx = foldx[foldx["mut"].isin(list(AA20)) & (foldx["mut"] != "C")].copy()
    foldx["position"] = foldx["position"].astype(int)
    foldx["ddg"] = pd.to_numeric(foldx["ddg"], errors="coerce")
    foldx = foldx.dropna(subset=["ddg"])
    foldx = foldx.sort_values(["position", "mut"]).reset_index(drop=True)

    brightness = select_brightness_top20(args.total_csv, args.wt_mlp_csv, args.brightness_top_n)
    brightness.to_csv(args.outdir / "brightness_support_top20.csv", index=False)

    all_single_records = [
        {
            "layer": "single_all_positions",
            "source": "foldx_positionscan_all_193_positions",
            "foldx_single_ddg": float(row.ddg),
            "foldx_ddg_class": row.ddg_class,
            "mutations": [(int(row.position), str(row.wt), str(row.mut))],
        }
        for row in foldx.itertuples(index=False)
    ]

    conservative_entries = foldx[foldx["ddg"] < args.conservative_ddg_cutoff].copy()
    conservative_single = [
        (int(row.position), str(row.wt), str(row.mut), float(row.ddg))
        for row in conservative_entries.itertuples(index=False)
    ]
    conservative_records = []
    for first, second in combinations(conservative_single, 2):
        if first[0] == second[0]:
            continue
        conservative_records.append(
            {
                "layer": "double_conservative",
                "source": "foldx_ddg_lt_minus0p5_pairwise",
                "component_ddg_sum": first[3] + second[3],
                "component_ddg_values": f"{first[3]:.6g};{second[3]:.6g}",
                "mutations": [(first[0], first[1], first[2]), (second[0], second[1], second[2])],
            }
        )

    middle_entries = foldx[foldx["ddg"] < args.middle_ddg_cutoff].copy()
    middle_single = [
        (int(row.position), str(row.wt), str(row.mut), float(row.ddg))
        for row in middle_entries.itertuples(index=False)
    ]
    bright_single = []
    for row in brightness.itertuples(index=False):
        wt, pos, mut = parse_mutation(row.mutation_code)
        bright_single.append((pos, wt, mut, row))

    middle_records = []
    for stable, bright in product(middle_single, bright_single):
        if stable[0] == bright[0]:
            continue
        middle_records.append(
            {
                "layer": "double_middle",
                "source": "foldx_ddg_lt0_plus_brightness_top20",
                "stable_component": f"{stable[1]}{stable[0]}{stable[2]}",
                "stable_foldx_single_ddg": stable[3],
                "brightness_component": bright[3].mutation_code,
                "brightness_rank": int(bright[3].brightness_rank),
                "brightness_mlp_selected_score": float(bright[3].mlp_selected_score),
                "brightness_mlp_full_score": float(bright[3].mlp_full_score),
                "mutations": [(stable[0], stable[1], stable[2]), (bright[0], bright[1], bright[2])],
            }
        )

    aggressive_records = []
    for first, second in combinations(bright_single, 2):
        if first[0] == second[0]:
            continue
        aggressive_records.append(
            {
                "layer": "double_aggressive",
                "source": "brightness_top20_pairwise_unique",
                "brightness_component_1": first[3].mutation_code,
                "brightness_component_2": second[3].mutation_code,
                "brightness_rank_1": int(first[3].brightness_rank),
                "brightness_rank_2": int(second[3].brightness_rank),
                "mutations": [(first[0], first[1], first[2]), (second[0], second[1], second[2])],
            }
        )

    outputs = {
        "single_all_positions": make_rows(all_single_records, wt_seq, excluded_sequences),
        "double_conservative": make_rows(conservative_records, wt_seq, excluded_sequences),
        "double_middle": make_rows(middle_records, wt_seq, excluded_sequences),
        "double_aggressive": make_rows(aggressive_records, wt_seq, excluded_sequences),
    }
    for name, frame in outputs.items():
        csv_path = args.outdir / f"{name}.csv"
        fasta_path = args.outdir / f"{name}.fasta"
        frame.to_csv(csv_path, index=False)
        write_fasta(frame, fasta_path)

    combined = pd.concat(outputs.values(), ignore_index=True, sort=False)
    combined.to_csv(args.outdir / "qiongju_all_layers.csv", index=False)
    write_fasta(combined, args.outdir / "qiongju_all_layers.fasta")
    combined_unique = combined.drop_duplicates("sequence", keep="first").reset_index(drop=True)
    combined_unique.to_csv(args.outdir / "qiongju_all_layers_unique.csv", index=False)
    write_fasta(combined_unique, args.outdir / "qiongju_all_layers_unique.fasta")

    summary = {
        "foldx_positionscan_rows": int(len(foldx)),
        "foldx_positionscan_positions": int(foldx["position"].nunique()),
        "foldx_ddg_lt0_entries": int((foldx["ddg"] < 0).sum()),
        "foldx_ddg_lt0_positions": int(foldx.loc[foldx["ddg"] < 0, "position"].nunique()),
        "foldx_ddg_lt_minus0p5_entries": int((foldx["ddg"] < -0.5).sum()),
        "brightness_top_n": int(len(brightness)),
        "outputs": {name: int(len(frame)) for name, frame in outputs.items()},
        "combined_rows": int(len(combined)),
        "combined_duplicate_sequences": int(combined["sequence"].duplicated().sum()),
        "combined_unique_rows": int(len(combined_unique)),
        "notes": [
            "Conservative layer keeps the original FoldX ddG < -0.5 pairwise rule.",
            "Middle layer uses FoldX ddG < 0 entries because the actual ddG < -0.5 table has 264 entries, not ~600; ddG < 0 has 624 entries and matches the requested ~13k scale with top20 brightness singles.",
            "Aggressive layer is unique unordered top20 brightness pairs; raw 20x20 is 400, but unique non-self pairs are smaller after deduplication.",
        ],
    }
    (args.outdir / "qiongju_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
