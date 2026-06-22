#!/usr/bin/env python3
"""Route A step 04: build second-batch block combinations from group topK blocks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_route_A_blocks import ROUTE_DIR, combine_blocks, write_explain, write_fasta


COMBO1_PLANS = {
    "G12p_G4_top30x30",
    "G12p_G8_top30x30",
    "G12p_G4_G8_top20x20x20",
}


def main() -> None:
    ranked_csv = ROUTE_DIR / "route_A_single_group_blocks_ranked.csv"
    if not ranked_csv.exists():
        raise SystemExit(f"Missing {ranked_csv}. Run 03_select_first_batch_top_blocks.py first.")

    blocks = pd.read_csv(ranked_csv)
    combos = combine_blocks(blocks)

    combined_csv = ROUTE_DIR / "route_A_second_batch_combos.csv"
    combined_fasta = ROUTE_DIR / "route_A_second_batch_combos.fasta"
    combos.to_csv(combined_csv, index=False)
    write_fasta(combos, combined_fasta)

    combo1 = combos[combos["plan"].isin(COMBO1_PLANS)].copy()
    combo2 = combos[~combos["plan"].isin(COMBO1_PLANS)].copy()
    combo1.to_csv(ROUTE_DIR / "route_A_second_batch_combo1_G12p_focused.csv", index=False)
    combo2.to_csv(ROUTE_DIR / "route_A_second_batch_combo2_G4_G8_G9_G10_expanded.csv", index=False)
    write_fasta(combo1, ROUTE_DIR / "route_A_second_batch_combo1_G12p_focused.fasta")
    write_fasta(combo2, ROUTE_DIR / "route_A_second_batch_combo2_G4_G8_G9_G10_expanded.fasta")

    for plan, sub in combos.groupby("plan", sort=False):
        safe = plan.replace("'", "").replace("/", "_")
        sub.to_csv(ROUTE_DIR / f"route_A_second_batch_{safe}.csv", index=False)
        print(f"{plan}_rows={len(sub)}")

    site_top5_csv = ROUTE_DIR / "route_A_site_top5_with_wt.csv"
    site_top5 = pd.read_csv(site_top5_csv) if site_top5_csv.exists() else pd.DataFrame()
    write_explain(site_top5, blocks, combos)

    print(f"combo1_rows={len(combo1)}")
    print(f"combo2_rows={len(combo2)}")
    print(f"second_batch_total_rows={len(combos)}")
    print(f"wrote={combined_csv}")
    print(f"wrote={combined_fasta}")


if __name__ == "__main__":
    main()
