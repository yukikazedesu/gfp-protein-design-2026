#!/usr/bin/env python3
"""Route A step 03: rank first-batch blocks and keep group topK sets."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_route_A_blocks import GROUPS, ROUTE_DIR, write_fasta


SORT_COLUMNS = [
    "group",
    "site_score_mean",
    "num_block_mutations",
    "conditional_rank_mean",
    "thermompnn_ddg_sum",
    "foldx_ddg_sum",
    "mutation_code",
]


def main() -> None:
    blocks_csv = ROUTE_DIR / "route_A_single_group_blocks_all.csv"
    if not blocks_csv.exists():
        raise SystemExit(f"Missing {blocks_csv}. Run 02_enumerate_single_group_blocks.py first.")

    blocks = pd.read_csv(blocks_csv)
    missing = [col for col in SORT_COLUMNS if col not in blocks.columns]
    if missing:
        raise SystemExit(f"Missing required ranking columns in {blocks_csv}: {missing}")

    ranked = blocks.sort_values(SORT_COLUMNS, ascending=[True, True, True, True, True, True, True]).copy()
    ranked["group_block_rank"] = ranked.groupby("group").cumcount() + 1
    ranked["variant_id"] = ranked.apply(
        lambda row: f"A1_{row['group']}_block{int(row['group_block_rank']):05d}", axis=1
    )
    ranked = ranked.reset_index(drop=True)

    ranked_csv = ROUTE_DIR / "route_A_single_group_blocks_ranked.csv"
    ranked.to_csv(ranked_csv, index=False)

    for top_n in (10, 20, 30, 100):
        top = ranked[ranked["group_block_rank"] <= top_n].copy()
        top_csv = ROUTE_DIR / f"route_A_single_group_blocks_top{top_n}.csv"
        top_fasta = ROUTE_DIR / f"route_A_first_batch_single_group_blocks_top{top_n}.fasta"
        top.to_csv(top_csv, index=False)
        write_fasta(top, top_fasta)
        print(f"top{top_n}_rows={len(top)}")

    for group in GROUPS:
        count = int((ranked["group"] == group).sum())
        print(f"{group}_ranked_blocks={count}")

    print(f"wrote={ranked_csv}")


if __name__ == "__main__":
    main()
