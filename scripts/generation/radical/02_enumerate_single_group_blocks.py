#!/usr/bin/env python3
"""Route A step 02: enumerate first-batch single-group blocks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_route_A_blocks import (
    GROUPS,
    ROUTE_DIR,
    enumerate_single_group_blocks,
    read_base_sequence,
    write_fasta,
)


def main() -> None:
    site_top5_csv = ROUTE_DIR / "route_A_site_top5_with_wt.csv"
    if not site_top5_csv.exists():
        raise SystemExit(f"Missing {site_top5_csv}. Run 01_select_site_top5_with_wt.py first.")

    site_top5 = pd.read_csv(site_top5_csv)
    base_sequence = read_base_sequence()
    blocks = enumerate_single_group_blocks(site_top5, base_sequence)

    all_csv = ROUTE_DIR / "route_A_single_group_blocks_all.csv"
    all_fasta = ROUTE_DIR / "route_A_first_batch_single_group_blocks_all.fasta"
    blocks.to_csv(all_csv, index=False)
    write_fasta(blocks, all_fasta)

    for group in GROUPS:
        sub = blocks[blocks["group"] == group].copy()
        sub.to_csv(ROUTE_DIR / f"route_A_first_batch_{group}_blocks_all.csv", index=False)
        write_fasta(sub, ROUTE_DIR / f"route_A_first_batch_{group}_blocks_all.fasta")
        print(f"{group}_blocks={len(sub)}")

    top100 = blocks[blocks["group_block_rank"] <= 100].copy()
    top100.to_csv(ROUTE_DIR / "route_A_single_group_blocks_top100.csv", index=False)
    write_fasta(top100, ROUTE_DIR / "route_A_first_batch_single_group_blocks_top100.fasta")

    print(f"single_group_blocks_total={len(blocks)}")
    print(f"wrote={all_csv}")
    print(f"wrote={all_fasta}")


if __name__ == "__main__":
    main()
