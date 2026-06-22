#!/usr/bin/env python3
"""Route A step 01: select per-site top5 candidates with WT included."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_route_A_blocks import (
    BASE_FIXED_MUTATIONS,
    GROUPS,
    ROUTE_DIR,
    SITE_TOP_N,
    build_candidate_pool,
)


def main() -> None:
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)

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
    top5 = pool[pool["site_rank"] <= SITE_TOP_N].copy()

    pool.to_csv(ROUTE_DIR / "route_A_site_candidate_pool_with_wt.csv", index=False)
    top5.to_csv(ROUTE_DIR / "route_A_site_top5_with_wt.csv", index=False)

    print(f"candidate_pool_rows={len(pool)}")
    print(f"top5_rows={len(top5)}")
    print(f"groups={','.join(GROUPS)}")
    print(f"wrote={ROUTE_DIR / 'route_A_site_top5_with_wt.csv'}")


if __name__ == "__main__":
    main()
