#!/usr/bin/env python3
"""Summarize ColabFold score JSON files into one CSV."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def mean(values: object) -> float | None:
    if not isinstance(values, list) or not values:
        return None
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    if not numeric:
        return None
    return statistics.fmean(numeric)


def parse_query_name(path: Path) -> str:
    name = path.name
    marker = "_scores_rank_"
    if marker in name:
        return name.split(marker, 1)[0]
    return path.stem


def summarize(score_dir: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(score_dir.rglob("*_scores_rank_*.json")):
        with path.open() as handle:
            payload = json.load(handle)
        rows.append(
            {
                "query": parse_query_name(path),
                "score_json": str(path),
                "mean_plddt": mean(payload.get("plddt")),
                "ptm": payload.get("ptm"),
                "iptm": payload.get("iptm"),
                "ranking_confidence": payload.get("ranking_confidence"),
                "max_pae": payload.get("max_pae"),
            }
        )
    rows.sort(
        key=lambda row: (
            row["query"],
            -(row["ranking_confidence"] if isinstance(row["ranking_confidence"], (int, float)) else -1),
            -(row["mean_plddt"] if isinstance(row["mean_plddt"], (int, float)) else -1),
        )
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-dir",
        default="outputs/screening/colabfold/predictions",
        help="ColabFold output directory containing *_scores_rank_*.json files.",
    )
    parser.add_argument(
        "--out-csv",
        default="outputs/screening/colabfold/summary.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    score_dir = Path(args.score_dir)
    out_csv = Path(args.out_csv)
    rows = summarize(score_dir)
    if not rows:
        raise SystemExit(f"No score JSON files found under {score_dir}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} model-score rows to {out_csv}")


if __name__ == "__main__":
    main()
