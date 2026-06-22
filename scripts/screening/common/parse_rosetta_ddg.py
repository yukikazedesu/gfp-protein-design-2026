#!/usr/bin/env python3
"""Merge Rosetta cartesian_ddg .ddg files back into rosetta.csv."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROSETTA_DIR = ROOT / "outputs/screening/rosetta"

LINE_RE = re.compile(r"^(COMPLEX|OPT_APART):\s+Round(\d+):\s+([^:]+):\s+(-?\d+(?:\.\d+)?)")


def parse_ddg(path: Path) -> dict[str, float | int | str]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        match = LINE_RE.match(line)
        if not match:
            continue
        state, round_s, tag, score_s = match.groups()
        rows.append(
            {
                "state": state,
                "round": int(round_s),
                "tag": tag.strip(),
                "score": float(score_s),
            }
        )
    if not rows:
        raise ValueError(f"No Rosetta score rows found in {path}")
    scores = pd.DataFrame(rows)
    complex_scores = scores[scores["state"] == "COMPLEX"].copy()
    wt = complex_scores[complex_scores["tag"].str.startswith("WT")]["score"]
    mutant = complex_scores[~complex_scores["tag"].str.startswith("WT")]["score"]
    if wt.empty or mutant.empty:
        raise ValueError(f"Missing WT or mutant COMPLEX score rows in {path}")
    return {
        "rosetta_ddg_file": str(path),
        "rosetta_wt_score_mean": float(wt.mean()),
        "rosetta_wt_score_min": float(wt.min()),
        "rosetta_mut_score_mean": float(mutant.mean()),
        "rosetta_mut_score_min": float(mutant.min()),
        "rosetta_cartesian_ddg_mean": float(mutant.mean() - wt.mean()),
        "rosetta_cartesian_ddg_min": float(mutant.min() - wt.min()),
        "rosetta_mutant_rounds": int(len(mutant)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rosetta-dir", type=Path, default=DEFAULT_ROSETTA_DIR)
    args = parser.parse_args()

    source_csv = args.rosetta_dir / "rosetta.csv"
    candidates = pd.read_csv(source_csv)
    records = []
    errors = []
    for row in candidates.itertuples(index=False):
        outdir = args.rosetta_dir / "outputs" / row.rosetta_id
        ddg_files = sorted(outdir.glob("*.ddg"))
        if not ddg_files:
            errors.append({"rosetta_id": row.rosetta_id, "error": "missing .ddg output"})
            continue
        try:
            parsed = parse_ddg(ddg_files[0])
            parsed["rosetta_id"] = row.rosetta_id
            records.append(parsed)
        except Exception as exc:
            errors.append({"rosetta_id": row.rosetta_id, "error": str(exc)})

    records_df = pd.DataFrame(records)
    if records_df.empty:
        raise RuntimeError("No Rosetta .ddg files were parsed successfully")
    result = candidates.merge(records_df, on="rosetta_id", how="left")
    out_csv = args.rosetta_dir / "rosetta_cartesian_ddg_results.csv"
    result.to_csv(out_csv, index=False)
    pd.DataFrame(errors).to_csv(args.rosetta_dir / "rosetta_parse_errors.csv", index=False)

    print(f"parsed={len(records)} errors={len(errors)}")
    print(f"output={out_csv}")
    if errors:
        print(f"errors={args.rosetta_dir / 'rosetta_parse_errors.csv'}")


if __name__ == "__main__":
    main()
