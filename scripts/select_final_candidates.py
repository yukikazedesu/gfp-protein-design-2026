#!/usr/bin/env python3
"""Reproduce final complement or radical candidate selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gfp_design.selection import select_complement, select_radical


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=["complement", "radical"])
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = {
        "complement": ROOT / "data/selection_input/complement_structure_validation.csv",
        "radical": ROOT / "data/selection_input/radical_top100_with_predictions.csv",
    }
    input_csv = args.input_csv or defaults[args.route]
    output_csv = args.output_csv or ROOT / f"results/{args.route}/reproduced_selection.csv"
    table = pd.read_csv(input_csv, low_memory=False)
    selected = select_complement(table) if args.route == "complement" else select_radical(table)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_csv, index=False)
    print(selected[["final_candidate_id", "mutation_code"]].to_string(index=False))
    print(f"wrote {output_csv}")


if __name__ == "__main__":
    main()
