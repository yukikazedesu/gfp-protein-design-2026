#!/usr/bin/env python3
"""Prepare ESM3 mask-generation task CSVs for the complement folders."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GROUPS = [
    ("G1", "7,8,12,114,119", "N terminal barrel hydrophobic/aromatic patch"),
    ("G2", "18,27,29,53,60", "Surface hydrophobic band"),
    ("G3", "22,54,55,106,130", "22/54/55 and 106/130 contact patch"),
    ("G4", "57,207,216,218", "Outer cross-strand patch"),
    ("G5", "75,78,226,227,229", "C-terminal cap region"),
    ("G6", "93,109,111,186,188", "Charged/polar surface patch"),
    ("G7", "100,103,106,130,136", "Mid-barrel aromatic/hydrophobic edge patch"),
    ("G8", "149,151,200,227,228", "Lower cap neighboring region"),
    ("G9", "154,156,159,195,196", "Local barrel-side rearrangement"),
    ("G10", "166,168,176,178,180", "Mixed charged/hydrophobic surface patch"),
    ("G11", "162,164,182,184", "Chromophore shell, high risk"),
    ("G12", "40,41,43,221,223", "N/C terminal barrel-contact region"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference/sfgfp.txt")
    parser.add_argument("--double-outdir", type=Path, default=ROOT / "outputs/generation/complement/double_mask")
    parser.add_argument("--multipal-outdir", type=Path, default=ROOT / "outputs/generation/complement/multi_mask")
    parser.add_argument("--double-samples-per-task", type=int, default=120)
    parser.add_argument("--multipal-samples-per-task", type=int, default=500)
    return parser.parse_args()


def read_sequence(path: Path) -> str:
    return "".join(line.strip() for line in path.read_text().splitlines() if line.strip()).upper()


def masked_sequence(sequence: str, positions: list[int]) -> str:
    chars = list(sequence)
    for pos in positions:
        chars[pos - 1] = "_"
    return "".join(chars)


def write_tasks(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    sequence = read_sequence(args.reference)

    group_rows = []
    double_rows = []
    multipal_rows = []
    for group_id, positions_text, description in GROUPS:
        positions = [int(x) for x in positions_text.split(",")]
        group_rows.append(
            {
                "group_id": group_id,
                "positions": positions_text,
                "num_positions": len(positions),
                "description": description,
            }
        )
        for pair in combinations(positions, 2):
            task_id = f"{group_id}_double_{pair[0]}_{pair[1]}"
            double_rows.append(
                {
                    "task_id": task_id,
                    "group_id": group_id,
                    "group_positions": positions_text,
                    "mask_positions": ",".join(str(x) for x in pair),
                    "mask_width": len(pair),
                    "samples_per_task": args.double_samples_per_task,
                    "base_sequence": sequence,
                    "masked_sequence": masked_sequence(sequence, list(pair)),
                    "description": description,
                }
            )
        multipal_rows.append(
            {
                "task_id": f"{group_id}_multipal_all",
                "group_id": group_id,
                "group_positions": positions_text,
                "mask_positions": positions_text,
                "mask_width": len(positions),
                "samples_per_task": args.multipal_samples_per_task,
                "base_sequence": sequence,
                "masked_sequence": masked_sequence(sequence, positions),
                "description": description,
            }
        )

    for outdir, rows, layer_name in [
        (args.double_outdir, double_rows, "double"),
        (args.multipal_outdir, multipal_rows, "multipal"),
    ]:
        write_tasks(outdir / "mask_tasks.csv", rows)
        write_tasks(outdir / "mask_groups.csv", group_rows)
        summary = {
            "layer": layer_name,
            "num_groups": len(GROUPS),
            "num_tasks": len(rows),
            "total_requested_generations": sum(int(row["samples_per_task"]) for row in rows),
            "output_task_csv": str(outdir / "mask_tasks.csv"),
        }
        (outdir / "input_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
