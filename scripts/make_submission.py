#!/usr/bin/env python3
"""Create the six-row competition submission CSV from released candidates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from gfp_design.sequence import validate_candidate


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-name", required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    team_name = args.team_name.strip()
    if not team_name:
        raise ValueError("--team-name must not be empty")
    reference = (ROOT / "data/reference/sfgfp.txt").read_text().strip()
    rows: list[dict[str, str]] = []
    for route in ("conservative", "complement", "radical"):
        with (ROOT / f"results/{route}/final_candidates.csv").open(newline="") as handle:
            candidates = list(csv.DictReader(handle))
        if len(candidates) != 2:
            raise ValueError(f"{route}: expected two candidates")
        for candidate in candidates:
            validate_candidate(reference, candidate["sequence"], candidate["mutation_code"])
            rows.append(
                {
                    "Team_Name": team_name,
                    "Seq_ID": str(len(rows) + 1),
                    "Sequence": candidate["sequence"],
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Team_Name", "Seq_ID", "Sequence"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} sequences to {args.output}")


if __name__ == "__main__":
    main()
