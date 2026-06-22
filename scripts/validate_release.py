#!/usr/bin/env python3
"""Validate all six released candidates against the sfGFP reference."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from gfp_design.sequence import read_fasta, validate_candidate


ROOT = Path(__file__).resolve().parents[1]


def validate_route(route: str, reference: str, constraints: dict) -> set[str]:
    route_dir = ROOT / "results" / route
    with (route_dir / "final_candidates.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2:
        raise ValueError(f"{route}: expected 2 candidates, found {len(rows)}")
    fasta_sequences = set(read_fasta((route_dir / "final_candidates.fasta").read_text()).values())
    csv_sequences = {row["sequence"] for row in rows}
    if fasta_sequences != csv_sequences:
        raise ValueError(f"{route}: FASTA and CSV sequences differ")
    for row in rows:
        sequence = row["sequence"]
        validate_candidate(reference, sequence, row["mutation_code"])
        for position in constraints["always_protected_positions"]:
            if sequence[position - 1] != reference[position - 1]:
                raise ValueError(f"{route}: protected position {position} was changed")
        for position, (wild_type, mutant) in enumerate(zip(reference, sequence), start=1):
            if mutant == "C" and wild_type != "C":
                raise ValueError(f"{route}: candidate introduces Cys at position {position}")
        if int(row["num_mutations"]) != len(row["mutation_code"].split(",")):
            raise ValueError(f"{route}: incorrect num_mutations for {row['mutation_code']}")
    return csv_sequences


def main() -> None:
    reference = (ROOT / "data/reference/sfgfp.txt").read_text().strip()
    constraints = json.loads((ROOT / "configs/design_constraints.json").read_text())
    all_sequences: set[str] = set()
    for route in ("conservative", "complement", "radical"):
        sequences = validate_route(route, reference, constraints)
        if overlap := all_sequences & sequences:
            raise ValueError(f"Duplicate sequence across routes: {overlap}")
        all_sequences.update(sequences)
        print(f"{route}: 2 candidates passed")
    print("release validation passed: 6 unique candidates")


if __name__ == "__main__":
    main()
