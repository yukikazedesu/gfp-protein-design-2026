#!/usr/bin/env python3
"""Enumerate conservative patch candidates from recorded per-site choices."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patches", type=Path, default=ROOT / "configs/patches.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference/sfgfp.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/generation/conservative/patch_candidates.csv")
    parser.add_argument("--allow-cys", action="store_true", help="Reproduce legacy choices that included Cys.")
    parser.add_argument("--exclude-sequences", type=Path, default=None, help="Optional CSV with a Sequence column.")
    return parser.parse_args()


def load_excluded(path: Path | None) -> set[str]:
    if path is None:
        return set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "Sequence" not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no Sequence column")
        return {row["Sequence"].strip().upper() for row in reader if row.get("Sequence")}


def main() -> None:
    args = parse_args()
    reference = args.reference.read_text().strip().upper()
    patches = json.loads(args.patches.read_text())
    excluded = load_excluded(args.exclude_sequences)
    rows: list[dict[str, object]] = []
    seen_sequences: set[str] = set()
    rejected_cys = rejected_exclusion = rejected_duplicate = 0

    for patch_id, patch in patches.items():
        positions = [int(position) for position in patch["positions"]]
        choices = [list(patch["legacy_candidate_aas"][str(position)]) for position in positions]
        for selected in itertools.product(*choices):
            mutations: list[str] = []
            sequence = list(reference)
            introduces_cys = False
            for position, mutant in zip(positions, selected):
                wild_type = reference[position - 1]
                introduces_cys |= mutant == "C" and wild_type != "C"
                if mutant != wild_type:
                    mutations.append(f"{wild_type}{position}{mutant}")
                    sequence[position - 1] = mutant
            if introduces_cys and not args.allow_cys:
                rejected_cys += 1
                continue
            sequence_text = "".join(sequence)
            if sequence_text in excluded:
                rejected_exclusion += 1
                continue
            if sequence_text in seen_sequences:
                rejected_duplicate += 1
                continue
            seen_sequences.add(sequence_text)
            rows.append({
                "variant_id": f"{patch_id}_var{len(rows) + 1:06d}",
                "group": patch_id,
                "mutation_code": ",".join(mutations) if mutations else "WT",
                "num_mutations": len(mutations),
                "sequence": sequence_text,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written={len(rows)}")
    print(f"rejected_new_cys={rejected_cys}")
    print(f"rejected_exclusion={rejected_exclusion}")
    print(f"rejected_cross_patch_duplicates={rejected_duplicate}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
