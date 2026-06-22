#!/usr/bin/env python3
"""Validate, deduplicate, and compare ESM3-generated sequences to prior pools."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", required=True, nargs="+", type=Path)
    parser.add_argument("--tasks-csv", required=True, type=Path)
    parser.add_argument("--existing-csv", action="append", default=[], type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sequence_set(path: Path) -> set[str]:
    rows = read_rows(path)
    if not rows:
        return set()
    fields = rows[0]
    column = "sequence" if "sequence" in fields else "Sequence"
    if column not in fields:
        raise ValueError(f"{path} has neither sequence nor Sequence column")
    return {row[column].strip().upper() for row in rows if row.get(column)}


def mutation_code(reference: str, sequence: str) -> tuple[str, list[int]]:
    mutations = []
    positions = []
    for position, (wild_type, mutant) in enumerate(zip(reference, sequence), start=1):
        if wild_type != mutant:
            positions.append(position)
            mutations.append(f"{wild_type}{position}{mutant}")
    return ",".join(mutations) if mutations else "WT", positions


def main() -> None:
    args = parse_args()
    tasks = read_rows(args.tasks_csv)
    if not tasks:
        raise ValueError("Task table is empty")
    task_by_id = {row["task_id"]: row for row in tasks}
    reference = tasks[0]["base_sequence"].strip().upper()
    existing = set().union(*(sequence_set(path) for path in args.existing_csv))
    accepted: dict[str, dict[str, object]] = {}
    counters = {"raw": 0, "status_error": 0, "invalid": 0, "cys": 0, "wt_at_mask": 0, "duplicate": 0, "existing": 0}

    for path in args.raw_csv:
        for row in read_rows(path):
            counters["raw"] += 1
            if row.get("status") != "ok":
                counters["status_error"] += 1
                continue
            sequence = row.get("sequence", "").strip().upper()
            task = task_by_id.get(row.get("task_id", ""))
            if task is None or len(sequence) != len(reference) or set(sequence) - AA20:
                counters["invalid"] += 1
                continue
            mask_positions = {int(value) for value in task["mask_positions"].split(",")}
            code, positions = mutation_code(reference, sequence)
            if set(positions) != mask_positions:
                counters["wt_at_mask"] += 1
                continue
            if any(sequence[position - 1] == "C" and reference[position - 1] != "C" for position in positions):
                counters["cys"] += 1
                continue
            if sequence in existing:
                counters["existing"] += 1
                continue
            if sequence in accepted:
                counters["duplicate"] += 1
                continue
            accepted[sequence] = {
                "sequence_id": f"complement_var{len(accepted) + 1:06d}",
                "task_id": row["task_id"],
                "group_id": task["group_id"],
                "mutation_code": code,
                "num_mutations": len(positions),
                "sequence": sequence,
            }

    rows = list(accepted.values())
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sequence_id", "task_id", "group_id", "mutation_code", "num_mutations", "sequence"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {**counters, "accepted_unique_new": len(rows), "output_csv": str(args.output_csv)}
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
