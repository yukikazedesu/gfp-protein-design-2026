#!/usr/bin/env python3
"""Select FoldX-filtered candidates and prepare Rosetta cartesian_ddg jobs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    ROOT
    / "outputs/screening/complement/foldx/foldx_combo_ddg.csv"
)
DEFAULT_OUT_DIR = ROOT / "outputs/screening/complement/rosetta"
DEFAULT_REFERENCE = ROOT / "data/reference/sfgfp.txt"
DEFAULT_PDB = ROOT / "data/reference/2B3P_sfGFP238_core_2_232_foldx_repaired.pdb"
QUOTAS = {1: 12, 2: 138, 4: 45, 5: 5}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "H1S": "H",
    "H2S": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
    "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--pdb", type=Path, default=DEFAULT_PDB)
    parser.add_argument("--foldx-max-ddg", type=float, default=2.0)
    parser.add_argument("--num-chunks", type=int, default=8)
    return parser.parse_args()


def read_sequence(path: Path) -> str:
    sequence = "".join(
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.startswith(">")
    ).upper()
    if not sequence or set(sequence) - AA20:
        raise ValueError(f"Invalid reference sequence: {path}")
    return sequence


def pdb_chain_sequence(path: Path, chain: str = "A") -> str:
    residues = []
    seen = set()
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA" or line[21].strip() != chain:
            continue
        key = (line[21], line[22:26], line[26])
        if key in seen:
            continue
        seen.add(key)
        name = line[17:20].strip()
        if name not in AA3_TO_1:
            raise ValueError(f"Unsupported PDB residue {name} in {path}")
        residues.append(AA3_TO_1[name])
    if not residues:
        raise ValueError(f"No chain {chain} CA residues in {path}")
    return "".join(residues)


def parse_mutations(code: str, reference: str, sequence: str):
    mutations = []
    positions = set()
    for token in str(code).replace(",", " ").split():
        match = MUTATION_RE.fullmatch(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token {token!r}")
        wt_aa, pos_text, new_aa = match.groups()
        pos = int(pos_text)
        if pos in positions:
            raise ValueError(f"Duplicate mutation position in {code!r}: {pos}")
        positions.add(pos)
        if not 1 <= pos <= len(reference):
            raise ValueError(f"Mutation {token} is outside the reference")
        if reference[pos - 1] != wt_aa or sequence[pos - 1] != new_aa:
            raise ValueError(f"Mutation {token} disagrees with reference or candidate sequence")
        if wt_aa != new_aa:
            mutations.append((wt_aa, pos, new_aa))
    if not mutations:
        raise ValueError(f"No real mutations in {code!r}")
    return mutations


def rankloss(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="raise").rank(method="average", pct=True, ascending=True)


def select_candidates(df: pd.DataFrame, max_ddg: float) -> pd.DataFrame:
    out = df.copy()
    out["rosetta_select_prior_rankloss"] = rankloss(out["foldx_select_composite_rankloss"])
    out["rosetta_select_foldx_rankloss"] = rankloss(out["foldx_combo_ddg"])
    out["rosetta_select_composite_rankloss"] = (
        0.65 * out["rosetta_select_prior_rankloss"]
        + 0.35 * out["rosetta_select_foldx_rankloss"]
    )
    eligible = out[out["foldx_combo_ddg"] <= max_ddg].copy()

    selected_parts = []
    for mutation_count, quota in QUOTAS.items():
        pool = eligible[eligible["num_mutations"].astype(int) == mutation_count]
        if len(pool) < quota:
            raise ValueError(
                f"Only {len(pool)} eligible {mutation_count}-mutation candidates at "
                f"FoldX ddG <= {max_ddg}; quota is {quota}"
            )
        selected_parts.append(
            pool.sort_values(
                ["rosetta_select_composite_rankloss", "foldx_combo_ddg", "variant_id"],
                kind="stable",
            ).head(quota)
        )

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values(
        ["rosetta_select_composite_rankloss", "foldx_combo_ddg", "variant_id"],
        kind="stable",
    ).reset_index(drop=True)
    selected.insert(0, "rosetta_select_rank", range(1, len(selected) + 1))
    selected.insert(
        1,
        "rosetta_id",
        [f"finale_complement_rosetta_var{i:06d}" for i in range(1, len(selected) + 1)],
    )
    return selected


def write_inputs(selected: pd.DataFrame, out_dir: Path, reference: str, pdb: Path, chunks: int) -> None:
    if chunks < 1:
        raise ValueError("--num-chunks must be positive")
    mut_dir = out_dir / "mutfiles"
    chunk_dir = out_dir / "chunks"
    shutil.rmtree(mut_dir, ignore_errors=True)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    mut_dir.mkdir(parents=True)
    chunk_dir.mkdir(parents=True)
    shutil.copy2(pdb, out_dir / pdb.name)

    mutfile_paths = []
    for row in selected.itertuples(index=False):
        sequence = str(row.sequence).strip().upper()
        mutations = parse_mutations(row.mutation_code, reference, sequence)
        if len(mutations) != int(row.num_mutations):
            raise ValueError(f"{row.variant_id} mutation count mismatch")
        lines = [f"total {len(mutations)}", str(len(mutations))]
        for wt_aa, full_position, new_aa in mutations:
            pose_position = full_position - 1
            if not 1 <= pose_position <= 231:
                raise ValueError(f"Mutation position {full_position} cannot map to the core PDB")
            lines.append(f"{wt_aa} {pose_position} {new_aa}")
        path = mut_dir / f"{row.rosetta_id}.mutfile"
        path.write_text("\n".join(lines) + "\n")
        mutfile_paths.append(str(path.resolve()))
    selected["rosetta_mutfile"] = mutfile_paths

    for chunk_index in range(chunks):
        part = selected.iloc[chunk_index::chunks].copy()
        current = chunk_dir / f"chunk_{chunk_index:02d}"
        current.mkdir()
        part.to_csv(current / "rosetta_chunk.csv", index=False)
        with (current / "job_list.tsv").open("w") as handle:
            for row in part.itertuples(index=False):
                handle.write(f"{row.rosetta_id}\t{row.rosetta_mutfile}\n")


def main() -> None:
    args = parse_args()
    reference = read_sequence(args.reference)
    if len(reference) != 238:
        raise ValueError(f"Expected a 238-aa reference, found {len(reference)}")
    if pdb_chain_sequence(args.pdb) != reference[1:232]:
        raise ValueError("PDB chain A sequence does not match reference positions 2-232")

    df = pd.read_csv(args.input_csv, low_memory=False)
    required = {
        "variant_id", "sequence", "mutation_code", "num_mutations", "source_dataset",
        "group_id", "foldx_select_composite_rankloss", "foldx_combo_ddg",
    }
    if missing := sorted(required - set(df.columns)):
        raise ValueError(f"Missing required columns: {missing}")
    if df["variant_id"].duplicated().any() or df["sequence"].duplicated().any():
        raise ValueError("FoldX results contain duplicate IDs or sequences")
    if df["foldx_combo_ddg"].isna().any():
        raise ValueError("FoldX results contain missing ddG values")

    selected = select_candidates(df, args.foldx_max_ddg)
    if len(selected) != sum(QUOTAS.values()):
        raise ValueError("Selected row count does not match quotas")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_inputs(selected, args.out_dir, reference, args.pdb, args.num_chunks)
    selected.to_csv(args.out_dir / "finale_complement_selected_for_rosetta_top200.csv", index=False)
    with (args.out_dir / "finale_complement_selected_for_rosetta_top200.fasta").open("w") as handle:
        for row in selected.itertuples(index=False):
            handle.write(f">{row.rosetta_id}|{row.variant_id}|{row.mutation_code}\n{row.sequence}\n")

    summary = {
        "input_csv": str(args.input_csv),
        "input_rows": len(df),
        "selected_rows": len(selected),
        "unique_variant_ids": int(selected["variant_id"].nunique()),
        "unique_sequences": int(selected["sequence"].nunique()),
        "weights": {"prior_composite": 0.65, "foldx_combo_ddg": 0.35},
        "foldx_max_ddg": args.foldx_max_ddg,
        "mutation_count_quotas": {str(k): v for k, v in QUOTAS.items()},
        "mutation_count_counts": {
            str(k): int(v) for k, v in selected["num_mutations"].value_counts().sort_index().items()
        },
        "source_dataset_counts": selected["source_dataset"].value_counts().sort_index().to_dict(),
        "group_counts": {
            str(k): int(v) for k, v in selected["group_id"].fillna("single_all_positions").value_counts().sort_index().items()
        },
        "foldx_ddg": {
            "min": float(selected["foldx_combo_ddg"].min()),
            "median": float(selected["foldx_combo_ddg"].median()),
            "max": float(selected["foldx_combo_ddg"].max()),
        },
        "num_chunks": args.num_chunks,
        "pdb": str((args.out_dir / args.pdb.name).resolve()),
    }
    summary_path = args.out_dir / "finale_complement_selected_for_rosetta_top200.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
